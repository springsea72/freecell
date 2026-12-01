"""Test the frozen tail-progress route with a fused opening on reserved deals 4801–4850."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_queue_routes import (
    RULES, SETTINGS as CALIBRATION_SETTINGS, _load_inputs as _load_calibration_sources, _summary as _calibration_summary,
)
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_initial_opening_value_holdout import SEARCH_SETTINGS
from benchmarks.compare_opening_fusion_route_holdout import _load_inputs as _load_frozen_models
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_rank_fusion_holdout import _rank_board
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
import initial_branch_search as search
from learned_policy import _import_torch
from solver import SearchContinuation
from trace_io import move_to_dict


DEALS = list(range(4801, 4851))
CANDIDATE = "tail_fusion"
FIXED_OPENINGS = ("heuristic_second", "fusion_first")
METHODS = ("direct", *FIXED_OPENINGS, "tail_heuristic", CANDIDATE)
PAIRS = {f"candidate_vs_{name}": (name, CANDIDATE) for name in METHODS[1:-1]}
SETTINGS = {**SEARCH_SETTINGS, "tail_expansions": search.TAIL_EXPANSIONS, "candidate": CANDIDATE,
            "action_model": "frozen", "value_model": "shared_encoder",
            "fusion": {"weights": [1, 1], "order": "ascending_rank_sum", "tie_break": "action_rank",
                       "representative": "action", "opening_rank": 1}}


def _load_inputs(verification, target, torch):
    source, calibration, calibration_refs = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    batches = calibration["cohorts"]
    rows = [row for batch in batches for row in batch["cases"]]
    selection = _calibration_summary(rows[:100])
    order = sorted(RULES, key=lambda name: (-selection["methods"][name]["solved"],
                                             selection["methods"][name]["expanded_nodes"]))
    if (len(batches) != 3 or [row["seed"] for row in rows] != list(range(4651, 4801))
            or calibration["settings"] != CALIBRATION_SETTINGS or calibration["selection"] != selection
            or calibration["review"] != _calibration_summary(rows[100:]) or calibration["selection_order"] != order
            or not (order[0] == calibration["candidate"] == proof["candidate"] == "tail_peak")
            or proof["deals"] != 150 or proof["pause_snapshots_verified"] != 38):
        raise ValueError("the archive does not match the frozen tail-progress calibration")
    scan_proof, _ = read_file_reference(source, batches[-1]["inputs"]["opening_scan"]["verification"])
    validated, frozen = _load_calibration_sources(scan_proof, target)
    for batch, (_, cases, _, _, report_refs, scan_refs) in zip(batches, validated, strict=True):
        if [row["seed"] for row in batch["cases"]] != [row["seed"] for row in cases]:
            raise ValueError("calibrated cases differ from the verified comparisons")
        for label, refs in (("comparison", report_refs), ("opening_scan", scan_refs)):
            for name, ref in batch["inputs"][label].items():
                if _reference(*read_file_reference(source, ref), target) != refs[name]:
                    raise ValueError("calibration uses different verified comparison or scan inputs")

    _, previous, _, _, previous_refs, _ = validated[-1]
    previous_path, raw = read_file_reference(source, batches[-1]["inputs"]["comparison"]["report"])
    previous_data = json.loads(raw)
    prior_proof, _ = read_file_reference(previous_path, previous_data["inputs"]["calibration"]["verification"])
    value, scorer, earlier, prior_refs = _load_frozen_models(prior_proof, target, torch)
    manifest, raw = read_file_reference(source, calibration["frozen_manifest"])
    if (_reference(manifest, raw, target) != frozen or frozen != prior_refs["frozen_manifest"]
            or previous_data["prior_archived_deals_verified"] != earlier):
        raise ValueError("the calibrated routes do not use the verified model and historical deal count")
    historical = set(range(3751, 3751 + earlier)) | {case["seed"] for case in previous}
    evaluation = set(DEALS)
    if (historical != set(range(3751, 4801)) or len(DEALS) != 50 or len(evaluation) != 50
            or evaluation.intersection(historical)):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    _check_model_splits(manifest, raw, evaluation)
    return value, scorer, len(historical), {"calibration": calibration_refs, "previous_comparison": previous_refs,
                                             "frozen_manifest": frozen}


def _fusion_opening(board, value, scorer, torch):
    _, ranking = _rank_board(board, value, scorer, torch)
    entry = ranking["fused_class_order"][0]
    move = board.generate_legal_moves()[entry["action_representative_index"] - 1]
    child = board.clone()
    if not child.apply_move(move):
        raise ValueError("the selected first fusion representative is illegal")
    return move, child


def _check_routed(actual, row, branch_method, branch_route, *, pending_home=False, tail_expansions=search.TAIL_EXPANSIONS):
    first = row["first_stage"]
    _check_result(actual.first, first)
    if first["solved"]:
        route, expected, index = "first_stage", first, None
    elif pending_home or search.tail_peak_improved(actual.peak_foundation_cards, actual.first_peak_expansion,
                                                  actual.first.expanded_nodes, tail_expansions=tail_expansions):
        route, expected, index = "continuation", row["direct"], None
    else:
        index = row["methods"][branch_method]["fallback_index"]
        branch = next(item for item in row["branches"] if item["index"] == index)
        route, expected = branch_route, branch["outcome"]
        if actual.opening_move is None or move_to_dict(actual.opening_move) != branch["move"]:
            raise ValueError("routed search used a different opening")
    if actual.route != route or (index is None and actual.opening_move is not None):
        raise ValueError("routed search used a different route")
    _check_result(actual.result, expected)
    expanded = actual.result.expanded_nodes + (0 if index is None else actual.first.expanded_nodes)
    return {"route": route, "fallback_index": index, "solved": actual.result.solved, "expanded_nodes": expanded}


def _measure(seed, value, scorer, output, torch):
    def fusion(board):
        return _fusion_opening(board, value, scorer, torch)

    def fixed_openings(board):
        return (("heuristic_second", search.second_successor(search.heuristic_successors(board))),
                ("fusion_first", fusion(board)))

    row = _search_selected_deal(seed, output, FIXED_OPENINGS, fixed_openings)
    board = FreeCellGame(seed=seed)
    selector = Mock(wraps=fusion)
    with (
        patch.object(search, "solve_with_continuation", wraps=search.solve_with_continuation) as first_call,
        patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume_call,
        patch.object(search, "solve", wraps=search.solve) as branch_call,
    ):
        candidate = search.solve_tail_progress_initial(board, opening_selector=selector)

    counts = {"first": first_call.call_count, "resume": resume_call.call_count,
              "branch": branch_call.call_count, "opening_selector": selector.call_count}
    chosen = _check_routed(candidate, row, "fusion_first", "model_branch")
    opening_route = chosen["route"] == "model_branch"
    if counts != {"first": 1, "resume": int(chosen["route"] == "continuation"),
                  "branch": int(opening_route), "opening_selector": int(opening_route)}:
        raise ValueError("candidate made an unexpected search or scoring call")
    heuristic = search.solve_tail_progress_initial(board)
    if (heuristic.peak_foundation_cards != candidate.peak_foundation_cards
            or heuristic.first_peak_expansion != candidate.first_peak_expansion):
        raise ValueError("candidate and heuristic measured different initial peaks")
    row["methods"]["tail_heuristic"] = _check_routed(heuristic, row, "heuristic_second", "heuristic_branch")
    row["methods"][CANDIDATE] = chosen
    return {**row, "first_stage_peak": candidate.peak_foundation_cards, "first_peak_expansion": candidate.first_peak_expansion,
            "candidate_search_calls": counts}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, previous, inputs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, output, torch))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    summary = _summarize(rows, methods=METHODS, pairs=PAIRS)
    summary["candidate_routes"] = {route: [row["seed"] for row in rows if row["methods"][CANDIDATE]["route"] == route]
                                   for route in ("first_stage", "continuation", "model_branch")}
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS, "settings": SETTINGS,
            "summary": summary, "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4651–4800 queue route calibration")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening queue route holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
