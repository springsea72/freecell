"""Test the near-peak pending home move signal on reserved deals 4851–4900."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_queue_routes_holdout import _load_inputs as _load_previous_comparison
from benchmarks.calibrate_opening_queue_routes import _pause_signals
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_queue_routes_holdout import SETTINGS as TAIL_SETTINGS
from benchmarks.compare_opening_queue_routes_holdout import _check_routed, _fusion_opening, _load_inputs as _load_frozen_models
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
import initial_branch_search as search
from learned_policy import _import_torch
from solver import FoundationStats, SearchContinuation


DEALS = list(range(4851, 4901))
CANDIDATE = "tail_or_pending_home"
METHODS = ("direct", "fusion_first", "tail_fusion", CANDIDATE)
PAIRS = {f"candidate_vs_{name}": (name, CANDIDATE) for name in METHODS[1:-1]}
SETTINGS = {**TAIL_SETTINGS, "candidate": CANDIDATE,
            "queue_signal": {"pending_head_limit": search.TOP_PENDING, "maximum_peak_gap": 1, "can_move_home": True}}


def _load_inputs(verification, target, torch):
    source, scan, scan_refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    previous_proof, _ = read_file_reference(source, scan["inputs"]["verification"])
    previous_path, cases, previous_refs = _load_previous_comparison(previous_proof, target)
    previous, raw = read_file_reference(source, scan["inputs"]["report"])
    data = json.loads(raw)
    misses = [case["seed"] for case in cases if not case["first_stage"]["solved"]]
    routing = scan["summary"]["routing"]["methods"]
    if (previous.resolve() != previous_path.resolve() or _reference(previous, raw, target) != previous_refs["report"]
            or not proof["summary_independently_recounted"] or proof["pause_snapshots_verified"] != 16
            or proof["independent_opening_searches"] != 550 or proof["pending_positions_checked"] != 320
            or proof["continuation_limits_verified"] != {"4848": 4772}
            or proof["deals"] != misses or scan["deals"] != misses or [row["seed"] for row in scan["cases"]] != misses
            or routing["tail_peak"]["solved"] != 35 or routing["tail_or_near_peak_with_home_move"]["solved"] != 36
            or sorted(set(routing["tail_or_near_peak_with_home_move"]["solved_seeds"])
                      - set(routing["tail_peak"]["solved_seeds"])) != [4848]):
        raise ValueError("the archived scan does not match the verified pending-home result")
    calibration_proof, _ = read_file_reference(previous_path, data["inputs"]["calibration"]["verification"])
    value, scorer, earlier, inputs = _load_frozen_models(calibration_proof, target, torch)
    manifest, raw = read_file_reference(previous_path, data["inputs"]["frozen_manifest"])
    if _reference(manifest, raw, target) != inputs["frozen_manifest"] or data["prior_archived_deals_verified"] != earlier:
        raise ValueError("verified comparison references different frozen models or historical deals")
    historical = set(range(3751, 3751 + earlier)) | {case["seed"] for case in cases}
    evaluation = set(DEALS)
    if (historical != set(range(3751, 4851)) or len(DEALS) != 50 or len(evaluation) != 50
            or historical.intersection(evaluation)):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    _check_model_splits(manifest, raw, evaluation)
    return value, scorer, len(historical), {"opening_scan": scan_refs, "previous_comparison": previous_refs,
                                             "frozen_manifest": inputs["frozen_manifest"]}


def _first_stage_signals(board, expected):
    pauses = []
    stats = FoundationStats()
    first, queue = search.solve_with_continuation(board, search.FIRST_STAGE_NODES, search.INITIAL_DEPTH,
                                                  collapse_symmetries=True, foundation_stats=stats, on_pause=pauses.append)
    _check_result(first, expected)
    if first.solved:
        return None, stats
    if queue is None or len(pauses) != 1 or pauses[0].expanded_nodes != first.expanded_nodes:
        raise ValueError("a first-stage miss did not yield a resumable snapshot")
    return _pause_signals(pauses[0], stats), stats


def _measure(seed, value, scorer, output, torch):
    def fusion(board):
        return _fusion_opening(board, value, scorer, torch)

    row = _search_selected_deal(seed, output, ("fusion_first",), lambda board: (("fusion_first", fusion(board)),))
    board = FreeCellGame(seed=seed)
    pause, stats = _first_stage_signals(board, row["first_stage"])
    pending_home = pause is not None and pause["signals"]["near_peak_with_home_move"]
    selector = Mock(wraps=fusion)
    with (
        patch.object(search, "solve_with_continuation", wraps=search.solve_with_continuation) as first_call,
        patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume_call,
        patch.object(search, "solve", wraps=search.solve) as branch_call,
    ):
        candidate = search.solve_tail_progress_initial(board, opening_selector=selector, use_pending_home=True)
    counts = {"first": first_call.call_count, "resume": resume_call.call_count,
              "branch": branch_call.call_count, "opening_selector": selector.call_count}
    chosen = _check_routed(candidate, row, "fusion_first", "model_branch", pending_home=pending_home)
    model_branch = chosen["route"] == "model_branch"
    if counts != {"first": 1, "resume": int(chosen["route"] == "continuation"),
                  "branch": int(model_branch), "opening_selector": int(model_branch)}:
        raise ValueError("candidate made an unexpected search or scoring call")
    baseline = search.solve_tail_progress_initial(board, opening_selector=fusion)
    for decision in (candidate, baseline):
        if (decision.peak_foundation_cards, decision.first_peak_expansion) != (stats.peak_cards, stats.first_peak_expansion):
            raise ValueError("the routed first-stage peak differs from the inspected snapshot")
    row["methods"]["tail_fusion"] = _check_routed(baseline, row, "fusion_first", "model_branch")
    row["methods"][CANDIDATE] = chosen
    return {**row, "first_stage_peak": stats.peak_cards, "first_peak_expansion": stats.first_peak_expansion,
            "pause": pause, "candidate_search_calls": counts}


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
    summary["additional_queue_seeds"] = [row["seed"] for row in rows if row["methods"][CANDIDATE]["route"] == "continuation"
                                         and row["methods"]["tail_fusion"]["route"] == "model_branch"]
    summary["candidate_routes"] = {route: [row["seed"] for row in rows if row["methods"][CANDIDATE]["route"] == route]
                                   for route in ("first_stage", "continuation", "model_branch")}
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS, "settings": SETTINGS,
            "summary": summary, "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4801–4850 queue route analysis")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pending home holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
