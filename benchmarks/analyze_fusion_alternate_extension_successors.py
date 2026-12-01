"""Search all legal openings on the final misses of the 5251–5300 holdout."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_alternate_extension_holdout import (
    DEALS, SETTINGS as HOLDOUT_SETTINGS, STAGES, _load_inputs as _load_holdout_inputs, _summary as _holdout_summary,
)
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from learned_policy import _import_torch
from opening_fusion import fuse_classes, opening_class_ranks
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve
from trace_io import move_to_dict


ROUTES = ("model_branch", "continuation")
RANKINGS = ("fusion", "successor_value", "action")
SETTINGS = {
    "selection": "final_misses_after_recorded_retries", "fallback_nodes": FALLBACK_NODES,
    "max_depth": INITIAL_DEPTH - 1, "search_priority": DEFAULT_SEARCH_PRIORITY,
    "collapse_symmetries": True, "search_every_legal_coordinate": True,
    "fusion_order": "ascending_action_plus_value_class_ranks_then_action_rank",
    "fusion_representative": "action", "equal_score_break": "legal_move_order",
}


def _load_inputs(verification, target, torch):
    path, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = report["cases"]
    last = report["summary"]["stages"]["buried_first_12500"]
    if (report["settings"] != HOLDOUT_SETTINGS or report["deals"] != DEALS or [row["seed"] for row in rows] != DEALS
            or report["summary"] != _holdout_summary(rows) or proof["primary_searches_independently_replayed"] != len(rows)
            or proof["winning_traces_independently_reproduced"] != last["total_solved"]):
        raise ValueError("the holdout does not match the frozen retry budgets and verified deals")
    misses = [row for row in rows if not row["primary"]["outcome"]["solved"]
              and not any(stage["outcome"]["solved"] for stage in row["retries"].values())]
    if (len(misses) != len(rows) - last["total_solved"]
            or [sum(row["primary"]["route"] == route for row in misses) for route in ROUTES] != [8, 3]
            or [row["seed"] for row in misses if row["primary"]["route"] == "continuation"] != last["attempted_seeds"]):
        raise ValueError("expected the verified eight branch misses and three exhausted queue pairs")

    previous, _ = read_file_reference(path, report["inputs"]["previous_holdout"]["verification"])
    value, scorer, checked, model_refs = _load_holdout_inputs(previous, target, torch)
    if checked != report["prior_archived_deals_verified"] or checked != proof["prior_archived_deals_verified"]:
        raise ValueError("the earlier evaluation archive changed")
    for key, ref in report["inputs"].items():
        rebased = (_reference(*read_file_reference(path, ref), target) if key in ("frozen_manifest", "desktop") else
                   {name: _reference(*read_file_reference(path, link), target) for name, link in ref.items()})
        if rebased != model_refs[key]:
            raise ValueError("the holdout uses different verified model inputs")
    return misses, value, scorer, {"holdout": refs, "frozen_manifest": model_refs["frozen_manifest"]}


def _rank_openings(board, legal, value, scorer, torch, measured):
    _, groups, _, action, values = opening_class_ranks(board, legal, value, scorer, torch)
    classes = {group: {"indices": [], "solving_indices": []} for group in action}
    solving = set(measured["solving_indices"])
    for index, (group, trial) in enumerate(zip(groups, measured["successors"], strict=True), 1):
        if group != trial["symmetry_class"]:
            raise ValueError("ranking and search disagree on the opening symmetry class")
        classes[group]["indices"].append(index)
        if index in solving:
            classes[group]["solving_indices"].append(index)

    fusion = fuse_classes(action, values)
    for rank, item in enumerate(fusion, 1):
        item["fusion_rank"] = rank
        item["rank_sum"] = item["action_rank"] + item["value_rank"]
        item.update(classes[item["symmetry_class"]])
    rankings = {}
    for name, rank_key, representative in (
        ("fusion", "fusion_rank", "action_representative_index"),
        ("successor_value", "value_rank", "value_representative_index"),
        ("action", "action_rank", "action_representative_index"),
    ):
        order = sorted(fusion, key=lambda item: item[rank_key])
        rankings[name] = {
            "top_index": order[0][representative],
            "first_winning_class_rank": next((item[rank_key] for item in order if item["solving_indices"]), None),
            "first_winning_representative_rank": next((item[rank_key] for item in order if item[representative] in solving), None),
        }
    return fusion, rankings


def _measure(row, value, scorer, torch, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    _check_result(first, row["first_stage"])
    peak, first_peak = stats.peak_cards, stats.first_peak_expansion
    route = row["primary"]["route"]
    continues = tail_peak_improved(peak, first_peak, first.expanded_nodes, tail_expansions=HOLDOUT_SETTINGS["tail_expansions"])
    if (first.reason != "max_nodes_exceeded" or (peak, first_peak) != (row["peak_foundation_cards"], row["first_peak_expansion"])
            or continues != (route == "continuation")):
        raise ValueError("the archived first-stage routing signal changed")

    legal = board.generate_legal_moves()
    measured = _measure_successors(seed, board, legal, output)
    fusion, rankings = _rank_openings(board, legal, value, scorer, torch, measured)
    fused_index = rankings["fusion"]["top_index"]
    if route == "model_branch":
        selected = measured["successors"][fused_index - 1]
        if (row["retries"] or selected["move"] != row["primary"]["opening"]
                or selected["outcome"] != row["primary"]["outcome"]
                or first.expanded_nodes + selected["outcome"]["expanded_nodes"] != row["primary"]["total_expanded_nodes"]):
            raise ValueError("the archived first fused opening changed")
    else:
        cap = HOLDOUT_SETTINGS["primary_limit"]
        _check_result(solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True), row["primary"]["outcome"])
        if row["primary"]["opening"] is not None or row["retries"].keys() != STAGES.keys():
            raise ValueError("the exhausted deal lacked both retry queues")
        for name, (priority, cap) in STAGES.items():
            result = solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True, search_priority=priority)
            _check_result(result, row["retries"][name]["outcome"])
            if result.reason != "max_nodes_exceeded":
                raise ValueError("the deal did not exhaust both retry queues")
    return {"seed": seed, "primary_route": route, "frozen_fused_opening": move_to_dict(legal[fused_index - 1]),
            "archived_opening": row["primary"]["opening"], "fused_classes": fusion,
            "rankings": rankings, **measured}


def _summarize(rows):
    return {
        "deals": len(rows), "legal_openings": sum(len(row["successors"]) for row in rows),
        "winning_openings": sum(len(row["solving_indices"]) for row in rows),
        "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
        "winning_symmetry_classes": sum(row["solving_symmetry_classes"] for row in rows),
        "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
        "recoverable_seeds": [row["seed"] for row in rows if row["solving_indices"]],
        "no_winning_opening_seeds": [row["seed"] for row in rows if not row["solving_indices"]],
        "top_representative_wins": {method: [row["seed"] for row in rows
            if row["rankings"][method]["first_winning_representative_rank"] == 1] for method in RANKINGS},
    }


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases, value, scorer, inputs = _load_inputs(verification, output / "successors.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(case, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"checked {len(rows)}/{len(cases)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "cases": rows, "summary": _summarize(rows),
            "by_primary_route": {route: _summarize([row for row in rows if row["primary_route"] == route]) for route in ROUTES}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 5251–5300 retry holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"fusion retry successor analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
