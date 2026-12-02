"""Measure exact opening retry boundaries and two fixed 1,250-node allocations."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.analyze_unpromoted_opening_coverage import _inputs as _coverage_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.calibrate_unpromoted_opening_retry import _baseline, _describe_probes, _probe_retry, _unpromoted_choices
from benchmarks.measure_winning_node_limits import _first_winning_limit, _scan_to_win
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.validate_selected_opening_continuation import RESTART, RESUME, _record_retry, _reproduce_primary, _resume
from benchmarks.validate_unpromoted_reprobe import (
    CANDIDATE, DEALS, SETTINGS as HOLDOUT_SETTINGS, _inputs as _holdout_inputs, _summary as _holdout_summary,
)
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import PROBE_DEPTH
from opening_retry import SPLIT_RETRY_SHARES, split_opening_retry
from solver import DEFAULT_SEARCH_PRIORITY, solve


SPLITS = {"split_625_625": [625, 625], "split_700_550": list(SPLIT_RETRY_SHARES)}
RESERVED = list(range(6301, 6351))
BASELINES = (RESUME, RESTART)
SETTINGS = {"controls": list(BASELINES), "splits": SPLITS, "additional_node_limit": FALLBACK_NODES,
            "order": list(BASELINES), "same_opening": RESUME, "depth": PROBE_DEPTH,
            "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True}


def _inputs(verification, target):
    source, report, holdout_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    calibration, _ = read_file_reference(source, report["inputs"]["reprobe_calibration"]["verification"])
    window, history, refs = _holdout_inputs(calibration, target)
    rows = report["cases"]
    fresh = [row for row in rows if row["retry"] is not None]
    if (report["settings"] != HOLDOUT_SETTINGS or report["primary_candidate"] != CANDIDATE or report["deals"] != DEALS
            or [row["seed"] for row in rows] != DEALS or report["summary"] != _holdout_summary(rows)
            or report["prior_archived_deals_verified"] != history or proof["prior_archived_deals_verified"] != history
            or proof["counts"]["primary_searches_checked"] != len(rows) or proof["counts"]["fixed_reprobe_trials_checked"] != len(fresh)
            or _rebase_inputs(source, report["inputs"], target) != refs or set(DEALS) & set(RESERVED)):
        raise ValueError("the latest source does not match the independently verified 6251–6300 comparison")

    previous, _ = read_file_reference(target, refs["holdout"]["verification"])
    earlier_window, earlier, _ = _coverage_inputs(previous, target)
    old = [(path, row, expected, scan) for path, row, expected, scan, _ in earlier]
    cases = old + [(source, row, row["retry"], None) for row in fresh]
    seeds = [row["seed"] for _, row, _, _ in cases]
    if (len(old) != 16 or len(fresh) != 9 or seeds != sorted(set(seeds)) or set(seeds) & set(RESERVED)
            or earlier_window.resolve() != window.resolve()):
        raise ValueError("expected all 25 distinct historical model-branch failures")
    for _, row, expected, _ in cases:
        if (row["route"] != "model_branch" or row["primary"]["solved"] or expected["seed"] != row["seed"]
                or any(expected["methods"][method] is None for method in BASELINES)):
            raise ValueError("both original retry results are required for each historical failure")
    return window, cases, {"latest_holdout": holdout_refs, **refs}


def _minimum(board, row, candidate, method, full, routing, output):
    seed, primary = row["seed"], row["primary"]
    if method == RESUME:
        branch = _reproduce_primary(board, routing, row["first_stage"], primary)
        start = branch.selected_limit
        limit, below, result = _scan_to_win(branch.result, branch.continuation, start, full["limit"])
        already_expanded = branch.result.expanded_nodes
        already_allocated = start
    else:
        start = 1
        limit, below, result = _first_winning_limit(candidate.board, PROBE_DEPTH, start, full["limit"], None)
        already_expanded = already_allocated = 0
    _check_result(result, full["outcome"])
    for cap, expected in ((limit - 1, below), (limit, result), (limit + 1, result)):
        if solve(candidate.board, cap, PROBE_DEPTH, collapse_symmetries=True) != expected:
            raise ValueError("fresh searches did not confirm the adjacent winning boundary")
    if below.solved or result.generated_nodes + 1 != limit:
        raise ValueError("the winning search did not use exactly the measured cumulative limit")
    return {"scan_start": start, "unsolved_limits_scanned": limit - start, "minimum_cumulative_limit": limit,
            "minimum_additional_nodes": limit - already_allocated, "below_limit_result": _result_fields(below),
            "trial": _record_retry(seed, f"minimum_{method}", candidate.move, result, limit, already_expanded, primary, output)}


def _split(board, row, routing, selected_move, fused_move, fused_board, full, name, shares, output):
    primary = row["primary"]
    if full[RESUME] is None:
        stage = full[RESTART]
        return {"same_opening": False, "additional_nodes_allocated": FALLBACK_NODES, "stages": {RESTART: stage},
                "solved": stage["outcome"]["solved"], "extra_expanded_nodes": stage["extra_expanded_nodes"]}
    if selected_move == fused_move:
        stage = full[RESUME]
        return {"same_opening": True, "additional_nodes_allocated": FALLBACK_NODES, "stages": {RESUME: stage},
                "solved": stage["outcome"]["solved"], "extra_expanded_nodes": stage["extra_expanded_nodes"]}

    branch = _reproduce_primary(board, routing, row["first_stage"], primary)
    selected_board = board.clone()
    if not selected_board.apply_move(selected_move):
        raise ValueError("the selected retry opening is illegal")
    retries = split_opening_retry(branch, (fused_move, fused_board), shares=shares)
    stages = {}
    for stage in retries:
        is_selected = stage.method == RESUME
        child = selected_board if is_selected else fused_board
        if solve(child, stage.node_limit, PROBE_DEPTH, collapse_symmetries=True) != stage.result:
            raise ValueError("the retained split stage differs from a fresh cumulative search")
        suffix = "selected" if is_selected else "fusion"
        stages[stage.method] = _record_retry(row["seed"], f"{name}_{suffix}", stage.move, stage.result, stage.node_limit,
                                             stage.result.expanded_nodes - stage.expanded_nodes, primary, output)
    return {"same_opening": False, "additional_nodes_allocated": sum(stage.additional_nodes for stage in retries),
            "stages": stages, "solved": retries[-1].result.solved, "extra_expanded_nodes": sum(stage.expanded_nodes for stage in retries)}


def _measure(source, row, expected, scan, routing, output):
    board = FreeCellGame(seed=row["seed"])
    branch, choices, search = _probe_retry(board, row, routing)
    eligible, _ = _unpromoted_choices(search)
    observed = _describe_probes(row, choices, search, eligible, scan)
    if any(expected[key] != value for key, value in observed.items()) or search.chosen is None or branch.continuation is None:
        raise ValueError("the archived opening choices or original queue changed")
    selected, fused = choices[search.chosen], choices[0]
    archived_row = {**row, "retries": expected["methods"]}
    selected_limit = branch.selected_limit + FALLBACK_NODES
    resumed = _resume(board, branch, selected_limit)
    restarted = solve(fused.board, FALLBACK_NODES, PROBE_DEPTH, collapse_symmetries=True)
    controls = {RESUME: _baseline(source, output, archived_row, RESUME, selected, resumed, selected_limit, branch.result.expanded_nodes),
                RESTART: _baseline(source, output, archived_row, RESTART, fused, restarted, FALLBACK_NODES, 0)}
    boundaries = {method: _minimum(board, row, candidate, method, controls[method], routing, output)
                  for method, candidate in ((RESUME, selected), (RESTART, fused)) if controls[method]["outcome"]["solved"]}
    trials = {name: _split(board, row, routing, selected.move, fused.move, fused.board, controls, name, amounts, output)
              for name, amounts in SPLITS.items()}
    minimums = {method: boundary["minimum_additional_nodes"] for method, boundary in boundaries.items()}
    for name, trial in trials.items():
        amounts = {RESUME: FALLBACK_NODES} if selected.move == fused.move else dict(zip(BASELINES, SPLITS[name], strict=True))
        predicted = any(needed <= amounts.get(method, 0) for method, needed in minimums.items())
        if predicted != trial["solved"]:
            raise ValueError("the measured split disagrees with the minimum winning node limits")
    return {"seed": row["seed"], "initial_selected_limit": branch.selected_limit, "same_opening": selected.move == fused.move,
            "primary_expanded_nodes": row["primary"]["total_expanded_nodes"], "controls": controls,
            "minimum_winning_budgets": boundaries, "splits": trials}


def _minimum_shared_budget(rows):
    known = [{m: v["minimum_additional_nodes"] for m, v in row["minimum_winning_budgets"].items()}
             for row in rows if not row["same_opening"] and row["minimum_winning_budgets"]]
    shared = [row["minimum_winning_budgets"][RESUME]["minimum_additional_nodes"] for row in rows
              if row["same_opening"] and row["minimum_winning_budgets"]]
    # Only the first winning limits can change which deals a selected-queue share covers.
    steps = {0, *(cost[RESUME] for cost in known if RESUME in cost)}
    schedules = []
    for selected in sorted(steps):
        needs_fusion = [cost for cost in known if cost.get(RESUME, FALLBACK_NODES + 1) > selected]
        if all(RESTART in cost for cost in needs_fusion):
            fusion = max((cost[RESTART] for cost in needs_fusion), default=0)
            total = max(selected + fusion, max(shared, default=0))
            schedules.append((total, selected, fusion))
    total, selected, fusion = min(schedules)
    return {"additional_nodes": total, "selected_share": selected, "fusion_share": fusion}


def _summary(rows):
    control_wins = {m: [row["seed"] for row in rows if row["controls"][m]["outcome"]["solved"]] for m in BASELINES}
    union = set().union(*control_wins.values())
    controls = {m: {"winning_seeds": control_wins[m], "extra_expanded_nodes": sum(row["controls"][m]["extra_expanded_nodes"] for row in rows)}
                for m in BASELINES}
    splits = {}
    for name in SPLITS:
        wins = [row["seed"] for row in rows if row["splits"][name]["solved"]]
        splits[name] = {"winning_seeds": wins, "missed_control_wins": sorted(union - set(wins)),
                        "extra_expanded_nodes": sum(row["splits"][name]["extra_expanded_nodes"] for row in rows),
                        "additional_nodes_allocated": sum(row["splits"][name]["additional_nodes_allocated"] for row in rows)}
    return {"deals": len(rows), "same_opening_seeds": [row["seed"] for row in rows if row["same_opening"]],
            "controls": controls, "known_control_wins": sorted(union), "splits": splits,
            "minimum_fixed_budget_preserving_control_wins": _minimum_shared_budget(rows),
            "winning_boundaries": sum(len(row["minimum_winning_budgets"]) for row in rows)}


def run(verification, output):
    window, cases, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row, expected, scan in cases:
        try:
            rows.append(_measure(source, row, expected, scan, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        if len(rows) % 5 == 0:
            print(f"measured {len(rows)}/{len(cases)} failed model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6251–6300 comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening retry split calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
