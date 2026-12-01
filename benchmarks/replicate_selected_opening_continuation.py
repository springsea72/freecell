"""Repeat the equal-budget selected-opening comparison on reserved deals 6151–6200."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_selected_opening_continuation import (
    DEALS as FIRST_DEALS, METHODS, RESTART, RESUME, SETTINGS,
    _check_primary, _inputs as _original_inputs, _measure_deals, _summary,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH, solve_tail_progress_initial
from opening_probe_search import PROBE_DEPTH
from replay import SEARCH_COUNT_FIELDS, reproduce_search
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict, moves_from_trace, verify_trace


DEALS = list(range(6151, 6201))


def _inputs(verification, target):
    source, previous, previous_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = previous["cases"]
    summary = _summary(rows)
    if (previous["settings"] != SETTINGS or previous["deals"] != FIRST_DEALS
            or [row["seed"] for row in rows] != FIRST_DEALS or previous["summary"] != summary
            or previous["prior_archived_deals_verified"] != 2350 or proof["byte_identical_reproduction"] is not True
            or proof["counts"]["primary_console_runs_independently_checked"] != len(rows)
            or proof["counts"]["independent_reconstructed_queues_resumed"] != len(summary["retries"][RESUME]["attempted_seeds"])
            or proof["counts"]["independent_fusion_restarts"] != len(summary["retries"][RESTART]["attempted_seeds"])):
        raise ValueError("the previous holdout does not match the independently verified 6101–6150 comparison")

    scan, _ = read_file_reference(source, previous["inputs"]["opening_scan"]["verification"])
    window, history, _, refs = _original_inputs(scan, target, deals=DEALS, earlier_holdout=previous["deals"])
    if history != 2400 or _rebase_inputs(source, previous["inputs"], target) != refs:
        raise ValueError("the replication does not use the verified historical deals and frozen inputs")
    return window, history, source, rows, {"previous_holdout": previous_refs, **refs}


def _check_trace(report, reference, seed, budget, prefix, result):
    _, data = read_file_reference(report, reference)
    trace = json.loads(data)
    full_result = replace(result, moves=[*prefix, *result.moves])
    counts = {field: getattr(result, field) for field in SEARCH_COUNT_FIELDS}
    if ((trace["seed"], trace["max_nodes"], trace["max_depth"], trace["search_start_step"])
            != (seed, budget, INITIAL_DEPTH - len(prefix), len(prefix))
            or trace["collapse_symmetries"] is not True or trace["solved"] is not True
            or trace.get("search_priority", DEFAULT_SEARCH_PRIORITY) != DEFAULT_SEARCH_PRIORITY
            or trace["reason"] != result.reason or trace["stats"] != {**counts, "path_length": len(full_result.moves)}
            or not verify_trace(trace) or moves_from_trace(trace) != full_result.moves
            or reproduce_search(trace) != full_result):
        raise ValueError("winning trace does not reproduce the opening, full path, settings or search counts")


def _check_retry(report, seed, entry, opening, child, limit, prior_expanded, primary_expanded):
    independent = solve(child, limit, PROBE_DEPTH, collapse_symmetries=True)
    outcome = entry["outcome"]
    _check_result(independent, outcome)
    extra = independent.expanded_nodes - prior_expanded
    if (entry["opening"] != move_to_dict(opening) or entry["limit"] != limit or extra < 0
            or independent.generated_nodes >= limit or entry["extra_expanded_nodes"] != extra
            or entry["total_expanded_nodes"] != primary_expanded + extra
            or ("trace" in outcome) != independent.solved):
        raise ValueError("retry does not match the legal opening and independently recounted budget")
    if independent.solved:
        _check_trace(report, outcome["trace"], seed, limit, (opening,), independent)
    return independent.solved, extra


def _audit_case(report, row, routing):
    seed, primary, retries = row["seed"], row["primary"], row["retries"]
    board = FreeCellGame(seed=seed)
    routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS,
                                         opening_search=routing.search_opening)
    result = routed.result
    branch = routed.opening_branch
    total = result.expanded_nodes if branch is None else routed.first.expanded_nodes + branch.expanded_nodes
    _check_primary(routed, row["route"], row["first_stage"], primary)
    if ("trace" in primary) != result.solved:
        raise ValueError("the primary trace does not match the independent result")
    if result.solved:
        prefix = () if routed.opening_move is None else (routed.opening_move,)
        _check_trace(report, primary["trace"], seed, primary["node_limit"], prefix, result)
    eligible = routed.route == "model_branch" and not result.solved
    if set(retries) != (set(METHODS) if eligible else set()):
        raise ValueError("the retry policy was applied to the wrong route")
    checked = {}
    if eligible:
        move, child = routing.select_opening(board)
        checked[RESTART] = _check_retry(report, seed, retries[RESTART], move, child, FALLBACK_NODES, 0, total)
        selected = routed.opening_move
        available = selected is not None and result.reason == "max_nodes_exceeded"
        if (retries[RESUME] is not None) != available:
            raise ValueError("the selected branch does not match the recorded retry availability")
        if available:
            child = board.clone()
            if not child.apply_move(selected):
                raise ValueError("the selected opening was illegal")
            limit = branch.selected_limit + FALLBACK_NODES
            checked[RESUME] = _check_retry(report, seed, retries[RESUME], selected, child, limit, result.expanded_nodes, total)
    return result.solved, total, checked


def _audit(report, rows, routing, summary):
    attempts = {method: [] for method in METHODS}
    wins = {method: [] for method in METHODS}
    expanded, routes = Counter(), Counter()
    primary_wins, primary_expanded = [], 0
    for row in rows:
        seed = row["seed"]
        try:
            solved, total, checked = _audit_case(report, row, routing)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"audit seed {seed}: {exc}") from exc
        routes[row["route"]] += 1
        primary_expanded += total
        if solved:
            primary_wins.append(seed)
        for method, (solved, extra) in checked.items():
            attempts[method].append(seed)
            expanded[method] += extra
            if solved:
                wins[method].append(seed)
    if (summary["primary_solved_seeds"] != primary_wins or summary["primary_expanded_nodes"] != primary_expanded
            or summary["eligible_seeds"] != attempts[RESTART]
            or summary["unavailable_resume_seeds"] != sorted(set(attempts[RESTART]) - set(attempts[RESUME]))):
        raise ValueError("the primary counts or retry eligibility differ from the independently checked searches")
    for method in METHODS:
        expected = {"attempted_seeds": attempts[method], "additional_wins": wins[method],
                    "solved": len(primary_wins) + len(wins[method]), "extra_expanded_nodes": expanded[method],
                    "total_expanded_nodes": primary_expanded + expanded[method]}
        if summary["retries"][method] != expected:
            raise ValueError("the reported aggregates differ from the independently checked retries")
    return {"primary_searches_checked": len(rows), "routes": dict(routes),
            "retry_searches_checked": {method: len(attempts[method]) for method in METHODS},
            "exact_winning_traces": len(primary_wins) + sum(map(len, wins.values()))}


def _check_pooled(parts, pooled):
    if (pooled["deals"] != sum(part["deals"] for part in parts)
            or pooled["primary_solved_seeds"] != [seed for part in parts for seed in part["primary_solved_seeds"]]
            or pooled["eligible_seeds"] != [seed for part in parts for seed in part["eligible_seeds"]]
            or pooled["unavailable_resume_seeds"] != [seed for part in parts for seed in part["unavailable_resume_seeds"]]
            or pooled["primary_expanded_nodes"] != sum(part["primary_expanded_nodes"] for part in parts)):
        raise ValueError("pooled primary counts do not match the two disjoint holdouts")
    for method in METHODS:
        for key in ("solved", "extra_expanded_nodes", "total_expanded_nodes"):
            if pooled["retries"][method][key] != sum(part["retries"][method][key] for part in parts):
                raise ValueError("pooled retry totals do not add up")
        for key in ("attempted_seeds", "additional_wins"):
            if pooled["retries"][method][key] != [seed for part in parts for seed in part["retries"][method][key]]:
                raise ValueError("pooled retry seeds do not match both holdouts")
    for key in ("resume_only", "restart_only", "both_solved"):
        if pooled["head_to_head"][key] != [seed for part in parts for seed in part["head_to_head"][key]]:
            raise ValueError("pooled paired wins do not match both holdouts")
    if pooled["head_to_head"]["neither_solved"] != sum(part["head_to_head"]["neither_solved"] for part in parts):
        raise ValueError("pooled paired losses do not match both holdouts")


def run(verification, output):
    target = output / "comparison.json"
    window, history, previous, first, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    rows = _measure_deals(DEALS, window, routing, output)
    initial, summary = _summary(first), _summary(rows)
    pooled = _summary(first + rows)
    _check_pooled((initial, summary), pooled)
    report = {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": history,
              "cases": rows, "summary": summary, "pooled_deals": FIRST_DEALS + DEALS, "pooled_summary": pooled}
    audited = {}
    for source, cases, expected in ((previous, first, initial), (target, rows, summary)):
        print(f"auditing {cases[0]['seed']}–{cases[-1]['seed']}", file=sys.stderr, flush=True)
        audited[f"{cases[0]['seed']}_{cases[-1]['seed']}"] = _audit(source, cases, routing, expected)
    write_json(target, report)
    receipt = output / "verification.json"
    write_json(receipt, {"report": _reference(target, target.read_bytes(), receipt), "cohorts": audited,
                         "prior_archived_deals_verified": history, "pooled_deals": pooled["deals"],
                         "pooled_summary_independently_recounted": True, "summary_independently_recounted": True})
    return target


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6101–6150 comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        target = run(args.verification, args.output_dir)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"selected opening continuation replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
