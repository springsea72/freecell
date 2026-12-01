"""Evaluate a fixed 250-node continuation probe on previously observed deals."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_buried_first_restart import COHORTS, _archived_arm
from benchmarks.compare_continuation_branch_budgets import BASE_SETTINGS
from benchmarks.compare_foundation_routing_holdout import _record
from benchmarks.compare_tail_progress_routing import DEALS, METHODS, REPLICATION_DEALS, ROUTED, TOTAL_NODES, _settings
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, heuristic_successors, second_successor,
    solve_staged_initial, solve_tail_progress_initial, tail_peak_improved,
)
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


PROBE_NODES = 250
PROBE_LIMIT = FIRST_STAGE_NODES + PROBE_NODES
BRANCH_NODES = FALLBACK_NODES - PROBE_NODES
PROBED = "tail_progress_probe"


def _load_cases(frontier_verification, historical_verification, target):
    frontier_path, frontier, frontier_refs = _verified_report(frontier_verification, target)
    linked_verification, _ = read_file_reference(frontier_path, frontier["source"]["verification"])
    source, cohort, cohort_refs = _verified_report(linked_verification, target)
    linked_source, _ = read_file_reference(frontier_path, frontier["source"]["report"])
    deals = DEALS + REPLICATION_DEALS
    misses = [case for case in cohort["cases"] if not case["first_stage_solved"]]
    if (source.resolve() != linked_source.resolve() or cohort["deals"] != deals or cohort["settings"] != _settings()
            or [case["seed"] for case in cohort["cases"]] != deals or len(misses) != 35
            or [case["seed"] for case in misses] != [case["seed"] for case in frontier["cases"]]):
        raise ValueError("the verified frontier analysis and 100-deal cohort do not match")

    historical_path, archive, historical_refs = _verified_report(historical_verification, target)
    previous = [seed for batch in COHORTS for seed in batch]
    historical = [case for case in archive["cases"] if not case["first_stage_solved"]
                  and case["methods"]["heuristic_staged"]["outcome"]["solved"]]
    if (archive["deals"] != previous or [case["seed"] for case in archive["cases"]] != previous
            or len(historical) != 5 or any(archive["settings"][key] != value for key, value in BASE_SETTINGS.items())):
        raise ValueError("expected all five heuristic branch wins from the verified historical cohort")
    sources = {"cohort": cohort_refs, "frontier": frontier_refs, "historical": historical_refs}
    first_stage_wins = [case["seed"] for case in cohort["cases"] if case["first_stage_solved"]]
    return (source, misses), (historical_path, historical), sources, first_stage_wins


def _check_tail_baseline(baseline, expected):
    opening = baseline.opening_move
    expanded = baseline.result.expanded_nodes + (baseline.first.expanded_nodes if opening is not None else 0)
    if (baseline.route != expected["route"] or expanded != expected["total_expanded_nodes"]
            or (None if opening is None else move_to_dict(opening)) != expected["opening_move"]):
        raise ValueError("current tail routing differs from the archive")
    _check_result(baseline.result, expected["outcome"])


def _probe(board, seed, first, queue, stats, output):
    peak = stats.peak_cards
    before = tail_peak_improved(peak, stats.first_peak_expansion, first.expanded_nodes)
    probe = opening = None
    branch_limit = 0
    continuation_limit = TOTAL_NODES
    if before:
        route, result = "tail_continuation", queue.resume(TOTAL_NODES)
    else:
        measured = queue.resume(PROBE_LIMIT)
        improved = stats.peak_cards > peak
        probe = {**asdict(measured), "moves": [move_to_dict(move) for move in measured.moves],
                 "peak_foundation_cards": stats.peak_cards, "first_peak_expansion": stats.first_peak_expansion,
                 "improved": improved}
        if measured.solved:
            route, result, continuation_limit = "probe_win", measured, PROBE_LIMIT
        elif improved and measured.reason == "max_nodes_exceeded":
            route, result = "probe_continuation", queue.resume(TOTAL_NODES)
        else:
            choice = second_successor(heuristic_successors(board))
            if choice is None:
                raise ValueError("the archive's heuristic successor is missing")
            opening, child = choice
            route, continuation_limit, branch_limit = "heuristic_branch", PROBE_LIMIT, BRANCH_NODES
            result = solve(child, max_nodes=branch_limit, max_depth=INITIAL_DEPTH - 1, collapse_symmetries=True)

    if branch_limit:
        continued_expanded = probe["expanded_nodes"]
        continued_generated = probe["generated_nodes"]
    else:
        continued_expanded = result.expanded_nodes
        continued_generated = result.generated_nodes
    allocated = continuation_limit + branch_limit
    admitted = continued_generated + 1 + (result.generated_nodes + 1 if branch_limit else 0)
    if admitted > allocated or allocated > TOTAL_NODES:
        raise ValueError("the probe exceeded its node allocation")
    arm = _record(seed, PROBED, route, result, output, branch_limit or continuation_limit, opening=opening,
                  earlier_expanded=continued_expanded if branch_limit else 0)
    arm["probe"] = probe
    arm["budget"] = {"first_stage_limit": FIRST_STAGE_NODES, "continuation_limit": continuation_limit,
                     "branch_limit": branch_limit, "allocated_nodes": allocated, "admitted_nodes": admitted,
                     "first_stage_expanded": first.expanded_nodes,
                     "continuation_expanded_after_first": continued_expanded - first.expanded_nodes,
                     "branch_expanded": result.expanded_nodes if branch_limit else 0}
    return arm


def _measure(source, case, output, *, historical):
    seed = case["seed"]
    target = output / "comparison.json"
    board = FreeCellGame(seed=seed)
    methods = {method: _archived_arm(case["methods"][method], source, target)
               for method in ("direct", "heuristic_staged")}
    baseline = solve_tail_progress_initial(board)
    if historical:
        fixed_first, fixed_opening, fixed = solve_staged_initial(board)
        staged = methods["heuristic_staged"]
        if (fixed_first != baseline.first or fixed is None or fixed_opening is None
                or move_to_dict(fixed_opening) != staged["opening_move"]
                or fixed_first.expanded_nodes + fixed.expanded_nodes != staged["total_expanded_nodes"]):
            raise ValueError("the archived historical branch could not be recreated")
        _check_result(fixed, staged["outcome"])
        selected = methods["direct" if baseline.route == "continuation" else "heuristic_staged"]
        methods[ROUTED] = {**selected, "route": baseline.route}
    else:
        methods[ROUTED] = _archived_arm(case["methods"][ROUTED], source, target)
    _check_tail_baseline(baseline, methods[ROUTED])

    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats)
    if (queue is None or first.solved or first != baseline.first
            or first.expanded_nodes != case["first_stage_expanded_nodes"]
            or stats.peak_cards != baseline.peak_foundation_cards or stats.first_peak_expansion != baseline.first_peak_expansion):
        raise ValueError("the probe's first-stage search differs from the verified initial search")
    if not historical and (stats.peak_cards != case["peak_foundation_cards"]
                           or stats.first_peak_expansion != case["first_peak_expansion"]):
        raise ValueError("first-stage peak does not match the archived peak")
    methods[PROBED] = _probe(board, seed, first, queue, stats, output)
    arm = methods[PROBED]
    if arm["route"] in ("tail_continuation", "probe_continuation", "probe_win"):
        direct = methods["direct"]["outcome"]
        if {k: v for k, v in arm["outcome"].items() if k != "trace"} != {k: v for k, v in direct.items() if k != "trace"}:
            raise ValueError("continuation from the original deal differs from the archived direct outcome")
    elif arm["opening_move"] != methods["heuristic_staged"]["opening_move"]:
        raise ValueError("the reduced-budget branch selected a different opening")
    return {"seed": seed, "first_stage_peak": baseline.peak_foundation_cards,
            "first_peak_expansion": baseline.first_peak_expansion, "methods": methods}


def _summarize(rows):
    wins = {name: [row["seed"] for row in rows if row["methods"][name]["outcome"]["solved"]]
            for name in (*METHODS, PROBED)}
    probe = [row for row in rows if row["methods"][PROBED]["probe"] is not None]
    return {"deals": len(rows), "solved_seeds": wins,
            "expanded_nodes": {name: sum(row["methods"][name]["total_expanded_nodes"] for row in rows) for name in wins},
            "probe_routes": dict(Counter(row["methods"][PROBED]["route"] for row in rows)),
            "probe_improved_seeds": [row["seed"] for row in probe if row["methods"][PROBED]["probe"]["improved"]],
            "recovered_vs_tail": sorted(set(wins[PROBED]) - set(wins[ROUTED])),
            "lost_vs_tail": sorted(set(wins[ROUTED]) - set(wins[PROBED])),
            "lost_vs_fixed_staged": sorted(set(wins["heuristic_staged"]) - set(wins[PROBED]))}


def run(frontier_verification, historical_verification, output):
    cohort, historical, sources, first_stage_wins = _load_cases(frontier_verification, historical_verification,
                                                                output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    result = {}
    for name, (source, cases) in (("cohort_misses", cohort), ("historical_branch_wins", historical)):
        rows = []
        for case in cases:
            try:
                rows.append(_measure(source, case, output, historical=name == "historical_branch_wins"))
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
        result[name] = {"cases": rows, "summary": _summarize(rows)}
    return {"sources": sources, "settings": {**_settings(), "probe_nodes": PROBE_NODES, "probe_limit": PROBE_LIMIT,
            "branch_after_probe_limit": BRANCH_NODES}, "cohort_archived_first_stage_wins": first_stage_wins, **result}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier-verification", type=Path, required=True)
    parser.add_argument("--historical-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.frontier_verification, args.historical_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"short continuation probe comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
