"""Find the first winning retained-node limit for each archived fallback path."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks.compare_continuation_branch_budgets import BASELINES, BASE_SETTINGS, COHORTS, SCHEDULES
from benchmarks.compare_foundation_routing_holdout import _record
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, solve, solve_with_continuation
from trace_io import move_from_dict, move_to_dict


DEALS = (3856, 3882, 3889, 3916, 3957)
ROUTES = ("continuation", "heuristic_branch", "model_branch")


def _load_cases(verification, target):
    source, report, references = _verified_report(verification, target)
    settings = report["settings"]
    deals = [seed for cohort in COHORTS for seed in cohort]
    cases = [row for row in report["cases"] if not row["first_stage_solved"]
             and any(row["methods"][name]["outcome"]["solved"] for name in BASELINES)]
    if (report["deals"] != deals or [row["seed"] for row in report["cases"]] != deals
            or tuple(row["seed"] for row in cases) != DEALS
            or any(settings[key] != value for key, value in BASE_SETTINGS.items())
            or settings["branch_rank"] != 2 or settings["branch_depth"] != INITIAL_DEPTH - 1):
        raise ValueError("source does not match the verified comparison and five fallback wins")
    return source, cases, references


def _first_winning_limit(board, depth, start, upper, first_stage_expansions, *, search_priority=DEFAULT_SEARCH_PRIORITY):
    result, queue = solve_with_continuation(board, start, depth, collapse_symmetries=True, search_priority=search_priority)
    if (result.solved or queue is None
            or (first_stage_expansions is not None and result.expanded_nodes != first_stage_expansions)):
        raise ValueError("the initial scan position does not match the archived failed stage")
    return _scan_to_win(result, queue, start, upper)


def _scan_to_win(result, queue, start, upper):
    for limit in range(start + 1, upper + 1):
        previous = result
        result = queue.resume(limit)
        if result.solved:
            return limit, previous, result
        if result.reason != "max_nodes_exceeded":
            break
    raise ValueError("the archived path did not win within its source limit")


def _run_at(board, budget, depth):
    return solve(board, max_nodes=budget, max_depth=depth, collapse_symmetries=True)


def _check_source_trace(source, target, seed, arm, board, depth, opening, winner):
    reference = arm["outcome"]["trace"]
    path, payload = read_file_reference(source, reference)
    trace = json.loads(payload)
    if (trace["seed"] != seed or trace["max_depth"] != depth or not trace["collapse_symmetries"]
            or trace["search_start_step"] != int(opening is not None)
            or trace["moves"] != ([opening] if opening is not None else []) + arm["outcome"]["moves"]):
        raise ValueError("archived winning trace does not match its route and recorded path")
    archived_limit = trace["max_nodes"]
    _check_result(winner, arm["outcome"])
    if _run_at(board, archived_limit, depth) != winner:
        raise ValueError("the source node limit produced a different result")
    return {**reference, "path": manifest_file_reference(path, target), "limit": archived_limit}


def _schedule_evidence(row, route, limit):
    if route == "model_branch":
        return {}
    evidence = {}
    for name, (_, branch_nodes) in SCHEDULES.items():
        arm = row["methods"][name]
        if route == "continuation":
            compared_limit = arm["continuation"]["limit"]
            observed = arm["continuation"]["solved"]
        else:
            compared_limit = branch_nodes
            observed = arm["outcome"]["solved"] if arm["route"] == route else None
        if observed is not None and observed != (limit <= compared_limit):
            raise ValueError("winning node limit disagrees with the archived budget split")
        evidence[name] = {"limit": compared_limit, "observed_solved": observed}
    return evidence


def _measure(source, seed, row, route, methods, output):
    representative = row["methods"][methods[0]]
    opening = representative["opening_move"]
    board = FreeCellGame(seed=seed)
    move = None if opening is None else move_from_dict(opening)
    if move is not None and not board.apply_move(move):
        raise ValueError("archived opening is not legal")
    start, upper, depth = (FIRST_STAGE_NODES, BASE_SETTINGS["total_nodes"], INITIAL_DEPTH) if move is None else (
        1, FALLBACK_NODES, INITIAL_DEPTH - 1,
    )
    first_expanded = row["first_stage_expanded_nodes"]
    limit, below, winner = _first_winning_limit(board, depth, start, upper, first_expanded if move is None else None)
    if (winner.generated_nodes + 1 != limit
            or _run_at(board, limit - 1, depth) != below
            or _run_at(board, limit, depth) != winner
            or _run_at(board, limit + 1, depth) != winner):
        raise ValueError("independent bounded searches did not confirm the scan boundary")
    target = output / "comparison.json"
    archived = {}
    for name in methods:
        arm = row["methods"][name]
        if arm["opening_move"] != opening:
            raise ValueError("archived methods use different coordinates for the same route")
        archived[name] = _check_source_trace(source, target, seed, arm, board, depth, opening, winner)
    record = _record(seed, route, route, winner, output, limit, opening=move,
                     earlier_expanded=first_expanded if move is not None else 0)
    return {"route": route, "opening_move": opening, "depth": depth, "scan_start": start,
            "unsolved_limits_scanned": limit - start, "minimum_winning_limit": limit,
            "below_limit_result": {**asdict(below), "moves": list(map(move_to_dict, below.moves))},
            "additional_expanded_nodes": winner.expanded_nodes - first_expanded if move is None else winner.expanded_nodes,
            "archived_traces": archived, "budget_split_evidence": _schedule_evidence(row, route, limit),
            "outcome": record["outcome"]}


def run(verification, output):
    source, cases, references = _load_cases(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        seed = case["seed"]
        by_route = {route: [name for name, arm in case["methods"].items()
                            if arm["outcome"]["solved"]
                            and ("continuation" if arm["route"] == "direct" else arm["route"]) == route]
                    for route in ROUTES}
        try:
            paths = [_measure(source, seed, case, route, methods, output)
                     for route, methods in by_route.items() if methods]
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        rows.append({"seed": seed, "first_stage_expanded_nodes": case["first_stage_expanded_nodes"], "paths": paths})
    return {"source": references, "deals": list(DEALS), "settings": BASE_SETTINGS, "cases": rows,
            "summary": {"winning_paths": sum(len(row["paths"]) for row in rows),
                        "unsolved_limits_scanned": sum(path["unsolved_limits_scanned"] for row in rows for path in row["paths"])}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        target = args.output_dir / "comparison.json"
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"winning node limit analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
