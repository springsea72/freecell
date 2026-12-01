"""Time the three deployed initial-deal searches against their verified 100-deal archive."""

import argparse
import json
import os
import platform
import sys
from itertools import permutations
from pathlib import Path
from time import get_clock_info, perf_counter_ns

from artifact_integrity import read_file_reference
from benchmarks.compare_tail_progress_routing import DEALS, METHODS, REPLICATION_DEALS, ROUTED, TOTAL_NODES, _settings
from benchmarks.time_initial_branch_search import _check_result, _summarize
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, solve_staged_initial, solve_tail_progress_initial
from solver import solve
from trace_io import move_to_dict, verify_trace


ORDERS = tuple(permutations(METHODS))


def _direct(board):
    return solve(board, TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True)


SEARCHES = {"direct": _direct, "heuristic_staged": solve_staged_initial, ROUTED: solve_tail_progress_initial}


def _check_traces(source, cases):
    traces = {}
    for case in cases:
        for method in METHODS:
            expected = case["methods"][method]
            outcome = expected["outcome"]
            if not outcome["solved"]:
                if "trace" in outcome:
                    raise ValueError("the archive references a winning trace for an unsolved deal")
                continue
            reference = outcome["trace"]
            key = (reference["path"], reference["sha256"], reference["size_bytes"])
            if key not in traces:
                path, payload = read_file_reference(source, reference)
                trace = json.loads(payload)
                if not verify_trace(trace):
                    raise ValueError(f"archived trace cannot be replayed: {path}")
                traces[key] = trace
            trace = traces[key]
            opening = expected["opening_move"]
            prefix = [] if opening is None else [opening]
            budget = {"direct": TOTAL_NODES, "first_stage": FIRST_STAGE_NODES,
                      "continuation": TOTAL_NODES, "heuristic_branch": FALLBACK_NODES}[expected["route"]]
            if (trace["seed"] != case["seed"] or trace["moves"] != prefix + outcome["moves"]
                    or trace["max_nodes"] != budget or trace["max_depth"] != INITIAL_DEPTH - len(prefix)
                    or trace.get("search_start_step", 0) != len(prefix)
                    or trace["collapse_symmetries"] is not True or trace.get("search_priority", "default") != "default"):
                raise ValueError(f"archived trace settings or moves differ for {case['seed']}, {method}")
    return len(traces)


def _timed_trial(case, method):
    search = SEARCHES[method]
    started = perf_counter_ns()
    actual = search(FreeCellGame(seed=case["seed"]))
    elapsed = perf_counter_ns() - started

    first, opening = None, None
    if method == "direct":
        route, result = "direct", actual
    elif method == "heuristic_staged":
        first, opening, fallback = actual
        route = "first_stage" if fallback is None else "heuristic_branch"
        result = first if fallback is None else fallback
    else:
        first, opening, route, result = actual.first, actual.opening_move, actual.route, actual.result
        if (actual.peak_foundation_cards != case["peak_foundation_cards"]
                or actual.first_peak_expansion != case["first_peak_expansion"]):
            raise ValueError("measured foundation progress differs from the archive")
    if first is not None and (first.solved != case["first_stage_solved"]
                              or first.expanded_nodes != case["first_stage_expanded_nodes"]):
        raise ValueError("first-stage result differs from the archive")

    expected = case["methods"][method]
    expanded = result.expanded_nodes
    if opening is not None:
        expanded += first.expanded_nodes
    if (route != expected["route"] or expanded != expected["total_expanded_nodes"]
            or (None if opening is None else move_to_dict(opening)) != expected["opening_move"]):
        raise ValueError("route, opening move or total expansions differ from the archive")
    _check_result(result, expected["outcome"])
    return {"method": method, "total_ns": elapsed, "route": route, "solved": result.solved,
            "expanded_nodes": expanded}


def run(verification, target):
    source, archive, references = _verified_report(verification, target)
    cases = archive["cases"]
    deals = DEALS + REPLICATION_DEALS
    if archive["deals"] != deals or [case["seed"] for case in cases] != deals or archive["settings"] != _settings():
        raise ValueError("archive does not match the verified two-cohort timing design")
    checked_traces = _check_traces(source, cases)

    warmup = [next(case for case in cases if case["methods"][ROUTED]["route"] == route)
              for route in ("first_stage", "continuation", "heuristic_branch")]
    for case in warmup:
        for method in METHODS:
            _timed_trial(case, method)

    rounds = []
    for round_index in range(len(ORDERS)):
        rows = []
        for seed_index, case in enumerate(cases):
            order = ORDERS[(round_index + seed_index) % len(ORDERS)]
            samples = []
            for method in order:
                try:
                    samples.append(_timed_trial(case, method))
                except ValueError as exc:
                    raise ValueError(f"seed {case['seed']}, {method}: {exc}") from exc
            rows.append({"seed": case["seed"], "samples": samples})
        rounds.append(rows)
        print(f"validated timing round {round_index + 1}/{len(ORDERS)}", file=sys.stderr, flush=True)

    first_wins = {case["seed"] for case in cases if case["first_stage_solved"]}
    by_first_stage = {
        name: _summarize([[row for row in rows if (row["seed"] in first_wins) == won] for rows in rounds], METHODS)
        for name, won in (("solved", True), ("unsolved", False))
    }
    return {
        "source": references,
        "settings": archive["settings"],
        "environment": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                        "python": platform.python_version(), "clock_resolution_seconds": get_clock_info("perf_counter").resolution},
        "timing_scope": "deal_creation_and_search_including_branch_selection",
        "deals": deals,
        "excluded_warmup_seeds": [case["seed"] for case in warmup],
        "verified_archived_traces": checked_traces,
        "verified_trials": len(rounds) * len(deals) * len(METHODS),
        "rounds": rounds,
        "summary": _summarize(rounds, METHODS),
        "summary_by_first_stage": by_first_stage,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="Two-cohort routing verification")
    parser.add_argument("--output-dir", required=True, type=Path, help="New report directory")
    args = parser.parse_args(argv)
    target = args.output_dir / "timings.json"
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(target, run(args.verification, target))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"tail progress timing failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
