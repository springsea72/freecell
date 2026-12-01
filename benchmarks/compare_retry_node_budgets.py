"""Compare the old retry cost with two budgets on the current solver."""

import argparse
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

from benchmarks.measure_retry_scoring import (
    DEPTH, PRIORITIES, _current_source_digests, _load_baseline, _timed, _verify_initial_deals,
)
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from solver import solve


BASELINE = "d109d0a"
BASE_NODES = 10_000
EXTENDED_NODES = 12_500
BUDGETS = {"baseline": BASE_NODES, "current": BASE_NODES, "extended": EXTENDED_NODES}
ARMS = tuple(BUDGETS)
ROUNDS = len(ARMS)


def _run_order(seed_offset, priority_index, round_index):
    start = (seed_offset + priority_index + round_index) % len(ARMS)
    step = -1 if (seed_offset // len(ARMS) + priority_index) % 2 else 1
    return [ARMS[(start + n * step) % len(ARMS)] for n in range(len(ARMS))]


def _win_changes(rows):
    original = {row["seed"] for row in rows if row["outcomes"][str(BASE_NODES)]["solved"]}
    extended = {row["seed"] for row in rows if row["outcomes"][str(EXTENDED_NODES)]["solved"]}
    return {"wins_at_10000": len(original), "wins_at_12500": len(extended),
            "gained_seeds": sorted(extended - original), "lost_seeds": sorted(original - extended)}


def _summarize(rows, rounds):
    summary = {}
    for priority in (*PRIORITIES, "all"):
        group = [row for row in rows if priority == "all" or row["priority"] == priority]
        rounds_by_priority = [[row for row in timing if priority == "all" or row["priority"] == priority]
                              for timing in rounds]
        summary[priority] = {"winning_deals": _win_changes(group)}
        for metric in ("cpu_ns", "wall_ns"):
            totals = {arm: [sum(row["timings"][arm][metric] for row in timing) for timing in rounds_by_priority]
                      for arm in ARMS}
            summary[priority][metric] = {"round_totals_ns": totals,
                                         "median_round_ns": {arm: median(values) for arm, values in totals.items()}}
    return summary


def run(seed_start, seed_count, revision):
    if seed_count < 1:
        raise ValueError("seed count must be positive")
    seeds = range(seed_start, seed_start + seed_count)
    commit, baseline = _load_baseline(revision)
    _verify_initial_deals(seeds, baseline)
    digests = _current_source_digests()
    search = {"baseline": baseline, "current": solve, "extended": solve}
    cases = [(seed, priority) for seed in seeds for priority in PRIORITIES]
    outcomes = {case: {} for case in cases}

    def measure(seed, priority, order):
        observed = outcomes[seed, priority]
        timings = {}
        for arm in order:
            limit = BUDGETS[arm]
            timings[arm], result = _timed(search[arm], seed, priority, limit)
            if not 0 <= result.generated_nodes < limit:
                raise ValueError(f"seed {seed}, {priority}, {arm}: generated nodes exceed the budget")
            if limit in observed:
                try:
                    _check_result(result, observed[limit])
                except ValueError as exc:
                    raise ValueError(f"seed {seed}, {priority}, {arm}: {exc}") from exc
            else:
                observed[limit] = _result_fields(result)
        return timings

    for seed, priority in cases[:len(PRIORITIES)]:
        measure(seed, priority, ARMS)
    rounds = []
    for round_index in range(ROUNDS):
        rows = []
        for index, (seed, priority) in enumerate(cases):
            seed_offset, priority_index = divmod(index, len(PRIORITIES))
            order = _run_order(seed_offset, priority_index, round_index)
            rows.append({"seed": seed, "priority": priority, "order": order, "timings": measure(seed, priority, order)})
        rounds.append(rows)
        print(f"verified timing round {round_index + 1}/{ROUNDS}", file=sys.stderr, flush=True)

    rows = [{"seed": seed, "priority": priority, "outcomes": {str(limit): result for limit, result in observed.items()}}
            for (seed, priority), observed in outcomes.items()]
    return {"source": {"seed_start": seed_start, "seed_count": seed_count}, "baseline_commit": commit,
            "baseline_uses_current_game_model": baseline.__globals__["FreeCellGame"] is FreeCellGame,
            "environment": {"python": platform.python_version(), "platform": platform.platform()},
            "settings": {"max_nodes_by_arm": BUDGETS, "max_depth": DEPTH, "collapse_symmetries": True,
                         "priorities": list(PRIORITIES)}, **digests,
            "cases": rows, "rounds": rounds, "summary": _summarize(rows, rounds)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=4251)
    parser.add_argument("--seed-count", type=int, default=50)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists")
        write_json(args.output, run(args.seed_start, args.seed_count, args.baseline))
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"retry node budget comparison failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
