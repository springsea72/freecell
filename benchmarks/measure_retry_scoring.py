"""Profile and time exact 10,000-node retries from the verified 48-deal archive."""

import argparse
import cProfile
from hashlib import sha256
import json
from pathlib import Path
import platform
import pstats
from statistics import median
import subprocess
import sys
from time import perf_counter_ns, process_time_ns
from types import ModuleType

from artifact_integrity import read_file_reference
from benchmarks.compare_tail_retry_allocations import DEPTH, PRIORITIES, TOTAL_NODES
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from solver import solve


BASELINE = "9332090"
ROUNDS = 4


def _cases(verification, target):
    path, diagnostic, source = _verified_report(verification, target)
    if diagnostic["settings"]["retry_nodes"] != TOTAL_NODES or diagnostic["settings"]["max_depth"] != DEPTH:
        raise ValueError("the archived retry settings differ")
    archived = {}
    for name in ("calibration", "holdout"):
        _, contents = read_file_reference(path, diagnostic["sources"][name]["report"])
        archived[name] = {row["seed"]: row["trials"] for row in json.loads(contents)["cases"] if row["trials"]}
    trials = []
    if [(b["name"], len(b["cases"])) for b in diagnostic["batches"]] != [("calibration", 32), ("holdout", 16)]:
        raise ValueError("expected both verified retry cohorts")
    for batch in diagnostic["batches"]:
        group = archived[batch["name"]]
        if [row["seed"] for row in batch["cases"]] != list(group):
            raise ValueError("archived deals do not match the verified retry cohort")
        for row in batch["cases"]:
            seed = row["seed"]
            for priority in PRIORITIES:
                expected = group[seed][priority][str(TOTAL_NODES)]
                if any(row["orders"][priority][key] != expected[key] for key in ("solved", "expanded_nodes", "generated_nodes")):
                    raise ValueError(f"verified search counts differ for {seed}, {priority}")
                trials.append((seed, priority, expected))
    return trials, source


def _load_baseline(revision):
    commit = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
                                     text=True, encoding="utf-8").strip()
    source = subprocess.check_output(["git", "show", f"{commit}:solver.py"])
    model_source = subprocess.check_output(["git", "show", f"{commit}:game_model.py"])
    model_path = Path(sys.modules[FreeCellGame.__module__].__file__)
    if model_path.read_bytes().replace(b"\r\n", b"\n") != model_source.replace(b"\r\n", b"\n"):
        raise ValueError("game_model.py differs from the baseline used by both solvers")
    module = ModuleType("retry_scoring_baseline")
    sys.modules[module.__name__] = module
    exec(compile(source, "baseline/solver.py", "exec"), vars(module))
    return commit, module.solve


def _search(run, board, priority):
    return run(board, TOTAL_NODES, DEPTH, collapse_symmetries=True, search_priority=priority)


def _profile(trials, baseline):
    result = {}
    for priority in PRIORITIES:
        profiler = cProfile.Profile()
        started = process_time_ns()
        for seed, order, expected in trials:
            if order != priority:
                continue
            measured = profiler.runcall(_search, baseline, FreeCellGame(seed=seed), priority)
            _check_result(measured, expected)
        cpu = process_time_ns() - started
        stats = pstats.Stats(profiler)
        ordered = sorted(stats.stats.items(), key=lambda item: (-item[1][3], item[0]))
        result[priority] = {"profile_cpu_ns": cpu, "profile_total_seconds": stats.total_tt,
                            "functions": [{"file": Path(file).name, "line": line, "name": function, "calls": values[1],
                                           "self_seconds": values[2], "cumulative_seconds": values[3]}
                                          for (file, line, function), values in ordered]}
        print(f"profiled 48 archived retries for {priority}", file=sys.stderr, flush=True)
    return result


def _timed(run, seed, priority, expected):
    board = FreeCellGame(seed=seed)
    cpu = process_time_ns()
    wall = perf_counter_ns()
    result = _search(run, board, priority)
    wall = perf_counter_ns() - wall
    cpu = process_time_ns() - cpu
    _check_result(result, expected)
    return {"cpu_ns": cpu, "wall_ns": wall}


def _timings(trials, baseline):
    compared = {"baseline": baseline, "current": solve}
    names = tuple(compared)
    for seed, priority, expected in trials[:2]:
        for run in compared.values():
            _timed(run, seed, priority, expected)
    rounds = []
    for round_index in range(ROUNDS):
        pairs = []
        for index, (seed, priority, expected) in enumerate(trials):
            order = names if (index + round_index + index // 2) % 2 == 0 else names[::-1]
            try:
                values = {name: _timed(compared[name], seed, priority, expected) for name in order}
            except ValueError as exc:
                raise ValueError(f"seed {seed}, {priority}: {exc}") from exc
            pairs.append({"seed": seed, "priority": priority, "first": order[0], **values})
        rounds.append(pairs)
        print(f"verified timing round {round_index + 1}/{ROUNDS}", file=sys.stderr, flush=True)

    summary = {}
    for priority in (*PRIORITIES, "all"):
        focused = [[row for row in pairs if priority == "all" or row["priority"] == priority] for pairs in rounds]
        summary[priority] = {}
        for metric in ("cpu_ns", "wall_ns"):
            totals = {name: [sum(row[name][metric] for row in rows) for rows in focused] for name in names}
            summary[priority][metric] = {"round_totals_ns": totals, "median_round_ns": {k: median(v) for k, v in totals.items()},
                                         "paired_median_change_ns": median(row["current"][metric] - row["baseline"][metric]
                                                                            for rows in focused for row in rows)}
    return {"rounds": rounds, "summary": summary}


def run(verification, revision, target, *, profile):
    trials, source = _cases(verification, target)
    commit, baseline = _load_baseline(revision)
    result = {"source": source, "baseline_commit": commit, "trial_count": len(trials),
              "environment": {"python": platform.python_version(), "platform": platform.platform()}}
    if profile:
        return {**result, "profiles": _profile(trials, baseline)}
    current = Path(solve.__code__.co_filename).read_bytes().replace(b"\r\n", b"\n")
    return {**result, "current_solver_lf_sha256": sha256(current).hexdigest(), **_timings(trials, baseline)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists")
        write_json(args.output, run(args.verification, args.baseline, args.output, profile=args.profile))
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"retry scoring measurement failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
