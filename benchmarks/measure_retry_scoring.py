"""Time 10,000-node searches on verified retries or a fresh range of deals."""

import argparse
import builtins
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
from benchmarks.time_initial_branch_search import _check_result, _result_fields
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
    module = ModuleType("retry_scoring_baseline")
    sys.modules[module.__name__] = module
    if model_path.read_bytes().replace(b"\r\n", b"\n") != model_source.replace(b"\r\n", b"\n"):
        model = ModuleType("retry_game_model_baseline")
        sys.modules[model.__name__] = model
        exec(compile(model_source, "baseline/game_model.py", "exec"), vars(model))

        def baseline_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "game_model" and level == 0:
                return model
            return builtins.__import__(name, globals, locals, fromlist, level)

        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": baseline_import}
    exec(compile(source, "baseline/solver.py", "exec"), vars(module))
    return commit, module.solve


def _search(run, board, priority, max_nodes=TOTAL_NODES):
    return run(board, max_nodes, DEPTH, collapse_symmetries=True, search_priority=priority)


def _verify_initial_deals(seeds, baseline):
    baseline_board = baseline.__globals__["FreeCellGame"]
    for seed in seeds:
        if baseline_board(seed=seed).state_key() != FreeCellGame(seed=seed).state_key():
            raise ValueError(f"seed {seed}: initial deal differs from the baseline")


def _current_source_digests():
    current = Path(solve.__code__.co_filename).read_bytes().replace(b"\r\n", b"\n")
    model = Path(sys.modules[FreeCellGame.__module__].__file__).read_bytes().replace(b"\r\n", b"\n")
    return {"current_solver_lf_sha256": sha256(current).hexdigest(),
            "current_game_model_lf_sha256": sha256(model).hexdigest()}


def _profile(trials, baseline):
    result = {}
    board_type = baseline.__globals__["FreeCellGame"]
    for priority in PRIORITIES:
        profiler = cProfile.Profile()
        started = process_time_ns()
        for seed, order, expected in trials:
            if order != priority:
                continue
            measured = profiler.runcall(_search, baseline, board_type(seed=seed), priority)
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


def _timed(run, seed, priority, max_nodes=TOTAL_NODES):
    board = run.__globals__["FreeCellGame"](seed=seed)
    cpu = process_time_ns()
    wall = perf_counter_ns()
    result = _search(run, board, priority, max_nodes)
    wall = perf_counter_ns() - wall
    cpu = process_time_ns() - cpu
    return {"cpu_ns": cpu, "wall_ns": wall}, result


def _timings(trials, baseline, round_count):
    compared = {"baseline": baseline, "current": solve}
    names = tuple(compared)
    outcomes = {(seed, priority): expected for seed, priority, expected in trials}

    def measure_pair(seed, priority, order):
        case = (seed, priority)
        values = {}
        for name in order:
            values[name], result = _timed(compared[name], seed, priority)
            if outcomes[case] is None:
                outcomes[case] = _result_fields(result)
            else:
                try:
                    _check_result(result, outcomes[case])
                except ValueError as exc:
                    raise ValueError(f"seed {seed}, {priority}, {name}: {exc}") from exc
        return values

    for seed, priority, _ in trials[:2]:
        measure_pair(seed, priority, names)
    rounds = []
    for round_index in range(round_count):
        pairs = []
        for index, (seed, priority, _) in enumerate(trials):
            order = names if (index + round_index + index // 2) % 2 == 0 else names[::-1]
            values = measure_pair(seed, priority, order)
            pairs.append({"seed": seed, "priority": priority, "first": order[0], **values})
        rounds.append(pairs)
        print(f"verified timing round {round_index + 1}/{round_count}", file=sys.stderr, flush=True)

    summary = {}
    for priority in (*PRIORITIES, "all"):
        focused = [[row for row in pairs if priority == "all" or row["priority"] == priority] for pairs in rounds]
        summary[priority] = {}
        for metric in ("cpu_ns", "wall_ns"):
            totals = {name: [sum(row[name][metric] for row in rows) for rows in focused] for name in names}
            summary[priority][metric] = {"round_totals_ns": totals, "median_round_ns": {k: median(v) for k, v in totals.items()},
                                         "paired_median_change_ns": median(row["current"][metric] - row["baseline"][metric]
                                                                            for rows in focused for row in rows)}
    return {"rounds": rounds, "summary": summary}, outcomes


def run(verification, revision, target, *, profile, rounds=ROUNDS, seed_start=None, seed_count=None):
    if verification is None:
        if profile:
            raise ValueError("profiling requires an archived verification")
        if seed_start is None or (seed_count is not None and seed_count < 1):
            raise ValueError("fresh timing requires a starting seed and a positive count")
        count = 50 if seed_count is None else seed_count
        seeds = range(seed_start, seed_start + count)
        trials = [(seed, priority, None) for seed in seeds for priority in PRIORITIES]
        source = {"seed_start": seed_start, "seed_count": count}
    else:
        if seed_start is not None or seed_count is not None:
            raise ValueError("a seed range cannot be combined with an archived verification")
        trials, source = _cases(verification, target)
    commit, baseline = _load_baseline(revision)
    result = {"source": source, "baseline_commit": commit, "trial_count": len(trials),
              "baseline_uses_current_game_model": baseline.__globals__["FreeCellGame"] is FreeCellGame,
              "environment": {"python": platform.python_version(), "platform": platform.platform()}}
    if profile:
        return {**result, "profiles": _profile(trials, baseline)}
    if verification is None:
        _verify_initial_deals(seeds, baseline)
        result["settings"] = {"max_nodes": TOTAL_NODES, "max_depth": DEPTH, "collapse_symmetries": True,
                              "priorities": list(PRIORITIES)}
    result.update(_current_source_digests())
    measurements, outcomes = _timings(trials, baseline, rounds)
    if verification is None:
        result["outcomes"] = [{"seed": seed, "priority": priority, **outcome}
                              for (seed, priority), outcome in outcomes.items()]
    return {**result, **measurements}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--verification", type=Path)
    source.add_argument("--seed-start", type=int, help="first seed for fresh paired timings")
    parser.add_argument("--seed-count", type=int, help="number of fresh deals (default: 50)")
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists")
        if args.rounds < 1:
            raise ValueError("at least one timing round is required")
        write_json(args.output, run(args.verification, args.baseline, args.output, profile=args.profile,
                                    rounds=args.rounds, seed_start=args.seed_start, seed_count=args.seed_count))
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"retry scoring measurement failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
