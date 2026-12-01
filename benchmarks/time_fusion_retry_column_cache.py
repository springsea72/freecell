"""Measure reuse of the existing column-score cache across retry priorities."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import solver
from artifact_integrity import read_file_reference
from benchmarks.calibrate_fusion_queue_retry_order import (
    BASE, END, SETTINGS as ORDER_SETTINGS, _load_cases as _prior_cases,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_fusion_retry_order_holdout import DEALS, SETTINGS as HOLDOUT_SETTINGS
from benchmarks.measure_retry_scoring import _current_source_digests
from benchmarks.time_initial_branch_search import _check_result
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import BURIED_FIRST_SEARCH_PRIORITY, COLUMN_SCORE_CACHE_SIZE, INTERACTIVE_SOLVE_MAX_NODES


SUMMARY_KEY = "summary_independently_recounted"
MODES = ("separate", "shared")
ROUNDS = 6


def _load_trials(verification, target):
    source, latest, latest_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    _, order, order_refs = _linked_archive(source, latest["inputs"]["order_calibration"], target, summary_key=SUMMARY_KEY)
    prior_proof, _ = read_file_reference(source, latest["inputs"]["queue_holdout"]["verification"])
    first, second, refs = _prior_cases(prior_proof, target)
    if (latest["settings"] != HOLDOUT_SETTINGS or order["settings"] != ORDER_SETTINGS
            or latest["deals"] != DEALS or [row["seed"] for row in latest["cases"]] != DEALS):
        raise ValueError("retry archives do not describe the frozen budgets and cohorts")

    batches = {}
    for name, (_, rows, key) in zip(("calibration", "review"), (first, second), strict=True):
        previous = order[name]["cases"]
        if [r["seed"] for r in rows] != order[name]["deals"] or [r["seed"] for r in rows] != [r["seed"] for r in previous]:
            raise ValueError("order calibration and retry comparisons cover different deals")
        batches[name] = {}
        for row, measured in zip(rows, previous, strict=True):
            default = row["retries"][key]["outcome"]
            if default != measured["default_profile"][str(BASE)] or row["primary"]["route"] != "continuation":
                raise ValueError("early retry outcome differs from the verified default queue")
            alternate = measured["alternate"]
            batches[name][row["seed"]] = {
                "first": row["first_stage"], "primary": row["primary"]["outcome"], "default": default,
                "alternate": alternate, "extension": None if alternate["solved"] else measured["default_extended"],
            }
    batches["holdout"] = {}
    for row in latest["cases"]:
        if row["orders"]:
            stages = row["orders"][str(BASE)]["stages"]
            alternate, *extension = stages
            if (row["primary"]["route"] != "continuation" or alternate["priority"] != BURIED_FIRST_SEARCH_PRIORITY
                    or alternate["limit"] != BASE or len(extension) != int(not alternate["outcome"]["solved"])
                    or any(stage["limit"] != END for stage in extension)):
                raise ValueError("holdout stages do not match the immediate alternate schedule")
            batches["holdout"][row["seed"]] = {
                "first": row["first_stage"], "primary": row["primary"]["outcome"], "default": row["default_retry"]["outcome"],
                "alternate": alternate["outcome"], "extension": extension[0]["outcome"] if extension else None,
            }
    deals = [seed for cases in batches.values() for seed in cases]
    if [len(cases) for cases in batches.values()] != [8, 8, 4] or len(set(deals)) != 20:
        raise ValueError("expected 20 distinct deals from the three archived retry cohorts")
    return batches, {**refs, "order_calibration": order_refs, "holdout": latest_refs}


def _timed(run, *args, **kwargs):
    cpu_start = process_time_ns()
    wall_start = perf_counter_ns()
    result = run(*args, **kwargs)
    return result, {"wall_ns": perf_counter_ns() - wall_start, "cpu_ns": process_time_ns() - cpu_start}


def _cache_delta(before, after):
    if not (0 <= before.currsize <= before.maxsize == after.maxsize == COLUMN_SCORE_CACHE_SIZE
            and before.currsize <= after.currsize <= after.maxsize and before.hits <= after.hits
            and before.misses <= after.misses):
        raise ValueError("the retry cache exceeded its limit or lost counters")
    return {"hits": after.hits - before.hits, "misses": after.misses - before.misses,
            "entries_before": before.currsize, "entries_after": after.currsize}


def _trial(seed, mode, expected):
    board = FreeCellGame(seed=seed)
    default_cache = lru_cache(maxsize=COLUMN_SCORE_CACHE_SIZE)(solver._column_score)
    alternate_cache = default_cache if mode == "shared" else lru_cache(maxsize=COLUMN_SCORE_CACHE_SIZE)(solver._column_score)
    remaining_caches = iter((default_cache, alternate_cache))

    # Substitute only the local cache allocation. Search queues, state pruning and scores are real.
    def allocate(*, maxsize):
        if maxsize != COLUMN_SCORE_CACHE_SIZE:
            raise ValueError("solver requested a different cache size")

        def wrap(score):
            if score is not solver._column_score:
                raise ValueError("solver changed the column score function")
            return next(remaining_caches)

        return wrap

    with patch.object(solver, "lru_cache", allocate):
        default_before = default_cache.cache_info()
        (first, default_queue), timing = _timed(solver.solve_with_continuation, board, FIRST_STAGE_NODES,
                                               INITIAL_DEPTH, collapse_symmetries=True)
        primary, primary_time = _timed(default_queue.resume, INTERACTIVE_SOLVE_MAX_NODES)
        default, default_time = _timed(default_queue.resume, BASE)
        default_cache_info = default_cache.cache_info()
        alt_before = alternate_cache.cache_info()
        (alternate, alternate_queue), alternate_time = _timed(
            solver.solve_with_continuation, board, BASE, INITIAL_DEPTH,
            collapse_symmetries=True, search_priority=BURIED_FIRST_SEARCH_PRIORITY,
        )
        if next(remaining_caches, None) is not None or alternate_queue is default_queue:
            raise ValueError("the two searches did not allocate independent queues")
        alt_after = alternate_cache.cache_info()
        default_after_alternate = default_cache.cache_info()
        extension, extension_sample = None, None
        if not alternate.solved:
            if alternate_queue is None:
                raise ValueError("alternate search did not reach its expected node limit")
            extension, extension_time = _timed(default_queue.resume, END)
            extension_sample = {**extension_time, **_cache_delta(default_after_alternate, default_cache.cache_info())}
    _check_result(first, expected["first"])
    _check_result(primary, expected["primary"])
    _check_result(default, expected["default"])
    _check_result(alternate, expected["alternate"])
    if expected["extension"] is not None:
        _check_result(extension, expected["extension"])
    elif extension is not None:
        raise ValueError("unexpected default extension after alternate win")

    default_sample = {metric: timing[metric] + primary_time[metric] + default_time[metric] for metric in timing}
    entries = alt_after.currsize if mode == "shared" else default_after_alternate.currsize + alt_after.currsize
    return {
        "default": {**default_sample, **_cache_delta(default_before, default_cache_info)},
        "alternate": {**alternate_time, **_cache_delta(alt_before, alt_after)},
        "extension": extension_sample,
        "cache_entries_after_alternate": entries,
    }


def _summarize(rounds):
    totals = []
    for samples in rounds:
        total = {}
        for mode in MODES:
            measured = [row["measurements"][mode] for row in samples]
            for scope, stages in (("alternate", ("alternate",)), ("retry", ("alternate", "extension"))):
                phases = [m[stage] for m in measured for stage in stages if m[stage] is not None]
                total.setdefault(mode, {})[scope] = {
                    key: sum(phase[key] for phase in phases) for key in ("wall_ns", "cpu_ns", "hits", "misses")
                }
            total[mode]["peak_entries_after_alternate"] = max(m["cache_entries_after_alternate"] for m in measured)
        totals.append(total)
    return {
        "totals_by_round": totals,
        "median_round": {mode: {
            scope: {key: median(r[mode][scope][key] for r in totals) for key in ("wall_ns", "cpu_ns", "hits", "misses")}
            for scope in ("alternate", "retry")
        } for mode in MODES},
        "peak_entries_after_alternate": {mode: max(r[mode]["peak_entries_after_alternate"] for r in totals) for mode in MODES},
    }


def run(verification, target, round_count):
    batches, refs = _load_trials(verification, target)
    cases = {seed: outcome for batch in batches.values() for seed, outcome in batch.items()}
    if target.parent.exists():
        raise FileExistsError(target.parent)
    warmup = next(iter(cases))
    for mode in MODES:
        _trial(warmup, mode, cases[warmup])
    rounds = []
    for cycle in range(round_count):
        rows = []
        for index, (seed, expected) in enumerate(cases.items()):
            order = MODES if (cycle + index) % 2 == 0 else MODES[::-1]
            try:
                measured = {mode: _trial(seed, mode, expected) for mode in order}
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"seed {seed}, round {cycle + 1}: {exc}") from exc
            rows.append({"seed": seed, "order": order, "measurements": measured})
        rounds.append(rows)
        print(f"checked cache timing round {cycle + 1}/{round_count}", file=sys.stderr, flush=True)
    return {
        "inputs": refs, "sources": _current_source_digests(), "python_version": platform.python_version(),
        "platform": platform.platform(), "cache_limit": COLUMN_SCORE_CACHE_SIZE, "round_count": round_count,
        "batches": {name: list(cases) for name, cases in batches.items()}, "outcomes": cases,
        "rounds": rounds, "summary": _summarize(rounds),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 5201–5250 retry holdout")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="positive even count for balanced pair order")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be even and at least 2")
    target = args.output_dir / "timings.json"
    try:
        report = run(args.verification, target, args.rounds)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(target, report)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"fusion retry cache timing failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
