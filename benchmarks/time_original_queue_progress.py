"""Time the released original-queue policies on the verified hundred deals."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import get_clock_info
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.time_opening_pause_value import METRICS, _clock, _elapsed
from benchmarks.validate_original_queue_gate import METHODS, SETTINGS
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_progress_cli import _expected_progress, _inputs as _holdouts
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import solve_tail_progress_initial
from opening_retry import extend_original_queue, original_queue_progress
from replay import SEARCH_COUNT_FIELDS
import solver
from trace_io import moves_from_trace


ZERO = dict.fromkeys(METRICS, 0)
PAUSE_FIELDS = ("pause_boundary", "progress_predicate")
TIME_FIELDS = ("elapsed", "two_stage", "extension", *PAUSE_FIELDS)


def _inputs(verification, target):
    raw = verification.read_bytes()
    proof = json.loads(raw)
    holdout, _ = read_file_reference(verification, proof["inputs"]["second_holdout"])
    window, sources, _, refs = _holdouts(holdout, target)
    rows = [row for _, row in sources]
    terminal = {row["seed"]: row for row in proof["original_queue_pauses"]}
    expected_pauses = [row["seed"] for row in rows if row["pause"] is not None]
    if (len(rows) != proof["deals_checked"] or list(terminal) != expected_pauses
            or proof["exact_replayed_traces"] != sum(row["conditional_extend"]["solved"] for row in rows)
            or proof["total_expanded_nodes"] != sum(row["conditional_extend"]["total_expanded_nodes"] for row in rows)
            or read_file_reference(verification, proof["inputs"]["window"])[0].resolve() != window.resolve()):
        raise ValueError("timing requires the deployed conditional option's verified results")
    paths, winners = {}, {}
    for source, row in sources:
        seed = row["seed"]
        if seed in terminal:
            expected = row["conditional_extend"]
            observed = terminal[seed]
            if (observed["progress"] != _expected_progress(row) or observed["solved"] != expected["solved"]
                    or observed["total_expanded_nodes"] != expected["total_expanded_nodes"]
                    or observed["original_queue_extended"] != row["gate_passed"]):
                raise ValueError(f"seed {seed}: terminal verification disagrees with the archived pause")
        for method in METHODS:
            entry = row[method]
            if entry["solved"]:
                key = source, entry["trace"]["path"]
                if key not in paths:
                    _, encoded = read_file_reference(source, entry["trace"])
                    paths[key] = moves_from_trace(json.loads(encoded))
                winners[seed, method] = paths[key]
    return window, rows, winners, {**refs, "terminal_verification": _reference(verification, raw, target)}


def _validate(row, method, initial, extension, signals, winners):
    _check_primary(initial, row["route"], row["first_stage"], row["primary"])
    needs_extension = row["pause"] is not None and (method == "always_extend" or
                                                   method == "conditional_extend" and row["gate_passed"])
    if (extension is not None) != needs_extension:
        raise ValueError("the timed method resumed a different queue")
    observed_pause = method == "conditional_extend" and row["pause"] is not None
    if (signals is not None) != observed_pause:
        raise ValueError("the timed method observed an unexpected pause")
    if signals is not None:
        observed = {"policy": "progress", "peak_foundation_cards": signals.peak_foundation_cards,
                    "expansions_since_peak": signals.expansions_since_peak, "recent_peak": signals.recent_peak,
                    "pending_near_peak_home": signals.pending_near_peak_home, "progress_matched": signals.should_extend}
        if observed != _expected_progress(row):
            raise ValueError("the pause signals differ from the accepted terminal result")
    result = extension if extension is not None else initial.result
    expected = row[method]
    if any(getattr(result, key) != expected[key] for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved")):
        raise ValueError("the timed method changed search counts or result")
    if result.solved:
        prefix = [initial.opening_move] if initial.opening_move is not None else []
        if prefix + result.moves != winners[row["seed"], method]:
            raise ValueError("the winning moves differ from the accepted trace")
    return result.solved, expected["total_expanded_nodes"]


def _trial(row, method, routing, winners):
    node_limit_result = solver._node_limit_result
    base_generated = SETTINGS["pause_limit"] - 1
    boundary, predicate = [], []
    signals = None

    def record_boundary(nodes, frontier, explored_nodes, generated_nodes, max_frontier, expanded_nodes, **options):
        args = nodes, frontier, explored_nodes, generated_nodes, max_frontier, expanded_nodes
        if generated_nodes != base_generated:
            return node_limit_result(*args, **options)
        started = _clock()
        result = node_limit_result(*args, **options)
        boundary.append(_elapsed(started, _clock()))
        return result

    def observe(pause, stats):
        nonlocal signals
        started = _clock()
        signals = original_queue_progress(pause, stats)
        predicate.append(_elapsed(started, _clock()))

    eligible = row["pause"] is not None
    options = {"opening_search": routing.search_opening, "tail_expansions": SETTINGS["original_tail_expansions"],
               "retain_continuation": method != "primary"}
    if method == "conditional_extend":
        options["on_original_queue_pause"] = observe
    instrumentation = patch.object(solver, "_node_limit_result", record_boundary) if eligible else nullcontext()
    with instrumentation:
        started = _clock()
        board = FreeCellGame(seed=row["seed"])
        initial = solve_tail_progress_initial(board, **options)
        two_stage_done = _clock()
        extension = None
        if method == "always_extend" or (signals is not None and signals.should_extend):
            extension = extend_original_queue(initial)
        finished = _clock()
    if len(boundary) != int(eligible) or len(predicate) != int(eligible and method == "conditional_extend"):
        raise ValueError("the timing hooks did not capture the expected 5,000-node pause")
    solved, expanded = _validate(row, method, initial, extension, signals, winners)
    return {"method": method, "solved": solved, "expanded_nodes": expanded, "elapsed": _elapsed(started, finished),
            "two_stage": _elapsed(started, two_stage_done), "extension": _elapsed(two_stage_done, finished) if extension else ZERO,
            "pause_boundary": boundary[0] if boundary else ZERO, "progress_predicate": predicate[0] if predicate else ZERO}


def _aggregate(rounds, eligible):
    result = {}
    each_pause = []
    for cohort, seeds in (("all", None), ("original_queue_pauses", eligible)):
        totals = []
        for group in rounds:
            methods = {method: {field: dict.fromkeys(METRICS, 0) for field in TIME_FIELDS} for method in METHODS}
            for row in group:
                if seeds is not None and row["seed"] not in seeds:
                    continue
                if seeds is not None:
                    boundary = {sample["method"]: sample["pause_boundary"]["wall_ns"] for sample in row["samples"]}
                    each_pause.append(boundary["conditional_extend"] - boundary["always_extend"])
                for sample in row["samples"]:
                    total = methods[sample["method"]]
                    for field in TIME_FIELDS:
                        for metric in METRICS:
                            total[field][metric] += sample[field][metric]
            totals.append(methods)
        deltas = {field: {metric: [r["conditional_extend"][field][metric] - r["always_extend"][field][metric] for r in totals]
                          for metric in METRICS} for field in TIME_FIELDS}
        result[cohort] = {"round_totals": totals,
                          "medians": {m: {field: {metric: median(row[m][field][metric] for row in totals) for metric in METRICS}
                                          for field in TIME_FIELDS} for m in METHODS},
                          "conditional_minus_always": {field: {metric: {"per_round": values, "median": median(values)}
                                                                for metric, values in metrics.items()}
                                                       for field, metrics in deltas.items()}}
    result["pause_overhead_wall_ns"] = {"paired_samples": len(each_pause), "median": median(each_pause),
                                        "minimum": min(each_pause), "maximum": max(each_pause)}
    return result


def run(verification, target):
    window, rows, winners, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    started = _clock()
    _, _, torch = routing._opening_models()
    model_startup = _elapsed(started, _clock())
    warmup = [next(row for row in rows if row["route"] == route and (route != "continuation" or row["pause"] is not None))
              for route in ("first_stage", "continuation", "model_branch")]
    for row in warmup:
        for method in METHODS:
            _trial(row, method, routing, winners)

    rounds = []
    print(f"warmed CPU with {len(warmup)} deals for each policy", file=sys.stderr, flush=True)
    for turn in range(len(METHODS)):
        group = []
        for index, row in enumerate(rows):
            offset = (turn + index) % len(METHODS)
            order = METHODS[offset:] + METHODS[:offset]
            samples = []
            for method in order:
                try:
                    samples.append(_trial(row, method, routing, winners))
                except ValueError as exc:
                    raise ValueError(f"seed {row['seed']} {method}: {exc}") from exc
            group.append({"seed": row["seed"], "samples": samples})
            if len(group) % 25 == 0:
                print(f"round {turn + 1}/{len(METHODS)}: verified {len(group)}/{len(rows)} deals", file=sys.stderr, flush=True)
        rounds.append(group)

    eligible = {row["seed"] for row in rows if row["pause"] is not None}
    return {"inputs": refs, "settings": SETTINGS, "methods": list(METHODS), "deals": [row["seed"] for row in rows],
            "eligible_deals": sorted(eligible), "timed_trials": len(rounds) * len(METHODS) * len(rows),
            "environment": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                            "python": platform.python_version(), "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
                            "process_clock_resolution": get_clock_info("process_time").resolution,
                            "wall_clock_resolution": get_clock_info("perf_counter").resolution},
            "scope": "cached_model_session_deal_creation_to_final_search_excluding_ui_and_archive_checks",
            "pause_boundary_scope": "timed_second_pause_result_includes_pending_count_and_optional_snapshot_and_predicate",
            "startup": {"model_setup": model_startup, "excluded_warmup_seeds": [row["seed"] for row in warmup]},
            "rounds": rounds, "summary": _aggregate(rounds, eligible)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified original-queue progress CLI receipt")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.verification, args.output))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original queue progress timing failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
