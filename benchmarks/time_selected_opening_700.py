"""Time the three released two-stage policies on the verified 150 deals."""

import argparse
from functools import partial
from itertools import permutations
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import get_clock_info

from artifact_integrity import read_file_reference
from benchmarks.calibrate_selected_retry_budget import SHORT, SPLIT
from benchmarks.time_opening_pause_value import METRICS, _clock, _elapsed
from benchmarks.validate_selected_opening_700_cli_holdout import (
    DEALS, METHODS, SETTINGS, _inputs as _latest_inputs, _summary,
)
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_progress_cli import _expected_progress
from benchmarks.verify_selected_opening_700_cli import _inputs as _earlier_inputs
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import TOP_PENDING, solve_tail_progress_initial
from learned_policy import _import_torch
from opening_retry import (
    EXTENDED_INITIAL_QUEUE_NODES, extend_original_queue, original_queue_progress, resume_selected_opening_retry, split_opening_retry,
)
from replay import SEARCH_COUNT_FIELDS
from trace_io import move_to_dict, moves_from_trace


ORDERS = tuple(permutations(METHODS))
TIME_FIELDS = ("elapsed", "two_stage", "retry")


def _inputs(verification, target):
    raw = verification.read_bytes()
    report = json.loads(raw)
    previous, _ = read_file_reference(verification, report["inputs"]["previous_holdout"])
    terminal, terminal_raw = read_file_reference(verification, report["inputs"]["terminal"])
    window, count, refs = _latest_inputs(previous, terminal, verification)
    later = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or [row["seed"] for row in later] != DEALS or report["summary"] != _summary(later)
            or report["historical_deals_isolated"] != count or report["terminal_trials_checked"] != len(DEALS) * len(METHODS)):
        raise ValueError("expected the verified independent comparison of the released policies")
    proof = json.loads(terminal_raw)
    prior, _ = read_file_reference(terminal, proof["inputs"]["second_holdout"])
    earlier_window, earlier, _, _ = _earlier_inputs(prior, target)
    sources = earlier + [(verification, row) for row in later]
    rows = [row for _, row in sources]
    if earlier_window.resolve() != window.resolve() or [row["seed"] for row in rows] != list(range(6751, 6851)) + DEALS:
        raise ValueError("the three timing cohorts changed routing, omitted or reused a deal")
    trace_cache, winners = {}, {}
    for source, row in sources:
        for method in METHODS:
            expected = row["primary"] if method == "primary" else row["outcomes"][method]
            if expected["solved"]:
                reference = expected["trace"]
                key = (source, reference["path"])
                if key not in trace_cache:
                    _, payload = read_file_reference(source, reference)
                    trace_cache[key] = moves_from_trace(json.loads(payload))
                winners[row["seed"], method] = trace_cache[key]
    return window, rows, winners, {
        "terminal": _reference(terminal, terminal_raw, target), "later_holdout": _reference(verification, raw, target),
        "earlier_holdout": _reference(prior, prior.read_bytes(), target), "window": _reference(window, window.read_bytes(), target),
    }


def _stages(retry):
    return [{"method": stage.method, "opening": move_to_dict(stage.move), "node_limit": stage.node_limit,
             "nodes_allocated": stage.additional_nodes, "expanded_nodes": stage.expanded_nodes, "reason": stage.result.reason}
            for stage in retry]


def _validate(row, method, initial, extension, signals, retry, winners):
    _check_primary(initial, row["route"], row["first_stage"], row["primary"])
    combined = method != "primary"
    observes_pause = combined and row["pause"] is not None
    if (signals is not None) != observes_pause or (extension is not None) != (combined and row["gate_passed"]):
        raise ValueError("timed policy used a different original queue")
    if signals is not None:
        observed = {**vars(signals), "policy": "progress", "progress_matched": signals.should_extend}
        if observed != _expected_progress(row):
            raise ValueError("timed original-queue progress disagreed with the archive")
    expected_trial = row["opening_trials"].get(method, {})
    archived = [{k: value for k, value in stage.items() if k != "trace"} for stage in expected_trial.get("stages", [])]
    if _stages(retry) != archived:
        raise ValueError("timed opening stages differed from the archive")

    expected = row["outcomes"][method] if combined else row["primary"]
    limit, move = row["primary"]["node_limit"], initial.opening_move
    result, total = initial.result, row["primary"]["total_expanded_nodes"]
    if retry:
        stage = retry[-1]
        result, limit, move = stage.result, stage.node_limit, stage.move
        total += sum(item.expanded_nodes for item in retry)
    elif extension is not None:
        result, limit = extension, EXTENDED_INITIAL_QUEUE_NODES
        total = extension.expanded_nodes
    if (any(getattr(result, key) != expected[key] for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved"))
            or (limit, int(move is not None), total) != (expected["node_limit"], expected["search_start_step"], expected["total_expanded_nodes"])
            or (move_to_dict(move) if move is not None else None) != expected["opening"]):
        raise ValueError("timed final result, opening or expansion counts differed from the archive")
    if result.solved and ([move] if move is not None else []) + result.moves != winners[row["seed"], method]:
        raise ValueError("the winning path differed from the exact trace")
    return result.solved, total


def _trial(row, method, routing, winners):
    signals = None

    def observe(pause, stats):
        nonlocal signals
        signals = original_queue_progress(pause, stats)

    combined = method != "primary"
    opening_search = partial(routing.search_opening, retain_continuation=True) if combined else routing.search_opening
    options = {"opening_search": opening_search, "tail_expansions": FUSION_TAIL_EXPANSIONS,
               "retain_continuation": combined}
    if combined:
        options.update(on_original_queue_pause=observe, original_queue_pause_frontier_limit=TOP_PENDING)
    started = _clock()
    board = FreeCellGame(seed=row["seed"])
    initial = solve_tail_progress_initial(board, **options)
    two_stage_done = _clock()
    retry, extension = (), None
    if (combined and initial.route == "model_branch" and initial.opening_branch is not None
            and not initial.result.solved and initial.result.reason != "cancelled"):
        retry_opening = split_opening_retry if method == SPLIT else resume_selected_opening_retry
        retry = retry_opening(initial.opening_branch, routing.select_opening(board))
    elif signals is not None and signals.should_extend:
        extension = extend_original_queue(initial)
    finished = _clock()
    solved, expanded = _validate(row, method, initial, extension, signals, retry, winners)
    return {"method": method, "solved": solved, "expanded_nodes": expanded,
            "elapsed": _elapsed(started, finished), "two_stage": _elapsed(started, two_stage_done),
            "retry": _elapsed(two_stage_done, finished) if retry or extension is not None else dict.fromkeys(METRICS, 0)}


def _aggregate(rounds, triggered, original):
    summary = {}
    for name, seeds in (("all", None), ("model_retry", triggered), ("original_retry", original)):
        totals = []
        for group in rounds:
            methods = {method: {phase: dict.fromkeys(METRICS, 0) for phase in TIME_FIELDS} for method in METHODS}
            for row in group:
                if seeds is not None and row["seed"] not in seeds:
                    continue
                for sample in row["samples"]:
                    for phase in TIME_FIELDS:
                        for metric in METRICS:
                            methods[sample["method"]][phase][metric] += sample[phase][metric]
            totals.append(methods)
        medians = {method: {phase: {metric: median(r[method][phase][metric] for r in totals) for metric in METRICS}
                            for phase in TIME_FIELDS} for method in METHODS}
        differences = {}
        for phase in TIME_FIELDS:
            differences[phase] = {}
            for metric in METRICS:
                values = [r[SPLIT][phase][metric] - r[SHORT][phase][metric] for r in totals]
                differences[phase][metric] = {"per_round": values, "median": median(values)}
        summary[name] = {"deals": len(rounds[0]) if seeds is None else len(seeds),
                         "round_totals": totals, "medians": medians, "split_minus_selected_700": differences}
    return summary


def run(verification, target):
    window, rows, winners, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    started = _clock()
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    configured = _clock()
    routing._opening_models()
    loaded = _clock()
    warmup = [next(row for row in rows if row["route"] == "first_stage"), next(row for row in rows if row["gate_passed"]),
              next(row for row in rows if len(row["opening_trials"].get(SPLIT, {}).get("stages", [])) == 2)]
    warm = [{"seed": row["seed"], "samples": [_trial(row, method, routing, winners) for method in METHODS]} for row in warmup]
    triggered = {row["seed"] for row in rows if row["opening_trials"]}
    original = {row["seed"] for row in rows if row["gate_passed"]}
    print(f"warmed CPU with {len(warmup)} deals per policy; timing {len(rows)} deals", file=sys.stderr, flush=True)
    rounds = []
    for turn in range(len(ORDERS)):
        group = []
        for index, row in enumerate(rows):
            order = ORDERS[(turn + index) % len(ORDERS)]
            try:
                group.append({"seed": row["seed"], "samples": [_trial(row, method, routing, winners) for method in order]})
            except ValueError as exc:
                raise ValueError(f"seed {row['seed']}: {exc}") from exc
        rounds.append(group)
        print(f"verified timing round {turn + 1}/{len(ORDERS)}", file=sys.stderr, flush=True)
    return {
        "inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows], "methods": list(METHODS),
        "model_retry_seeds": sorted(triggered), "original_retry_seeds": sorted(original), "timed_trials": len(rows) * len(ORDERS) * len(METHODS),
        "environment": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                        "python": platform.python_version(), "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
                        "torch_interop_threads": torch.get_num_interop_threads(),
                        "process_clock_resolution": get_clock_info("process_time").resolution,
                        "wall_clock_resolution": get_clock_info("perf_counter").resolution},
        "scope": "cached_checkpoint_session_deal_creation_through_final_search_excluding_validation_and_trace_io",
        "startup": {"torch_import_and_configuration": _elapsed(started, configured), "checkpoint_load_and_scorer": _elapsed(configured, loaded)},
        "warmup": warm, "rounds": rounds, "summary": _aggregate(rounds, triggered, original),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6901–6950 terminal holdout")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, run(args.verification, args.output))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"selected-opening 700 timing failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
