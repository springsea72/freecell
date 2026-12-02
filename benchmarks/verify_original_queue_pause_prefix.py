"""Compare full and bounded pause observations without changing search results."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import BASE, _fresh, _reject_model_branch
from benchmarks.calibrate_original_queue_gate import _inputs as _historical_inputs, _snapshot
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_progress_cli import _inputs as _holdout_inputs
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import TOP_PENDING, pending_head, solve_tail_progress_initial
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES, extend_original_queue, original_queue_progress
import solver
from trace_io import moves_from_trace


ROUNDS = 4
ORDERS = (("full", "bounded"), ("bounded", "full"))


def _archived_cases(verification, target):
    window, holdouts, _, refs = _holdout_inputs(verification, target)
    comparison = json.loads(verification.read_bytes())
    calibration, raw = read_file_reference(verification, comparison["inputs"]["calibration"])
    history = json.loads(raw)
    routed, _ = read_file_reference(calibration, history["inputs"]["second_holdout"])
    earlier, expected_refs = _historical_inputs(routed, calibration)
    if (history["inputs"] != expected_refs or read_file_reference(calibration, expected_refs["window"])[0].resolve() != window.resolve()
            or [row["seed"] for row in history["cases"]] != [row["seed"] for _, row, _, _ in earlier]):
        raise ValueError("the archived pause evidence and extension trials do not match")
    cases = []
    for (_, row, trial, _), recorded in zip(earlier, history["cases"], strict=True):
        if trial["extra_expanded_nodes"] != recorded["extra_expanded_nodes"] or trial["result"]["solved"] != recorded["solved"]:
            raise ValueError("the historical pause does not match its extension result")
        cases.append((row, recorded["pause"], trial["result"], trial["extra_expanded_nodes"], recorded["trace"], calibration))
    holdout_pauses = []
    for source, row in holdouts:
        if row["pause"] is not None:
            result = row["always_extend"]
            extra = result["expanded_nodes"] - row["primary"]["expanded_nodes"]
            holdout_pauses.append(row["seed"])
            cases.append((row, row["pause"], result, extra, result.get("trace"), source))
    if len(earlier) != 44 or len(holdout_pauses) != 13:
        raise ValueError("expected 44 historical pauses and 13 independently held-out pauses")
    return cases, holdout_pauses, {**refs, "pause_calibration": _reference(calibration, raw, target)}


def _observe(row, mode):
    pauses, elapsed = [], []
    node_limit_result = solver._node_limit_result

    def capture(pause, stats):
        pauses.append((pause, replace(stats), original_queue_progress(pause, stats)))

    def timed_boundary(nodes, frontier, explored_nodes, generated_nodes, max_frontier, expanded_nodes, **options):
        args = nodes, frontier, explored_nodes, generated_nodes, max_frontier, expanded_nodes
        if generated_nodes != BASE - 1:
            return node_limit_result(*args, **options)
        start = perf_counter_ns()
        result = node_limit_result(*args, **options)
        elapsed.append(perf_counter_ns() - start)
        return result

    board = FreeCellGame(seed=row["seed"])
    limit = TOP_PENDING if mode == "bounded" else None
    with patch.object(solver, "_node_limit_result", timed_boundary):
        routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS, retain_continuation=True,
                                             opening_search=_reject_model_branch, on_original_queue_pause=capture,
                                             original_queue_pause_frontier_limit=limit)
    _check_primary(routed, "continuation", row["first_stage"], row["primary"])
    if routed.continuation is None or len(pauses) != 1 or len(elapsed) != 1:
        raise ValueError("expected one resumable original-queue pause")
    pause, stats, progress = pauses[0]
    return board, routed, pause, stats, progress, elapsed[0]


def _compare(row, expected_pause, order):
    recorded = {mode: _observe(row, mode) for mode in order}
    _, full, full_pause, stats, signal, _ = recorded["full"]
    _, bounded, short_pause, short_stats, short_signal, _ = recorded["bounded"]
    if (_snapshot(full_pause, stats) != expected_pause or stats != short_stats or signal != short_signal
            or full.result != bounded.result or replace(full_pause, frontier=full_pause.frontier[:TOP_PENDING]) != short_pause
            or pending_head(full_pause) != pending_head(short_pause)):
        raise ValueError(f"seed {row['seed']}: prefix, pause state or rule result differs from the full archive")
    return recorded


def _check_extension(row, expected_pause, expected, extra, trace, source, target):
    recorded = _compare(row, expected_pause, ORDERS[row["seed"] % len(ORDERS)])
    board, root, pause, _, signal, _ = recorded["full"]
    complete = extend_original_queue(root)
    bounded = extend_original_queue(recorded["bounded"][1])
    measured = _result_fields(complete)
    if (complete != bounded or complete != _fresh(board, EXTENDED_INITIAL_QUEUE_NODES)
            or any(key in expected and value != expected[key] for key, value in measured.items())
            or complete.expanded_nodes - root.result.expanded_nodes != extra or complete.solved != (trace is not None)):
        raise ValueError(f"seed {row['seed']}: the extension diverged from the archived one-shot search")
    record = {"seed": row["seed"], "during_expansion": pause.during_expansion, "live_frontier_size": len(pause.frontier),
              "bounded_frontier_size": len(recorded["bounded"][2].frontier), "progress_matched": signal.should_extend,
              "solved": complete.solved, "extra_expanded_nodes": extra}
    if trace is not None:
        path, raw = read_file_reference(source, trace)
        if complete.moves != moves_from_trace(json.loads(raw)):
            raise ValueError(f"seed {row['seed']}: different winning trace")
        record["trace"] = _reference(path, raw, target)
    return record


def _time_pairs(cases, seeds):
    paused = [(row, pause) for row, pause, *_ in cases if row["seed"] in seeds]
    rounds = []
    for turn in range(ROUNDS):
        group = []
        for index, (row, pause) in enumerate(paused):
            order = ORDERS[(turn + index) % len(ORDERS)]
            measured = _compare(row, pause, order)
            group.append({"seed": row["seed"], "order": list(order),
                          "boundary_wall_ns": {mode: measured[mode][-1] for mode in order}})
        rounds.append(group)
        print(f"checked timing round {turn + 1}/{ROUNDS}", file=sys.stderr, flush=True)
    return rounds


def run(verification, target):
    cases, holdout_pauses, refs = _archived_cases(verification, target)
    outcomes = [_check_extension(*case, target) for case in cases]
    print(f"verified {len(outcomes)} full and bounded searches", file=sys.stderr, flush=True)
    rounds = _time_pairs(cases, holdout_pauses)
    pairs = [row["boundary_wall_ns"] for group in rounds for row in group]
    saved = [row["full"] - row["bounded"] for row in pairs]
    return {"inputs": refs, "frontier_limit": TOP_PENDING, "deals": outcomes, "timed_deals": holdout_pauses, "rounds": rounds,
            "environment": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()},
            "scope": "5,000-node pause result including pending count, snapshot construction and rule evaluation",
            "summary": {"matched_pauses_and_extensions": len(outcomes), "winning_seeds": [r["seed"] for r in outcomes if r["solved"]],
                        "timed_pairs": len(pairs), "median_full_ns": median(row["full"] for row in pairs),
                        "median_bounded_ns": median(row["bounded"] for row in pairs), "median_saved_ns": median(saved),
                        "bounded_faster_pairs": sum(delta > 0 for delta in saved)}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6601–6650 pause-rule replication")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.verification, args.output))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"original queue pause prefix verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
