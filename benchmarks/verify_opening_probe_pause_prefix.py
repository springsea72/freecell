"""Compare released opening probe snapshots with the previous observation path."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_extension_cli import _inputs as _routed_inputs
from benchmarks.verify_original_queue_progress_cli import _inputs as _progress_inputs
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import solve_tail_progress_initial
import opening_probe_search
import solver
from trace_io import moves_from_trace


ROUNDS = 4
ORDERS = (("previous", "bounded"), ("bounded", "previous"))


def _inputs(verification, target):
    window, new, _, recent_refs = _progress_inputs(verification, target)
    latest = json.loads(verification.read_bytes())
    calibration, raw = read_file_reference(verification, latest["inputs"]["calibration"])
    earlier_path, _ = read_file_reference(calibration, json.loads(raw)["inputs"]["second_holdout"])
    earlier_window, earlier, earlier_refs = _routed_inputs(earlier_path, target)
    cases = [(source, row) for source, row in earlier + new if row["route"] == "model_branch"]
    if earlier_window.resolve() != window.resolve() or len(cases) != 21:
        raise ValueError("expected 21 model branches under the frozen routing")
    return window, cases, {"routed_holdouts": earlier_refs, "progress_holdouts": recent_refs}


def _winning_inputs(verification, target, window):
    current, second, second_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    previous, first, first_refs = _linked_archive(current, second["inputs"]["previous_cli_holdout"], target,
                                                    summary_key=SUMMARY_KEY)
    cases = []
    for source, archive, seed in ((previous, first, 5764), (current, second, 5887)):
        checked, _ = read_file_reference(source, archive["inputs"]["window_verification"])
        row = next(row for row in archive["cases"] if row["seed"] == seed)
        primary = row["methods"][CANDIDATE]
        if checked.resolve() != window.resolve() or row["route"] != "model_branch" or not primary["solved"]:
            raise ValueError("expected a verified opening win on the same frozen routing")
        cases.append((source, {**row, "primary": primary}))
    return cases, {"first_winners": first_refs, "second_winners": second_refs}


def _run_probe(search, args, options, mode):
    events = []
    boundary = solver._node_limit_result
    start_search = opening_probe_search.solve_with_continuation
    resume_search = solver.SearchContinuation.resume

    def previous_start(*args, **kwargs):
        kwargs.pop("pause_frontier_limit", None)
        return start_search(*args, **kwargs)

    def previous_resume(queue, *args, **kwargs):
        kwargs.pop("pause_frontier_limit", None)
        kwargs.pop("on_pause", None)
        return resume_search(queue, *args, **kwargs)

    def record_boundary(*args, **kwargs):
        callback = kwargs["on_pause"]
        size = 0

        def observe(pause):
            nonlocal size
            size = len(pause.frontier)
            callback(pause)

        if callback is not None:
            kwargs["on_pause"] = observe
        started = perf_counter_ns()
        result = boundary(*args, **kwargs)
        duration = perf_counter_ns() - started
        events.append({"limit": result.generated_nodes + 1, "observed": callback is not None,
                       "frontier_entries": size, "wall_ns": duration})
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(solver, "_node_limit_result", record_boundary))
        if mode == "previous":
            stack.enter_context(patch.object(opening_probe_search, "solve_with_continuation", previous_start))
            stack.enter_context(patch.object(solver.SearchContinuation, "resume", previous_resume))
        started = perf_counter_ns()
        outcome = search(*args, **options)
        duration = perf_counter_ns() - started
    return outcome, events, duration


def _trial(source, row, routing, mode):
    observed = []
    search = opening_probe_search.search_opening_probes

    def timed_search(*args, **options):
        probe = _run_probe(search, args, options, mode)
        observed.append(probe)
        return probe[0]

    with patch.object(opening_probe_search, "search_opening_probes", timed_search):
        result = solve_tail_progress_initial(FreeCellGame(seed=row["seed"]), opening_search=routing.search_opening,
                                             tail_expansions=FUSION_TAIL_EXPANSIONS)
    _check_primary(result, row["route"], row["first_stage"], row["primary"])
    if result.result.solved:
        _, raw = read_file_reference(source, row["primary"]["trace"])
        if [result.opening_move, *result.result.moves] != moves_from_trace(json.loads(raw)):
            raise ValueError(f"seed {row['seed']}: opening probe changed the archived winning path")
    if len(observed) != 1:
        raise ValueError("the archived model branch did not run exactly one opening probe sequence")
    return observed[0]


def _compare(source, row, routing, order):
    trials = {mode: _trial(source, row, routing, mode) for mode in order}
    original, old_events, _ = trials["previous"]
    optimized, new_events, _ = trials["bounded"]
    if original != optimized or [e["limit"] for e in old_events] != [e["limit"] for e in new_events]:
        raise ValueError(f"seed {row['seed']}: different pending nodes, scores, promotion or final search")
    for old, new in zip(old_events, new_events, strict=True):
        if old["limit"] in (opening_probe_search.FIRST_PROBE_NODES, opening_probe_search.SECOND_PROBE_NODES):
            if not old["observed"] or not new["observed"] or new["frontier_entries"] != min(1, old["frontier_entries"]):
                raise ValueError("a scoring stage did not retain its exact heap head")
        elif not old["observed"] or new["observed"]:
            raise ValueError("the final extension should bypass its unused observer")
    return optimized, {"seed": row["seed"], "order": list(order),
                       "probe_wall_ns": {m: trials[m][2] for m in trials},
                       "pause_wall_ns": {m: sum(e["wall_ns"] for e in trials[m][1]) for m in trials},
                       "frontier_entries": {m: sum(e["frontier_entries"] for e in trials[m][1]) for m in trials},
                       "final_snapshots_eliminated": sum(o["observed"] and not n["observed"] for o, n in zip(old_events, new_events))}


def _summary(rounds):
    pairs = [row for group in rounds for row in group]
    summary = {"pairs": len(pairs)}
    for metric in ("probe_wall_ns", "pause_wall_ns", "frontier_entries"):
        samples = [row[metric] for row in pairs]
        summary[metric] = {"previous_median": median(x["previous"] for x in samples),
                           "bounded_median": median(x["bounded"] for x in samples),
                           "paired_saving_median": median(x["previous"] - x["bounded"] for x in samples),
                           "bounded_lower_pairs": sum(x["bounded"] < x["previous"] for x in samples)}
    summary["final_snapshots_eliminated"] = sum(row["final_snapshots_eliminated"] for row in pairs)
    return summary


def run(verification, winning_verification, target):
    window, cases, refs = _inputs(verification, target)
    winning_cases, winning_refs = _winning_inputs(winning_verification, target, window)
    routing = load_fusion_routing(window)
    routing._opening_models()
    source, row = cases[0]
    _compare(source, row, routing, ORDERS[0])
    rounds, outcomes = [], []
    for turn in range(ROUNDS):
        group = []
        for index, (source, row) in enumerate(cases):
            probe, sample = _compare(source, row, routing, ORDERS[(turn + index) % len(ORDERS)])
            group.append(sample)
            if turn == 0:
                outcomes.append({"seed": row["seed"], "scored_first": sum(a.value is not None for a in probe.first),
                                 "promoted": [a.position for a in probe.second],
                                 "scored_second": sum(a.value is not None for a in probe.second),
                                 "selected": probe.chosen, "phase": probe.phase, "budget": probe.limit, "expanded_nodes": probe.expanded,
                                 "solved": row["primary"]["solved"]})
        rounds.append(group)
        print(f"verified opening probe timing round {turn + 1}/{ROUNDS}", file=sys.stderr, flush=True)
    winning = []
    with TemporaryDirectory(dir=target.parent.parent) as folder:
        for source, row in winning_cases:
            probe, _ = _compare(source, row, routing, ORDERS[0])
            path, raw = read_file_reference(source, row["primary"]["trace"])
            output = Path(folder) / f"{row['seed']}.json"
            route, progress, result = _measure(row["seed"], CANDIDATE, window, output)
            if ((route, progress, result) != (row["route"], row["first_stage"],
                                               {key: value for key, value in row["primary"].items() if key != "trace"})
                    or output.read_bytes() != raw):
                raise ValueError("the terminal export differed from the verified opening win")
            winning.append({"seed": row["seed"], "selected": probe.chosen, "budget": probe.limit,
                            "promoted": [a.position for a in probe.second], "trace": _reference(path, raw, target),
                            "terminal_trace_replayed": True})
    return {"inputs": {**refs, **winning_refs}, "environment": {"platform": platform.platform(), "python": platform.python_version()},
            "scope": "probe search and scoring after the candidate shortlist, excluding archive validation",
            "cases": outcomes, "winning_regressions": winning, "rounds": rounds, "summary": _summary(rounds)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6601–6650 pause-rule replication")
    parser.add_argument("--winning-verification", required=True, type=Path, help="verified 5851–5900 terminal holdout")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.verification, args.winning_verification, args.output))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"opening probe prefix verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
