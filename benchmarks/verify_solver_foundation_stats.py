"""Check lightweight peak counts and measure their cost on archived first-stage failures."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns

from benchmarks.compare_initial_fallback_budget import _exact_trace, _result
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import FoundationStats, solve, solve_with_continuation


TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
ROUNDS = 4


def _load_sources(early, calibration, holdout, target):
    expected = (("early", early, "verified_peaks", 56), ("calibration", calibration, "verified_peak_counts", 28),
                ("holdout", holdout, "checked_first_stage_peaks", 20))
    peaks = {}
    sources = {}
    reports = {}
    for label, verification, field, count in expected:
        proof_data = verification.read_bytes()
        proof = json.loads(proof_data)
        source, data = _read_reference(verification, proof["report"])
        report = json.loads(data)
        entries = {row["seed"]: row["peak_foundation_cards"] for row in report["cases"] if "peak_foundation_cards" in row}
        if len(entries) != count or proof[field] != count or peaks.keys() & entries.keys() or not proof["byte_identical_reproduction"]:
            raise ValueError(f"archive does not match verified first-stage peaks: {label}")
        peaks.update(entries)
        reports[label] = (source, report)
        sources[label] = {"report": _reference(source, data, target), "verification": _reference(verification, proof_data, target)}
    early_path, early_report = reports["early"]
    seed_3692 = next(row for row in early_report["cases"] if row["seed"] == 3692)
    cal_path, cal_report = reports["calibration"]
    budget_path, budget_data = _read_reference(cal_path, cal_report["inputs"]["comparison"])
    budget = {row["seed"]: row for row in json.loads(budget_data)["cases"]}
    triggers = {3692: (early_path, seed_3692["comparison"]["continuation"]),
                **{seed: (budget_path, budget[seed]["methods"]["continuation"]["outcome"]) for seed in (3776, 3836)}}
    if {seed for seed, peak in peaks.items() if peak >= 30} != triggers.keys():
        raise ValueError("archived triggered deals differ from the verification design")
    return peaks, triggers, sources


def _observed(board, budget):
    peak = None

    def record(_node, position, _depth, _moves):
        nonlocal peak
        cards = position.home_card_count()
        if peak is None or cards > peak:
            peak = cards

    result = solve(board, budget, INITIAL_DEPTH, {"on_expand_state": record}, collapse_symmetries=True)
    return result, peak


def _verify_deal(seed, archived_peak, trigger, output_dir):
    board = FreeCellGame(seed=seed)
    first, continuation = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    stats = FoundationStats()
    measured, measured_queue = solve_with_continuation(
        board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
    )
    standalone = FoundationStats()
    direct = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=standalone)
    observed_first, observed_peak = _observed(board, FIRST_STAGE_NODES)
    if (first != measured or first != direct or first != observed_first or first.solved
            or continuation is None or measured_queue is None
            or stats.peak_cards != archived_peak or standalone.peak_cards != archived_peak or observed_peak != archived_peak):
        raise ValueError("first-stage result or peak differs from the archive")
    final = continuation.resume(TOTAL_NODES)
    measured_final = measured_queue.resume(TOTAL_NODES)
    observed_final, observed_final_peak = _observed(board, TOTAL_NODES)
    if final != measured_final or final != observed_final or stats.peak_cards != observed_final_peak:
        raise ValueError("continuation result or peak differs from the exact full search")
    row = {"seed": seed, "first_stage_peak": archived_peak, "continued_peak": stats.peak_cards,
           "first_stage_expanded_nodes": first.expanded_nodes, "continued_expanded_nodes": final.expanded_nodes,
           "continued_solved": final.solved}
    if trigger is not None:
        source, archived = trigger
        _check_result(final, archived)
        storage = output_dir / "traces" / f"seed_{seed:06d}" / "continuation.json"
        outcome = _result(final, storage, output_dir, seed, TOTAL_NODES)
        _exact_trace(source, archived, output_dir, outcome)
        row["triggered_continuation"] = outcome
    return row, first


def _time_cases(cases):
    rounds = []
    for round_index in range(ROUNDS):
        timings = []
        for index, (seed, peak, expected) in enumerate(cases):
            arms = ("plain", "peak") if (round_index + index) % 2 == 0 else ("peak", "plain")
            pair = {"seed": seed, "first": arms[0]}
            for arm in arms:
                board = FreeCellGame(seed=seed)
                stats = FoundationStats() if arm == "peak" else None
                cpu = process_time_ns()
                wall = perf_counter_ns()
                result, queue = solve_with_continuation(
                    board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                )
                wall_elapsed = perf_counter_ns() - wall
                cpu_elapsed = process_time_ns() - cpu
                if result != expected or queue is None or (stats is not None and stats.peak_cards != peak):
                    raise ValueError(f"timed result differs for seed {seed}, {arm}")
                pair[arm] = {"cpu_ns": cpu_elapsed, "wall_ns": wall_elapsed}
                del queue
            timings.append(pair)
        rounds.append(timings)
        print(f"timed round {round_index + 1}/{ROUNDS}", file=sys.stderr, flush=True)
    totals = [{arm: {metric: sum(pair[arm][metric] for pair in round_) for metric in ("cpu_ns", "wall_ns")}
               for arm in ("plain", "peak")} for round_ in rounds]
    summaries = {metric: {"plain_median_round_ns": median(r["plain"][metric] for r in totals),
                          "peak_median_round_ns": median(r["peak"][metric] for r in totals),
                          "paired_median_delta_ns": median(r["peak"][metric] - r["plain"][metric] for r in totals)}
                 for metric in ("cpu_ns", "wall_ns")}
    return {"rounds": rounds, "round_totals": totals, "summary": summaries}


def run(early, calibration, holdout, output_dir):
    peaks, triggers, sources = _load_sources(early, calibration, holdout, output_dir / "comparison.json")
    output_dir.mkdir(parents=True, exist_ok=False)
    rows, timings = [], []
    for index, (seed, peak) in enumerate(sorted(peaks.items()), 1):
        try:
            row, first = _verify_deal(seed, peak, triggers.get(seed), output_dir)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        rows.append(row)
        timings.append((seed, peak, first))
        if index % 26 == 0:
            print(f"verified {index}/{len(peaks)} deals", file=sys.stderr, flush=True)
    return {"inputs": sources, "first_stage_nodes": FIRST_STAGE_NODES, "continuation_nodes": TOTAL_NODES,
            "cases": rows, "timing": _time_cases(timings)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early-verification", type=Path, required=True)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--holdout-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.early_verification, args.calibration_verification, args.holdout_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, StopIteration) as exc:
        print(f"foundation stats verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
