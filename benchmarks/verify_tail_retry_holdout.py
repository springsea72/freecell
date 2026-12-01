"""Evaluate the frozen dual-order retry schedule on independently held-out deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_foundation_routing_holdout import _record
from benchmarks.compare_heuristic_stage_budgets import _isolation
from benchmarks.compare_tail_progress_routing import ROUTED, _settings
from benchmarks.compare_tail_retry_allocations import PAIRED, SINGLE, TOTAL_NODES, _measure_trial, _run_schedule
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, solve_tail_progress_initial


DEALS = list(range(4151, 4201))
FROZEN = "buried-first-2500_then_default-7500"
SCHEDULES = {**SINGLE, FROZEN: PAIRED[FROZEN]}


def _load_design(calibration_verification, isolation_path, target):
    proof_bytes = calibration_verification.read_bytes()
    calibration_path, calibration, refs = _verified_report(calibration_verification, target)
    proof = json.loads(proof_bytes)
    expected = {name: [{"priority": priority, "budget": limit} for priority, limit in plan]
                for name, plan in SCHEDULES.items()}
    if (_reference(calibration_verification, proof_bytes, target) != refs["verification"]
            or proof["best_observed_split"] != FROZEN or proof["deals_verified"] != 32
            or calibration["settings"]["retry_nodes"] != TOTAL_NODES
            or any(calibration["settings"]["schedules"][name] != plan for name, plan in expected.items())):
        raise ValueError("holdout schedules do not match the verified historical comparison")

    cohort_path, cohort_data = read_file_reference(calibration_path, calibration["sources"]["cohort"])
    cohort = json.loads(cohort_data)
    _, earlier_data = read_file_reference(cohort_path, cohort["isolation"]["previous_comparison"]["report"])
    earlier = json.loads(earlier_data)
    if (cohort["deals"] != list(range(4051, 4151)) or earlier["deals"] != list(range(3851, 4051))
            or cohort["settings"] != _settings()):
        raise ValueError("holdout history does not match the two verified cohorts")
    limits_path, _ = read_file_reference(cohort_path, cohort["isolation"]["previous_node_limits"]["verification"])
    isolation = _isolation(limits_path, target, deals=DEALS, extra_previous_deals=[*earlier["deals"], *cohort["deals"]])

    scan_bytes = isolation_path.read_bytes()
    scan = json.loads(scan_bytes)
    if (scan["cohort"] != DEALS or scan["frozen_schedule"] != FROZEN
            or scan["calibration_verification_sha256"] != refs["verification"]["sha256"]
            or scan["formal_isolation_groups"] != isolation["groups"]
            or scan["archive_scan_before_search"]["matching_seed_fields_or_ranges"]):
        raise ValueError("holdout isolation evidence does not match the frozen comparison")
    return {"calibration": refs, "isolation": isolation, "prior_cohort": _reference(cohort_path, cohort_data, target),
            "archive_scan": _reference(isolation_path, scan_bytes, target)}, expected


def _measure(seed, output):
    board = FreeCellGame(seed=seed)
    routed = solve_tail_progress_initial(board)
    opening = routed.opening_move
    budget = {"first_stage": FIRST_STAGE_NODES, "continuation": FIRST_STAGE_NODES + FALLBACK_NODES,
              "heuristic_branch": FALLBACK_NODES}[routed.route]
    base = _record(seed, ROUTED, routed.route, routed.result, output, budget, opening=opening,
                   earlier_expanded=routed.first.expanded_nodes if opening is not None else 0)
    trials, schedules = {}, {}
    if not routed.result.solved:
        for name, plan in SCHEDULES.items():
            for priority, limit in plan:
                entries = trials.setdefault(priority, {})
                if str(limit) not in entries:
                    entries[str(limit)] = _measure_trial(seed, priority, limit, output)
                if entries[str(limit)]["solved"]:
                    break
            schedules[name] = _run_schedule(trials, plan)
    return {"seed": seed, "tail_progress": base, "first_stage_expanded_nodes": routed.first.expanded_nodes,
            "first_stage_peak": routed.peak_foundation_cards, "first_peak_expansion": routed.first_peak_expansion,
            "trials": trials, "retry_schedules": schedules}


def _summarize(rows):
    starting_wins = [row["seed"] for row in rows if row["tail_progress"]["outcome"]["solved"]]
    starting_expanded = sum(row["tail_progress"]["total_expanded_nodes"] for row in rows)
    misses = [row for row in rows if row["retry_schedules"]]
    result = {}
    for name in SCHEDULES:
        arms = [(row["seed"], row["retry_schedules"][name]) for row in misses]
        wins = [seed for seed, arm in arms if arm["solved"]]
        expanded = sum(arm["expanded_nodes"] for _, arm in arms)
        result[name] = {"retry_solved_seeds": wins, "total_solved_deals": len(starting_wins) + len(wins),
                        "first_stage_wins": [seed for seed, arm in arms if arm["winning_stage"] == 1],
                        "second_stage_wins": [seed for seed, arm in arms if arm["winning_stage"] == 2],
                        "retry_searches": sum(arm["executed_stages"] for _, arm in arms),
                        "retry_expanded_nodes": expanded, "total_expanded_nodes": starting_expanded + expanded}
    candidate = set(result[FROZEN]["retry_solved_seeds"])
    paired = {}
    for name in SINGLE:
        before = set(result[name]["retry_solved_seeds"])
        paired[name] = {"candidate_only": sorted(candidate - before), "baseline_only": sorted(before - candidate),
                        "retry_expanded_delta": result[FROZEN]["retry_expanded_nodes"] - result[name]["retry_expanded_nodes"]}
    return {"tail_solved_seeds": starting_wins, "tail_expanded_nodes": starting_expanded,
            "tail_missed_seeds": [row["seed"] for row in misses], "retry_schedules": result, "frozen_vs_single": paired}


def run(calibration_verification, isolation_path, output):
    sources, schedules = _load_design(calibration_verification, isolation_path, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"verified {len(rows)}/{len(DEALS)} independent retry deals", file=sys.stderr, flush=True)
    return {"deals": DEALS, "sources": sources, "settings": {"tail_progress": _settings(), "retry_nodes": TOTAL_NODES,
            "retry_schedules": schedules, "frozen_schedule": FROZEN, "stop_after_win": True},
            "cases": rows, "summary": _summarize(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--isolation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.calibration_verification, args.isolation, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"independent retry holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
