"""Compare equal retry allowances on archived deals missed by tail routing."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from artifact_integrity import file_fingerprint, read_file_reference
from benchmarks.compare_tail_progress_routing import DEALS, REPLICATION_DEALS, ROUTED, _settings
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from replay import reproduce_search
from solver import (
    BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, INTERACTIVE_RETRY_MAX_NODES, INTERACTIVE_SOLVE_MAX_DEPTH, solve,
)
from trace_io import load_trace, move_from_dict, move_to_dict, save_trace, verify_trace


PRIORITIES = (DEFAULT_SEARCH_PRIORITY, BURIED_FIRST_SEARCH_PRIORITY)
TOTAL_NODES = INTERACTIVE_RETRY_MAX_NODES
DEPTH = INTERACTIVE_SOLVE_MAX_DEPTH
SPLITS = ((2500, 7500), (5000, 5000), (7500, 2500))
SINGLE = {f"{priority}-{TOTAL_NODES}": ((priority, TOTAL_NODES),) for priority in PRIORITIES}
PAIRED = {f"{first}-{left}_then_{second}-{right}": ((first, left), (second, right))
          for first, second in (PRIORITIES, PRIORITIES[::-1]) for left, right in SPLITS}
SCHEDULES = {**SINGLE, **PAIRED}
TRIALS = sorted({stage for schedule in SCHEDULES.values() for stage in schedule})


def _load_cases(terminal_path, target):
    terminal_bytes = terminal_path.read_bytes()
    terminal = json.loads(terminal_bytes)
    desktop_path, desktop_bytes = read_file_reference(terminal_path, terminal["source"])
    desktop = json.loads(desktop_bytes)
    cohort_path, cohort_bytes = read_file_reference(desktop_path, desktop["source"])
    cohort = json.loads(cohort_bytes)
    deals = DEALS + REPLICATION_DEALS
    expected = [case["seed"] for case in cohort["cases"] if not case["methods"][ROUTED]["outcome"]["solved"]]
    desktop_rows = [case for case in desktop["cases"] if not case["routed_solved"]]
    terminal_rows = terminal["cases"]
    if (cohort["deals"] != deals or [case["seed"] for case in cohort["cases"]] != deals
            or cohort["settings"] != _settings() or len(expected) != 32
            or [case["seed"] for case in desktop_rows] != expected or [case["seed"] for case in terminal_rows] != expected):
        raise ValueError("expected the verified 32 misses in the archived 100-deal cohort")
    sources = {"terminal": _reference(terminal_path, terminal_bytes, target),
               "desktop": _reference(desktop_path, desktop_bytes, target),
               "cohort": _reference(cohort_path, cohort_bytes, target)}
    return zip(desktop_rows, terminal_rows, strict=True), sources


def _measure_trial(seed, priority, budget, output):
    board = FreeCellGame(seed=seed)
    result = solve(board, budget, DEPTH, collapse_symmetries=True, search_priority=priority)
    if not 0 < result.generated_nodes + 1 <= budget:
        raise ValueError("search exceeded its allocated nodes")
    outcome = {**asdict(result), "moves": [move_to_dict(move) for move in result.moves]}
    if result.solved:
        path = output / "traces" / f"seed_{seed:06d}" / f"{priority}-{budget}.json"
        save_trace(path, seed, budget, DEPTH, result, collapse_symmetries=True, search_priority=priority)
        trace = load_trace(path)
        if not verify_trace(trace) or reproduce_search(trace) != result:
            raise ValueError("winning trace did not replay and reproduce exactly")
        size, digest = file_fingerprint(path)
        outcome["trace"] = {"path": path.relative_to(output).as_posix(), "size_bytes": size, "sha256": digest}
    return outcome


def _run_schedule(trials, schedule):
    executed = []
    for priority, budget in schedule:
        outcome = trials[priority][str(budget)]
        executed.append({"priority": priority, "budget": budget, "outcome": outcome})
        if outcome["solved"]:
            break
    last = executed[-1]["outcome"]
    return {"solved": last["solved"], "executed_stages": len(executed),
            "winning_stage": len(executed) if last["solved"] else None,
            "allocated_nodes": sum(stage["budget"] for stage in executed),
            "admitted_nodes": sum(stage["outcome"]["generated_nodes"] + 1 for stage in executed),
            "expanded_nodes": sum(stage["outcome"]["expanded_nodes"] for stage in executed)}


def _check_existing_retry(seed, priority, outcome, desktop, terminal):
    if (desktop["max_nodes"] != TOTAL_NODES or desktop["solved"] != outcome["solved"]
            or terminal["solved"] != outcome["solved"] or desktop["expanded_nodes"] != outcome["expanded_nodes"]
            or not desktop["started_from_initial_deal"]):
        raise ValueError("10,000-node retry differs from the desktop or terminal record")
    if outcome["solved"]:
        board = FreeCellGame(seed=seed)
        opening = move_from_dict(outcome["moves"][0])
        if (desktop["trace_sha256"] != outcome["trace"]["sha256"]
                or desktop["path_length"] != len(outcome["moves"])
                or terminal["hint_action_index"] != board.generate_legal_moves().index(opening)):
            raise ValueError(f"{priority} winning retry differs from the desktop trace or terminal hint")


def _measure(desktop, terminal, output):
    seed = desktop["seed"]
    trials = {priority: {} for priority in PRIORITIES}
    for priority, budget in TRIALS:
        trials[priority][str(budget)] = _measure_trial(seed, priority, budget, output)
    expected_desktop = {attempt["priority"]: attempt for attempt in desktop["retries"]}
    expected_terminal = {attempt["priority"]: attempt for attempt in terminal["retry_attempts"]}
    if set(expected_desktop) != set(PRIORITIES) or set(expected_terminal) != set(PRIORITIES):
        raise ValueError("the archived retry orders do not match the experiment")
    for priority in PRIORITIES:
        _check_existing_retry(seed, priority, trials[priority][str(TOTAL_NODES)],
                              expected_desktop[priority], expected_terminal[priority])
    return {"seed": seed, "trials": trials,
            "schedules": {name: _run_schedule(trials, schedule) for name, schedule in SCHEDULES.items()}}


def _summarize(cases):
    baseline_wins = {name: {row["seed"] for row in cases if row["schedules"][name]["solved"]} for name in SINGLE}
    summaries = {}
    for name in SCHEDULES:
        results = [(row["seed"], row["schedules"][name]) for row in cases]
        wins = {seed for seed, result in results if result["solved"]}
        summaries[name] = {
            "solved_seeds": sorted(wins),
            "first_stage_wins": [seed for seed, result in results if result["winning_stage"] == 1],
            "second_stage_wins": [seed for seed, result in results if result["winning_stage"] == 2],
            "executed_searches": sum(result["executed_stages"] for _, result in results),
            "expanded_nodes": sum(result["expanded_nodes"] for _, result in results),
            "admitted_nodes": sum(result["admitted_nodes"] for _, result in results),
            "paired_vs_single": {baseline: {"gained_seeds": sorted(wins - before), "lost_seeds": sorted(before - wins)}
                                 for baseline, before in baseline_wins.items()},
        }
    return summaries


def run(terminal_path, output):
    if any(sum(budget for _, budget in schedule) != TOTAL_NODES for schedule in SCHEDULES.values()):
        raise ValueError("all planned schedules must use the same total allowance")
    cases, sources = _load_cases(terminal_path, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for desktop, terminal in cases:
        try:
            rows.append(_measure(desktop, terminal, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {desktop['seed']}: {exc}") from exc
        if len(rows) % 8 == 0:
            print(f"verified {len(rows)}/32 retry deals", file=sys.stderr, flush=True)
    return {"sources": sources, "settings": {"retry_nodes": TOTAL_NODES, "max_depth": DEPTH,
            "collapse_symmetries": True, "restart_from_initial_deal": True, "stop_after_win": True,
            "schedules": {name: [{"priority": priority, "budget": budget} for priority, budget in plan]
                          for name, plan in SCHEDULES.items()}},
            "cases": rows, "summary": _summarize(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.terminal_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"equal retry allocation comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
