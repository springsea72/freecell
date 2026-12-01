"""Calibrate a shorter default continuation before trying the alternate order."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_opening_retry_holdout import SETTINGS as FIRST_SETTINGS, _summary as _first_summary
from benchmarks.compare_fusion_queue_retry_holdout import (
    ALTERNATE, DEFAULT, DEALS, EXTENDED, PREVIOUS_DEALS, SETTINGS as SECOND_SETTINGS, _summarize as _second_summary,
)
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.measure_winning_node_limits import _first_winning_limit
from benchmarks.time_initial_branch_search import _check_result
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import INITIAL_DEPTH
from solver import (
    BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, INTERACTIVE_EXTENDED_MAX_NODES,
    INTERACTIVE_RETRY_MAX_NODES, solve, solve_with_continuation,
)
from trace_io import move_to_dict


BASE = INTERACTIVE_RETRY_MAX_NODES
END = INTERACTIVE_EXTENDED_MAX_NODES
CUTS = (BASE, 10250, 10500, 11000, 11500, END)
SETTINGS = {"default_start": BASE, "default_cuts": list(CUTS), "default_end": END, "alternate_limit": BASE,
            "depth": INITIAL_DEPTH, "collapse_symmetries": True, "alternate_priority": BURIED_FIRST_SEARCH_PRIORITY,
            "selection_order": ["wins_descending", "additional_expanded_nodes_ascending", "cut_ascending"]}


def _load_cases(verification, target):
    source, second, second_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    first_path, first, first_refs = _linked_archive(source, second["inputs"]["retry_comparison"], target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    if (second["settings"] != SECOND_SETTINGS or first["settings"] != FIRST_SETTINGS
            or second["deals"] != DEALS or [row["seed"] for row in second["cases"]] != DEALS
            or first["deals"] != PREVIOUS_DEALS or [row["seed"] for row in first["cases"]] != PREVIOUS_DEALS
            or second["summary"] != _second_summary(second["cases"]) or first["summary"] != _first_summary(first["cases"])):
        raise ValueError("the verified retry cohorts have different settings, deals or summaries")
    first_rows = [row for row in first["cases"] if row["retries"] and not row["retries"]["default_restart"]["outcome"]["solved"]]
    second_rows = [row for row in second["cases"] if DEFAULT in row["retries"] and not row["retries"][DEFAULT]["outcome"]["solved"]]
    if (len(first_rows) != 8 or len(second_rows) != 8 or proof["default_10000_matches"] != len(second["summary"]["retained_queue_seeds"])
            or proof["extended_12500_matches"] != len(second_rows) or proof["alternate_10000_searches_verified"] != len(second_rows)
            or [row["seed"] for row in second_rows] != second["summary"]["remaining_after_default_10000"]):
        raise ValueError("the cohorts do not match the verified misses at 10,000 nodes")
    return (first_path, first_rows, "default_restart"), (source, second_rows, DEFAULT), {"calibration": first_refs, "review": second_refs}


def _outcome(result):
    return {**asdict(result), "moves": [move_to_dict(move) for move in result.moves]}


def _search(board, cap, priority=DEFAULT_SEARCH_PRIORITY):
    return solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True, search_priority=priority)


def _winning_limit(board, final, start, cap, priority, seed, output):
    limit, below, winner = _first_winning_limit(board, INITIAL_DEPTH, start, cap, None, search_priority=priority)
    if (winner != final or winner.generated_nodes + 1 != limit or below.solved
            or _search(board, limit - 1, priority) != below or _search(board, limit, priority) != winner
            or _search(board, limit + 1, priority) != winner):
        raise ValueError("independent searches did not confirm the minimum winning limit")
    trace = output / "traces" / f"seed_{seed:06d}" / f"{priority}_minimum.json"
    return {"nodes": limit, "unsolved_limits_scanned": limit - start, "below_limit": _outcome(below),
            "outcome": _result(winner, trace, output, seed, limit, INITIAL_DEPTH, priority=priority)}


def _check_archived(source, row, name, result, measured, output):
    arm = row["retries"][name]["outcome"]
    _check_result(result, arm)
    if result.solved:
        _, data = read_file_reference(source, arm["trace"])
        if (output / measured["trace"]["path"]).read_bytes() != data:
            raise ValueError("the archived retry trace has different bytes")


def _measure(source, row, default_key, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    start, queue = solve_with_continuation(board, BASE, INITIAL_DEPTH, collapse_symmetries=True)
    _check_result(start, row["retries"][default_key]["outcome"])
    if queue is None or start.solved or start.generated_nodes + 1 != BASE:
        raise ValueError("expected a retained default queue at 10,000 nodes")
    result = start
    profile = {BASE: _outcome(start)}
    for cap in CUTS[1:]:
        if result.reason == "max_nodes_exceeded":
            result = queue.resume(cap)
        profile[cap] = _outcome(result)
    if result != _search(board, END):
        raise ValueError("the segmented default queue differs from a fresh extended search")
    other = _search(board, BASE, BURIED_FIRST_SEARCH_PRIORITY)
    storage = output / "traces" / f"seed_{seed:06d}"
    full = _result(result, storage / f"default_{END}.json", output, seed, END, INITIAL_DEPTH)
    alternate = _result(other, storage / f"buried_first_{BASE}.json", output, seed, BASE, INITIAL_DEPTH,
                        priority=BURIED_FIRST_SEARCH_PRIORITY)
    if default_key == DEFAULT:
        _check_archived(source, row, EXTENDED, result, full, output)
        _check_archived(source, row, ALTERNATE, other, alternate, output)
    minimum = {}
    if result.solved:
        minimum[DEFAULT_SEARCH_PRIORITY] = _winning_limit(board, result, BASE, END, DEFAULT_SEARCH_PRIORITY, seed, output)
    if other.solved:
        minimum[BURIED_FIRST_SEARCH_PRIORITY] = _winning_limit(board, other, 1, BASE, BURIED_FIRST_SEARCH_PRIORITY, seed, output)
    return {"seed": seed, "default_profile": profile, "default_extended": full, "alternate": alternate, "winning_limits": minimum}


def _order(row, cut):
    profile = row["default_profile"]
    previous = profile[BASE]["expanded_nodes"]
    first = profile[cut]
    extra = first["expanded_nodes"] - previous
    stages = [f"default_{cut}"] if cut != BASE else []
    if first["solved"]:
        return {"stages": stages, "solved": True, "additional_expanded_nodes": extra}
    alternate = row["alternate"]
    stages.append(ALTERNATE)
    extra += alternate["expanded_nodes"]
    if alternate["solved"]:
        return {"stages": stages, "solved": True, "additional_expanded_nodes": extra}
    last = row["default_extended"]
    if cut != END and first["reason"] == "max_nodes_exceeded":
        stages.append(EXTENDED)
        extra += last["expanded_nodes"] - first["expanded_nodes"]
    return {"stages": stages, "solved": last["solved"], "additional_expanded_nodes": extra}


def _summary(rows):
    schedules = {}
    for cut in CUTS:
        decisions = [(row["seed"], _order(row, cut)) for row in rows]
        winners = [seed for seed, result in decisions if result["solved"]]
        schedules[cut] = {"wins": len(winners), "solved_seeds": winners,
                          "additional_expanded_nodes": sum(result["additional_expanded_nodes"] for _, result in decisions),
                          "per_deal": dict(decisions)}
    return {"deals": [row["seed"] for row in rows], "schedules": schedules}


def _measure_cohort(source, cases, default_key, output):
    rows = []
    for case in cases:
        try:
            rows.append(_measure(source, case, default_key, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    return {**_summary(rows), "cases": rows}


def run(verification, output):
    first, second, refs = _load_cases(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    calibration = _measure_cohort(*first, output)
    scores = calibration["schedules"]
    selected = min(CUTS, key=lambda cut: (-scores[cut]["wins"], scores[cut]["additional_expanded_nodes"], cut))
    print(f"selected a default cut of {selected:,} nodes on {len(calibration['deals'])} calibration deals", file=sys.stderr, flush=True)
    review = _measure_cohort(*second, output)
    print(f"checked review options on {len(review['deals'])} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "selected_cut": selected, "calibration": calibration, "review": review}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5151–5200 queue retry holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"fusion queue retry order calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
