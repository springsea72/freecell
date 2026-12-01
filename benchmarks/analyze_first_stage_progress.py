"""Describe the first-stage foundation progress of 56 archived fallback deals."""

import argparse
from pathlib import Path
from statistics import median
import sys

from benchmarks.compare_continuation_branch_budgets import BASE_SETTINGS, TOTAL_NODES
from benchmarks.compare_initial_fallback_budget import _observed
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, FOUNDATION_CONTINUATION_THRESHOLD, INITIAL_DEPTH,
    heuristic_successors, second_successor,
)
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


DEALS = list(range(3851, 4051))
TAIL_EXPANSIONS = 250
GROUPS = {(True, False): "direct_only", (False, True): "heuristic_only",
          (True, True): "both", (False, False): "neither"}


def _load_cases(verification, target):
    _, archive, reference = _verified_report(verification, target)
    cases = [row for row in archive["cases"] if not row["first_stage_solved"]]
    if (archive["deals"] != DEALS or [row["seed"] for row in archive["cases"]] != DEALS
            or len(cases) != 56 or archive["summary"]["first_stage_solved"] != 144
            or any(archive["settings"][key] != value for key, value in BASE_SETTINGS.items())):
        raise ValueError("expected the verified 200-deal comparison with 56 first-stage misses")
    return cases, reference


def _progress(positions):
    counts = [sum(len(pile) for pile in state[2]) for state in positions]
    peak = max(counts)
    reached = counts.index(peak) + 1
    boundary = max(0, len(counts) - TAIL_EXPANSIONS)
    before_tail = max(counts[:boundary], default=0)
    milestones = []
    best = -1
    for index, cards in enumerate(counts, 1):
        if cards > best:
            milestones.append({"expansion": index, "foundation_cards": cards})
            best = cards
    return {"peak_foundation_cards": peak, "first_peak_expansion": reached,
            "expansions_after_first_peak": len(counts) - reached, "tail_expansions": len(counts) - boundary,
            "peak_before_tail": before_tail, "tail_peak_gain": peak - before_tail, "peak_milestones": milestones}


def _measure(case):
    board = FreeCellGame(seed=case["seed"])
    observed, positions = _observed(board, FIRST_STAGE_NODES)
    if observed.solved or not positions or observed.expanded_nodes != case["first_stage_expanded_nodes"]:
        raise ValueError("observed first stage does not match the archived first-stage miss")
    progress = _progress(positions)
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats)
    if first != observed or queue is None or stats.peak_cards != progress["peak_foundation_cards"]:
        raise ValueError("observer and resumable first stages produced different results")

    direct = queue.resume(TOTAL_NODES)
    _check_result(direct, case["methods"]["direct"]["outcome"])
    selected = second_successor(heuristic_successors(board))
    if selected is None:
        raise ValueError("the verified heuristic branch is missing")
    move, child = selected
    archived = case["methods"]["heuristic_staged"]
    if archived["route"] != "heuristic_branch" or move_to_dict(move) != archived["opening_move"]:
        raise ValueError("heuristic first move differs from the verified comparison")
    branch = solve(child, FALLBACK_NODES, INITIAL_DEPTH - 1, collapse_symmetries=True)
    _check_result(branch, archived["outcome"])
    if archived["total_expanded_nodes"] != first.expanded_nodes + branch.expanded_nodes:
        raise ValueError("heuristic stage expansion count differs from the verified comparison")
    return {"seed": case["seed"], "first_stage_expanded_nodes": first.expanded_nodes,
            "group": GROUPS[direct.solved, branch.solved], "direct_solved": direct.solved,
            "heuristic_solved": branch.solved, **progress}


def _range(rows, key):
    values = [row[key] for row in rows]
    return None if not values else {"min": min(values), "median": median(values), "max": max(values)}


def _summarize(rows):
    groups = {}
    for name in GROUPS.values():
        members = [row for row in rows if row["group"] == name]
        groups[name] = {"seeds": [row["seed"] for row in members],
                        "positive_tail_seeds": [row["seed"] for row in members if row["tail_peak_gain"] > 0],
                        "frozen_threshold_triggered_seeds": [row["seed"] for row in members
                                                             if row["peak_foundation_cards"] >= FOUNDATION_CONTINUATION_THRESHOLD]}
        for key in ("peak_foundation_cards", "first_peak_expansion", "expansions_after_first_peak", "tail_peak_gain"):
            groups[name][key] = _range(members, key)
    total_expansions = sum(row["first_stage_expanded_nodes"] for row in rows)
    return {"observed_first_stage_misses": len(rows), "total_expansions_observed": total_expansions, "groups": groups}


def run(verification, output):
    target = output / "analysis.json"
    cases, reference = _load_cases(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(case))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    return {"source": reference, "settings": {**BASE_SETTINGS, "tail_expansions": TAIL_EXPANSIONS,
            "frozen_foundation_threshold": FOUNDATION_CONTINUATION_THRESHOLD},
            "deals": [row["seed"] for row in rows], "cases": rows, "summary": _summarize(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "analysis.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"first-stage progress analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
