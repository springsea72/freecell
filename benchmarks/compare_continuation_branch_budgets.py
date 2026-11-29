"""Compare two fixed splits of the 1,250-node fallback budget on archived deals."""

import argparse
from pathlib import Path
import sys

from benchmarks.compare_foundation_routing_holdout import METHODS as BASELINES, TOTAL_NODES, _record, _summarize
from benchmarks.compare_foundation_routing_pooled import _rebase_traces, _same_references
from benchmarks.compare_foundation_routing_value import CONTROL
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, heuristic_successors, second_successor,
)
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


SCHEDULES = {"continue_250_branch_1000": (250, 1000), "continue_500_branch_750": (500, 750)}
METHODS = (*BASELINES, *SCHEDULES)
COHORTS = tuple(list(range(start, start + 50)) for start in (3851, 3901, 3951))
BASE_SETTINGS = {"total_nodes": TOTAL_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
                 "fallback_nodes": FALLBACK_NODES, "max_depth": INITIAL_DEPTH,
                 "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}


def _load_inputs(pooled_verification, ranks_verification, target):
    pooled_path, pooled, pooled_ref = _verified_report(pooled_verification, target)
    ranks_path, ranks, ranks_ref = _verified_report(ranks_verification, target)
    first_deals = COHORTS[0] + COHORTS[1]
    if (pooled["deals"] != first_deals or ranks["deals"] != COHORTS[2]
            or [row["seed"] for row in pooled["cases"]] != first_deals
            or [row["seed"] for row in ranks["cases"]] != COHORTS[2]
            or not _same_references(ranks["inputs"]["pooled"], pooled_ref)
            or pooled["rule"] != ranks["rule"]
            or pooled["checkpoint"]["sha256"] != ranks["checkpoints"][CONTROL]["sha256"]
            or ranks["settings"]["model_selectors"][f"{CONTROL}_rank_2"] != {"model": CONTROL, "rank": 2}
            or any(report["settings"][key] != value for report in (pooled, ranks) for key, value in BASE_SETTINGS.items())):
        raise ValueError("the comparison sources differ from the verified deals or fixed search settings")

    for row in ranks["cases"]:
        arms = row["methods"]
        row["methods"] = {"direct": arms["direct"], "heuristic_staged": arms["heuristic_staged"],
                          "foundation_routed": arms[f"{CONTROL}_rank_2"]}
    _rebase_traces(pooled["cases"], pooled_path, target)
    _rebase_traces(ranks["cases"], ranks_path, target)
    rows = pooled["cases"] + ranks["cases"]
    if sum(not row["first_stage_solved"] for row in rows) != 41:
        raise ValueError("expected 41 first-stage misses in the original 150 deals")
    return rows, {"pooled": pooled_ref, "ranks": ranks_ref}


def _measure(row, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    selected = second_successor(heuristic_successors(board))
    if selected is None:
        raise ValueError("the original deal lacks a second distinct heuristic successor")
    move, child = selected
    archived = row["methods"]["heuristic_staged"]
    if archived["route"] != "heuristic_branch" or move_to_dict(move) != archived["opening_move"]:
        raise ValueError("the heuristic branch differs from the verified comparison")

    arms = {}
    for name, (continuation_nodes, branch_nodes) in SCHEDULES.items():
        stats = FoundationStats()
        first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH,
                                               collapse_symmetries=True, foundation_stats=stats)
        if (first.solved or queue is None or first.expanded_nodes != row["first_stage_expanded_nodes"]
                or stats.peak_cards != row["peak_foundation_cards"]):
            raise ValueError("the original first stage did not reproduce")
        limit = FIRST_STAGE_NODES + continuation_nodes
        continued = queue.resume(limit)
        del queue
        if continued.solved:
            arm = _record(seed, name, "continuation", continued, output, limit)
        else:
            branch = solve(child, branch_nodes, INITIAL_DEPTH - 1, collapse_symmetries=True)
            arm = _record(seed, name, "heuristic_branch", branch, output, branch_nodes,
                          opening=move, earlier_expanded=continued.expanded_nodes)
        arm["continuation"] = {"limit": limit, "reason": continued.reason, "solved": continued.solved,
                               "additional_expanded_nodes": continued.expanded_nodes - first.expanded_nodes}
        arms[name] = arm
    return arms


def _summarize_schedules(rows):
    result = _summarize(rows, method_names=METHODS)
    result["stages"] = {}
    failures = [row for row in rows if not row["first_stage_solved"]]
    for name in SCHEDULES:
        arms = [(row["seed"], row["methods"][name]) for row in failures]
        result["stages"][name] = {
            "continuation_wins": [seed for seed, arm in arms if arm["route"] == "continuation"],
            "branch_wins": [seed for seed, arm in arms if arm["route"] == "heuristic_branch" and arm["outcome"]["solved"]],
            "branch_attempts": sum(arm["route"] == "heuristic_branch" for _, arm in arms),
            "continuation_expanded_nodes": sum(arm["continuation"]["additional_expanded_nodes"] for _, arm in arms),
        }
    return result


def run(pooled_verification, ranks_verification, output):
    if any(sum(split) != FALLBACK_NODES for split in SCHEDULES.values()):
        raise ValueError("schedules must have the same 1,250-node fallback budget")
    rows, sources = _load_inputs(pooled_verification, ranks_verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    for row in rows:
        if row["first_stage_solved"]:
            row["methods"].update(dict.fromkeys(SCHEDULES, row["methods"]["heuristic_staged"]))
            continue
        try:
            row["methods"].update(_measure(row, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
    return {"deals": [row["seed"] for row in rows], "settings": {**BASE_SETTINGS, "branch_depth": INITIAL_DEPTH - 1,
            "branch_rank": 2, "schedules": {name: {"continuation_nodes": a, "branch_nodes": b}
                                          for name, (a, b) in SCHEDULES.items()}},
            "inputs": sources, "cases": rows, "summary": _summarize_schedules(rows),
            "batches": [{"deals": cohort, "summary": _summarize_schedules(rows[index:index + len(cohort)])}
                        for index, cohort in zip(range(0, len(rows), 50), COHORTS, strict=True)]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-verification", type=Path, required=True)
    parser.add_argument("--ranks-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.pooled_verification, args.ranks_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"continuation and branch comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
