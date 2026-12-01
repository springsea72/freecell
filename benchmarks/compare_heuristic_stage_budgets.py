"""Compare fixed 3,750+1,250 and 3,500+1,500 searches on deals 4001–4050."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_foundation_routing_holdout import TOTAL_NODES, _record
from benchmarks.compare_foundation_routing_ranks import _linked_report
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, heuristic_successors, second_successor, solve_staged_initial,
)
from solver import DEFAULT_SEARCH_PRIORITY, solve


DEALS = list(range(4001, 4051))
STANDARD, SHORTER = "heuristic_3750_1250", "heuristic_3500_1500"
SPLITS = {STANDARD: (FIRST_STAGE_NODES, FALLBACK_NODES), SHORTER: (3500, 1500)}
METHODS = ("direct", *SPLITS)


def _read_json(source, reference):
    path, data = read_file_reference(source, reference)
    return path, json.loads(data)


def _isolation(verification, target, *, deals=DEALS, extra_previous_deals=()):
    limits_path, limits, limits_refs = _verified_report(verification, target)
    split_path, previous, _ = _linked_report(limits_path, limits["source"], target)
    ranks_path, ranks, _ = _linked_report(split_path, previous["inputs"]["ranks"], target)
    _, pooled, _ = _linked_report(split_path, previous["inputs"]["pooled"], target)
    if previous["deals"] != list(range(3851, 4001)) or pooled["deals"] + ranks["deals"] != previous["deals"]:
        raise ValueError("verified sources do not cover the previous 150 deals")

    frozen = ranks["inputs"]["frozen"]
    manifest_path, manifest = _read_json(ranks_path, frozen["training_manifest"])
    _, evidence = _read_json(manifest_path, manifest["inputs"]["search_evidence"])
    split = evidence["split"]
    prior = split["prior_seeds"]
    calibration_path, calibration = _read_json(ranks_path, frozen["calibration"])
    budget_path, budget = _read_json(calibration_path, calibration["inputs"]["comparison"])
    calibration_reports = [_read_json(budget_path, source["report"])[1] for source in budget["sources"]]
    groups = {
        "training": set(split["training_seeds"]) | set(prior["train_seeds"])
                    | set(prior["comparison_train_seeds"]) | set(prior["value_train_seeds"]),
        "validation": set(manifest["validation_seeds"]) | set(prior["validation_seeds"]),
        "calibration": set().union(*(archive["deals"] for archive in calibration_reports)),
        "previous_evaluation": set(previous["deals"]) | set(extra_previous_deals) | set(manifest["reserved_holdout_seeds"])
                               | set(calibration["validation_deals"]) | set(prior["historical_evaluation_seeds"])
                               | set(prior["diagnostic_seeds"]),
    }
    for checkpoint in ranks["checkpoints"].values():
        data_split = checkpoint["data_split"]
        groups["validation"].update(data_split["validation_seeds"])
        for field in ("train_seeds", "comparison_train_seeds", "value_train_seeds"):
            groups["training"].update(data_split[field])
    checked = {name: {"distinct_deals": len(seeds), "overlap": sorted(seeds.intersection(deals))}
               for name, seeds in groups.items()}
    if any(group["overlap"] for group in checked.values()):
        raise ValueError(f"new cohort overlaps verified project history: {checked}")
    return {"previous_node_limits": limits_refs, "groups": checked}


def _staged_record(seed, method, first, move, branch, output):
    first_nodes, child_nodes = SPLITS[method]
    initial = _record(seed, f"{method}_first", "first_stage", first, output, first_nodes)
    final = initial if branch is None else _record(
        seed, method, "heuristic_branch", branch, output, child_nodes,
        opening=move, earlier_expanded=first.expanded_nodes,
    )
    return {**final, "first_stage": initial["outcome"]}


def _measure(seed, output):
    board = FreeCellGame(seed=seed)
    direct = solve(board, TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    standard, standard_move, standard_branch = solve_staged_initial(board)
    first_nodes, branch_nodes = SPLITS[SHORTER]
    shorter = solve(board, first_nodes, INITIAL_DEPTH, collapse_symmetries=True)
    move, branch = None, None
    if not shorter.solved:
        choice = second_successor(heuristic_successors(board))
        if choice is not None:
            move, child = choice
            branch = solve(child, branch_nodes, INITIAL_DEPTH - 1, collapse_symmetries=True)
    if (shorter.solved and shorter != standard) or (standard_move is not None and standard_move != move):
        raise ValueError("first-stage prefix or fixed heuristic opening differed between budgets")
    return {"seed": seed, "methods": {
        "direct": _record(seed, "direct", "direct", direct, output, TOTAL_NODES),
        STANDARD: _staged_record(seed, STANDARD, standard, standard_move, standard_branch, output),
        SHORTER: _staged_record(seed, SHORTER, shorter, move, branch, output),
    }}


def _summarize(rows):
    methods = {}
    for name in METHODS:
        records = [(row["seed"], row["methods"][name]) for row in rows]
        methods[name] = {
            "solved_seeds": [seed for seed, arm in records if arm["outcome"]["solved"]],
            "expanded_nodes": sum(arm["total_expanded_nodes"] for _, arm in records),
        }
        if name != "direct":
            methods[name]["first_stage_solved_seeds"] = [seed for seed, arm in records if arm["first_stage"]["solved"]]
            methods[name]["branch_solved_seeds"] = [seed for seed, arm in records if arm["route"] == "heuristic_branch"
                                                    and arm["outcome"]["solved"]]

    paired = []
    for baseline, candidate in combinations(METHODS, 2):
        before, after = methods[baseline], methods[candidate]
        left, right = set(before["solved_seeds"]), set(after["solved_seeds"])
        paired.append({"baseline": baseline, "candidate": candidate, "baseline_only_seeds": sorted(left - right),
                       "candidate_only_seeds": sorted(right - left), "solved_delta": len(right) - len(left),
                       "expanded_nodes_delta": after["expanded_nodes"] - before["expanded_nodes"]})
    shorter_branch_wins = set(methods[SHORTER]["branch_solved_seeds"])
    shifted = set(methods[STANDARD]["first_stage_solved_seeds"]) - set(methods[SHORTER]["first_stage_solved_seeds"])
    return {"deals": len(rows), "methods": methods, "paired": paired,
            "shorter_first_stage_missed_seeds": sorted(shifted),
            "shorter_branch_regained_first_stage_wins": sorted(shifted & shorter_branch_wins),
            "longer_branch_wins_after_both_first_stages_failed": sorted(
                shorter_branch_wins - shifted - set(methods[STANDARD]["branch_solved_seeds"]),
            )}


def run(verification, output):
    if any(sum(split) != TOTAL_NODES for split in SPLITS.values()):
        raise ValueError("both staged budgets must match the 5,000-node total")
    isolation = _isolation(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    return {"deals": DEALS, "isolation": isolation, "cases": rows, "summary": _summarize(rows),
            "settings": {"total_nodes": TOTAL_NODES, "depth": INITIAL_DEPTH, "branch_depth": INITIAL_DEPTH - 1,
                         "branch_rank": 2, "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY,
                         "splits": {name: {"first_stage_nodes": first, "branch_nodes": branch}
                                    for name, (first, branch) in SPLITS.items()}}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"heuristic budget comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
