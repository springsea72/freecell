"""Search all legal openings on the verified 4751–4800 misses."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.analyze_opening_fusion_tie_rules_holdout import _check_archived_branches
from benchmarks.calibrate_opening_fusion_route import _choose_ranks
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_fusion_route_holdout import CANDIDATE, DEALS, METHODS, PAIRS, SETTINGS, STAGED_METHODS
from benchmarks.measure_initial_opening_node_limits import _measure_path
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, solve


def _load_inputs(verification, target):
    source, report, refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    cases = report["cases"]
    misses = [row for row in cases if not row["first_stage"]["solved"]]
    if (report["deals"] != DEALS or [row["seed"] for row in cases] != DEALS or report["settings"] != SETTINGS
            or not proof["summary_recounted"] or proof["deals"] != len(DEALS) or proof["first_stage_solved"] != 38
            or proof["frozen_candidate"] != CANDIDATE or len(misses) != 12
            or proof["fallback_selections"] != len(misses) * len(STAGED_METHODS)
            or sum(len(row["branches"]) for row in misses) != 45 or proof["unique_fallback_searches"] != 45
            or [row["seed"] for row in misses if row["direct"]["solved"]] != [4772]):
        raise ValueError("the verified comparison does not match the reserved holdout and search settings")
    summary = _summarize(cases, methods=METHODS, pairs=PAIRS)
    if (any(report["summary"][key] != value for key, value in summary.items())
            or any(proof[name] != summary["model_pairs"][name]
                   for name in ("candidate_vs_fusion_first", "prefer_value_vs_candidate"))):
        raise ValueError("the archived comparison summary differs from its cases or verification")
    return source, misses, refs


def _describe_openings(fusion, successors, choices):
    groups = [branch["symmetry_class"] for branch in successors]
    order = fusion["fused_class_order"]
    if (groups != fusion["class_by_opening"] or sorted(row["symmetry_class"] for row in order) != sorted(set(groups))
            or order != sorted(order, key=lambda row: (row["action_rank"] + row["value_rank"], row["action_rank"]))
            or {method: groups[index - 1] for method, index in choices.items()} != fusion["selected_classes"]):
        raise ValueError("archived fusion ranking does not match the legal successors")
    for row in order:
        for kind in ("action", "value"):
            index = row[f"{kind}_representative_index"]
            if not 1 <= index <= len(groups) or groups[index - 1] != row["symmetry_class"]:
                raise ValueError("archived representative is outside its symmetry class")
    ranks = _choose_ranks(order)
    if (ranks["prefer_value"] != fusion["preferred_value_fusion_rank"]
            or any(choices[name] != order[ranks[name] - 1]["action_representative_index"]
                   for name in ("fusion_first", "fusion_second", "prefer_value"))):
        raise ValueError("the recorded fusion choices differ from the archived ranks")

    winners = {}
    for branch in successors:
        if branch["outcome"]["solved"]:
            winners.setdefault(branch["symmetry_class"], []).append(branch["index"])
    rank_by_class = {row["symmetry_class"]: rank for rank, row in enumerate(order, 1)}
    selectors = {}
    for method, index in choices.items():
        group = groups[index - 1]
        winning_indices = winners.get(group, [])
        if index in winning_indices:
            outcome = "selected_coordinate_wins"
        elif winning_indices:
            outcome = "selected_class_has_other_winner"
        elif winners:
            outcome = "winning_coordinates_in_other_classes"
        else:
            outcome = "no_winning_opening"
        selectors[method] = {"index": index, "symmetry_class": group, "fusion_rank": rank_by_class[group],
                             "class_winning_indices": winning_indices, "outcome": outcome}
    winning_classes = [{**row, "fusion_rank": rank, "winning_indices": winners[row["symmetry_class"]]}
                       for rank, row in enumerate(order, 1) if row["symmetry_class"] in winners]
    return selectors, winning_classes


def _measure(source, case, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    for limit, key in ((FIRST_STAGE_NODES, "first_stage"), (FIRST_STAGE_NODES + FALLBACK_NODES, "direct")):
        _check_result(solve(board, limit, INITIAL_DEPTH, collapse_symmetries=True), case[key])
    scan = _measure_successors(seed, board, board.generate_legal_moves(), output)
    choices = _check_archived_branches(source, case, scan["successors"], output, methods=STAGED_METHODS)
    selectors, winning_classes = _describe_openings(case["fusion"], scan["successors"], choices)
    continuation = _measure_path(source, case, output) if case["direct"]["solved"] else None
    return {"seed": seed, **scan, "archived_branches_matched": len(case["branches"]), "selectors": selectors,
            "winning_classes": winning_classes, "direct_continuation_limit": continuation}


def _summary(rows):
    recoverable = [row["seed"] for row in rows if row["solving_indices"]]
    outcomes = ("selected_coordinate_wins", "selected_class_has_other_winner",
                "winning_coordinates_in_other_classes", "no_winning_opening")
    selectors = {method: {outcome: [row["seed"] for row in rows if row["selectors"][method]["outcome"] == outcome]
                         for outcome in outcomes} for method in STAGED_METHODS}
    return {"first_stage_solved": len(DEALS) - len(rows), "first_stage_failures": len(rows),
            "legal_openings": sum(len(row["successors"]) for row in rows),
            "winning_openings": sum(len(row["solving_indices"]) for row in rows),
            "winning_symmetry_classes": sum(len(row["winning_classes"]) for row in rows),
            "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
            "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows), "recoverable_seeds": recoverable,
            "maximum_staged_wins_with_one_branch_per_deal": len(DEALS) - len(rows) + len(recoverable),
            "selectors": selectors, "direct_continuation_limits": {
                row["seed"]: row["direct_continuation_limit"]["minimum_winning_limit"]
                for row in rows if row["direct_continuation_limit"] is not None}}


def run(verification, output):
    source, misses, inputs = _load_inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for case in misses:
        try:
            cases.append(_measure(source, case, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"searched all legal first moves for {len(cases)}/{len(misses)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "deals": [row["seed"] for row in cases], "summary": _summary(cases), "cases": cases,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4751–4800 route holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening fusion route analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
