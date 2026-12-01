"""Search all legal first moves on the verified fusion tie-rule holdout misses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_fusion_tie_rules_holdout import (
    DEALS, FUSION_METHODS, METHODS, PAIRS, SETTINGS, STAGED_METHODS, _order_classes,
)
from benchmarks.measure_initial_opening_node_limits import _measure_path
from benchmarks.search_all_divergent_successors import _check_branch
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
            or proof["deals"] != len(DEALS) or not proof["summary_recounted"] or proof["first_stage_solved"] != 39
            or len(misses) != 11 or proof["fallback_selections"] != len(misses) * len(STAGED_METHODS)
            or sum(len(row["branches"]) for row in misses) != proof["unique_fallback_searches"]
            or proof["unique_fallback_searches"] != 42
            or [row["seed"] for row in misses if row["direct"]["solved"]] != [4693]):
        raise ValueError("the verified comparison does not match the reserved holdout and search settings")
    if any(report["summary"].get(key) != value for key, value in _summarize(cases, methods=METHODS, pairs=PAIRS).items()):
        raise ValueError("the archived comparison summary differs from its cases")
    return source, misses, refs


def _check_archived_branches(source, case, successors, output, *, methods=STAGED_METHODS):
    archived = {branch["index"]: branch for branch in case["branches"]}
    choices = {name: case["methods"][name]["fallback_index"] for name in methods}
    if (len(archived) != len(case["branches"]) or set(choices.values()) != archived.keys()
            or not archived.keys() <= set(range(1, len(successors) + 1))):
        raise ValueError("archived branch indices differ from the recorded legal choices")
    for index, branch in archived.items():
        actual = successors[index - 1]
        if branch["move"] != actual["move"]:
            raise ValueError(f"archived branch {index} has a different move")
        outcome = actual["outcome"]
        _check_branch(branch["outcome"], outcome)
        if outcome["solved"]:
            _, data = read_file_reference(source, branch["outcome"]["trace"])
            if (output / outcome["trace"]["path"]).read_bytes() != data:
                raise ValueError(f"archived winning branch {index} has different trace bytes")
    return choices


def _describe_rankings(fusion, successors, winning_classes, choices):
    groups = [row["symmetry_class"] for row in successors]
    order = fusion["fused_class_order"]
    classes = set(groups)
    if (groups != fusion["class_by_opening"] or {entry["symmetry_class"] for entry in order} != classes
            or len(order) != len(classes)):
        raise ValueError("frozen class order and legal successor classes differ")
    for entry in order:
        group = entry["symmetry_class"]
        for name in ("action", "value"):
            index = entry[f"{name}_representative_index"]
            if not 1 <= index <= len(groups) or groups[index - 1] != group:
                raise ValueError(f"the frozen {name} representative is outside its class")
    rankings = {}
    for name, ranked in _order_classes(order).items():
        if (ranked[1]["symmetry_class"] != fusion["selected_classes"][name]
                or ranked[1]["action_representative_index"] != choices[name]):
            raise ValueError(f"{name} differs from the archived second choice")
        top = [{**entry, "winning_indices": winning_classes.get(entry["symmetry_class"], [])} for entry in ranked[:2]]
        rankings[name] = {
            "first": top[0], "second": top[1],
            "winning_class_ranks": [rank for rank, entry in enumerate(ranked, 1) if entry["symmetry_class"] in winning_classes],
        }
    return rankings


def _measure(source, case, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    for limit, name in ((FIRST_STAGE_NODES, "first_stage"), (FIRST_STAGE_NODES + FALLBACK_NODES, "direct")):
        _check_result(solve(board, limit, INITIAL_DEPTH, collapse_symmetries=True), case[name])
    scan = _measure_successors(seed, board, board.generate_legal_moves(), output)
    successors = scan["successors"]
    choices = _check_archived_branches(source, case, successors, output)
    winning_classes = {}
    for index in scan["solving_indices"]:
        winning_classes.setdefault(successors[index - 1]["symmetry_class"], []).append(index)
    rankings = _describe_rankings(case["fusion"], successors, winning_classes, choices)
    continuation = _measure_path(source, case, output) if case["direct"]["solved"] else None
    return {"seed": seed, **scan, "winning_classes": winning_classes, "archived_branches_matched": len(case["branches"]),
            "archived_choices": choices, "fusion_rankings": rankings, "direct_continuation_limit": continuation}


def _summary(rows):
    recoverable = [row["seed"] for row in rows if row["solving_indices"]]
    known = {row["seed"] for row in rows if set(row["archived_choices"].values()).intersection(row["solving_indices"])}
    rankings = {}
    for name in FUSION_METHODS:
        coverage = {}
        for rank in ("first", "second"):
            entries = [(row["seed"], row["fusion_rankings"][name][rank]) for row in rows]
            coverage[rank] = {
                "winning_class_seeds": [seed for seed, entry in entries if entry["winning_indices"]],
                "winning_action_representative_seeds": [seed for seed, entry in entries
                                                        if entry["action_representative_index"] in entry["winning_indices"]],
                "winning_value_representative_seeds": [seed for seed, entry in entries
                                                       if entry["value_representative_index"] in entry["winning_indices"]],
            }
        rankings[name] = coverage
    return {"first_stage_solved": len(DEALS) - len(rows), "first_stage_failures": len(rows),
            "legal_openings": sum(len(row["successors"]) for row in rows),
            "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
            "winning_openings": sum(len(row["solving_indices"]) for row in rows),
            "winning_symmetry_classes": sum(len(row["winning_classes"]) for row in rows),
            "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
            "recoverable_seeds": recoverable,
            "missed_by_all_archived_selectors": [seed for seed in recoverable if seed not in known],
            "maximum_staged_wins_with_one_branch_per_deal": len(DEALS) - len(rows) + len(recoverable),
            "fusion_rankings": rankings,
            "direct_continuation_limits": {row["seed"]: row["direct_continuation_limit"]["minimum_winning_limit"]
                                           for row in rows if row["direct_continuation_limit"] is not None}}


def run(verification, output):
    source, misses, inputs = _load_inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in misses:
        try:
            rows.append(_measure(source, case, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"searched all legal first moves for {len(rows)}/{len(misses)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "deals": [row["seed"] for row in rows], "summary": _summary(rows), "cases": rows,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4651–4700 tie-rule comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening fusion successor analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
