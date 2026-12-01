"""Search every legal opening and measure two-branch budgets on the verified 4701–4750 misses."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.analyze_opening_fusion_tie_rules_holdout import _check_archived_branches
from benchmarks.compare_initial_branches import _search
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_fusion_class_ranks_holdout import DEALS, METHODS, PAIRS, SETTINGS, STAGED_METHODS
from benchmarks.measure_initial_opening_node_limits import _measure_path
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_from_dict


FIRST_BUDGETS = (250, 500, 625, 750, 1000)
FUSION = ("fusion_first", "fusion_second")


def _load_inputs(verification, target):
    source, report, refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    cases = report["cases"]
    misses = [row for row in cases if not row["first_stage"]["solved"]]
    if (report["deals"] != DEALS or [row["seed"] for row in cases] != DEALS or report["settings"] != SETTINGS
            or proof["deals"] != len(DEALS) or not proof["summary_recounted"] or proof["first_stage_solved"] != 35
            or len(misses) != 15 or proof["fallback_selections"] != len(misses) * len(STAGED_METHODS)
            or sum(len(row["branches"]) for row in misses) != 70 or proof["unique_fallback_searches"] != 70
            or [row["seed"] for row in misses if row["direct"]["solved"]] != [4742]):
        raise ValueError("the verified comparison does not match the reserved holdout and search settings")
    summary = _summarize(cases, methods=METHODS, pairs=PAIRS)
    if (any(report["summary"].get(key) != value for key, value in summary.items())
            or summary["model_pairs"]["fusion_first_vs_second"] != proof["fusion_pair"]):
        raise ValueError("the archived comparison summary differs from its cases or verification")
    first_stage_expanded = sum(row["first_stage"]["expanded_nodes"] for row in cases)
    return source, misses, first_stage_expanded, refs


def _ranked_opening(seed, source, case, board, branch, ranked_class, winners, output):
    index = branch["index"]
    if (branch["symmetry_class"] != ranked_class["symmetry_class"]
            or index != ranked_class["action_representative_index"]):
        raise ValueError("the archived fusion class does not match its legal action representative")
    move = move_from_dict(branch["move"])
    child = board.clone()
    if not child.apply_move(move):
        raise ValueError("the selected opening move is illegal")
    selected_limit = None
    if branch["outcome"]["solved"]:
        archived = next(entry for entry in case["branches"] if entry["index"] == index)
        selected_limit = _measure_path(source, case, output, archived, trace_suffix="_minimum")
    minimum = None if selected_limit is None else selected_limit["minimum_winning_limit"]
    results = {}
    for budget in FIRST_BUDGETS:
        trace = output / "traces" / f"seed_{seed:06d}" / f"move_{index:03d}_budget_{budget}.json"
        outcome = _search(seed, child, budget, INITIAL_DEPTH - 1, trace, output, prefix=(move,))
        if outcome["solved"] != (minimum is not None and budget >= minimum):
            raise ValueError(f"the search at {budget} disagrees with the measured opening threshold")
        results[budget] = outcome
    return {"index": index, "symmetry_class": branch["symmetry_class"], "class_winning_indices": winners,
            "minimum": selected_limit, "budgets": results}


def _measure(source, case, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    direct = solve(board, FIRST_STAGE_NODES + FALLBACK_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    _check_result(first, case["first_stage"])
    _check_result(direct, case["direct"])
    scan = _measure_successors(seed, board, board.generate_legal_moves(), output)
    successors = scan["successors"]
    choices = _check_archived_branches(source, case, successors, output, methods=STAGED_METHODS)
    groups = [branch["symmetry_class"] for branch in successors]
    if groups != case["fusion"]["class_by_opening"]:
        raise ValueError("the archived symmetry classes do not match the legal coordinates")
    winners = {}
    for index in scan["solving_indices"]:
        winners.setdefault(groups[index - 1], []).append(index)
    order = case["fusion"]["fused_class_order"]
    if (sorted(entry["symmetry_class"] for entry in order) != sorted(set(groups))
            or {name: groups[index - 1] for name, index in choices.items()} != case["fusion"]["selected_classes"]):
        raise ValueError("the archived class ranking or staged selections differ from the legal coordinates")
    ranked = {
        name: _ranked_opening(seed, source, case, board, successors[choices[name] - 1], entry,
                              winners.get(entry["symmetry_class"], []), output)
        for name, entry in zip(FUSION, order[:2], strict=True)
    }
    return {"seed": seed, **scan, "winning_classes": winners, "archived_branches_matched": len(case["branches"]),
            "archived_choices": choices, "first_stage_expanded_nodes": first.expanded_nodes,
            "fusion": ranked, "direct_continuation_limit": _measure_path(source, case, output) if direct.solved else None}


def _summarize_splits(rows, first_stage_solved, first_stage_expanded):
    splits = []
    for first_budget in FIRST_BUDGETS:
        second_budget = FALLBACK_NODES - first_budget
        first_wins, second_wins = [], []
        expanded = first_stage_expanded
        for row in rows:
            first = row["fusion"]["fusion_first"]["budgets"][first_budget]
            expanded += first["expanded_nodes"]
            if first["solved"]:
                first_wins.append(row["seed"])
            else:
                second = row["fusion"]["fusion_second"]["budgets"][second_budget]
                expanded += second["expanded_nodes"]
                if second["solved"]:
                    second_wins.append(row["seed"])
        recoveries = sorted(first_wins + second_wins)
        splits.append({"first_nodes": first_budget, "second_nodes": second_budget, "first_wins": first_wins,
                       "second_wins": second_wins, "recoveries": recoveries,
                       "total_solved": first_stage_solved + len(recoveries), "total_expanded_nodes": expanded})
    return splits


def run(verification, output):
    source, cases, first_expanded, inputs = _load_inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(source, case, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"measured openings and both paths at all split budgets for {len(rows)}/{len(cases)} deals",
              file=sys.stderr, flush=True)
    first_count = len(DEALS) - len(rows)
    recoverable = [row["seed"] for row in rows if row["solving_indices"]]
    missed = [row["seed"] for row in rows if row["solving_indices"]
              and not set(row["archived_choices"].values()).intersection(row["solving_indices"])]
    summary = {"first_stage_solved": first_count, "first_stage_failures": len(rows),
               "legal_openings": sum(len(row["successors"]) for row in rows),
               "winning_openings": sum(len(row["solving_indices"]) for row in rows),
               "winning_symmetry_classes": sum(len(row["winning_classes"]) for row in rows),
               "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
               "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
               "split_branch_searches": len(rows) * len(FUSION) * len(FIRST_BUDGETS),
               "recoverable_seeds": recoverable, "missed_by_all_archived_selectors": missed,
               "maximum_staged_wins_with_one_branch_per_deal": first_count + len(recoverable),
               "splits": _summarize_splits(rows, first_count, first_expanded)}
    return {"inputs": inputs, "deals": [row["seed"] for row in rows], "summary": summary, "cases": rows,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "split_first_node_limits": list(FIRST_BUDGETS), "collapse_symmetries": True,
                         "search_priority": DEFAULT_SEARCH_PRIORITY}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4701–4750 class-rank holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening fusion class-rank analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
