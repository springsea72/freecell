"""Rank and search every legal opening on the frozen-model holdout failures."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.compare_initial_fallback_holdout import METHODS, _load_frozen
from benchmarks.search_all_divergent_successors import _check_branch, _read_reference
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from learned_policy_eval import _ranked_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve


def _load_holdout(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, source_data = _read_reference(verification, proof["report"])
    report = json.loads(source_data)
    frozen_proof, _ = _read_reference(source, report["training_verification"])
    _read_reference(source, report["training_manifest"])
    torch = _import_torch()
    torch.set_num_threads(1)
    deals, scorers, checkpoints, manifest, _ = _load_frozen(frozen_proof, target)
    expected = {"direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
                "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
                "fallback_rank": 2, "model_scoring": "combined", "search_priority": DEFAULT_SEARCH_PRIORITY,
                "collapse_symmetries": True, "torch_threads": 1}
    if (any(report["settings"].get(key) != value for key, value in expected.items())
            or report["deals"] != deals or [row["seed"] for row in report["cases"]] != deals
            or proof["deals"] != len(deals) or proof["methods"] != len(METHODS) or not proof["byte_identical_reproduction"]
            or manifest["sha256"] != report["training_manifest"]["sha256"]
            or {key: ref["sha256"] for key, ref in report["checkpoints"].items()}
            != {key: ref["sha256"] for key, ref in checkpoints.items()}):
        raise ValueError("holdout report does not match the verified search design")
    failures = [case for case in report["cases"] if not case["first_stage"]["solved"]]
    if (len(deals) - len(failures) != report["summary"]["first_stage_solved"]
            or len(failures) * (len(METHODS) - 1) != proof["checked_fallback_selections"]
            or sum(len(row["branches"]) for row in failures) != proof["unique_fallback_searches"]):
        raise ValueError("verified fallback counts do not match the holdout cases")
    return source, failures, len(deals), scorers, _reference(source, source_data, target), _reference(verification, proof_data, target)


def _rank_in_order(successors, order):
    by_index = {row["index"]: row for row in successors}
    seen = {}
    rows = []
    for coordinate_rank, index in enumerate(order, 1):
        branch = by_index[index]
        group = branch["symmetry_class"]
        representative = group not in seen
        class_rank = seen.setdefault(group, len(seen) + 1)
        rows.append({"index": branch["index"], "coordinate_rank": coordinate_rank, "class_rank": class_rank,
                     "deduplicated_rank": class_rank if representative else None})
    if len(rows) != len(successors) or len({row["index"] for row in rows}) != len(successors):
        raise ValueError("ranking does not contain every legal successor exactly once")
    selected = next((row["index"] for row in rows if row["deduplicated_rank"] == 2), None)
    if selected is None:
        raise ValueError("ranking does not contain a second distinct successor")
    winning = {row["index"] for row in successors if row["outcome"]["solved"]}
    first_raw = next((row["coordinate_rank"] for row in rows if row["index"] in winning), None)
    first_class = next((row["deduplicated_rank"] for row in rows if row["index"] in winning and row["deduplicated_rank"] is not None), None)
    return {"selected_index": selected, "ranks": rows, "first_coordinate_win_rank": first_raw,
            "first_deduplicated_win_rank": first_class}


def _rank(board, legal, successors, scorer, selected):
    mode = "heuristic" if scorer is None else "combined"
    order = _ranked_moves(board, None, None, mode, legal_moves=legal, score_moves=scorer, game_key=board.state_key())
    by_move = {move: branch["index"] for move, branch in zip(legal, successors, strict=True)}
    result = _rank_in_order(successors, (by_move[move] for move in order))
    if result["selected_index"] != selected:
        raise ValueError("ranked successors disagree with the holdout branch choice")
    return result


def _measure_openings(source, case, output_dir):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    first = solve(board, max_nodes=FIRST_STAGE_NODES, max_depth=INITIAL_DEPTH, collapse_symmetries=True)
    _check_result(first, case["first_stage"])
    legal = board.generate_legal_moves()
    measured = _measure_successors(seed, board, legal, output_dir)
    successors = measured["successors"]
    by_index = {row["index"]: row for row in successors}
    archived = {row["index"]: row for row in case["branches"]}
    if len(archived) != len(case["branches"]):
        raise ValueError("holdout report has duplicate branches")
    for index, branch in archived.items():
        actual = by_index[index]
        if branch["move"] != actual["move"]:
            raise ValueError("holdout branch coordinates changed")
        _check_branch(branch["outcome"], actual["outcome"])
        if actual["outcome"]["solved"]:
            _, payload = _read_reference(source, branch["outcome"]["trace"])
            if (output_dir / actual["outcome"]["trace"]["path"]).read_bytes() != payload:
                raise ValueError("holdout branch trace changed")
    return board, legal, measured, archived.keys()


def _measure_case(source, case, scorers, output_dir, *, methods=METHODS):
    board, legal, measured, archived = _measure_openings(source, case, output_dir)
    successors = measured["successors"]
    ranks = {method: _rank(board, legal, successors, scorers.get(method), case["methods"][method]["fallback_index"])
             for method in methods[1:]}
    if {row["selected_index"] for row in ranks.values()} != archived:
        raise ValueError("ranked branches do not account for all archived searches")
    return {"seed": case["seed"], "direct_solved": case["direct"]["solved"], "archived_branches_matched": len(archived), **measured,
            "rankings": ranks}


def _summarize(rows, total):
    recoverable = {row["seed"] for row in rows if row["solving_indices"]}
    methods = {}
    for method in METHODS[1:]:
        wins = {row["seed"] for row in rows if row["rankings"][method]["selected_index"] in row["solving_indices"]}
        unrepresented = [row["seed"] for row in rows if row["solving_indices"] and row["rankings"][method]["first_deduplicated_win_rank"] is None]
        methods[method] = {"fixed_second_rank_wins": sorted(wins), "missed_recoverable_seeds": sorted(recoverable - wins),
                           "no_winning_representative_seeds": unrepresented}
    selected = set().union(*(set(method["fixed_second_rank_wins"]) for method in methods.values()))
    return {"deals": total, "first_stage_failures": len(rows), "searched_legal_openings": sum(len(row["successors"]) for row in rows),
            "winning_openings": sum(len(row["solving_indices"]) for row in rows), "recoverable_seeds": sorted(recoverable),
            "direct_only_recovered_by_an_opening": [row["seed"] for row in rows if row["direct_solved"] and row["solving_indices"]],
            "direct_only_without_a_winning_opening": [row["seed"] for row in rows if row["direct_solved"] and not row["solving_indices"]],
            "maximum_staged_wins_with_one_branch_per_deal": total - len(rows) + len(recoverable),
            "missed_by_all_five_methods": sorted(recoverable - selected),
            "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
            "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
            "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
            "mixed_symmetry_seeds": [row["seed"] for row in rows if row["mixed_symmetry_classes"]], "methods": methods}


def run(verification, output_dir):
    target = output_dir / "successors.json"
    source, failures, deals, scorers, comparison, proof = _load_holdout(verification, target)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in failures:
        try:
            rows.append(_measure_case(source, case, scorers, output_dir))
        except (KeyError, TypeError, ValueError, OSError, StopIteration) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    return {"comparison": comparison, "verification": proof, "summary": _summarize(rows, deals), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"initial fallback holdout analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
