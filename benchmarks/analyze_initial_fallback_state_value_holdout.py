"""Search and rank every opening on the verified 4351–4400 first-stage misses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks.analyze_initial_fallback_holdout import _measure_openings, _rank
from benchmarks.analyze_initial_fallback_state_value import _measure_rankings, _pairwise_summary
from benchmarks.compare_initial_fallback_state_value_holdout import DEALS, STAGED_METHODS
from benchmarks.rank_divergent_successors import _check_split
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import MODEL_TYPE, _import_torch, load_checkpoint, prepare_legal_move_scorer
from solver import DEFAULT_SEARCH_PRIORITY


RANK_METHODS = ("action_combined", "successor_value")


def _load_inputs(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, data = read_file_reference(verification, proof["report"])
    report = json.loads(data)
    settings = report["settings"]
    expected = {
        "direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
        "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
        "heuristic_rank": 2, "action_scoring": "combined", "action_ranks": [1, 2],
        "value_scoring": "successor_state_value", "value_ranks": [1, 2], "value_ties": "legal_move_order",
        "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True, "torch_threads": 1,
    }
    cases = report["cases"]
    failures = [row for row in cases if not row["first_stage"]["solved"]]
    branch_count = sum(len(row["branches"]) for row in failures)
    if (report["deals"] != DEALS or [row["seed"] for row in cases] != DEALS
            or any(settings.get(key) != value for key, value in expected.items())
            or not proof["byte_identical_reproduction"] or not proof["summary_recounted"]
            or proof["deals"] != len(DEALS) or len(DEALS) - len(failures) != proof["first_stage_solved"]
            or len(failures) * len(STAGED_METHODS) != proof["fallback_selections"]
            or branch_count != proof["unique_fallback_searches"]):
        raise ValueError("source report does not match the verified fixed-rank holdout")

    checkpoint = report["inputs"]["checkpoint"]
    model = source.parent / checkpoint["path"]
    training, training_data = read_file_reference(source, checkpoint["training"])
    if model.stat().st_size != checkpoint["size_bytes"]:
        raise ValueError("verified checkpoint size changed")
    torch = _import_torch()
    torch.set_num_threads(1)
    bundle, _ = load_checkpoint(model, "cpu", expected_sha256=checkpoint["sha256"])
    split = _check_split(bundle.metadata, 123, set(DEALS))
    if (split != checkpoint["data_split"] or bundle.metadata["model_type"] != MODEL_TYPE
            or checkpoint["value_loss_weight"] != 0.1 or bundle.metadata["value_loss_weight"] != 0.1):
        raise ValueError("checkpoint configuration or split differs from the verified holdout")
    return source, failures, bundle, torch, {
        "comparison": _reference(source, data, target), "verification": _reference(verification, proof_data, target),
        "checkpoint": {**checkpoint, "path": manifest_file_reference(model, target),
                       "training": _reference(training, training_data, target)},
    }


def _measure_case(source, case, bundle, scorer, torch, output_dir):
    seed = case["seed"]
    board, legal, measured, archived = _measure_openings(source, case, output_dir)
    ranked = _measure_rankings({"seed": seed, **measured}, bundle, scorer, torch)
    rankings = ranked["rankings"]
    winning = set(measured["solving_indices"])
    indices = {method: case["methods"][method]["fallback_index"] for method in STAGED_METHODS}
    heuristic = _rank(board, legal, measured["successors"], None, indices["heuristic"])
    selections = {"heuristic": heuristic["selected_index"]}
    for label, prefix in zip(RANK_METHODS, ("action", "value"), strict=True):
        ranks = rankings[label]["ranks"]
        selections[f"{prefix}_first"] = ranks[0]["index"]
        selections[f"{prefix}_second"] = rankings[label]["selected_index"]
    if selections != indices or set(selections.values()) != archived:
        raise ValueError("recomputed ranked choices do not account for the verified branches")

    successors = measured["successors"]
    for method, index in selections.items():
        branch = successors[index - 1]["outcome"]
        recorded = case["methods"][method]
        if (recorded["solved"] != (index in winning) or recorded["expanded_nodes"]
                != case["first_stage"]["expanded_nodes"] + branch["expanded_nodes"]):
            raise ValueError(f"fixed-rank outcome differs from verified comparison: {method}")
    for row, scores in zip(successors, ranked["candidates"], strict=True):
        row.update((field, scores[field]) for field in ("action_score", "combined_score", "successor_value"))
    return {"seed": seed, **measured, "direct_solved": case["direct"]["solved"], "selections": selections,
            "archived_branches_matched": len(archived), "rankings": rankings,
            "mixed_class_representatives": ranked["mixed_symmetry_classes"]}


def _summarize(rows):
    recoverable = {row["seed"] for row in rows if row["solving_indices"]}
    fixed_wins = {name: [row["seed"] for row in rows if row["selections"][name] in row["solving_indices"]]
                  for name in STAGED_METHODS}
    any_fixed_win = set().union(*fixed_wins.values())
    methods = {}
    for name in RANK_METHODS:
        ranks = [row["rankings"][name] for row in rows]
        methods[name] = {
            "pairs_by_coordinate": _pairwise_summary(ranks, "pairs_by_coordinate"),
            "pairs_by_representative": _pairwise_summary(ranks, "pairs_by_representative"),
            "no_winning_representative_seeds": [row["seed"] for row in rows if row["seed"] in recoverable
                                                and row["rankings"][name]["first_deduplicated_win_rank"] is None],
            "winning_classes_with_losing_representative": sum(
                len(rank["winning_classes_with_losing_representative"]) for rank in ranks),
        }
    return {
        "deals": len(DEALS), "first_stage_failures": len(rows),
        "openings": sum(len(row["successors"]) for row in rows),
        "winning_openings": sum(len(row["solving_indices"]) for row in rows),
        "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
        "winning_symmetry_classes": sum(row["solving_symmetry_classes"] for row in rows),
        "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
        "mixed_symmetry_seeds": [row["seed"] for row in rows if row["mixed_symmetry_classes"]],
        "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
        "recoverable_seeds": sorted(recoverable),
        "no_winning_opening_seeds": [row["seed"] for row in rows if not row["solving_indices"]],
        "missed_by_all_fixed_rank_methods": sorted(recoverable - any_fixed_win),
        "direct_wins_without_winning_opening": [row["seed"] for row in rows
                                                if row["direct_solved"] and not row["solving_indices"]],
        "maximum_staged_wins_with_one_branch_per_deal": len(DEALS) - len(rows) + len(recoverable),
        "fixed_rank_wins": fixed_wins, "methods": methods,
    }


def run(verification, output_dir):
    target = output_dir / "successors.json"
    source, cases, bundle, torch, inputs = _load_inputs(verification, target)
    scorer = prepare_legal_move_scorer(bundle, "cpu")
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, case in enumerate(cases, 1):
        try:
            rows.append(_measure_case(source, case, bundle, scorer, torch, output_dir))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        if index % 4 == 0:
            print(f"searched all legal openings for {index}/{len(cases)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "deals": [row["seed"] for row in rows],
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
                         "action_scoring": "combined", "value_scoring": "successor_state_value",
                         "tie_order": "legal_move_order", "pytorch_version": str(torch.__version__), "torch_threads": 1},
            "summary": _summarize(rows), "cases": rows}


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
        print(f"initial fallback state value holdout analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
