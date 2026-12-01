"""Search every opening on the verified 4301–4350 first-stage misses."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.analyze_initial_fallback_holdout import _measure_case
from benchmarks.compare_initial_fallback_holdout import _load_frozen
from benchmarks.compare_initial_fallback_value_holdout import DEALS, METHODS, MODELS, SELECTORS, _check_model_pair
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from solver import DEFAULT_SEARCH_PRIORITY


def _load_cases(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, raw = _read_reference(verification, proof["report"])
    report = json.loads(raw)
    expected = {"direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
                "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
                "fallback_rank": 2, "model_scoring": "combined", "search_priority": DEFAULT_SEARCH_PRIORITY,
                "collapse_symmetries": True, "torch_threads": 1}
    if (report["deals"] != DEALS or [row["seed"] for row in report["cases"]] != DEALS
            or any(report["settings"].get(key) != value for key, value in expected.items())
            or not proof["byte_identical_reproduction"] or not proof["summary_recounted"]
            or proof["deals"] != len(DEALS)):
        raise ValueError("source report does not match the verified value holdout design")
    failures = [row for row in report["cases"] if not row["first_stage"]["solved"]]
    if (len(failures) != 15 or len(DEALS) - len(failures) != proof["first_stage_solved"]
            or len(failures) * len(SELECTORS) != proof["fallback_selections"]
            or sum(len(row["branches"]) for row in failures) != proof["unique_fallback_searches"]):
        raise ValueError("verified first-stage failures or fallback counts differ from the source")

    training, _ = _read_reference(source, report["training_verification"])
    _read_reference(source, report["training_manifest"])
    _import_torch().set_num_threads(1)
    _, scorers, checkpoints, manifest, training_proof = _load_frozen(
        training, target, model_names=MODELS, evaluation_deals=DEALS,
    )
    _check_model_pair(checkpoints, target)
    fields = ("sha256", "size_bytes", "value_loss_weight", "data_split")
    if (manifest["sha256"] != report["training_manifest"]["sha256"]
            or set(report["checkpoints"]) != set(checkpoints)
            or any(checkpoints[name][field] != report["checkpoints"][name][field]
                   for name in MODELS for field in fields)):
        raise ValueError("current models differ from the verified holdout checkpoints")
    return source, failures, scorers, checkpoints, {
        "comparison": _reference(source, raw, target),
        "comparison_verification": _reference(verification, proof_data, target),
        "training_manifest": manifest,
        "training_verification": training_proof,
    }


def _diagnose_ranking(ranking, winning):
    rows = ranking["ranks"]
    coordinate_second = rows[1]["index"]
    selected = ranking["selected_index"]
    winning_classes = {row["class_rank"] for row in rows if row["index"] in winning}
    return {
        **ranking,
        "second_coordinate_index": coordinate_second,
        "second_coordinate_solved": coordinate_second in winning,
        "selected_solved": selected in winning,
        "first_winning_class_rank": min(winning_classes, default=None),
        "winning_coordinates_discarded_by_symmetry": [
            row["index"] for row in rows if row["index"] in winning and row["deduplicated_rank"] is None],
        "winning_classes_with_losing_representative": [
            row["class_rank"] for row in rows if row["deduplicated_rank"] in winning_classes and row["index"] not in winning],
    }


def _summarize(rows):
    recoverable = {row["seed"] for row in rows if row["solving_indices"]}
    selected_wins = set()
    methods = {}
    for method in SELECTORS:
        rankings = {row["seed"]: row["rankings"][method] for row in rows}
        before = {seed for seed, rank in rankings.items() if rank["second_coordinate_solved"]}
        after = {seed for seed, rank in rankings.items() if rank["selected_solved"]}
        selected_wins.update(after)
        methods[method] = {
            "fixed_second_rank_wins": sorted(after),
            "missed_recoverable_seeds": sorted(recoverable - after),
            "no_winning_representative_seeds": sorted(
                seed for seed in recoverable if rankings[seed]["first_deduplicated_win_rank"] is None),
            "second_rank_choice_changed_by_symmetry": [
                seed for seed, rank in rankings.items() if rank["second_coordinate_index"] != rank["selected_index"]],
            "second_rank_wins_gained_by_symmetry": sorted(after - before),
            "second_rank_wins_lost_by_symmetry": sorted(before - after),
            "winning_classes_with_losing_representative": sum(
                len(rank["winning_classes_with_losing_representative"]) for rank in rankings.values()),
        }
    return {
        "deals": len(DEALS), "first_stage_failures": len(rows),
        "searched_legal_openings": sum(len(row["successors"]) for row in rows),
        "winning_openings": sum(len(row["solving_indices"]) for row in rows),
        "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
        "winning_symmetry_classes": sum(row["solving_symmetry_classes"] for row in rows),
        "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
        "mixed_symmetry_seeds": [row["seed"] for row in rows if row["mixed_symmetry_classes"]],
        "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
        "recoverable_seeds": sorted(recoverable),
        "missed_by_all_three_selectors": sorted(recoverable - selected_wins),
        "maximum_staged_wins_with_one_branch_per_deal": len(DEALS) - len(rows) + len(recoverable),
        "methods": methods,
    }


def run(verification, output_dir):
    target = output_dir / "successors.json"
    source, failures, scorers, checkpoints, inputs = _load_cases(verification, target)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, case in enumerate(failures, 1):
        try:
            row = _measure_case(source, case, scorers, output_dir, methods=METHODS)
            winning = set(row["solving_indices"])
            row["rankings"] = {method: _diagnose_ranking(ranking, winning)
                               for method, ranking in row["rankings"].items()}
            rows.append(row)
        except (IndexError, KeyError, TypeError, ValueError, OSError, StopIteration) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        if index % 5 == 0:
            print(f"searched all legal openings for {index}/{len(failures)} deals", file=sys.stderr, flush=True)
    return {
        "inputs": inputs, "checkpoints": checkpoints, "deals": [row["seed"] for row in rows],
        "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                     "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                     "fallback_rank": 2, "model_scoring": "combined", "search_priority": DEFAULT_SEARCH_PRIORITY,
                     "collapse_symmetries": True},
        "summary": _summarize(rows), "cases": rows,
    }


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
        print(f"initial fallback value holdout analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
