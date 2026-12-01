"""Compare the four frozen opening selectors on their reserved deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference
from benchmarks.compare_initial_branches import _search
from benchmarks.rank_divergent_successors import _check_split
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.time_initial_branch_search import _ranked_branch
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import MODEL_TYPE, _import_torch, load_checkpoint, prepare_legal_move_scorer
from solver import DEFAULT_SEARCH_PRIORITY
from trace_io import move_to_dict


MODELS = {"original_no_value": ("original", 0.0), "original_value": ("original", 0.1),
          "replacement_no_value": ("replacement", 0.0), "replacement_value": ("replacement", 0.1)}
METHODS = ("direct", "heuristic", *MODELS)
SELECTORS = {"heuristic": (None, 2), **{method: (method, 2) for method in MODELS}}
PAIRS = {"replacement_at_zero_value": ("original_no_value", "replacement_no_value"),
         "replacement_at_point_one_value": ("original_value", "replacement_value"),
         "value_on_original": ("original_no_value", "original_value"),
         "value_on_replacement": ("replacement_no_value", "replacement_value")}


def _load_frozen(verification, target, *, model_names=None, evaluation_deals=()):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    manifest, payload = _read_reference(verification, proof["manifest"])
    design = json.loads(payload)
    seeds = design["reserved_holdout_seeds"]
    seed_set = set(seeds)
    training_seed = design["parameters"]["training_seed"]
    if (seeds != list(range(3751, 3801)) or training_seed != 123 or proof["test_holdout_seeds_used"]
            or [row["name"] for row in design["models"]] != list(MODELS) or set(proof["validated_models"]) != MODELS.keys()):
        raise ValueError("frozen manifest must contain all four planned models and the original reserved deals")
    _, evidence_data = _read_reference(manifest, design["inputs"]["search_evidence"])
    split = json.loads(evidence_data)["split"]
    previous = set(split["training_seeds"]) | set().union(*split["prior_seeds"].values())
    if seeds != split["reserved_holdout_seeds"] or seed_set & previous:
        raise ValueError("reserved deals overlap the training evidence or its prior sources")
    later = set(evaluation_deals)
    if later & (seed_set | previous):
        raise ValueError("new deals overlap the original holdout or training evidence")
    selected = MODELS.keys() if model_names is None else set(model_names)
    if not selected or selected - MODELS.keys():
        raise ValueError("unknown frozen model selection")

    scorers, checkpoints = {}, {}
    for run in design["models"]:
        name = run["name"]
        if name not in selected:
            continue
        label, weight = MODELS[name]
        checked_path, checked_data = _read_reference(manifest, run["training"])
        details = json.loads(checked_data)
        ref = run["checkpoint"]
        path = manifest.parent / ref["path"]
        if (run["comparison_input"] != label or run["value_loss_weight"] != weight or path.stat().st_size != ref["size_bytes"]
                or details["checkpoint_sha256"] != ref["sha256"] or details["value_loss_weight"] != weight
                or details["validation_accuracy"] != proof["validated_models"][name]["validation_accuracy"]):
            raise ValueError(f"frozen checkpoint does not match its training verification: {name}")
        bundle, digest = load_checkpoint(path, "cpu", expected_sha256=ref["sha256"])
        fields = _check_split(bundle.metadata, training_seed, seed_set | later)
        if (bundle.metadata["model_type"] != MODEL_TYPE or bundle.metadata["value_loss_weight"] != weight
                or bundle.metadata["data_split"] != details["data_split"] or fields["validation_seeds"] != design["validation_seeds"]):
            raise ValueError(f"checkpoint training split or configuration changed: {name}")
        scorers[name] = prepare_legal_move_scorer(bundle, "cpu")
        checkpoints[name] = {"path": manifest_file_reference(path, target), "size_bytes": ref["size_bytes"],
                             "sha256": digest, "data_split": fields, "value_loss_weight": weight,
                             "training": _reference(checked_path, checked_data, target)}
    return seeds, scorers, checkpoints, _reference(manifest, payload, target), _reference(verification, proof_data, target)


def _search_deal(seed, scorers, output_dir, *, selectors=SELECTORS):
    def choose_branches(board):
        for method, (checkpoint, rank) in selectors.items():
            scorer = None if checkpoint is None else scorers[checkpoint]
            yield method, _ranked_branch(board, scorer, rank)

    return _search_selected_deal(seed, output_dir, selectors, choose_branches)


def _search_selected_deal(seed, output_dir, staged_methods, choose_branches):
    board = FreeCellGame(seed=seed)
    storage = output_dir / "traces" / f"seed_{seed:06d}"
    direct = _search(seed, board, FIRST_STAGE_NODES + FALLBACK_NODES, INITIAL_DEPTH, storage / "direct.json", output_dir)
    first = _search(seed, board, FIRST_STAGE_NODES, INITIAL_DEPTH, storage / "first_stage.json", output_dir)
    selected, branches = {}, {}
    if not first["solved"]:
        indices = {move: index for index, move in enumerate(board.generate_legal_moves(), 1)}
        for method, (move, child) in choose_branches(board):
            index = indices[move]
            selected[method] = index
            if index not in branches:
                outcome = _search(seed, child, FALLBACK_NODES, INITIAL_DEPTH - 1, storage / f"move_{index:03d}.json",
                                  output_dir, prefix=(move,))
                branches[index] = {"index": index, "move": move_to_dict(move), "outcome": outcome}

    methods = {"direct": {key: direct[key] for key in ("solved", "expanded_nodes")}}
    for method in staged_methods:
        index = selected.get(method)
        outcome = first if index is None else branches[index]["outcome"]
        methods[method] = {"solved": outcome["solved"], "fallback_index": index,
                           "expanded_nodes": first["expanded_nodes"] + (0 if index is None else outcome["expanded_nodes"])}
    return {"seed": seed, "direct": direct, "first_stage": first, "branches": list(branches.values()), "methods": methods}


def _paired(rows, before, after, wins, methods):
    base, trial = wins[before], wins[after]
    return {"baseline": before, "candidate": after, "both_solved": len(base & trial),
            "baseline_only_seeds": sorted(base - trial), "candidate_only_seeds": sorted(trial - base),
            "neither_solved": len(rows) - len(base | trial),
            "expanded_nodes_delta": methods[after]["expanded_nodes"] - methods[before]["expanded_nodes"],
            "different_fallback_seeds": [row["seed"] for row in rows
                                         if before != "direct" and row["methods"][before]["fallback_index"]
                                         != row["methods"][after]["fallback_index"]]}


def _summarize(rows, *, methods=METHODS, pairs=PAIRS):
    wins = {method: {row["seed"] for row in rows if row["methods"][method]["solved"]} for method in methods}
    metrics = {method: {"solved": len(seeds), "solved_seeds": sorted(seeds),
                        "expanded_nodes": sum(row["methods"][method]["expanded_nodes"] for row in rows)}
               for method, seeds in wins.items()}
    first_wins = sum(row["first_stage"]["solved"] for row in rows)
    return {"deals": len(rows), "first_stage_solved": first_wins, "unique_fallback_searches": sum(len(row["branches"]) for row in rows),
            "methods": metrics,
            "against_direct": {method: _paired(rows, "direct", method, wins, metrics) for method in methods if method != "direct"},
            "model_pairs": {name: _paired(rows, before, after, wins, metrics) for name, (before, after) in pairs.items()}}


def run(verification, output_dir):
    target = output_dir / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    seeds, scorers, checkpoints, manifest, proof = _load_frozen(verification, target)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in seeds:
        try:
            rows.append(_search_deal(seed, scorers, output_dir))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    return {"training_manifest": manifest, "training_verification": proof, "checkpoints": checkpoints, "deals": seeds,
            "settings": {"direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
                         "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
                         "fallback_rank": 2, "model_scoring": "combined", "search_priority": DEFAULT_SEARCH_PRIORITY,
                         "collapse_symmetries": True, "pytorch_version": str(torch.__version__), "torch_threads": 1},
            "summary": _summarize(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.training_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"initial fallback holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
