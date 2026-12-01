"""Compare value-head and shared-encoder updates on fixed opening value folds."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
import sys

from artifact_integrity import file_fingerprint, read_file_reference
from benchmarks.analyze_initial_fallback_state_value import _pairwise_summary, _scored_ranking
from benchmarks.build_initial_opening_value_dataset import RESERVED_HOLDOUT, TRAINING_RANGE
from benchmarks.compare_initial_fallback_holdout import _load_frozen
from benchmarks.rank_divergent_successors import _check_split
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json
from game_model import FreeCellGame
from learned_policy import (
    _import_torch, load_checkpoint, prepare_legal_move_scorer, save_model, state_value_scores_from_output,
)
from learned_policy_eval import _reranked_score
from solver_value_dataset_builder import BOUNDED_OPENING_VALUE_SOURCE
from trace_io import move_to_dict
from train_policy import _load_value_partitions


CHECKPOINT = "original_value"
ARMS = ("frozen", "value_head", "shared_encoder")
RANKINGS = ("successor_value", "action_combined")
TRAINABLE = {"value_head": ("state_value.",), "shared_encoder": ("state_value.", "state_encoder.")}
TRAINING_SEED = 123
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001


def _training_settings(torch):
    return {"training_seed": TRAINING_SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "optimizer": "Adam", "loss": "mean_squared_error",
            "torch_threads": 1, "device": "cpu", "pytorch_version": str(torch.__version__),
            "trainable_prefixes": {arm: list(prefixes) for arm, prefixes in TRAINABLE.items()},
            "deterministic_algorithms": True}


def _load_data(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    manifest_path, payload = read_file_reference(verification, proof["manifest"])
    manifest = json.loads(payload)
    dataset, dataset_data = read_file_reference(manifest_path, manifest["value_dataset"])
    rows = list(iter_jsonl(dataset, expected_sha256=manifest["value_dataset"]["sha256"]))
    by_seed = Counter(row["seed"] for row in rows)
    positives = Counter(row["seed"] for row in rows if row["state_value"] == 1.0)
    folds = manifest["folds"]
    if (manifest["sampled_training_seeds"] != TRAINING_RANGE or manifest["reserved_holdout_seeds"] != RESERVED_HOLDOUT
            or manifest["target"]["source"] != BOUNDED_OPENING_VALUE_SOURCE
            or manifest["target"]["max_nodes"] != 1250 or manifest["target"]["max_depth"] != 199
            or not proof["byte_identical_reproduction"] or proof["reserved_holdout_deals"] != len(RESERVED_HOLDOUT)
            or proof["validation_folds_verified"] != len(folds) or len(folds) != 4
            or manifest["rows"] != proof["unique_exact_states"] or len(rows) != manifest["rows"]
            or sum(positives.values()) != manifest["positive_rows"]
            or any(row["source"] != BOUNDED_OPENING_VALUE_SOURCE or row["state_value"] not in (0.0, 1.0) for row in rows)
            or not by_seed.keys() <= set(TRAINING_RANGE) or by_seed.keys() & set(RESERVED_HOLDOUT)):
        raise ValueError("dataset, split or supervision differs from the verified opening value experiment")
    held_out = Counter()
    for number, fold in enumerate(folds, 1):
        training = fold["training_seeds"]
        validation = fold["validation_seeds"]
        if (fold["fold"] != number or len(training) != 9 or len(validation) != 3
                or set(training) & set(validation) or set(training) | set(validation) != by_seed.keys()
                or sum(seed in positives for seed in validation) != 1):
            raise ValueError(f"invalid grouped training or validation split for fold {number}")
        for key, seeds in (("training", training), ("validation", validation)):
            if (fold[f"{key}_rows"] != sum(by_seed[seed] for seed in seeds)
                    or fold[f"{key}_positive_rows"] != sum(positives[seed] for seed in seeds)):
                raise ValueError(f"row counts differ for fold {number}")
        held_out.update(validation)
    if held_out != dict.fromkeys(by_seed, 1):
        raise ValueError("each deal must appear in exactly one validation fold")
    return dataset, folds, {
        "dataset": _reference(dataset, dataset_data, target),
        "dataset_manifest": _reference(manifest_path, payload, target),
        "dataset_verification": _reference(verification, proof_data, target),
    }


def _predict(model, features, torch):
    with torch.inference_mode():
        values = state_value_scores_from_output(model(features)).tolist()
    if any(not isfinite(value) for value in values):
        raise ValueError("model produced a nonfinite state value")
    return values


def _train(initial, arm, rows, prepared, torch):
    bundle = deepcopy(initial)
    parameters = []
    for name, tensor in bundle.model.named_parameters():
        tensor.requires_grad_(name.startswith(TRAINABLE[arm]))
        if tensor.requires_grad:
            parameters.append(tensor)
    features = torch.stack([prepared[id(row)] for row in rows])
    labels = torch.tensor([row["state_value"] for row in rows], dtype=torch.float32, device=bundle.device)
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(TRAINING_SEED)
    bundle.model.train()
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(rows), generator=generator).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            scores = state_value_scores_from_output(bundle.model(features[indices]))
            loss = torch.nn.functional.mse_loss(scores, labels[indices])
            loss.backward()
            optimizer.step()
    bundle.model.eval()
    changed = [name for name, tensor in bundle.model.state_dict().items()
               if not torch.equal(tensor, initial.model.state_dict()[name])]
    if not changed or any(not name.startswith(TRAINABLE[arm]) for name in changed):
        raise ValueError(f"updates did not respect the frozen layers for {arm}")
    rmse = sqrt(mean((guess - row["state_value"]) ** 2
                     for guess, row in zip(_predict(bundle.model, features, torch), rows, strict=True)))
    return bundle, {"changed_tensors": changed, "training_rmse": rmse}


def _save(bundle, initial_sha, arm, fold, inputs, training, output):
    metadata = bundle.metadata
    split = metadata["data_split"]
    split["value_train_seeds"] = sorted(set(split["value_train_seeds"]) | set(fold["training_seeds"]))
    split["validation_seeds"] = sorted(set(split["validation_seeds"]) | set(fold["validation_seeds"]))
    split["value_validation_rows_excluded"] += fold["validation_rows"]
    metadata["bounded_opening_finetune"] = {
        "arm": arm, "fold": fold, "initial_sha256": initial_sha, "dataset_sha256": inputs["dataset"]["sha256"],
        "seed": TRAINING_SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "optimizer": "Adam", "loss": "mean_squared_error", **training,
    }
    _check_split(metadata, TRAINING_SEED, set(RESERVED_HOLDOUT))
    checkpoint = output / f"fold_{fold['fold']}" / arm / "policy.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=False)
    save_model(checkpoint, bundle.model, metadata)
    size, digest = file_fingerprint(checkpoint)
    return {"path": checkpoint.relative_to(output).as_posix(), "size_bytes": size, "sha256": digest,
            "data_split": split, **training}


def _score_deal(seed, rows, prepared, bundles, scorers, torch):
    board = FreeCellGame(seed=seed)
    legal = board.generate_legal_moves()
    if [row["opening_move"] for row in rows] != list(map(move_to_dict, legal)):
        raise ValueError(f"seed {seed}: value samples do not cover every legal opening in order")
    features = torch.stack([prepared[id(row)] for row in rows])
    winning = {row["opening_index"] for row in rows if row["state_value"] == 1.0}
    successors = [{"index": row["opening_index"], "symmetry_class": row["symmetry_class"],
                   "outcome": {"solved": row["opening_index"] in winning}} for row in rows]
    arms = {}
    for arm in ARMS:
        raw = scorers[arm](board, legal, state_key=board.state_key())
        if [move for move, _ in raw] != legal or any(not isfinite(score) for _, score in raw):
            raise ValueError(f"seed {seed}: invalid action scores for {arm}")
        action = [_reranked_score(board, move, score) for move, score in raw]
        values = _predict(bundles[arm].model, features, torch)
        rankings = {name: _scored_ranking(successors, dict(enumerate(scores, 1)), winning)
                    for name, scores in zip(RANKINGS, (values, action), strict=True)}
        arms[arm] = {"raw_action_scores": [score for _, score in raw], "combined_action_scores": action,
                     "successor_values": values, "rankings": rankings}
    return {"seed": seed, "targets": [row["state_value"] for row in rows], "winning_indices": sorted(winning),
            "symmetry_classes": [row["symmetry_class"] for row in rows], "arms": arms}


def _rank_summary(rows, arm, name):
    ranks = [row["arms"][arm]["rankings"][name] for row in rows]
    first = [row["seed"] for row, rank in zip(rows, ranks, strict=True) if rank["first_deduplicated_win_rank"] == 1]
    second = [row["seed"] for row, rank in zip(rows, ranks, strict=True) if rank["selected_solved"]]
    return {"pairs_by_coordinate": _pairwise_summary(ranks, "pairs_by_coordinate"),
            "pairs_by_representative": _pairwise_summary(ranks, "pairs_by_representative"),
            "first_winning_representative_rank": {row["seed"]: rank["first_deduplicated_win_rank"]
                                                  for row, rank in zip(rows, ranks, strict=True) if row["winning_indices"]},
            "first_rank_wins": first, "second_rank_wins": second}


def _action_change(rows, arm):
    diffs, first, second = [], [], []
    for row in rows:
        frozen, candidate = row["arms"]["frozen"], row["arms"][arm]
        diffs.extend(abs(a - b) for a, b in zip(frozen["raw_action_scores"], candidate["raw_action_scores"], strict=True))
        baseline, trained = (entry["rankings"]["action_combined"] for entry in (frozen, candidate))
        if baseline["ranks"][0]["index"] != trained["ranks"][0]["index"]:
            first.append(row["seed"])
        if baseline["selected_index"] != trained["selected_index"]:
            second.append(row["seed"])
    return {"scores_changed": sum(value != 0 for value in diffs), "mean_absolute_change": mean(diffs),
            "max_absolute_change": max(diffs), "different_first_representative_seeds": first,
            "different_second_representative_seeds": second}


def _summarize(rows):
    rows = sorted(rows, key=lambda row: row["seed"])
    summary = {}
    for arm in ARMS:
        errors = [(prediction - target) ** 2 for row in rows
                  for prediction, target in zip(row["arms"][arm]["successor_values"], row["targets"], strict=True)]
        summary[arm] = {"validation_rmse": sqrt(mean(errors)), "action_change_vs_frozen": _action_change(rows, arm),
                        "rankings": {name: _rank_summary(rows, arm, name) for name in RANKINGS}}
    return summary


def run(verification, training_verification, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset, folds, inputs = _load_data(verification, target)
    _, _, checkpoints, manifest, proof = _load_frozen(
        training_verification, target, model_names=(CHECKPOINT,), evaluation_deals=RESERVED_HOLDOUT,
    )
    frozen = checkpoints[CHECKPOINT]
    initial, digest = load_checkpoint(output / frozen["path"], "cpu", expected_sha256=frozen["sha256"])
    _check_split(initial.metadata, TRAINING_SEED, set(TRAINING_RANGE) | set(RESERVED_HOLDOUT))
    inputs.update({"initial_checkpoint": frozen, "training_manifest": manifest, "training_verification": proof})
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for fold in folds:
        prepared = {}
        train, validation, total, held = _load_value_partitions(dataset, set(fold["validation_seeds"]),
                                                               prepared_inputs=prepared, torch=torch)
        if (len(train) != fold["training_rows"] or len(validation) != held or held != fold["validation_rows"]
                or total != len(train) + len(validation) or len(prepared) != total
                or {row["seed"] for row in train} != set(fold["training_seeds"])
                or {row["seed"] for row in validation} != set(fold["validation_seeds"])):
            raise ValueError(f"loader failed to match the seed split for fold {fold['fold']}")
        bundles, tracked = {"frozen": initial}, {}
        for arm in TRAINABLE:
            bundle, training = _train(initial, arm, train, prepared, torch)
            bundles[arm] = bundle
            tracked[arm] = _save(bundle, digest, arm, fold, inputs, training, output)
        scorers = {arm: prepare_legal_move_scorer(bundle) for arm, bundle in bundles.items()}
        grouped = defaultdict(list)
        for row in validation:
            grouped[row["seed"]].append(row)
        cases = [_score_deal(seed, rows, prepared, bundles, scorers, torch) for seed, rows in sorted(grouped.items())]
        results.append({"split": fold, "checkpoints": tracked, "summary": _summarize(cases), "cases": cases})
        print(f"trained and scored fold {fold['fold']}/{len(folds)}", file=sys.stderr, flush=True)
    return {"inputs": inputs, "reserved_holdout_seeds": RESERVED_HOLDOUT, "settings": _training_settings(torch),
            "folds": results, "summary": _summarize([row for fold in results for row in fold["cases"]])}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the grouped value dataset")
    parser.add_argument("--training-verification", type=Path, required=True, help="verification of the frozen starting checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.training_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening value fold training failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
