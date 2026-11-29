"""Train the matched opening-comparison and value-loss ablation on CPU."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import file_fingerprint, manifest_file_reference, write_text_atomically
from benchmarks.search_all_divergent_successors import _read_reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json, write_jsonl
from learned_policy import MODEL_TYPE, _import_torch, load_checkpoint
from train_policy import parse_args as parse_training_args, train


PARAMETERS = ("epochs", "batch_size", "hidden_size", "lr", "progress_loss_weight", "comparison_loss_weight")
WEIGHTS = (0.0, 0.1)


def _file(path, target):
    size, digest = file_fingerprint(path)
    return {"path": manifest_file_reference(path, target), "size_bytes": size, "sha256": digest}


def _inputs(archive, comparison_manifest, value_path, target):
    archived_paths = [archive / arm / "manifest.json" for arm in ("control", "value")]
    old, old_value = (json.loads(path.read_bytes()) for path in archived_paths)
    config = {key: old["parameters"][key] for key in PARAMETERS}
    seed = old["parameters"]["training_seed"]
    if seed != 123 or any(old_value["parameters"][key] != value for key, value in config.items()):
        raise ValueError("archives do not share the seed-123 training configuration")
    original, original_value = old["train_summary"], old_value["train_summary"]
    validation = original["data_split"]["validation_seeds"]
    shared = ("samples", "train_samples", "validation_samples", "comparison_samples", "model_type")
    if (len(validation) != 7 or original_value["data_split"]["validation_seeds"] != validation
            or original["model_type"] != MODEL_TYPE or any(original[key] != original_value[key] for key in shared)
            or [old["parameters"]["value_loss_weight"], old_value["parameters"]["value_loss_weight"]] != list(WEIGHTS)):
        raise ValueError("archives do not share supervision, comparison counts and held-out validation")

    supervision = archived_paths[0].parent / "dataset.jsonl"
    comparison = archived_paths[0].parent / "comparison_dataset.jsonl"
    for path in (supervision, comparison):
        if file_fingerprint(path) != file_fingerprint(archived_paths[1].parent / path.name):
            raise ValueError(f"archived arms have different input bytes: {path.name}")
    value_paths = old_value["paths"]["value_datasets"]
    if len(value_paths) != 1 or file_fingerprint(value_path) != file_fingerprint(Path(value_paths[0])):
        raise ValueError("value data differs from the archived experiment")

    new_manifest = json.loads(comparison_manifest.read_bytes())
    new_path, new_bytes = _read_reference(comparison_manifest, new_manifest["comparison_dataset"])
    evidence_path, evidence_bytes = _read_reference(comparison_manifest, new_manifest["search_evidence"])
    evidence = json.loads(evidence_bytes)
    replacement = [json.loads(line) for line in new_bytes.splitlines() if line.strip()]
    train_counts = Counter(row["seed"] for row in replacement)
    sampled = set(evidence["split"]["training_seeds"])
    holdout = new_manifest["reserved_holdout_seeds"]
    if (holdout != list(range(3751, 3801)) or holdout != evidence["split"]["reserved_holdout_seeds"]
            or len(replacement) != 16 or not train_counts.keys() <= sampled
            or {str(deal): count for deal, count in train_counts.items()} != new_manifest["rows_per_seed"]
            or new_manifest["provenance_audit"]["verified_rows"] != len(replacement)
            or train_counts.keys() & (set(validation) | set(holdout)) or any(row["step_index"] != 0 for row in replacement)):
        raise ValueError("replacement comparisons must be the 16 verified training openings")

    references = {"supervision": _file(supervision, target), "original_comparisons": _file(comparison, target),
                  "value": _file(value_path, target), "replacement_source": _file(new_path, target),
                  "replacement_manifest": _file(comparison_manifest, target), "search_evidence": _file(evidence_path, target),
                  "archives": [_file(path, target) for path in archived_paths]}
    rows = list(iter_jsonl(comparison, expected_sha256=references["original_comparisons"]["sha256"]))
    eligible = sorted((row["seed"], index) for index, row in enumerate(rows)
                      if row["step_index"] == 0 and row["seed"] not in validation)
    removed = eligible[:len(replacement)]
    if len(removed) != len(replacement) or {row["seed"] for row in rows} & (sampled | set(holdout)):
        raise ValueError("original comparisons overlap new deals or lack eligible opening rows")
    for name, path, history, count in (("supervision", supervision, original, "samples"),
                                       ("value", value_path, original_value, "value_rows")):
        seeds = Counter(row["seed"] for row in iter_jsonl(path, expected_sha256=references[name]["sha256"]))
        if sum(seeds.values()) != history[count] or seeds.keys() & (sampled | set(holdout)):
            raise ValueError(f"archived {name} has changed counts or overlaps new deals")
    common = rows.copy()
    for (_, index), new_row in zip(removed, replacement, strict=True):
        source = new_path.parent / new_row["source_trace"]
        common[index] = {**new_row, "source_trace": manifest_file_reference(source, target)}
    if len(rows) != original["comparison_samples"] + original["data_split"]["comparison_validation_rows_excluded"]:
        raise ValueError("original comparison count differs from the archive")
    expected = {"original": original, "value": original_value,
                "comparison_seeds": {"original": sorted({row["seed"] for row in rows if row["seed"] not in validation}),
                                     "replacement": sorted({row["seed"] for row in common if row["seed"] not in validation})}}
    return supervision, comparison, common, removed, references, seed, validation, holdout, config, expected


def _train_arm(supervision, comparison, value_path, validation_file, holdout, seed, config, expected, label, weight, directory):
    checkpoint_path = directory / "policy.pt"
    arguments = ["--dataset", str(supervision), "--comparison-dataset", str(comparison),
                 "--validation-seed-file", str(validation_file), "--seed", str(seed), "--device", "cpu",
                 "--value-loss-weight", str(weight), "--output", str(checkpoint_path)]
    for key, value in config.items():
        arguments.extend((f"--{key.replace('_', '-')}", str(value)))
    if weight:
        arguments.extend(("--value-dataset", str(value_path)))
    result = train(parse_training_args(arguments))
    historical = expected["value" if weight else "original"]
    division = {**historical["data_split"], "comparison_train_seeds": expected["comparison_seeds"][label]}
    shared = ("model_type", "samples", "train_samples", "validation_samples", "comparison_samples",
              "value_rows", "value_samples", "value_draws", "value_unique_states_seen")
    train_deals = set().union(*(result["data_split"][key] for key in ("train_seeds", "comparison_train_seeds", "value_train_seeds")))
    if (result["data_split"] != division or train_deals & (set(holdout) | set(division["validation_seeds"]))
            or any(result[key] != historical[key] for key in shared) or result["value_loss_weight"] != weight
            or any(result[key] != value for key, value in config.items())
            or any(not isfinite(result[key]) for key in ("train_loss", "comparison_loss", "validation_accuracy", "value_loss"))):
        raise ValueError(f"training results for {label}, weight {weight} differ from the matched design")
    bundle, digest = load_checkpoint(checkpoint_path, "cpu")
    if (bundle.metadata["data_split"] != result["data_split"] or bundle.metadata["seed"] != seed
            or bundle.metadata["value_loss_weight"] != weight or bundle.metadata["model_type"] != MODEL_TYPE):
        raise ValueError(f"checkpoint metadata differs from training results for {label}, weight {weight}")
    summary_path = directory / "training.json"
    write_json(summary_path, {**result, "checkpoint_sha256": digest})
    return checkpoint_path, summary_path, result


def run(archive, comparison_manifest, value_path, output_dir):
    target = output_dir / "manifest.json"
    supervision, original, rows, removed, inputs, seed, validation, holdout, config, expected = _inputs(
        archive, comparison_manifest, value_path, target,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    replacement = output_dir / "replacement_comparisons.jsonl"
    validation_file = output_dir / "validation_seeds.txt"
    write_jsonl(replacement, rows)
    write_text_atomically(validation_file, "".join(f"{deal}\n" for deal in validation))
    inputs["replacement_comparisons"] = _file(replacement, target)
    inputs["validation_seed_file"] = _file(validation_file, target)
    torch = _import_torch()
    torch.set_num_threads(1)
    cases = []
    for label, comparison in (("original", original), ("replacement", replacement)):
        for weight, suffix in zip(WEIGHTS, ("no_value", "value"), strict=True):
            name = f"{label}_{suffix}"
            directory = output_dir / name
            directory.mkdir()
            print(f"training {name}", file=sys.stderr, flush=True)
            checkpoint, training_summary, summary = _train_arm(
                supervision, comparison, value_path, validation_file, holdout, seed, config, expected, label, weight, directory,
            )
            cases.append({"name": name, "comparison_input": label, "value_loss_weight": weight,
                          "checkpoint": _file(checkpoint, target), "training": _file(training_summary, target),
                          "validation_accuracy": summary["validation_accuracy"]})
            print(f"verified {name}", file=sys.stderr, flush=True)
    for name in ("supervision", "value", "original_comparisons", "replacement_comparisons", "validation_seed_file"):
        reference = inputs[name]
        if _file(output_dir / reference["path"], target) != reference:
            raise ValueError(f"training input changed during the run: {name}")
    return {"inputs": inputs, "parameters": {**config, "training_seed": seed, "device": "cpu", "torch_threads": 1,
                                               "torch_version": str(torch.__version__)},
            "validation_seeds": validation, "reserved_holdout_seeds": holdout,
            "removed_openings": [{"seed": deal, "line": index + 1} for deal, index in removed], "models": cases}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--comparison-manifest", type=Path, required=True)
    parser.add_argument("--value-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "manifest.json"
    try:
        write_json(target, run(args.archive_dir, args.comparison_manifest, args.value_dataset, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"initial fallback ablation failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
