"""Freeze both opening value models, then test them on deals 4401–4450."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import file_fingerprint, read_file_reference
from benchmarks.analyze_initial_fallback_state_value import _successor_values
from benchmarks.build_initial_opening_value_dataset import RESERVED_HOLDOUT, TRAINING_RANGE
from benchmarks.compare_initial_fallback_holdout import _load_frozen, _search_selected_deal, _summarize
from benchmarks.rank_divergent_successors import _check_split
from benchmarks.time_initial_branch_search import _ranked_branch
from benchmarks.train_initial_opening_value_folds import (
    ARMS, CHECKPOINT, TRAINABLE, TRAINING_SEED, _load_data, _train, _training_settings,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, distinct_successors
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer, save_model
from solver import DEFAULT_SEARCH_PRIORITY
from train_policy import _load_value_partitions


SELECTORS = (
    ("heuristic", None, "heuristic", 2),
    ("frozen_action_second", "frozen", "combined", 2),
    ("shared_encoder_action_second", "shared_encoder", "combined", 2),
    *((f"{model}_value_{name}", model, "successor_value", rank)
      for model in ARMS for name, rank in (("first", 1), ("second", 2))),
)
STAGED_METHODS = tuple(spec[0] for spec in SELECTORS)
METHODS = ("direct", *STAGED_METHODS)
PAIRS = {
    "shared_encoder_action_second_vs_frozen": ("frozen_action_second", "shared_encoder_action_second"),
    **{f"{arm}_value_{rank}_vs_frozen": (f"frozen_value_{rank}", f"{arm}_value_{rank}")
       for arm in TRAINABLE for rank in ("first", "second")},
}
SEARCH_SETTINGS = {"direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
                   "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
                   "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True, "ties": "legal_move_order"}


def _design():
    return {
        "deals": RESERVED_HOLDOUT, "search_settings": SEARCH_SETTINGS,
        "selectors": [{"method": name, "model": arm, "score": scoring, "rank": rank}
                      for name, arm, scoring, rank in SELECTORS],
        "pairs": {key: list(pair) for key, pair in PAIRS.items()},
    }


def _archived_deal_count(source, manifest):
    previous = set()
    for entry in manifest["inputs"]["prior_evaluations"].values():
        path, data = read_file_reference(source, entry["report"])
        proof_path, receipt = read_file_reference(source, entry["verification"])
        proof = json.loads(receipt)
        expected_path, raw = read_file_reference(proof_path, proof.get("report", proof.get("timings")))
        report = json.loads(data)
        seeds = {row["seed"] for row in report.get("cases", report.get("outcomes"))}
        if expected_path.resolve() != path.resolve() or raw != data or previous.intersection(seeds):
            raise ValueError("earlier evaluation evidence is inconsistent")
        previous.update(seeds)
    if previous != set(range(3751, 4401)) or previous.intersection(RESERVED_HOLDOUT):
        raise ValueError("reserved deals overlap earlier evaluations or coverage is incomplete")
    return len(previous)


def _freeze(fold_verification, output):
    target = output / "manifest.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    receipt = fold_verification.read_bytes()
    proof = json.loads(receipt)
    comparison, raw = read_file_reference(fold_verification, proof["report"])
    folds = json.loads(raw)
    if (folds["settings"] != _training_settings(torch) or folds["reserved_holdout_seeds"] != RESERVED_HOLDOUT
            or proof["reserved_deals_used"] != 0 or not proof["summary_independently_recounted"]
            or not proof["byte_identical_reproduction"] or proof["independently_retrained_parameter_matches"] != 8):
        raise ValueError("fold study does not verify the planned training configuration")
    data_proof, _ = read_file_reference(comparison, folds["inputs"]["dataset_verification"])
    training_proof, _ = read_file_reference(comparison, folds["inputs"]["training_verification"])
    dataset, partitions, inputs = _load_data(data_proof, target)
    if (inputs["dataset"]["sha256"] != folds["inputs"]["dataset"]["sha256"]
            or partitions != [row["split"] for row in folds["folds"]]):
        raise ValueError("training data differs from the verified fold experiment")
    data_manifest_path, data_manifest = read_file_reference(target, inputs["dataset_manifest"])
    data_manifest = json.loads(data_manifest)
    prior_count = _archived_deal_count(data_manifest_path, data_manifest)
    _, _, references, _, _ = _load_frozen(training_proof, target, model_names=(CHECKPOINT,), evaluation_deals=RESERVED_HOLDOUT)
    frozen = references[CHECKPOINT]
    if frozen["sha256"] != folds["inputs"]["initial_checkpoint"]["sha256"]:
        raise ValueError("initial weights differ from the verified fold experiment")
    initial, initial_sha = load_checkpoint(output / frozen["path"], "cpu", expected_sha256=frozen["sha256"])
    initial_split = _check_split(initial.metadata, TRAINING_SEED, set(TRAINING_RANGE) | set(RESERVED_HOLDOUT))

    prepared = {}
    rows, validation, total, excluded = _load_value_partitions(dataset, set(), prepared_inputs=prepared, torch=torch)
    fit_seeds = sorted({row["seed"] for row in rows})
    if (validation or excluded or len(rows) != total or len(prepared) != total
            or total != data_manifest["rows"] or total != proof["held_out_openings_scored"]
            or set(fit_seeds) != {seed for fold in partitions for seed in fold["validation_seeds"]}
            or set(fit_seeds).intersection(RESERVED_HOLDOUT)):
        raise ValueError("full training did not load exactly the verified training deals")

    fit = {"training_seeds": fit_seeds, "training_rows": total, "positive_rows": data_manifest["positive_rows"]}
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = {"frozen": frozen}
    for arm in TRAINABLE:
        bundle, result = _train(initial, arm, rows, prepared, torch)
        metadata = bundle.metadata
        metadata["data_split"]["value_train_seeds"] = sorted(set(initial_split["value_train_seeds"]) | set(fit_seeds))
        metadata["bounded_opening_finetune"] = {"arm": arm, "initial_sha256": initial_sha,
                                                "dataset_sha256": inputs["dataset"]["sha256"],
                                                "training_settings": _training_settings(torch), **fit, **result}
        split = _check_split(metadata, TRAINING_SEED, set(RESERVED_HOLDOUT))
        checkpoint = output / arm / "policy.pt"
        checkpoint.parent.mkdir()
        save_model(checkpoint, bundle.model, metadata)
        size, digest = file_fingerprint(checkpoint)
        checkpoints[arm] = {"path": checkpoint.relative_to(output).as_posix(), "size_bytes": size, "sha256": digest,
                            "data_split": split, **result}
    return {
        "inputs": {**inputs, "fold_comparison": _reference(comparison, raw, target),
                   "fold_verification": _reference(fold_verification, receipt, target)},
        "training": fit, "training_settings": _training_settings(torch), "checkpoints": checkpoints,
        "prior_archived_deals_verified": prior_count, "evaluation": _design(),
    }


def _read_frozen(manifest_path, torch):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    paths = manifest["checkpoints"]
    fit = manifest["training"]
    data_manifest_path, payload = read_file_reference(manifest_path, manifest["inputs"]["dataset_manifest"])
    data = json.loads(payload)
    dataset_path, dataset = read_file_reference(manifest_path, manifest["inputs"]["dataset"])
    previous = _archived_deal_count(data_manifest_path, data)
    expected_dataset, raw_dataset = read_file_reference(data_manifest_path, data["value_dataset"])
    if (manifest["evaluation"] != _design() or manifest["training_settings"] != _training_settings(torch)
            or set(paths) != set(ARMS) or previous != manifest["prior_archived_deals_verified"]
            or dataset_path.resolve() != expected_dataset.resolve() or dataset != raw_dataset
            or data["reserved_holdout_seeds"] != RESERVED_HOLDOUT
            or fit["training_seeds"] != sorted(map(int, data["rows_per_seed"]))
            or (fit["training_rows"], fit["positive_rows"]) != (data["rows"], data["positive_rows"])
            or set(fit["training_seeds"]).intersection(RESERVED_HOLDOUT)):
        raise ValueError("frozen models and holdout design do not match the verified data")
    bundles = {}
    for arm in ARMS:
        ref = paths[arm]
        path = manifest_path.parent / ref["path"]
        if path.stat().st_size != ref["size_bytes"]:
            raise ValueError(f"frozen checkpoint size changed: {arm}")
        bundle, _ = load_checkpoint(path, "cpu", expected_sha256=ref["sha256"])
        split = _check_split(bundle.metadata, TRAINING_SEED, set(RESERVED_HOLDOUT))
        if split != ref["data_split"]:
            raise ValueError(f"frozen checkpoint split changed: {arm}")
        if arm != "frozen":
            expected = {"arm": arm, "initial_sha256": paths["frozen"]["sha256"],
                        "dataset_sha256": manifest["inputs"]["dataset"]["sha256"],
                        "training_settings": _training_settings(torch), **fit,
                        **{key: ref[key] for key in ("changed_tensors", "training_rmse")}}
            base = paths["frozen"]["data_split"]
            expected_split = {**base, "value_train_seeds": sorted(set(base["value_train_seeds"]) | set(fit["training_seeds"]))}
            base_state = bundles["frozen"].model.state_dict()
            changed = [name for name, tensor in bundle.model.state_dict().items() if not torch.equal(tensor, base_state[name])]
            if (bundle.metadata["bounded_opening_finetune"] != expected or split != expected_split
                    or changed != ref["changed_tensors"] or not changed
                    or any(not name.startswith(TRAINABLE[arm]) for name in changed)):
                raise ValueError(f"final training metadata differs from the plan: {arm}")
        bundles[arm] = bundle
    return raw, bundles


def _opening_children(board, legal):
    children = [board.clone() for _ in legal]
    for child, move in zip(children, legal, strict=True):
        if not child.apply_move(move):
            raise ValueError("generated opening move is illegal")
    return children


def _ranked_value_successors(board, legal, children, bundle, torch):
    values = _successor_values(children, bundle, torch)
    order = sorted(range(len(legal)), key=values.__getitem__, reverse=True)
    return distinct_successors(board, (legal[index] for index in order))


def _choose_branches(board, bundles, scorers, torch):
    yield "heuristic", _ranked_branch(board, None, 2)
    for arm in ("frozen", "shared_encoder"):
        yield f"{arm}_action_second", _ranked_branch(board, scorers[arm], 2)
    legal = board.generate_legal_moves()
    children = _opening_children(board, legal)
    for arm, bundle in bundles.items():
        ranked = _ranked_value_successors(board, legal, children, bundle, torch)
        yield f"{arm}_value_first", next(ranked)
        yield f"{arm}_value_second", next(ranked)


def _measure_batch(deals, bundles, output, torch):
    scorers = {arm: prepare_legal_move_scorer(bundles[arm]) for arm in ("frozen", "shared_encoder")}

    def choose(board):
        return _choose_branches(board, bundles, scorers, torch)

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_search_selected_deal(seed, output, STAGED_METHODS, choose))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    return rows


def _compare(manifest_path, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw, bundles = _read_frozen(manifest_path, torch)
    rows = _measure_batch(RESERVED_HOLDOUT, bundles, output, torch)
    return {"inputs": {"frozen_manifest": _reference(manifest_path, raw, target)}, "deals": RESERVED_HOLDOUT,
            "settings": SEARCH_SETTINGS, "selectors": _design()["selectors"],
            "summary": _summarize(rows, methods=METHODS, pairs=PAIRS), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    freeze = stages.add_parser("freeze")
    freeze.add_argument("--fold-verification", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    compare = stages.add_parser("compare")
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.stage == "freeze":
            target = args.output_dir / "manifest.json"
            write_json(target, _freeze(args.fold_verification, args.output_dir))
        else:
            target = args.output_dir / "comparison.json"
            write_json(target, _compare(args.manifest, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening value holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
