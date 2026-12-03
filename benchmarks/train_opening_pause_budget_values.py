"""Fit paused-position budget readouts using deal-level folds."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.build_opening_pause_budget_labels import RESERVED, SETTINGS as LABEL_SETTINGS, VERSION as LABEL_VERSION
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.train_opening_budget_values import LEARNING_RATE, TRAINING_SEED, WEIGHT_DECAY
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from learned_policy import _import_torch, load_checkpoint
from policy_features import state_to_features


STAGES = ("20", "50")
METHODS = ("balanced_bce", "within_deal_pairwise")
EPOCHS = 40
SETTINGS = {
    "feature_stages": list(STAGES), "target_nodes": LABEL_SETTINGS["target_nodes"], "methods": list(METHODS),
    "epochs": EPOCHS, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "training_seed": TRAINING_SEED,
    "optimizer": "Adam", "initial_head": "frozen_state_value", "bce_weighting": "deal_equal_then_class_balanced",
    "pairwise_weighting": "mixed_deal_equal_then_pair_average", "folds": 4,
    "selection_order": ["out_of_fold_wins_descending", "out_of_fold_top_two_coverage_descending", "method_order"],
}


def _inputs(verification, target):
    proof_raw = verification.read_bytes()
    proof = json.loads(proof_raw)
    path, raw = read_file_reference(verification, proof["manifest"])
    manifest = json.loads(raw)
    training, review = (manifest["partitions"][name]["seeds"] for name in ("training", "review"))
    reserved = set(range(RESERVED[0], RESERVED[1] + 1))
    if (manifest["version"] != LABEL_VERSION or manifest["settings"] != LABEL_SETTINGS
            or manifest["reserved_seed_range"] != list(RESERVED) or (len(training), len(review)) != (38, 71)
            or set(training) & set(review) or reserved & (set(training) | set(review))
            or proof["deals"] != 109 or proof["reserved_deals_excluded"] != 50
            or not all(proof[k] for k in ("summary_independently_recounted", "partition_seed_disjointness_verified",
                                          "snapshot_input_fields_checked", "byte_identical_reproduction"))):
        raise ValueError("the pause-label archive does not match the verified training design")
    frozen, frozen_raw = read_file_reference(path, manifest["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, frozen_raw, set(training) | set(review) | reserved)
    expected = CHECKPOINT_DIGESTS["shared_encoder"]
    ref = json.loads(frozen_raw)["checkpoints"]["shared_encoder"]
    checkpoint, payload = read_file_reference(frozen, ref)
    if ref["sha256"] != expected:
        raise ValueError("the pause-label archive uses a different state encoder")
    value, _ = load_checkpoint(checkpoint, "cpu", expected_sha256=expected)
    if any(value.metadata["data_split"][key] != seeds for key, seeds in ref["data_split"].items()):
        raise ValueError("the encoder uses a different frozen data split")
    return path, manifest, value, {"labels": _reference(path, raw, target),
        "label_verification": _reference(verification, proof_raw, target), "frozen_manifest": _reference(frozen, frozen_raw, target),
        "encoder_checkpoint": _reference(checkpoint, payload, target)}


def _partition(name, manifest_path, manifest, value, torch):
    summary = manifest["partitions"][name]
    _, raw = read_file_reference(manifest_path, summary["file"])
    grouped = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        grouped[row["seed"]].append(row)
    if list(grouped) != summary["seeds"] or sum(map(len, grouped.values())) != summary["candidates"]:
        raise ValueError(f"{name} does not have the verified deal coverage")
    result = _encode_deals(grouped, value, torch)
    positive = {seed: sum(row["outcome"]["solved"] for row in deal["rows"]) for seed, deal in result.items()}
    if (sum(positive.values()) != summary["winning_candidates"]
            or [seed for seed, count in positive.items() if count] != summary["recoverable_seeds"]):
        raise ValueError(f"{name} does not reproduce the verified labels")
    return result


def _encode_deals(grouped, value, torch, *, stages=STAGES):
    result = {}
    for seed, rows in grouped.items():
        if (len(rows) != 8 or [row["probe_order"] for row in rows] != list(range(1, 9))
                or len({row["symmetry_class"] for row in rows}) != 8
                or any(row["snapshots"][stage] is None or row["probes"][stage]["reason"] != "max_nodes_exceeded"
                       for row in rows for stage in stages)):
            raise ValueError(f"seed {seed} does not contain eight paired pause snapshots")
        snapshots, baseline = {}, {}
        for stage in stages:
            raw_features = torch.tensor([state_to_features(row["snapshots"][stage]["state"]) for row in rows], dtype=torch.float32)
            with torch.no_grad():
                snapshots[stage] = value.model.state_encoder(raw_features)
                verified = value.model.state_value(snapshots[stage]).flatten().tolist()
            baseline[stage] = [row["snapshots"][stage]["frozen_value"] for row in rows]
            if any(not isfinite(actual) or not isfinite(expected) or abs(actual - expected) > 1e-6
                   for actual, expected in zip(verified, baseline[stage], strict=True)):
                raise ValueError(f"seed {seed} does not reproduce the frozen pause values")
        result[seed] = {"rows": rows, "features": snapshots, "baseline": baseline}
    return result


def _folds(deals, *, expected_positive=4):
    positive = [seed for seed, deal in deals.items() if any(row["outcome"]["solved"] for row in deal["rows"])]
    if len(positive) != expected_positive:
        raise ValueError(f"expected {expected_positive} positive training deals")
    ordered = positive + sorted(set(deals) - set(positive))
    return [{"fold": index + 1, "validation_seeds": sorted(ordered[index::4]),
             "training_seeds": sorted(set(deals) - set(ordered[index::4]))} for index in range(4)]


def _fit(initial, deals, seeds, stage, method, torch, *, fixed_logits=None):
    head = deepcopy(initial)
    features = torch.cat([deals[seed]["features"][stage] for seed in seeds])
    offsets = torch.cat([fixed_logits[seed] for seed in seeds]) if fixed_logits is not None else None
    labels = torch.tensor([float(row["outcome"]["solved"]) for seed in seeds for row in deals[seed]["rows"]])
    per_deal = torch.tensor([1 / len(deals[seed]["rows"]) for seed in seeds for _ in deals[seed]["rows"]])
    positive, negative = per_deal[labels == 1].sum(), per_deal[labels == 0].sum()
    if not positive > 0 or not negative > 0:
        raise ValueError("the fitting set lacks both winning and losing candidates")
    weights = torch.where(labels == 1, per_deal / (2 * positive), per_deal / (2 * negative))
    pairs = []
    offset = 0
    for seed in seeds:
        rows = deals[seed]["rows"]
        won = [offset + i for i, row in enumerate(rows) if row["outcome"]["solved"]]
        lost = [offset + i for i, row in enumerate(rows) if not row["outcome"]["solved"]]
        if won and lost:
            pairs.append((torch.tensor(won), torch.tensor(lost)))
        offset += len(rows)

    optimizer = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        logits = head(features).flatten()
        if offsets is not None:
            logits = logits + offsets
        if method == "balanced_bce":
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, weight=weights, reduction="sum")
        else:
            loss = torch.stack([torch.nn.functional.softplus(logits[n][None, :] - logits[p][:, None]).mean()
                                for p, n in pairs]).mean()
        loss.backward()
        optimizer.step()
    if all(torch.equal(p, ref) for p, ref in zip(head.parameters(), initial.parameters(), strict=True)):
        raise ValueError("the budget head did not update")
    return head.eval()


def _decision(deal, scores):
    rows = deal["rows"]
    top = sorted(range(len(rows)), key=lambda i: (-scores["20"][i], i))[:2]
    choice = min(top, key=lambda i: (-scores["50"][i], i))
    outcome = rows[choice]["outcome"]
    expanded = sum(row["probes"]["20"]["expanded_nodes"] for row in rows)
    expanded += sum(rows[i]["probes"]["50"]["expanded_nodes"] - rows[i]["probes"]["20"]["expanded_nodes"] for i in top)
    expanded += outcome["expanded_nodes"] - rows[choice]["probes"]["50"]["expanded_nodes"]
    return {"advanced_indices": [rows[i]["index"] for i in top], "selected_index": rows[choice]["index"],
            "covered_by_top_two": any(rows[i]["outcome"]["solved"] for i in top),
            "solved": outcome["solved"], "expanded_nodes": expanded}


def _predict(heads, deal, torch):
    with torch.inference_mode():
        scores = {stage: heads[stage](deal["features"][stage]).flatten().tolist() for stage in STAGES}
    if any(not isfinite(score) for values in scores.values() for score in values):
        raise ValueError("the budget head returned a nonfinite score")
    return {"scores": scores, "decision": _decision(deal, scores)}


def _summarize(records):
    return {"winning_seeds": [seed for seed in sorted(records) if records[seed]["solved"]],
            "top_two_covered_seeds": [seed for seed in sorted(records) if records[seed]["covered_by_top_two"]],
            "expanded_nodes": sum(row["expanded_nodes"] for row in records.values())}


def _frozen(deals):
    return {seed: _decision(deal, deal["baseline"]) for seed, deal in deals.items()}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    target = output / "comparison.json"
    path, manifest, value, refs = _inputs(verification, target)
    original = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    training = _partition("training", path, manifest, value, torch)
    folds = _folds(training)
    predicted = {m: {} for m in METHODS}
    for fold in folds:
        for method in METHODS:
            heads = {stage: _fit(value.model.state_value, training, fold["training_seeds"], stage, method, torch) for stage in STAGES}
            for seed in fold["validation_seeds"]:
                predicted[method][seed] = _predict(heads, training[seed], torch)
        print(f"scored fold {fold['fold']}/4", file=sys.stderr, flush=True)
    for records in predicted.values():
        if records.keys() != training.keys():
            raise ValueError("out-of-fold predictions did not cover all training deals")
    summaries = {m: _summarize({seed: row["decision"] for seed, row in records.items()}) for m, records in predicted.items()}
    selected = min(METHODS, key=lambda m: (-len(summaries[m]["winning_seeds"]), -len(summaries[m]["top_two_covered_seeds"])))
    heads = {stage: _fit(value.model.state_value, training, list(training), stage, selected, torch) for stage in STAGES}
    weights = {stage: {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item()}
               for stage, head in heads.items()}
    output.mkdir(parents=True, exist_ok=False)
    head_file = output / "readouts.json"
    write_json(head_file, {"version": 1, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"],
                           "training_seeds": list(training), "method": selected, "epochs": EPOCHS, "stages": weights})
    readout = _reference(head_file, head_file.read_bytes(), target)
    print(f"froze {selected} before reading review", file=sys.stderr, flush=True)

    review = _partition("review", path, manifest, value, torch)
    if training.keys() & review.keys() or (len(training), len(review)) != (38, 71):
        raise ValueError("training and review partitions overlap or are incomplete")
    frozen = _frozen(review)
    decisions = {seed: _predict(heads, deal, torch) for seed, deal in review.items()}
    base, fitted = _summarize(frozen), _summarize({seed: row["decision"] for seed, row in decisions.items()})
    if any(not torch.equal(tensor, original[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("training modified the frozen encoder, action head or original state value")
    return {"inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)},
            "folds": folds, "training_seeds": list(training), "review_seeds": list(review), "reserved_seed_range": list(RESERVED),
            "selected_method": selected, "readouts": readout,
            "calibration": {"out_of_fold": predicted, "summary": summaries, "frozen": _summarize(_frozen(training))},
            "review": {"frozen_choices": frozen, "learned_choices": decisions, "summary": {"frozen": base, "learned": fitted},
                       "paired": {"frozen_only": sorted(set(base["winning_seeds"]) - set(fitted["winning_seeds"])),
                                  "learned_only": sorted(set(fitted["winning_seeds"]) - set(base["winning_seeds"]))}}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pause value fitting failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
