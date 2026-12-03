"""Fit a 40-node finalist readout, freeze it, and rank the isolated observed review."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_opening_finalist_40_labels as labels
from benchmarks import train_opening_pause_budget_values as training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_eight_opening_pause_heads import _ranks
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from learned_policy import _import_torch, load_checkpoint


STAGE = str(labels.PROBE)
METHOD = "within_deal_pairwise"
FROZEN, LEARNED = METHODS = ("frozen_40", "learned_40")
WEIGHTS_FILE = "readout.json"
SETTINGS = {key: training.SETTINGS[key] for key in ("epochs", "learning_rate", "weight_decay", "training_seed",
                                                   "optimizer", "initial_head", "pairwise_weighting")}
SETTINGS.update({"method": METHOD, "feature_stages": [STAGE], "target_nodes": labels.CAP,
                 "evaluation": "chronological_observed_review_after_freeze", "partition_unit": "deal_seed",
                 "ranking_scope": "all_eight_original_shortlist_candidates", "tie_break": "original_shortlist_order"})


def _inputs(verification, target):
    source, manifest, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    partitions = manifest["partitions"]
    if (manifest["settings"] != labels.SETTINGS or manifest["later_observed_deals"] != labels.LATER_OBSERVED
            or manifest["reserved_validation_deals"] != labels.RESERVED or set(partitions) != set(labels.PARTITIONS)
            or any(partitions[name]["source_deals"] != seeds for name, seeds in labels.PARTITIONS.items())
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected verified 40-node labels and the isolated deal ranges")
    encoder = manifest["inputs"]["encoder_checkpoint"]
    checkpoint, payload = read_file_reference(source, encoder)
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, digest = load_checkpoint(checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["shared_encoder"])
    return source, partitions, receipt, value, torch, digest, {"labels": evidence,
                                                             "encoder_checkpoint": _reference(checkpoint, payload, target)}


def _partition(source, name, partition, value, torch):
    reference = partition["labels"]
    expected = source.parent.resolve() / f"{name}_finalist_pauses.jsonl"
    if (source.parent / reference["path"]).resolve() != expected:
        raise ValueError(f"{name} labels must come from their own archived file")
    path, payload = read_file_reference(source, reference)
    grouped = defaultdict(list)
    for line in payload.splitlines():
        row = json.loads(line)
        grouped[row["seed"]].append(row)
    if (not set(grouped).issubset(labels.PARTITIONS[name]) or len(grouped) != partition["model_branches"]
            or sum(map(len, grouped.values())) != partition["candidates"]
            or any(len({row["index"] for row in rows}) != len(rows) for rows in grouped.values())):
        raise ValueError(f"{name} labels do not cover the verified original candidates by deal")
    encoded = training._encode_deals(grouped, value, torch, stages=(STAGE,))
    summaries = [labels._deal_summary(rows) for rows in grouped.values()]
    if (summaries != partition["cases"]
            or sum(row["usable_pairs"] for row in summaries) != partition["usable_pairs"]
            or [row["seed"] for row in summaries if row["usable_pairs"]] != partition["seeds_with_usable_pairs"]):
        raise ValueError(f"{name} labels do not reproduce the verified rankings and pairs")
    return path, encoded


def _fit(value, torch, fitting, digest, partition):
    pair_seeds = partition["seeds_with_usable_pairs"]
    if not pair_seeds:
        raise ValueError("the fitting partition contains no within-deal win/loss pairs")
    torch.manual_seed(training.TRAINING_SEED)
    frozen = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    head = training._fit(value.model.state_value, fitting, list(fitting), STAGE, METHOD, torch)
    if any(not torch.equal(tensor, frozen[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("fitting changed the frozen network")
    weights = {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item()}
    if not all(map(isfinite, [*weights["weight"], weights["bias"]])):
        raise ValueError("the learned readout contains nonfinite coefficients")
    return {"version": 1, "method": METHOD, "encoder_sha256": digest, "epochs": training.EPOCHS,
            "training_seeds": list(fitting), "training_pair_seeds": pair_seeds, "training_pairs": partition["usable_pairs"],
            "stages": {STAGE: weights}}


def _evaluate(deals, value, torch, weights, *, fixed):
    head = _load_head(value.model.state_value, weights["stages"][STAGE], torch)
    cases = []
    for seed, deal in deals.items():
        features = deal["features"][STAGE]
        with torch.inference_mode():
            logits = torch.nn.functional.linear(features, head.weight, head.bias) if fixed else head(features)
            scores = logits.flatten().tolist()
        if not all(map(isfinite, scores)):
            raise ValueError(f"deal {seed}: learned scores are nonfinite")
        indices = [row["index"] for row in deal["rows"]]
        winners = [row["index"] for row in deal["rows"] if row["outcome"]["solved"]]
        cases.append({"seed": seed, "winning_indices": winners,
                      FROZEN: _ranks(indices, deal["baseline"][STAGE], winners), LEARNED: _ranks(indices, scores, winners)})
    return cases


def _summary(cases):
    methods = {}
    for method in METHODS:
        methods[method] = {f"top_{limit}_covered_seeds": [row["seed"] for row in cases
                                                       if any(rank <= limit for rank in row[method]["winner_ranks"].values())]
                           for limit in (1, 2, 3)}
        methods[method]["same_deal_pairs"] = {key: sum(row[method]["same_deal_pairs"][key] for row in cases)
                                             for key in ("won_ranked_higher", "tied", "won_ranked_lower")}
    return {"model_branches": len(cases), "methods": methods,
            "changed_top_seeds": [row["seed"] for row in cases if row[FROZEN]["ranking"][0] != row[LEARNED]["ranking"][0]]}


def _report(source, partitions, receipt, value, torch, fitting_path, fitting, evidence, weight_ref, weights, *, fixed):
    print("40-node readout frozen; opening the isolated 8401–8450 review", file=sys.stderr, flush=True)
    review_path, review = _partition(source, "review", partitions["review"], value, torch)
    known, later, reserved = set(fitting) | set(review), set(labels.LATER_OBSERVED), set(labels.RESERVED)
    if (same_file_path(fitting_path, review_path) or fitting.keys() & review.keys()
            or known & (later | reserved) or later & reserved):
        raise ValueError("the fitting, review, later-observed and reserved deals must be isolated")
    if (receipt["usable_pairs_recounted"] != {name: part["usable_pairs"] for name, part in partitions.items()}
            or receipt["terminal_labels_reproduced"] != sum(part["candidates"] for part in partitions.values())
            or receipt["snapshots_reproduced"] != sum(part["pause_count"] for part in partitions.values())):
        raise ValueError("the datasets do not match the independent label verification")
    cases = {name: _evaluate(deals, value, torch, weights, fixed=fixed) for name, deals in (("fit", fitting), ("review", review))}
    return {"inputs": evidence, "settings": SETTINGS, "readout": weight_ref, "fit_source_deals": labels.PARTITIONS["fit"],
            "review_source_deals": labels.PARTITIONS["review"], "later_observed_deals": labels.LATER_OBSERVED,
            "reserved_validation_deals": labels.RESERVED, "cases": cases,
            "summary": {name: _summary(rows) for name, rows in cases.items()}}


def run(verification, output):
    target = output / "comparison.json"
    source, partitions, receipt, value, torch, digest, evidence = _inputs(verification, target)
    fitting_path, fitting = _partition(source, "fit", partitions["fit"], value, torch)
    weights = _fit(value, torch, fitting, digest, partitions["fit"])
    output.mkdir(parents=True, exist_ok=False)
    path = output / WEIGHTS_FILE
    write_json(path, weights)
    frozen = path.read_bytes()
    return _report(source, partitions, receipt, value, torch, fitting_path, fitting, evidence,
                   _reference(path, frozen, target), json.loads(frozen), fixed=False)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical scoring reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["labels"]["verification"])
    source, partitions, receipt, value, torch, digest, evidence = _inputs(verification, comparison)
    fitting_path, fitting = _partition(source, "fit", partitions["fit"], value, torch)
    weights = _fit(value, torch, fitting, digest, partitions["fit"])
    path, frozen = _reproduction_file(comparison, reproduction, report["readout"], WEIGHTS_FILE)
    if weights != json.loads(frozen):
        raise ValueError("the readout did not reproduce before opening the review")
    rebuilt = _report(source, partitions, receipt, value, torch, fitting_path, fitting, evidence,
                      _reference(path, frozen, comparison), weights, fixed=True)
    if rebuilt != report:
        raise ValueError("the independently rescored rankings or inputs differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "frozen_encoder_verified": True,
            "training_review_and_reservation_disjointness_verified": True, "readout_reproduced_before_review": True,
            "fit_deals_reproduced": len(fitting), "review_deals_reproduced": len(report["cases"]["review"]),
            "comparison_scores_reproduced": len(METHODS) * receipt["snapshots_reproduced"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified, partitioned 40-node finalist labels")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"40-node finalist readout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
