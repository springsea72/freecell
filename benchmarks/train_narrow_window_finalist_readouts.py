"""Fit deal-grouped 40/60-node readouts before opening the separate review labels."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_narrow_window_finalist_labels as labels
from benchmarks import train_opening_pause_budget_values as training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_eight_opening_pause_heads import _ranks
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.train_matched_finalist_readout import _coefficients
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from learned_policy import _import_torch, load_checkpoint
from opening_probe_search import score_joint_opening_finalists


EARLIER, LATER = STAGES = tuple(map(str, labels.STAGES))
CONTROL = "current_both"
METHODS = {CONTROL: (), "fit_40": (EARLIER,), "fit_60": (LATER,), "fit_both": STAGES}
PAIRWISE = "within_deal_pairwise"
WEIGHTS = "readouts.json"
SETTINGS = {
    **{key: training.SETTINGS[key] for key in ("epochs", "learning_rate", "weight_decay", "training_seed",
                                              "optimizer", "initial_head", "pairwise_weighting", "folds")},
    "feature_stages": list(labels.STAGES), "target_nodes": labels.CAP, "partition_unit": "deal_seed",
    "method": PAIRWISE, "fold_strata": "mixed_outcome_deal", "review_after_freeze": True,
    "current_scores": {EARLIER: "learned_value", LATER: "frozen_value"},
    "selection_order": ["out_of_fold_joint_top_one_desc", "out_of_fold_lost_current_top_one_asc",
                        "out_of_fold_joint_correct_pairs_desc", "candidate_order"],
    "candidate_order": [method for method in METHODS if method != CONTROL],
}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    parts = report["partitions"]
    counts = sum(part["candidates"] for part in parts.values())
    snapshots = sum(stats["positive"] + stats["negative"] for part in parts.values() for stats in part["stages"].values())
    if (
        report["settings"] != labels.SETTINGS or report["reserved_validation_deals"] != labels.RESERVED
        or set(parts) != set(labels.PARTITIONS) or any(parts[name]["source_deals"] != seeds for name, seeds in labels.PARTITIONS.items())
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["terminal_labels_reproduced"] != counts or receipt["snapshots_reproduced"] != snapshots
        or receipt["review_winning_labels_matched"] != parts["review"]["winning_candidates"]
    ):
        raise ValueError("expected verified, disjoint label data and a frozen encoder")
    checkpoint, payload = read_file_reference(source, report["inputs"]["encoder_checkpoint"])
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(training.TRAINING_SEED)
    value, _ = load_checkpoint(checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["shared_encoder"])
    original = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    return source, report, value, torch, original, {"labels": evidence, "encoder_checkpoint": _reference(checkpoint, payload, target)}


def _partition(source, name, partition, value, torch):
    path, raw = read_file_reference(source, partition["labels"])
    if path.resolve() != (source.parent / f"{name}_finalist_pauses.jsonl").resolve():
        raise ValueError("each partition must use its own fingerprinted label file")
    grouped = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        grouped[row["seed"]].append(row)
    if list(grouped) != sorted(grouped) or not set(grouped) <= set(labels.PARTITIONS[name]) or (
        {**labels._summaries(list(grouped.values())), "source_deals": partition["source_deals"], "labels": partition["labels"]} != partition
    ):
        raise ValueError("partition labels do not reproduce the verified seed groups and pairs")
    return training._encode_deals(grouped, value, torch, stages=STAGES)


def _scores(deal, heads, torch, *, independent):
    current = {EARLIER: [row["snapshots"][EARLIER]["learned_value"] for row in deal["rows"]],
               LATER: deal["baseline"][LATER]}
    with torch.inference_mode():
        updated = {
            stage: (torch.nn.functional.linear(deal["features"][stage], head.weight, head.bias) if independent
                    else head(deal["features"][stage])).flatten().tolist()
            for stage, head in heads.items()
        }
    if any(not isfinite(score) for bundle in (current, updated) for values in bundle.values() for score in values):
        raise ValueError("a finalist readout produced a nonfinite score")
    return {method: {stage: updated[stage] if stage in changed else current[stage] for stage in STAGES}
            for method, changed in METHODS.items()}


def _panel(indices, scores, winners, candidates):
    # Use positions in the original eight-candidate shortlist as the joint tie break.
    positions = [position for position, index in enumerate(indices) if index in candidates]
    subset = [indices[position] for position in positions]
    results = {}
    for method, stages in scores.items():
        earlier, later = ([stages[stage][position] for position in positions] for stage in STAGES)
        joint_scores = score_joint_opening_finalists(positions, earlier, later)
        results[method] = _ranks(subset, joint_scores, [index for index in winners if index in candidates])
    return results


def _evaluate(seed, deal, scores):
    indices = [row["index"] for row in deal["rows"]]
    winners = [row["index"] for row in deal["rows"] if row["outcome"]["solved"]]
    methods = {method: {stage: _ranks(indices, values, winners) for stage, values in stages.items()}
               for method, stages in scores.items()}
    for method, joint in _panel(indices, scores, winners, indices).items():
        methods[method]["joint"] = joint
    return {"seed": seed, "indices": indices, "winning_indices": winners, "methods": methods}


def _summary(rows):
    modes = (*STAGES, "joint")
    result = {}
    for method in METHODS:
        result[method] = {}
        for mode in modes:
            ranks = [row["methods"][method][mode] for row in rows]
            best = {str(row["seed"]): min(rank["winner_ranks"].values())
                    for row, rank in zip(rows, ranks, strict=True) if rank["winner_ranks"]}
            pairs = {key: sum(rank["same_deal_pairs"][key] for rank in ranks)
                     for key in ("won_ranked_higher", "tied", "won_ranked_lower")}
            result[method][mode] = {"best_winner_ranks": best, "same_deal_pairs": pairs,
                                    "top_one_seeds": [int(seed) for seed, rank in best.items() if rank == 1]}
    return result


def _select(summary):
    control = set(summary[CONTROL]["joint"]["top_one_seeds"])
    options = SETTINGS["candidate_order"]

    def key(method):
        joint = summary[method]["joint"]
        return (-len(joint["top_one_seeds"]), len(control - set(joint["top_one_seeds"])),
                -joint["same_deal_pairs"]["won_ranked_higher"], options.index(method))

    return min(options, key=key)


def _fit(fit, value, torch, *, independent):
    mixed = {seed for seed, deal in fit.items() if any(row["outcome"]["solved"] for row in deal["rows"])}
    original = value.model.state_value
    folds = training._folds(fit, expected_positive=len(mixed))
    heads_by_fold, scored = [], {}
    for fold in folds:
        training_seeds, validation = set(fold["training_seeds"]), set(fold["validation_seeds"])
        if training_seeds & validation or training_seeds | validation != set(fit) or validation & scored.keys():
            raise ValueError("a fold leaks, repeats, or omits fitting seeds")
        fold["validation_pair_seeds"] = sorted(validation & mixed)
        heads = {stage: training._fit(original, fit, fold["training_seeds"], stage, PAIRWISE, torch) for stage in STAGES}
        heads_by_fold.append({"fold": fold["fold"], "stages": {stage: _coefficients(head) for stage, head in heads.items()}})
        for seed in fold["validation_seeds"]:
            scores = _scores(fit[seed], heads, torch, independent=independent)
            scored[seed] = _evaluate(seed, fit[seed], scores)
        print(f"evaluated held-out deals for fold {fold['fold']}/{len(folds)}", file=sys.stderr, flush=True)
    if scored.keys() != fit.keys():
        raise ValueError("the four held-out seed folds must cover the complete fitting partition")
    rows = [scored[seed] for seed in fit]
    summary = _summary(rows)
    final = {stage: training._fit(original, fit, list(fit), stage, PAIRWISE, torch) for stage in STAGES}
    exported = {"version": 1, "method": PAIRWISE, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"],
                "training_seeds": list(fit), "training_pair_seeds": sorted(mixed), "selected_configuration": _select(summary),
                "fold_heads": heads_by_fold, "stages": {stage: _coefficients(head) for stage, head in final.items()}}
    return folds, rows, summary, exported


def _review_cases(source, label_report, review, heads, torch, *, independent):
    _, raw = read_file_reference(source, label_report["inputs"]["review_promotion_slots"]["report"])
    archive = json.loads(raw)
    rows = []
    for old, (seed, deal) in zip(archive["cases"], review.items(), strict=True):
        scores = _scores(deal, heads, torch, independent=independent)
        row = _evaluate(seed, deal, scores)
        indices, winners = row["indices"], row["winning_indices"]
        if old["seed"] != seed or sorted(old["winning_indices"]) != sorted(winners) or old["shortlist"] != indices:
            raise ValueError("the isolated review labels do not reproduce the verified shortlist")
        groups = [("archived_finalists", old["baseline_promoted"], old["baseline_selected"])]
        groups.extend((f"forced_{arm['inserted_index']}_{arm['slot']}", arm["planned_finalists"], arm["trial"]["probes"]["selected_index"])
                      for arm in old["replacements"])
        finalists = {}
        for name, candidates, selected in groups:
            ranked = _panel(indices, scores, winners, candidates)
            if ranked[CONTROL]["ranking"][0] != selected:
                raise ValueError("the current joint scores do not reproduce the archived terminal selection")
            finalists[name] = ranked
        rows.append({**row, "selected_route": old["selected_route"], "finalist_panels": finalists})
    return rows


def _build(verification, target, *, reported=None, duplicate=None):
    source, report, value, torch, original, refs = _inputs(verification, target)
    fit = _partition(source, "fit", report["partitions"]["fit"], value, torch)
    folds, fitting, fit_summary, weights = _fit(fit, value, torch, independent=reported is not None)
    if reported is None:
        target.parent.mkdir(parents=True, exist_ok=False)
        path = target.parent / WEIGHTS
        write_json(path, weights)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, reported["readouts"], WEIGHTS)
        if weights != json.loads(raw):
            raise ValueError("the frozen fit and fold weights differ before opening review data")
    frozen = json.loads(raw)
    heads = {stage: _load_head(value.model.state_value, frozen["stages"][stage], torch) for stage in STAGES}
    print("locked the fold-selected configuration and both full-fit weights before reading review labels", file=sys.stderr, flush=True)
    review = _partition(source, "review", report["partitions"]["review"], value, torch)
    if fit.keys() & review.keys() or (fit.keys() | review.keys()) & set(labels.RESERVED):
        raise ValueError("the fitting and review seeds overlap each other or the reservation")
    review_rows = _review_cases(source, report, review, heads, torch, independent=reported is not None)
    if any(not torch.equal(params, original[name]) for name, params in value.model.state_dict().items()):
        raise ValueError("the fitting process modified the frozen encoder or baseline weights")
    return {"inputs": refs, "settings": SETTINGS, "readouts": _reference(path, raw, target), "folds": folds,
            "selected_configuration": frozen["selected_configuration"], "reserved_validation_deals": labels.RESERVED,
            "fit_out_of_fold": {"cases": fitting, "summary": fit_summary},
            "review": {"cases": review_rows, "summary": _summary(review_rows)}}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical readout reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["labels"]["verification"])
    if _build(proof, comparison, reported=report, duplicate=duplicate) != report:
        raise ValueError("the independently rescored folds, review rankings or locked settings differ")
    review = report["review"]["cases"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True, "byte_identical_files": 2,
            "summary_independently_recounted": True, "frozen_encoder_verified": True,
            "training_review_and_reservation_disjointness_verified": True,
            "configuration_and_weights_reproduced_before_review": True, "folds_reproduced": len(report["folds"]),
            "fit_deals_reproduced": len(report["fit_out_of_fold"]["cases"]), "review_deals_reproduced": len(review),
            "review_finalist_panels_reproduced": sum(len(row["finalist_panels"]) for row in review)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified fitting and observer label partitions")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, _build(args.verification.resolve(), comparison)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"narrow-window finalist readout fit failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
