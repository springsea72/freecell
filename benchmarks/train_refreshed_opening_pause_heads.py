"""Refit paired opening readouts, then review observed deals 8401–8450 separately."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_head_agreement_holdout_successors as observed
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import build_eight_opening_pause_review as labels
from benchmarks import compare_eight_opening_pause_heads as prior
from benchmarks import train_opening_pause_budget_values as training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json, write_jsonl


FROZEN, HISTORICAL, UPDATED = METHODS = ("frozen", "historical", "updated")
PAIRWISE = "within_deal_pairwise"
WEIGHTS_FILE, LABEL_FILE = "readouts.json", "review_shortlist_pauses.jsonl"
REVIEW_DEALS, RESERVED = observed.holdout.DEALS, observed.holdout.RESERVED
SETTINGS = {key: training.SETTINGS[key] for key in ("feature_stages", "target_nodes", "epochs", "learning_rate", "weight_decay",
                                                   "training_seed", "optimizer", "initial_head", "pairwise_weighting")}
SETTINGS.update({"method": PAIRWISE, "evaluation": "chronological_observed_review_after_freeze", "unit_of_partition": "deal_seed",
                 "historical_partitions_used_for_fit": ["training", "review"]})


def _training_inputs(recent_proof, historic_proof, target):
    groups, routing, encoder, recent_ref = prior._review_input(recent_proof, target)
    value, _, torch = routing._opening_models()
    recent = training._encode_deals({group[0]["seed"]: group for group in groups}, value, torch)
    historical, metadata, refs = prior._historical_input(historic_proof, target, encoder, set(recent))
    fit_path, fit_raw = read_file_reference(target, refs["historical_fit"]["report"])
    fit = json.loads(fit_raw)
    manifest_path, manifest_raw = read_file_reference(fit_path, fit["inputs"]["labels"])
    manifest = json.loads(manifest_raw)
    partitions = {name: training._partition(name, manifest_path, manifest, value, torch) for name in SETTINGS["historical_partitions_used_for_fit"]}
    historical_deals = {seed: row for partition in partitions.values() for seed, row in partition.items()}
    if (list(partitions["training"]) != metadata["training_deals"] or list(partitions["review"]) != metadata["historical_review_deals"]
            or historical_deals.keys() & recent.keys() or set(historical_deals.keys() | recent.keys()).intersection(REVIEW_DEALS + RESERVED)):
        raise ValueError("the training deals overlap each other, the observed review or the protected reservation")
    provenance = {"historical_training": list(partitions["training"]), "historical_review_used_for_fit": list(partitions["review"]),
                  "recent_training": list(recent)}
    return routing, value, torch, {**historical_deals, **recent}, historical, encoder, provenance, {"recent_labels": recent_ref, **refs}


def _fit(value, torch, fitting, encoder, provenance):
    torch.manual_seed(training.TRAINING_SEED)
    checkpoint = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    heads = {stage: training._fit(value.model.state_value, fitting, list(fitting), stage, PAIRWISE, torch) for stage in training.STAGES}
    if any(not torch.equal(tensor, checkpoint[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("fitting changed the frozen encoder or its original heads")
    return {"version": 1, "method": PAIRWISE, "encoder_sha256": encoder, "epochs": training.EPOCHS,
            "training_seeds": list(fitting), "training_partitions": provenance,
            "stages": {stage: {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item()} for stage, head in heads.items()}}


def _review_inputs(verification, target, training_context):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    holdout_proof = read_file_reference(source, report["inputs"]["agreement_holdout"]["verification"])[0]
    _, routing, _, branches, refs = observed._inputs(holdout_proof, source)
    rows = report["cases"]
    summary = observed._summary(rows)
    if (report["inputs"] != refs or report["settings"] != observed.SETTINGS or report["source_deals"] != REVIEW_DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != summary
            or [row["seed"] for row in rows] != [branch["seed"] for branch in branches] or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["fixed_budget_outcomes_reproduced"] != summary["legal_coordinates"] * len(scan.BUDGETS)
            or any(not same_file_path(getattr(training_context, key), getattr(routing, key)) for key in ("value_checkpoint", "action_checkpoint"))):
        raise ValueError("expected an isolated, verified review scan with the same frozen models")
    cases = [(source, row, branch["methods"][observed.holdout.CONTROL]) for row, branch in zip(rows, branches, strict=True)]
    return cases, evidence


def _evaluate(groups, value, torch, historical, updated):
    review = training._encode_deals({group[0]["seed"]: group for group in groups}, value, torch)
    heads = {method: {stage: _load_head(value.model.state_value, weights, torch) for stage, weights in readouts.items()}
             for method, readouts in ((HISTORICAL, historical), (UPDATED, updated))}
    cases = []
    for seed, deal in review.items():
        rows = deal["rows"]
        indices = [row["index"] for row in rows]
        winners = [row["index"] for row in rows if row["outcome"]["solved"]]
        decisions = {FROZEN: training._decision(deal, deal["baseline"])}
        scores = {FROZEN: deal["baseline"]}
        for method, head in heads.items():
            predicted = training._predict(head, deal, torch)
            scores[method], decisions[method] = predicted["scores"], predicted["decision"]
        ranks = {stage: {method: prior._ranks(indices, current[stage], winners) for method, current in scores.items()}
                 for stage in training.STAGES}
        cases.append({"seed": seed, "winning_indices": winners, "stages": ranks, "decisions": decisions})
    return cases


def _summary(cases):
    summary = {"ranks": {}, "terminal_replay": {}, "terminal_wins_vs_frozen": {}}
    for stage in training.STAGES:
        result = {}
        for method in METHODS:
            stats = [(row["seed"], row["stages"][stage][method]) for row in cases]
            result[method] = {f"top_{limit}": [seed for seed, record in stats if any(rank <= limit for rank in record["winner_ranks"].values())]
                              for limit in (1, 2)}
            result[method]["same_deal_pairs"] = {key: sum(record["same_deal_pairs"][key] for _, record in stats)
                                                   for key in ("won_ranked_higher", "tied", "won_ranked_lower")}
        summary["ranks"][stage] = result
    outcomes = {method: training._summarize({row["seed"]: row["decisions"][method] for row in cases}) for method in METHODS}
    summary["terminal_replay"] = outcomes
    summary["terminal_wins_vs_frozen"] = {method: prior._paired_seeds(outcomes[FROZEN]["winning_seeds"], outcomes[method]["winning_seeds"])
                                         for method in (HISTORICAL, UPDATED)}
    return summary


def _report(cases, fitting, groups, refs, weights, dataset):
    train_rows = [row for deal in fitting.values() for row in deal["rows"]]
    return {"inputs": refs, "settings": SETTINGS, "readouts": weights, "review_dataset": dataset,
            "training_seeds": list(fitting), "training_candidates": len(train_rows),
            "winning_training_candidates": sum(row["outcome"]["solved"] for row in train_rows),
            "review_deals": REVIEW_DEALS, "review_labels": labels._summary(groups), "reserved_validation_deals": RESERVED,
            "cases": cases, "summary": _summary(cases)}


def run(recent_proof, historic_proof, review_proof, output):
    target = output / "comparison.json"
    routing, value, torch, fitting, historical, encoder, provenance, refs = _training_inputs(recent_proof, historic_proof, target)
    weights = _fit(value, torch, fitting, encoder, provenance)
    output.mkdir(parents=True, exist_ok=False)
    path = output / WEIGHTS_FILE
    write_json(path, weights)
    frozen_weights = _reference(path, path.read_bytes(), target)
    print(f"froze two readouts from {len(fitting)} fitting deals; now reading the 8401–8450 review", file=sys.stderr, flush=True)
    cases, review_ref = _review_inputs(review_proof, target, routing)
    groups = labels._collect(cases, routing, target, fixed=False)
    path = output / LABEL_FILE
    write_jsonl(path, (row for group in groups for row in group))
    return _report(_evaluate(groups, value, torch, historical, weights["stages"]), fitting, groups,
                   {**refs, "later_review": review_ref}, frozen_weights, _reference(path, path.read_bytes(), target))


def _reproduction_file(comparison, reproduction, reference, expected_name):
    path, raw = read_file_reference(comparison, reference)
    copy, copied = read_file_reference(reproduction, reference)
    if path.resolve() != (comparison.parent / expected_name).resolve() or same_file_path(path, copy) or raw != copied:
        raise ValueError("an independently reproduced artifact differs by file identity or content")
    return path, raw


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical chronological readout comparisons")
    report = json.loads(raw)
    recent_proof, historic_proof = (read_file_reference(comparison, report["inputs"][name]["verification"])[0]
                                    for name in ("recent_labels", "historical_fit"))
    routing, value, torch, fitting, historical, encoder, provenance, refs = _training_inputs(recent_proof, historic_proof, comparison)
    weights = _fit(value, torch, fitting, encoder, provenance)
    path, frozen_bytes = _reproduction_file(comparison, reproduction, report["readouts"], WEIGHTS_FILE)
    if weights != json.loads(frozen_bytes):
        raise ValueError("the two frozen readouts did not reproduce before the review was opened")
    frozen_weights = _reference(path, frozen_bytes, comparison)
    later_proof = read_file_reference(comparison, report["inputs"]["later_review"]["verification"])[0]
    cases, review_ref = _review_inputs(later_proof, comparison, routing)
    groups = labels._collect(cases, routing, comparison, fixed=True)
    path, dataset = _reproduction_file(comparison, reproduction, report["review_dataset"], LABEL_FILE)
    observed_rows = [row for group in groups for row in group]
    if observed_rows != list(iter_jsonl(path, expected_sha256=report["review_dataset"]["sha256"])):
        raise ValueError("the chronological review pauses or fixed-budget labels changed")
    rebuilt = _report(_evaluate(groups, value, torch, historical, weights["stages"]), fitting, groups,
                      {**refs, "later_review": review_ref}, frozen_weights, _reference(path, dataset, comparison))
    if rebuilt != report:
        raise ValueError("the review ranks, replayed outcomes or source references differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "frozen_encoder_verified": True,
            "training_review_and_reservation_disjointness_verified": True, "readouts_reproduced_before_review": len(training.STAGES),
            "review_model_branches_reproduced": len(cases), "review_terminal_labels_reproduced": len(observed_rows),
            "review_snapshots_reproduced": sum(data["snapshots"] for data in report["review_labels"]["stages"].values())}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified shortlist pauses from 8301–8400 used for fitting")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--historical-fit", type=Path, help="verified historical readouts and labels")
    parser.add_argument("--later-review", type=Path, help="verified terminal successor scan from 8401–8450")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if any((args.verification is None) != (path is None) for path in (args.historical_fit, args.later_review)):
        parser.error("supply --verification, --historical-fit and --later-review together")
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.historical_fit, args.later_review, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"chronological opening readout review failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
