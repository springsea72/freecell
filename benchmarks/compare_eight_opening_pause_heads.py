"""Review immutable historical 20- and 50-node readouts on the later shortlists."""

import argparse
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_eight_opening_pause_review as review
from benchmarks import train_opening_pause_budget_values as training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json
from policy_features import state_to_features


BASE, LEARNED = "frozen", "learned"
SCHEDULES = {f"{first}_20_{second}_50": (first, second) for first in (BASE, LEARNED) for second in (BASE, LEARNED)}
SETTINGS = {"label_cap": review.CAP, "stages": list(training.STAGES), "target_partition": "observed_review",
            "readout": "archived_historical_fit", "tie_break": "original_shortlist_order",
            "schedules": {name: list(methods) for name, methods in SCHEDULES.items()}, "schedule_outcomes": "archived_queue_results"}


def _review_input(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    first, second = (read_file_reference(source, report["inputs"][name]["verification"])[0] for name in ("first_scan", "second_scan"))
    cases, routing, refs = review._inputs(first, second, source)
    dataset_path, data = read_file_reference(source, report["dataset"])
    groups = [list(rows) for _, rows in groupby(iter_jsonl(dataset_path, expected_sha256=report["dataset"]["sha256"]), key=lambda row: row["seed"])]
    labels = sum(map(len, groups))
    snapshots = sum(row["snapshots"][stage] is not None for group in groups for row in group for stage in training.STAGES)
    if (report != review._report(groups, refs, _reference(dataset_path, data, source))
            or proof["byte_identical_reproduction"] is not True or proof["byte_identical_dataset"] is not True
            or proof["reservation_disjointness_verified"] is not True or proof["model_branch_trials_reproduced"] != len(cases)
            or proof["terminal_labels_reproduced"] != labels or proof["snapshots_reproduced"] != snapshots
            or snapshots != labels * len(training.STAGES)):
        raise ValueError("expected the verified eight-candidate labels and paired 20- and 50-node snapshots")
    for (_, scanned, control), group in zip(cases, groups, strict=True):
        if ([row["probe_order"] for row in group] != list(range(1, review.OPENING_CANDIDATE_LIMIT + 1))
                or [row["index"] for row in group] != scanned["shortlist"] or any(row["seed"] != scanned["seed"] for row in group)):
            raise ValueError("the reviewed labels change the original deal or shortlist order")
        frozen = {stage: [row["snapshots"][stage]["frozen_value"] for row in group] for stage in training.STAGES}
        _check_frozen_decision(control, group, frozen)
    return groups, routing, refs["value_checkpoint"]["sha256"], evidence


def _check_frozen_decision(control, group, frozen):
    decision = training._decision({"rows": group}, frozen)
    expected_indices = [probe["opening_index"] for probe in control["probes"]["second_attempts"]]
    if (decision["advanced_indices"] != expected_indices or decision["selected_index"] != control["probes"]["selected_index"]
            or decision["solved"] != control["outcome"]["solved"]
            or decision["expanded_nodes"] != control["outcome"]["total_expanded_nodes"] - control["first_stage_expanded_nodes"]):
        raise ValueError("the frozen replay differs from the verified actual shortlist outcome")


def _historical_input(verification, target, review_encoder, evaluated_seeds):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    label_proof = read_file_reference(source, report["inputs"]["label_verification"])[0]
    _, manifest, _, refs = training._inputs(label_proof, source)
    path, payload = read_file_reference(source, report["readouts"])
    proof_path, proof_payload = read_file_reference(verification, proof["readouts"])
    readouts = json.loads(payload)
    fit, historical_review = (report[key] for key in ("training_seeds", "review_seeds"))
    old_reserve = set(range(report["reserved_seed_range"][0], report["reserved_seed_range"][1] + 1))
    old_deals = set(fit) | set(historical_review) | old_reserve
    folds = report["folds"]
    tested = [seed for fold in folds for seed in fold["validation_seeds"]]
    if (report["inputs"] != refs or {key: value for key, value in report["settings"].items() if key != "torch_version"} != training.SETTINGS
            or (fit, historical_review) != tuple(manifest["partitions"][name]["seeds"] for name in ("training", "review"))
            or len(folds) != training.SETTINGS["folds"] or sorted(tested) != sorted(fit)
            or any(set(fold["training_seeds"]) != set(fit) - set(fold["validation_seeds"]) for fold in folds)
            or set(fit) & set(historical_review) or old_reserve & (set(fit) | set(historical_review))
            or old_deals.intersection(evaluated_seeds | set(review.DEALS + review.RESERVED)) or evaluated_seeds.intersection(review.RESERVED)
            or not same_file_path(path, proof_path) or payload != proof_payload or readouts["version"] != 1
            or readouts["training_seeds"] != fit or readouts["method"] != report["selected_method"]
            or readouts["method"] not in training.METHODS or readouts["epochs"] != training.EPOCHS
            or set(readouts["stages"]) != set(training.STAGES) or readouts["encoder_sha256"] != review_encoder
            or refs["encoder_checkpoint"]["sha256"] != review_encoder or proof["byte_identical_reproduction"] is not True
            or proof["partition_seed_disjointness_verified"] is not True or proof["readout_written_before_review_file_read"] is not True
            or proof["training_deals"] != len(fit) or proof["review_deals"] != len(historical_review)):
        raise ValueError("the historical readout, frozen encoder or deal isolation differs from the verified fit")
    metadata = {"method": readouts["method"], "training_deals": fit, "historical_review_deals": historical_review,
                "historical_reserved_seed_range": report["reserved_seed_range"], "encoder_sha256": review_encoder}
    return readouts["stages"], metadata, {"historical_fit": evidence, "historical_weights": _reference(path, payload, target)}


def _ranks(indices, scores, winners):
    order = sorted(range(len(indices)), key=lambda position: (-scores[position], position))
    ranked = [indices[position] for position in order]
    by_index = dict(zip(indices, scores, strict=True))
    pairs = [by_index[winner] - by_index[loser] for winner in winners for loser in indices if loser not in winners]
    return {"scores": dict(zip(map(str, indices), scores, strict=True)), "ranking": ranked,
            "winner_ranks": {str(index): position for position, index in enumerate(ranked, 1) if index in winners},
            "same_deal_pairs": {"won_ranked_higher": sum(item > 0 for item in pairs), "tied": sum(item == 0 for item in pairs),
                                "won_ranked_lower": sum(item < 0 for item in pairs)}}


def _case(group, model, heads, stages, torch, *, fixed):
    indices = [row["index"] for row in group]
    winners = [row["index"] for row in group if row["outcome"]["solved"]]
    data = {BASE: {}, LEARNED: {}}
    for stage in training.STAGES:
        raw = torch.tensor([state_to_features(row["snapshots"][stage]["state"]) for row in group], dtype=torch.float32)
        with torch.inference_mode():
            encoded = model.state_encoder(raw)
            frozen = model.state_value(encoded).flatten().tolist()
            head = heads[stage]
            learned = (torch.nn.functional.linear(encoded, stages[stage][0], stages[stage][1]) if fixed else head(encoded)).flatten().tolist()
        archived = [row["snapshots"][stage]["frozen_value"] for row in group]
        if (any(not isfinite(a) or not isfinite(b) or abs(a - b) > 1e-6 for a, b in zip(frozen, archived, strict=True))
                or not all(map(isfinite, learned))):
            raise ValueError("a frozen score did not reproduce or a learned score was nonfinite")
        data[BASE][stage] = archived
        data[LEARNED][stage] = learned
    ranks = {stage: {method: _ranks(indices, values[stage], winners) for method, values in data.items()}
             for stage in training.STAGES}
    schedules = {name: training._decision({"rows": group}, {"20": data[first]["20"], "50": data[second]["50"]})
                 for name, (first, second) in SCHEDULES.items()}
    return {"seed": group[0]["seed"], "winning_indices": winners, "stages": ranks, "schedules": schedules}


def _paired_seeds(base, candidate):
    return {"both": sorted(set(base) & set(candidate)), "gained": sorted(set(candidate) - set(base)), "lost": sorted(set(base) - set(candidate))}


def _summary(cases):
    stages, schedules = {}, {}
    for stage in training.STAGES:
        methods = {}
        for method in (BASE, LEARNED):
            measured = [(row["seed"], row["stages"][stage][method]) for row in cases]
            methods[method] = {f"top_{limit}": [seed for seed, result in measured
                                                if any(rank <= limit for rank in result["winner_ranks"].values())] for limit in (1, 2)}
            methods[method]["same_deal_pairs"] = {key: sum(result["same_deal_pairs"][key] for _, result in measured)
                                                   for key in ("won_ranked_higher", "tied", "won_ranked_lower")}
        stages[stage] = {**methods, "paired_coverage": {key: _paired_seeds(methods[BASE][key], methods[LEARNED][key]) for key in ("top_1", "top_2")}}
    for name in SCHEDULES:
        schedules[name] = {"winning_seeds": [row["seed"] for row in cases if row["schedules"][name]["solved"]],
                           "covered_seeds": [row["seed"] for row in cases if row["schedules"][name]["covered_by_top_two"]],
                           "model_branch_expanded_nodes": sum(row["schedules"][name]["expanded_nodes"] for row in cases)}
    baseline = schedules["frozen_20_frozen_50"]["winning_seeds"]
    return {"stages": stages, "schedules": schedules,
            "schedule_wins_vs_frozen": {name: _paired_seeds(baseline, result["winning_seeds"]) for name, result in schedules.items()}}


def _report(review_proof, historical_proof, target, *, fixed):
    groups, routing, encoder, review_refs = _review_input(review_proof, target)
    seeds = {group[0]["seed"] for group in groups}
    readouts, metadata, refs = _historical_input(historical_proof, target, encoder, seeds)
    value, _, torch = routing._opening_models()
    model = value.model
    if any(len(readout["weight"]) != model.state_value.in_features or not all(map(isfinite, [readout["bias"], *readout["weight"]]))
           for readout in readouts.values()):
        raise ValueError("the historical readout has an invalid shape or nonfinite coefficients")
    heads = {stage: _load_head(model.state_value, weights, torch) for stage, weights in readouts.items()}
    tensors = {stage: (torch.tensor([weights["weight"]], dtype=torch.float32), torch.tensor([weights["bias"]], dtype=torch.float32))
               for stage, weights in readouts.items()}
    cases = [_case(group, model, heads, tensors, torch, fixed=fixed) for group in groups]
    return {"inputs": {"shortlist_review": review_refs, **refs}, "settings": SETTINGS, "readout": metadata,
            "source_deals": review.DEALS, "reserved_validation_deals": review.RESERVED, "cases": cases, "summary": _summary(cases)}


def run(review_proof, historical_proof, output):
    report = _report(review_proof, historical_proof, output / "comparison.json", fixed=False)
    output.mkdir(parents=True, exist_ok=False)
    print(f"scored both historical readouts on all {len(report['cases'])} later model branches", file=sys.stderr, flush=True)
    return report


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical frozen versus learned ranking reports")
    report = json.loads(raw)
    review_proof, historical_proof = (read_file_reference(comparison, report["inputs"][name]["verification"])[0]
                                      for name in ("shortlist_review", "historical_fit"))
    if _report(review_proof, historical_proof, comparison, fixed=True) != report:
        raise ValueError("the independent scoring, ranks or historical readout provenance differs")
    score_count = sum(len(stage[method]["scores"]) for case in report["cases"] for stage in case["stages"].values() for method in (BASE, LEARNED))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "encoder_digest_matched": True, "frozen_and_learned_scores_reproduced": score_count,
            "archived_schedule_outcomes_recounted": len(report["cases"]) * len(SCHEDULES)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified eight-candidate pause review")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--historical-fit", type=Path, help="verified historical 20- and 50-node readouts")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.historical_fit is None):
        parser.error("supply --verification and --historical-fit together")
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.historical_fit, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"eight-opening historical readout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
