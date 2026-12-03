"""Fit a third-slot promotion readout on historical seed folds and score the isolated review."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_narrow_window_finalist_labels as finalist
from benchmarks import build_narrow_window_promotion_labels as labels
from benchmarks import extend_narrow_window_promotion_labels as expansion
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


STAGE = labels.STAGE
CONTROL, FITTED, JOINT = METHODS = ("current_third", "fitted_third", "joint_current_and_fitted")
PAIRWISE = "within_deal_pairwise"
WEIGHTS = "readout.json"
SETTINGS = {
    **{key: training.SETTINGS[key] for key in ("epochs", "learning_rate", "weight_decay", "training_seed",
                                              "optimizer", "initial_head", "pairwise_weighting", "folds")},
    "method": PAIRWISE, "feature_stage": int(STAGE), "terminal_cap": labels.CAP, "protected_slots": [1, 2],
    "methods": list(METHODS), "partition_unit": "deal_seed", "review_after_freeze": True,
    "gate": "keep_current_covered_seeds_and_cover_at_least_one_more",
    "selection_order": ["out_of_fold_covered_seeds_descending", "out_of_fold_correct_pairs_descending", "method_order"],
}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    plan = report["fold_plan"]
    if (
        report["settings"] != expansion.SETTINGS or report["reserved_validation_deals"] != finalist.RESERVED
        or report["fit"]["source_deals"] != expansion.historical.DEALS + finalist.PARTITIONS["fit"]
        or report["review"]["source_deals"] != finalist.PARTITIONS["review"]
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["folds_recounted"] != SETTINGS["folds"] or not plan["ready"]
        or plan != expansion._folds(report["fit"]["cases"])
        or receipt["early_terminal_labels_reproduced"] + receipt["inherited_labels_recounted"]
        != report["fit"]["candidates"] + report["review"]["candidates"]
    ):
        raise ValueError("expected verified matching 910-node labels and four disjoint historical folds")
    checkpoint, payload = read_file_reference(source, report["inputs"]["encoder_checkpoint"])
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(training.TRAINING_SEED)
    value, _ = load_checkpoint(checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["shared_encoder"])
    frozen = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    return source, report, value, torch, frozen, {
        "extended_labels": evidence, "encoder_checkpoint": _reference(checkpoint, payload, target),
    }


def _partition_labels(source, references, partition):
    grouped = defaultdict(list)
    for reference in references:
        _, raw = read_file_reference(source, reference)
        for line in raw.splitlines():
            row = json.loads(line)
            grouped[row["seed"]].append(row)
    if list(grouped) != [case["seed"] for case in partition["cases"]] or not set(grouped) <= set(partition["source_deals"]):
        raise ValueError("the partition's archived seed order or range differs")
    paired = [(rows, labels._promoted(rows)) for rows in grouped.values()]
    if any(partition[key] != expected for key, expected in labels._summary(paired).items()):
        raise ValueError("the archived promotion decisions and third-slot pair counts differ")
    return grouped


def _partition(source, references, partition, value, torch):
    grouped = _partition_labels(source, references, partition)
    encoded = training._encode_deals(grouped, value, torch, stages=(STAGE,))
    deals = {}
    for case in partition["cases"]:
        seed, promoted = case["seed"], case["baseline_promoted"]
        original = encoded[seed]
        positions = [pos for pos, row in enumerate(original["rows"]) if row["index"] not in promoted[:2]]
        indices = [original["rows"][pos]["index"] for pos in positions]
        if len(indices) != 6 or promoted[2] not in indices:
            raise ValueError("the third slot must rank six candidates with the first two protected")
        deals[seed] = {"rows": [original["rows"][pos] for pos in positions],
                       "features": {STAGE: original["features"][STAGE][positions]}, "baseline_promoted": promoted,
                       "protected_winners": case["protected_winning_indices"]}
    return deals


def _evaluate(seed, deal, head, torch, *, independent):
    rows, promoted = deal["rows"], deal["baseline_promoted"]
    indices = [row["index"] for row in rows]
    winners = [row["index"] for row in rows if row["outcome"]["solved"]]
    current = [row["snapshots"][STAGE]["learned_value"] for row in rows]
    features = deal["features"][STAGE]
    with torch.inference_mode():
        output = torch.nn.functional.linear(features, head.weight, head.bias) if independent else head(features)
        fitted = output.flatten().tolist()
    if not all(map(isfinite, current + fitted)):
        raise ValueError("the current or fitted third-slot scores are nonfinite")
    joint = score_joint_opening_finalists(list(range(len(indices))), current, fitted)
    methods = {}
    for method, scores in zip(METHODS, (current, fitted, joint), strict=True):
        ranked = _ranks(indices, scores, winners)
        chosen = ranked["ranking"][0]
        methods[method] = {**ranked, "promoted": [*promoted[:2], chosen],
                           "third_slot_has_win": chosen in winners,
                           "panel_has_win": bool(chosen in winners or deal["protected_winners"])}
    if methods[CONTROL]["promoted"] != promoted:
        raise ValueError("the control did not reproduce the original third-slot assignment")
    return {"seed": seed, "baseline_promoted": promoted, "protected_winners": deal["protected_winners"],
            "eligible_winners": winners, "methods": methods}


def _summary(rows):
    current_covered = {row["seed"] for row in rows if row["methods"][CONTROL]["panel_has_win"]}
    summaries = {}
    for method in METHODS:
        covered = {row["seed"] for row in rows if row["methods"][method]["panel_has_win"]}
        gained, lost = sorted(covered - current_covered), sorted(current_covered - covered)
        metrics = [row["methods"][method] for row in rows]
        summaries[method] = {"covered_seeds": sorted(covered), "added_coverage": gained, "lost_coverage": lost,
                             "third_slot_winning_seeds": [row["seed"] for row in rows if row["methods"][method]["third_slot_has_win"]],
                             "changed_third_slot_seeds": [row["seed"] for row in rows
                                                         if row["methods"][method]["promoted"] != row["baseline_promoted"]],
                             "same_deal_pairs": {key: sum(r["same_deal_pairs"][key] for r in metrics)
                                                 for key in ("won_ranked_higher", "tied", "won_ranked_lower")},
                             "passes_coverage_gate": bool(gained and not lost)}
    return summaries


def _select(summary):
    qualifying = [method for method in METHODS[1:] if summary[method]["passes_coverage_gate"]]
    if not qualifying:
        return CONTROL
    return min(qualifying, key=lambda method: (-len(summary[method]["covered_seeds"]),
                                               -summary[method]["same_deal_pairs"]["won_ranked_higher"], METHODS.index(method)))


def _fit(deals, plan, value, torch, *, independent):
    initial = value.model.state_value
    evaluated, fold_heads = {}, []
    for fold in plan["folds"]:
        train, validation = fold["training_seeds"], fold["validation_seeds"]
        if set(train) & set(validation) or set(train + validation) != deals.keys() or evaluated.keys() & set(validation):
            raise ValueError("the locked folds leak, repeat or omit fitting seeds")
        head = training._fit(initial, deals, train, STAGE, PAIRWISE, torch)
        fold_heads.append({"fold": fold["fold"], **_coefficients(head)})
        for seed in validation:
            evaluated[seed] = _evaluate(seed, deals[seed], head, torch, independent=independent)
        print(f"scored historical fold {fold['fold']}/{len(plan['folds'])}", file=sys.stderr, flush=True)
    if evaluated.keys() != deals.keys():
        raise ValueError("held-out fold scores must cover each fitting deal exactly once")
    rows = [evaluated[seed] for seed in deals]
    summary = _summary(rows)
    final = training._fit(initial, deals, list(deals), STAGE, PAIRWISE, torch)
    exported = {"version": 1, "training_seeds": list(deals), "feature_stage": int(STAGE), "terminal_cap": labels.CAP,
                "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"], "method": PAIRWISE, "selected_configuration": _select(summary),
                "fold_heads": fold_heads, "final": _coefficients(final)}
    return rows, summary, exported


def _build(verification, target, *, recorded=None, duplicate=None):
    source, report, value, torch, frozen, refs = _inputs(verification, target)
    fit = _partition(source, report["fit"]["label_sources"], report["fit"], value, torch)
    rows, fit_summary, weights = _fit(fit, report["fold_plan"], value, torch, independent=recorded is not None)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
        path = target.parent / WEIGHTS
        write_json(path, weights)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, recorded["readout"], WEIGHTS)
        if weights != json.loads(raw):
            raise ValueError("fold heads or the selected configuration differ before opening review")
    saved = json.loads(raw)
    head = _load_head(value.model.state_value, saved["final"], torch)
    print("locked the historical configuration before reading the observation labels", file=sys.stderr, flush=True)
    part = report["review"]
    review = _partition(source, [part["labels"]], part, value, torch)
    if fit.keys() & review.keys() or (fit.keys() | review.keys()) & set(finalist.RESERVED):
        raise ValueError("fitting, review and reserved seed ranges overlap")
    review_rows = [_evaluate(seed, deal, head, torch, independent=recorded is not None) for seed, deal in review.items()]
    if any(not torch.equal(params, frozen[name]) for name, params in value.model.state_dict().items()):
        raise ValueError("training changed the frozen network")
    return {"inputs": refs, "settings": SETTINGS, "readout": _reference(path, raw, target), "fold_plan": report["fold_plan"],
            "selected_configuration": saved["selected_configuration"], "reserved_validation_deals": finalist.RESERVED,
            "fit_out_of_fold": {"cases": rows, "summary": fit_summary},
            "review": {"cases": review_rows, "summary": _summary(review_rows)}}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical third-slot comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["extended_labels"]["verification"])
    if _build(proof, comparison, recorded=report, duplicate=duplicate) != report:
        raise ValueError("independently fitted readouts, fold results or review rankings differ")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True, "frozen_encoder_verified": True,
            "byte_identical_reproduction": True, "byte_identical_files": 2, "fit_review_and_reservation_disjointness_verified": True,
            "configuration_and_weights_reproduced_before_review": True, "folds_reproduced": len(report["fold_plan"]["folds"]),
            "fit_deals_reproduced": len(report["fit_out_of_fold"]["cases"]), "review_deals_reproduced": len(report["review"]["cases"])}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified expanded 910-node labels and four historical folds")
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
        print(f"third-slot readout fit failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
