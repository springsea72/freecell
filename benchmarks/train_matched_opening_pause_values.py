"""Fit first-probe values with 74 verified deals and deal-level live validation."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_matched_opening_labels import RESERVED, SETTINGS as LABEL_SETTINGS, VERSION
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.train_opening_pause_budget_extension import (
    SETTINGS as PRIOR_SETTINGS, STAGE, _choices, _inputs as _historical_inputs, _live, _summaries, _weights,
)
from benchmarks.train_opening_pause_budget_values import EPOCHS, METHODS, SETTINGS as TRAINING_SETTINGS, TRAINING_SEED, _fit, _folds, _partition
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from learned_policy import _import_torch
from opening_probe_search import FIRST_PROBE_NODES, SECOND_PROBE_NODES


FROZEN = "frozen"
SETTINGS = {**TRAINING_SETTINGS, "feature_stages": [STAGE], "promotion_stage": FIRST_PROBE_NODES,
            "final_stage": SECOND_PROBE_NODES, "second_stage_score": "frozen", "fold_stratification": "recoverable_deals_round_robin",
            "selection_order": ["out_of_fold_wins_descending", "frozen_wins_lost_ascending",
                                "out_of_fold_top_two_coverage_descending", "expanded_nodes_ascending", "method_order"]}


def _inputs(previous_fit, labels_verification, target, torch):
    fit_path, fit, fit_refs = _archive(previous_fit, target, summary_key=SUMMARY_KEY)
    proof = json.loads(previous_fit.read_bytes())
    original, _ = read_file_reference(fit_path, fit["inputs"]["original_labels"]["label_verification"])
    extension, _ = read_file_reference(fit_path, fit["inputs"]["extension_labels"]["verification"])
    prior, _ = read_file_reference(fit_path, fit["inputs"]["previous_fit"]["verification"])
    first_path, first, second_path, second, value, action, _, inherited = _historical_inputs(original, extension, prior, target, torch)
    old_train = first["partitions"]["training"]["seeds"]
    extended_train = second["partitions"]["training"]["seeds"]
    reviews = first["partitions"]["review"]["seeds"] + second["partitions"]["review"]["seeds"]
    old_training = old_train + extended_train
    if ({k: v for k, v in fit["settings"].items() if k != "torch_version"} != PRIOR_SETTINGS
            or fit["training_seeds"] != old_training or fit["review_seeds"] != second["partitions"]["review"]["seeds"]
            or proof["training_deals"] != len(old_training) or proof["partition_seed_disjointness_verified"] is not True
            or proof["readout_written_before_review_file_read"] is not True or len(old_training) != 61 or len(reviews) != 91):
        raise ValueError("the historical fit did not use the expected isolated labels")

    label_path, report, label_refs = _archive(labels_verification, target, summary_key=SUMMARY_KEY)
    label_proof = json.loads(labels_verification.read_bytes())
    summary = report["summary"]["shortlist_labels"]
    recent = report["deals"]
    parts = (old_train, extended_train, recent, reviews, RESERVED)
    if (report["settings"] != LABEL_SETTINGS or report["version"] != VERSION or len(recent) != 13
            or recent != summary["seeds"] or recent != [row["seed"] for row in report["cases"]]
            or report["source_deals"] != list(range(7101, 7201)) or report["reserved_validation_deals"] != RESERVED
            or label_proof["model_branch_seeds_checked"] != recent or not label_proof["training_reader_verified"]
            or label_proof["reserved_validation_deals_used"] is not False
            or len(set().union(*parts)) != sum(map(len, parts))):
        raise ValueError("the new labels, historical review and withheld deals are not isolated")
    label_file, payload = read_file_reference(label_path, report["candidate_pause_labels"])
    if _reference(label_file, payload, labels_verification) != label_proof["candidate_pause_labels"]:
        raise ValueError("the pause labels differ from the independently verified file")
    frozen, manifest = read_file_reference(label_path, report["inputs"]["frozen_manifest"])
    if _reference(frozen, manifest, target) != inherited["original_labels"]["frozen_manifest"]:
        raise ValueError("the new labels used different frozen weights")
    _check_model_splits(frozen, manifest, set().union(*parts))

    cohorts = {"original": old_train, "extension": extended_train, "matched": recent}
    training = {
        **_partition("training", first_path, first, value, torch),
        **_partition("training", second_path, second, value, torch),
        **_partition("training", label_path, {"partitions": {
            "training": {**summary, "file": report["candidate_pause_labels"]},
        }}, value, torch),
    }
    if list(training) != old_training + recent:
        raise ValueError("the live readers did not reproduce the expected training seed set")
    return training, value, action, fit, report, cohorts, reviews, {
        "historical_fit": fit_refs, "historical_training": {
            "original": _reference(first_path, first_path.read_bytes(), target),
            "extension": _reference(second_path, second_path.read_bytes(), target),
        },
        "matched_labels": label_refs, "candidate_pauses": _reference(label_file, payload, target),
        "frozen_manifest": _reference(frozen, manifest, target),
    }


def _selected_method(summaries):
    def key(method):
        summary = summaries[method]
        return (-len(summary["winning_seeds"]), len(summary["paired_wins_vs_frozen"]["control_only"]),
                -len(summary["top_two_covered_seeds"]), summary["expanded_nodes"])

    return min(METHODS, key=key)


def _summary(cases):
    summaries = _summaries(cases)
    baseline = summaries[FROZEN]
    for result in summaries.values():
        result["paired_wins_vs_frozen"] = _paired(set(result["winning_seeds"]), set(baseline["winning_seeds"]))
        result["paired_coverage_vs_frozen"] = _paired(set(result["top_two_covered_seeds"]), set(baseline["top_two_covered_seeds"]))
        result["extra_expanded_nodes_vs_frozen"] = result["expanded_nodes"] - baseline["expanded_nodes"]
    return summaries


def _by_seeds(records, seeds):
    return {method: {seed: cases[seed] for seed in seeds} for method, cases in records.items()}


def _head_record(head):
    weights, bias = _weights(head)
    return {"weight": weights.flatten().tolist(), "bias": bias.item()}


def run(previous_fit, labels_verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    target = output / "comparison.json"
    training, value, action, old, recent, cohorts, reviews, refs = _inputs(previous_fit, labels_verification, target, torch)
    checkpoint = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    choices = {seed: _choices(seed, deal, value, action, torch) for seed, deal in training.items()}
    folds = _folds(training, expected_positive=22)
    records = {method: {} for method in (FROZEN, *METHODS)}
    fold_heads, fold_summaries = {}, {}
    for fold in folds:
        train, validation = fold["training_seeds"], fold["validation_seeds"]
        if set(train) & set(validation) or set(train + validation) != training.keys():
            raise ValueError("the fold is not a deal-level partition")
        heads = {method: _fit(value.model.state_value, training, train, STAGE, method, torch) for method in METHODS}
        fold_heads[fold["fold"]] = {method: _head_record(head) for method, head in heads.items()}
        for method, weights in ((FROZEN, None), *((m, _weights(h)) for m, h in heads.items())):
            for seed in validation:
                records[method][seed] = _live(training[seed], choices[seed], value, weights, torch)
        fold_summaries[fold["fold"]] = _summary(_by_seeds(records, validation))
        print(f"fitted and searched fold {fold['fold']}/{len(folds)}", file=sys.stderr, flush=True)
    if any(cases.keys() != training.keys() for cases in records.values()):
        raise ValueError("the out-of-fold search did not cover every deal")
    earlier = old["calibration"]["frozen"]["cases"]
    for seed in old["training_seeds"]:
        if earlier[str(seed)] != records[FROZEN][seed]:
            raise ValueError(f"seed {seed}: the historical frozen baseline changed")
    for row in recent["cases"]:
        recorded = records[FROZEN][row["seed"]]["decision"]
        original = row["two_stage"]
        if (recorded["advanced_indices"] != row["promoted_indices"] or recorded["selected_index"] != original["selected_index"]
                or recorded["solved"] != original["solved"] or recorded["expanded_nodes"] != original["branch_expanded_nodes"]):
            raise ValueError(f"seed {row['seed']}: the frozen baseline differs from the matched labels")

    summary = _summary(records)
    method = _selected_method(summary)
    head = _fit(value.model.state_value, training, list(training), STAGE, method, torch)
    if any(not torch.equal(tensor, checkpoint[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("training changed the frozen encoder or original heads")
    output.mkdir(parents=True, exist_ok=False)
    readouts = output / "readouts.json"
    write_json(readouts, {"version": 1, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"],
                          "training_seeds": list(training), "method": method, "epochs": EPOCHS, "stages": {STAGE: _head_record(head)}})
    return {"inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)}, "training_cohorts": cohorts,
            "training_seeds": list(training), "historical_review_seeds": sorted(reviews), "reserved_validation_deals": RESERVED,
            "folds": folds, "fold_readouts": fold_heads, "fold_summary": fold_summaries, "cases": records, "summary": summary,
            "cohort_summary": {name: _summary(_by_seeds(records, seeds)) for name, seeds in cohorts.items()},
            "selected_learned_method": method, "readouts": _reference(readouts, readouts.read_bytes(), target)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-fit-verification", required=True, type=Path, help="verified 61-deal fit")
    parser.add_argument("--labels-verification", required=True, type=Path, help="verified matched-budget labels")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.previous_fit_verification, args.labels_verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched opening value training failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
