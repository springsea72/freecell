"""Fit and test a first-probe readout with the original and extended label cohorts."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.build_opening_pause_budget_extension import RANGES, RESERVED, SETTINGS as LABEL_SETTINGS, VERSION
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_pause_value_holdout import _score_nodes
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.train_opening_pause_budget_values import (
    EPOCHS, METHODS, SETTINGS as TRAINING_SETTINGS, TRAINING_SEED, _decision, _fit, _folds,
    _inputs as _legacy_inputs, _partition, _summarize,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
from opening_probe_search import FIRST_PROBE_NODES


STAGE = str(FIRST_PROBE_NODES)
REVIEW_METHODS = ("frozen", "previous_learned", "extended_learned")
SETTINGS = {**TRAINING_SETTINGS, "feature_stages": [STAGE], "promotion_stage": FIRST_PROBE_NODES,
            "second_stage_score": "frozen", "fold_stratification": "recoverable_deals_round_robin",
            "review_methods": list(REVIEW_METHODS)}


def _inputs(original, extension, previous_fit, target, torch):
    legacy_path, legacy, value, legacy_refs = _legacy_inputs(original, target)
    proof_raw = extension.read_bytes()
    proof = json.loads(proof_raw)
    extended_path, raw = read_file_reference(extension, proof["manifest"])
    extended = json.loads(raw)
    original_training, original_review = (legacy["partitions"][k]["seeds"] for k in ("training", "review"))
    new_training, review = (extended["partitions"][k]["seeds"] for k in ("training", "review"))
    reserved = list(range(RESERVED[0], RESERVED[1] + 1))
    all_seeds = original_training + original_review + new_training + review + reserved
    if (extended["version"] != VERSION or extended["settings"] != LABEL_SETTINGS
            or extended["partition_seed_ranges"] != {key: list(value) for key, value in RANGES.items()}
            or extended["reserved_seed_range"] != list(RESERVED) or (len(new_training), len(review)) != (23, 20)
            or len(all_seeds) != len(set(all_seeds)) or proof["deals"] != 43 or proof["reserved_deals_excluded"] != len(reserved)
            or any(proof[key] is not True for key in (
                "summary_independently_recounted", "partition_seed_disjointness_verified",
                "snapshot_input_fields_checked", "byte_identical_reproduction", "training_reader_verified",
            ))):
        raise ValueError("the extension does not match the verified training and review splits")
    frozen, frozen_raw = read_file_reference(extended_path, extended["inputs"]["frozen_manifest"])
    if _reference(frozen, frozen_raw, target) != legacy_refs["frozen_manifest"]:
        raise ValueError("the two label sets use different frozen weights")
    _check_model_splits(frozen, frozen_raw, set(all_seeds))
    window, _ = read_file_reference(extended_path, extended["inputs"]["window_verification"])
    routing = load_fusion_routing(window)
    if routing.input_paths[4].resolve() != frozen.resolve():
        raise ValueError("the live review uses different frozen weights")

    fit_path, fit, fit_refs = _archive(previous_fit, target, summary_key=SUMMARY_KEY)
    prior = json.loads(previous_fit.read_bytes())
    archived_fit = _reference(*read_file_reference(extended_path, extended["inputs"]["original_pause_fit"]), target)
    if (archived_fit != fit_refs["report"] or fit["training_seeds"] != original_training
            or _reference(*read_file_reference(fit_path, fit["inputs"]["labels"]), target) != legacy_refs["labels"]
            or prior["readout_written_before_review_file_read"] is not True):
        raise ValueError("the previous readout does not match the original training archive")
    prior_head, prior_raw = read_file_reference(fit_path, fit["readouts"])
    checked_path, checked_raw = read_file_reference(previous_fit, prior["readouts"])
    exported = json.loads(prior_raw)
    if (prior_head.resolve() != checked_path.resolve() or prior_raw != checked_raw
            or exported["version"] != 1 or exported["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"]
            or exported["training_seeds"] != original_training or exported["method"] != fit["selected_method"]):
        raise ValueError("the previous readout is not the archived frozen export")
    head = exported["stages"][STAGE]
    if (len(head["weight"]) != value.model.state_value.in_features
            or any(not isfinite(num) for num in [*head["weight"], head["bias"]])):
        raise ValueError("the previous head has invalid weights")
    previous_weights = torch.tensor([head["weight"]], dtype=torch.float32), torch.tensor([head["bias"]], dtype=torch.float32)

    action, _ = load_checkpoint(routing.action_checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["frozen"])
    return legacy_path, legacy, extended_path, extended, value, prepare_legal_move_scorer(action), previous_weights, {
        "original_labels": legacy_refs, "extension_labels": {
            "manifest": _reference(extended_path, raw, target), "verification": _reference(extension, proof_raw, target),
        },
        "previous_fit": fit_refs, "previous_readouts": _reference(prior_head, prior_raw, target),
    }


def _weights(head):
    return head.weight.detach(), head.bias.detach()


def _choices(seed, deal, value, scorer, torch):
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    if len(choices) != len(deal["rows"]):
        raise ValueError(f"seed {seed}: live shortlist size differs from the recorded labels")
    for (identity, _, _), row in zip(choices, deal["rows"], strict=True):
        if any(row[key] != value for key, value in identity.items()):
            raise ValueError(f"seed {seed}: live shortlist differs from the recorded labels")
    return choices


def _live(deal, choices, value, weights, torch):
    scores = deal["baseline"].copy()
    if weights is not None:
        with torch.inference_mode():
            scores[STAGE] = torch.nn.functional.linear(deal["features"][STAGE], *weights).flatten().tolist()
        if any(not isfinite(x) for x in scores[STAGE]):
            raise ValueError("the 20-node head returned a nonfinite score")

    def score(stage, nodes):
        if stage == FIRST_PROBE_NODES and weights is not None:
            return _score_nodes("learned", stage, nodes, value, {stage: weights}, torch)
        return _score_nodes("frozen", stage, nodes, value, {}, torch)

    expected = _decision(deal, scores)
    trial, result, position = _search_two_stage(choices, value, torch, score_nodes=score)
    if (trial["phase"] != "continuation" or trial["selected_limit"] != LABEL_SETTINGS["target_nodes"]
            or trial["total_node_limit"] != FALLBACK_NODES or trial["selected_index"] != expected["selected_index"]
            or [r["index"] for r in trial["second_attempts"]] != expected["advanced_indices"]
            or trial["branch_expanded_nodes"] != expected["expanded_nodes"] or trial["solved"] != expected["solved"]):
        raise ValueError("the live search differs from the selected labeled queue")
    for stage, attempts in (("20", trial["first_attempts"]), ("50", trial["second_attempts"])):
        for attempt in attempts:
            row = next(row for row in deal["rows"] if row["index"] == attempt["index"])
            if attempt["probe"] != row["probes"][stage]:
                raise ValueError("the live probe differs from the labeled search")
    _check_result(result, deal["rows"][position]["outcome"])
    return {"scores_20": scores[STAGE], "decision": expected}


def _selection(summaries):
    return min(METHODS, key=lambda m: (-len(summaries[m]["winning_seeds"]), -len(summaries[m]["top_two_covered_seeds"])))


def _summaries(records):
    return {method: _summarize({seed: r["decision"] for seed, r in cases.items()}) for method, cases in records.items()}


def run(original, extension, previous_fit, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    target = output / "comparison.json"
    old_path, old, new_path, new, value, scorer, previous, refs = _inputs(original, extension, previous_fit, target, torch)
    checkpoint = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    training = {**_partition("training", old_path, old, value, torch), **_partition("training", new_path, new, value, torch)}
    if len(training) != 61:
        raise ValueError("the combined fit does not contain 61 distinct deals")
    folds = _folds(training, expected_positive=14)
    choices = {seed: _choices(seed, deal, value, scorer, torch) for seed, deal in training.items()}
    predicted = {method: {} for method in METHODS}
    frozen = {seed: _live(deal, choices[seed], value, None, torch) for seed, deal in training.items()}
    for fold in folds:
        for method in METHODS:
            weights = _weights(_fit(value.model.state_value, training, fold["training_seeds"], STAGE, method, torch))
            for seed in fold["validation_seeds"]:
                predicted[method][seed] = _live(training[seed], choices[seed], value, weights, torch)
        print(f"verified fold {fold['fold']}/{len(folds)}", file=sys.stderr, flush=True)
    if any(records.keys() != training.keys() for records in predicted.values()):
        raise ValueError("the folds did not cover every training deal out of fold")
    summaries = _summaries(predicted)
    selected = _selection(summaries)
    head = _fit(value.model.state_value, training, list(training), STAGE, selected, torch)
    output.mkdir(parents=True, exist_ok=False)
    readout_file = output / "readouts.json"
    write_json(readout_file, {"version": 1, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"],
                            "training_seeds": list(training), "method": selected, "epochs": EPOCHS,
                            "stages": {STAGE: {"weight": head.weight.detach().flatten().tolist(),
                                               "bias": head.bias.detach().item()}}})
    readout = _reference(readout_file, readout_file.read_bytes(), target)
    print(f"froze {selected} before reading review", file=sys.stderr, flush=True)

    review = _partition("review", new_path, new, value, torch)
    if len(review) != 20 or training.keys() & review.keys():
        raise ValueError("the review partition does not contain 20 separate deals")
    records = {method: {} for method in REVIEW_METHODS}
    for seed, deal in review.items():
        shortlist = _choices(seed, deal, value, scorer, torch)
        for method, weights in zip(REVIEW_METHODS, (None, previous, _weights(head)), strict=True):
            records[method][seed] = _live(deal, shortlist, value, weights, torch)
    if any(not torch.equal(tensor, checkpoint[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("training changed the frozen encoder or original heads")
    return {
        "inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)},
        "folds": folds, "training_seeds": list(training), "review_seeds": list(review), "reserved_seed_range": list(RESERVED),
        "selected_method": selected, "readouts": readout,
        "calibration": {"out_of_fold": predicted, "summary": summaries,
                        "frozen": {"cases": frozen, "summary": _summaries({"frozen": frozen})["frozen"]}},
        "review": {"cases": records, "summary": _summaries(records)},
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-label-verification", type=Path, required=True)
    parser.add_argument("--extension-verification", type=Path, required=True)
    parser.add_argument("--previous-fit-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.original_label_verification, args.extension_verification,
                             args.previous_fit_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"extended pause readout training failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
