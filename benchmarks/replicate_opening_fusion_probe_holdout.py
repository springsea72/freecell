"""Repeat the frozen continuation probe on 5051–5100 and pool two holdouts."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_fusion_probe_holdout import (
    CANDIDATE, DEALS as FIRST_DEALS, METHODS, PAIRS, SETTINGS, WINDOW, _load_inputs as _load_models, _measure_batch,
)
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(5051, 5101))
SELECTION_ORDER = ["wins_descending", "expanded_nodes_ascending", "existing_window_first"]


def _check_value_exclusions(verification, target, evaluation, frozen_manifest):
    path, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    frozen = _reference(*read_file_reference(path, report["inputs"]["frozen_manifest"]), target)
    dataset, raw = read_file_reference(path, report["inputs"]["dataset_manifest"])
    data = json.loads(raw)
    _, weights = read_file_reference(path, report["readouts"])
    training, review = set(report["training_seeds"]), set(report["review_seeds"])
    if (frozen != frozen_manifest or training != set(data["partitions"]["training"]["seeds"])
            or review != set(data["partitions"]["review"]["seeds"]) or training & review
            or json.loads(weights)["training_seeds"] != sorted(training)
            or len(training) != proof["training_deals"] or len(review) != proof["review_deals"]
            or len(report["folds"]) != proof["grouped_folds_verified"] or proof["reserved_deals_excluded"] != 50
            or data["ranges"]["reserved_holdout"] != [5051, 5100]):
        raise ValueError("budget-value evidence does not match the reserved cohort or frozen models")
    held_back = set()
    for fold in report["folds"]:
        within_fit, within_validation = set(fold["training_seeds"]), set(fold["validation_seeds"])
        if within_fit & within_validation or within_fit | within_validation != training or held_back & within_validation:
            raise ValueError("budget-value folds do not isolate their evaluation deals")
        held_back.update(within_validation)
    if held_back != training or evaluation & (training | review):
        raise ValueError("new deals overlap budget-value training, validation or review")
    return {**refs, "dataset_manifest": _reference(dataset, raw, target)}


def _load_inputs(verification, value_verification, target, torch):
    path, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = report["cases"]
    if (report["settings"] != SETTINGS or report["deals"] != FIRST_DEALS or [row["seed"] for row in rows] != FIRST_DEALS
            or report["summary"] != _summarize(rows, methods=METHODS, pairs=PAIRS)
            or proof["deals"] != len(rows) or proof["baseline_calls_verified"] != len(rows)
            or proof["candidate_calls_and_budgets_verified"] != len(rows)):
        raise ValueError("the first holdout does not match the verified combination comparison")
    probe_path, _ = read_file_reference(path, report["inputs"]["short_probes"]["verification"])
    value, scorer, earlier, model_refs = _load_models(probe_path, target, torch)
    for key, ref in report["inputs"].items():
        target_refs = ({name: _reference(*read_file_reference(path, item), target) for name, item in ref.items()}
                       if key != "frozen_manifest" else _reference(*read_file_reference(path, ref), target))
        if target_refs != model_refs[key]:
            raise ValueError("the first holdout uses different archived inputs or model weights")
    previous = set(range(3751, 3751 + earlier)) | set(FIRST_DEALS)
    evaluation = set(DEALS)
    if (earlier != report["prior_archived_deals_verified"] or earlier != proof["prior_archived_deals_verified"]
            or previous != set(range(3751, 5051)) or len(DEALS) != 50 or len(evaluation) != 50 or evaluation & previous):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    frozen, raw = read_file_reference(path, report["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    value_refs = _check_value_exclusions(value_verification, target, evaluation, model_refs["frozen_manifest"])
    if DEALS != list(range(5051, 5101)):
        raise ValueError("expected the reserved deals in increasing seed order")
    return rows, value, scorer, len(previous), {**model_refs, "first_probe_comparison": refs, "budget_value_exclusions": value_refs}


def run(verification, value_verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    first, value, scorer, earlier, refs = _load_inputs(verification, value_verification, output / "comparison.json", torch)
    rows = _measure_batch(DEALS, value, scorer, output, torch)
    pooled = _summarize(first + rows, methods=METHODS, pairs=PAIRS)
    original, probe = (pooled["methods"][name] for name in (WINDOW, CANDIDATE))
    selected = CANDIDATE if (-probe["solved"], probe["expanded_nodes"]) < (-original["solved"], original["expanded_nodes"]) else WINDOW
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": earlier,
            "summary": _summarize(rows, methods=METHODS, pairs=PAIRS), "cases": rows, "pooled_deals": FIRST_DEALS + DEALS,
            "pooled_summary": pooled, "selection_order": SELECTION_ORDER, "selected": selected}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5001–5050 probe holdout")
    parser.add_argument("--value-verification", type=Path, required=True, help="verification of the grouped value folds")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.value_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening fusion probe replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
