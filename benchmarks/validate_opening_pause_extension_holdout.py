"""Validate the frozen expanded first-probe readout on reserved deals 5901–5950."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pause_value_holdout import _measure, _summary
from benchmarks.confirm_opening_pause_value_holdout import ARMS as PRIOR_ARMS, SETTINGS as PRIOR_SETTINGS
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation
from benchmarks.train_opening_pause_budget_extension import (
    RESERVED, SETTINGS as FIT_SETTINGS, STAGE, _inputs as _fit_inputs, _selection, _summaries,
)
from benchmarks.train_opening_pause_budget_values import EPOCHS, METHODS as FIT_METHODS
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from learned_policy import _import_torch


DEALS = list(range(RESERVED[0], RESERVED[1] + 1))
CANDIDATE = "extended_learned_20"
ARMS = {"frozen_both": PRIOR_ARMS["frozen_both"], CANDIDATE: PRIOR_ARMS["learned_20"]}
METHODS = ("fusion_first", *ARMS)
SETTINGS = {
    **PRIOR_SETTINGS, "methods": list(METHODS),
    "scores": {name: {str(stage): mode for stage, mode in scores.items()} for name, scores in ARMS.items()},
}


def _load_inputs(verification, target, torch):
    path, fit, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    reserved = list(range(RESERVED[0], RESERVED[1] + 1))
    training, review = set(fit["training_seeds"]), set(fit["review_seeds"])
    oof = {name: {int(seed): row for seed, row in cases.items()}
           for name, cases in fit["calibration"]["out_of_fold"].items()}
    summaries = _summaries(oof)
    if ({k: v for k, v in fit["settings"].items() if k != "torch_version"} != FIT_SETTINGS
            or fit["reserved_seed_range"] != list(RESERVED) or (len(training), len(review)) != (61, 20)
            or training & review or (training | review).intersection(reserved)
            or set(oof) != set(FIT_METHODS) or any(set(cases) != training for cases in oof.values())
            or summaries != fit["calibration"]["summary"]
            or not (fit["selected_method"] == proof["selected_method"] == _selection(summaries))
            or proof["readout_written_before_review_file_read"] is not True
            or proof["partition_seed_disjointness_verified"] is not True or proof["fit_seed_lists_verified"] != 9
            or proof["reserved_deals_excluded"] != len(reserved) or proof["counts"]["independent_selected_searches"] != 243):
        raise ValueError("the extension readout does not match the verified training and review")

    original, _ = read_file_reference(path, fit["inputs"]["original_labels"]["label_verification"])
    extension, _ = read_file_reference(path, fit["inputs"]["extension_labels"]["verification"])
    previous, _ = read_file_reference(path, fit["inputs"]["previous_fit"]["verification"])
    ext_manifest, ext_raw = read_file_reference(path, fit["inputs"]["extension_labels"]["manifest"])
    manifest = json.loads(ext_raw)
    if set(DEALS).intersection(manifest["partitions"]["training"]["seeds"] + manifest["partitions"]["review"]["seeds"]):
        raise ValueError("the reserved deals overlap the extended training or review split")

    _, terminal, _ = _linked_archive(ext_manifest, manifest["inputs"]["terminal_holdout"], target, summary_key=SUMMARY_KEY)
    scan_path, scan, _ = _linked_archive(ext_manifest, manifest["inputs"]["all_opening_scan"], target, summary_key=SUMMARY_KEY)
    confirmation, archive, _ = _linked_archive(scan_path, scan["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    history_size = terminal["prior_archived_deals_verified"] + len(terminal["cases"])
    historical = set(range(3751, 3751 + history_size))
    if terminal["pooled_deals"] != list(range(5601, 5901)) or historical != set(range(3751, 5901)):
        raise ValueError("the previous comparisons do not match the historical deal range")
    _check_evaluation(confirmation, archive, target, DEALS, historical)
    if DEALS != reserved:
        raise ValueError("expected the reserved 5901–5950 deals in increasing order")

    _, legacy, _, extended, value, scorer, _, model_refs = _fit_inputs(original, extension, previous, target, torch)
    if (fit["training_seeds"] != legacy["partitions"]["training"]["seeds"] + extended["partitions"]["training"]["seeds"]
            or fit["review_seeds"] != extended["partitions"]["review"]["seeds"] or fit["inputs"].keys() != model_refs.keys()):
        raise ValueError("the frozen readout and label archives have different deals")
    for name, ref in fit["inputs"].items():
        actual = (_reference(*read_file_reference(path, ref), target) if "path" in ref else
                  {key: _reference(*read_file_reference(path, link), target) for key, link in ref.items()})
        if actual != model_refs[name]:
            raise ValueError(f"the holdout used a different archive: {name}")

    head_path, head_data = read_file_reference(path, fit["readouts"])
    checked_path, checked_data = read_file_reference(verification, proof["readouts"])
    exported = json.loads(head_data)
    if (head_path.resolve() != checked_path.resolve() or head_data != checked_data
            or exported["version"] != 1 or exported["epochs"] != EPOCHS
            or exported["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"]
            or exported["training_seeds"] != fit["training_seeds"] or exported["method"] != fit["selected_method"]
            or set(exported["stages"]) != {STAGE}):
        raise ValueError("the exported 20-node readout does not match the frozen fit")
    weights = exported["stages"][STAGE]
    if (len(weights["weight"]) != value.model.state_value.in_features
            or any(type(x) not in (float, int) or not isfinite(x) for x in [*weights["weight"], weights["bias"]])):
        raise ValueError("the exported readout has invalid weights")
    heads = {int(STAGE): (torch.tensor([weights["weight"]], dtype=torch.float32),
                          torch.tensor([weights["bias"]], dtype=torch.float32))}
    return value, scorer, heads, history_size, {
        "fit": refs, **model_refs, "extended_readouts": _reference(head_path, head_data, target),
    }


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, heads, earlier, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, heads, torch, output, arms=ARMS))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {
        "inputs": refs, "settings": SETTINGS, "deals": DEALS, "primary_candidate": CANDIDATE,
        "prior_archived_deals_verified": earlier, "summary": _summary(rows, arms=ARMS), "cases": rows,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the locked expanded readout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"expanded first-probe holdout failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
