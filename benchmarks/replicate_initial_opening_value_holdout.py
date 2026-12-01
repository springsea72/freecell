"""Test the same frozen opening selectors on reserved deals 4451–4500."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.build_initial_opening_value_dataset import RESERVED_HOLDOUT
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_initial_opening_value_holdout import (
    METHODS, PAIRS, SEARCH_SETTINGS, TRAINING_SEED, _design, _measure_batch, _read_frozen,
)
from benchmarks.rank_divergent_successors import _check_split
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(4451, 4501))


def _load_inputs(verification, target, torch):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    prior_path, prior_data = read_file_reference(verification, proof["report"])
    prior = json.loads(prior_data)
    rows = prior["cases"]
    if (prior["deals"] != RESERVED_HOLDOUT or [row["seed"] for row in rows] != RESERVED_HOLDOUT
            or prior["settings"] != SEARCH_SETTINGS or prior["selectors"] != _design()["selectors"]
            or proof["deals"] != len(rows) or not proof["summary_recounted"] or not proof["byte_identical_reproduction"]
            or prior["summary"] != _summarize(rows, methods=METHODS, pairs=PAIRS)):
        raise ValueError("earlier holdout does not match the verified search protocol")

    manifest, raw = read_file_reference(prior_path, prior["inputs"]["frozen_manifest"])
    freeze_verification, freeze_data = read_file_reference(verification, proof["freeze_verification"])
    freeze = json.loads(freeze_data)
    certified_path, certified_bytes = read_file_reference(freeze_verification, freeze["manifest"])
    if (certified_path.resolve() != manifest.resolve() or certified_bytes != raw
            or not freeze["byte_identical_manifest_and_checkpoints"] or freeze["reserved_deals_used_in_fitting"] != 0
            or freeze["independently_retrained_parameter_matches"] != 2):
        raise ValueError("earlier holdout uses a different or unverified frozen model manifest")
    manifest_data, bundles = _read_frozen(manifest, torch)
    if manifest_data != raw:
        raise ValueError("frozen manifest changed during verification")

    frozen = json.loads(raw)
    historical_count = frozen["prior_archived_deals_verified"] + len(rows)
    if historical_count != 700 or set(DEALS).intersection(range(3751, 4451)):
        raise ValueError("replication deals overlap earlier evaluations or evaluated deal coverage is incomplete")
    for bundle in bundles.values():
        _check_split(bundle.metadata, TRAINING_SEED, set(DEALS))
    data_manifest, data = read_file_reference(manifest, frozen["inputs"]["dataset_manifest"])
    _, evidence = read_file_reference(data_manifest, json.loads(data)["inputs"]["search_evidence"])
    split = json.loads(evidence)["split"]
    earlier = set(split["training_seeds"]) | set().union(*split["prior_seeds"].values())
    if set(DEALS).intersection(earlier | set(frozen["training"]["training_seeds"])):
        raise ValueError("replication deals overlap training, calibration or earlier evidence")
    return rows, bundles, historical_count, {
        "prior_comparison": _reference(prior_path, prior_data, target),
        "prior_verification": _reference(verification, proof_data, target),
        "frozen_manifest": _reference(manifest, raw, target),
        "freeze_verification": _reference(freeze_verification, freeze_data, target),
    }


def run(verification, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior, bundles, historical_count, inputs = _load_inputs(verification, target, torch)
    rows = _measure_batch(DEALS, bundles, output, torch)
    return {
        "inputs": inputs, "prior_archived_deals_verified": historical_count,
        "deals": DEALS, "settings": SEARCH_SETTINGS, "selectors": _design()["selectors"],
        "summary": _summarize(rows, methods=METHODS, pairs=PAIRS),
        "pooled_summary": _summarize([*prior, *rows], methods=METHODS, pairs=PAIRS), "cases": rows,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the first frozen holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening value holdout replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
