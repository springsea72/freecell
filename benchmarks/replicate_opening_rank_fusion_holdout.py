"""Repeat the fixed opening rank fusion comparison on reserved deals 4601–4650."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_rank_fusion_holdout import (
    DEALS as FIRST_DEALS, METHODS, PAIRS, SETTINGS, _load_inputs as _load_fusion_inputs, _measure_batch,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(4601, 4651))


def _tie_seeds(rows):
    ties = []
    for row in rows:
        if row["fusion"] is None:
            continue
        sums = [entry["action_rank"] + entry["value_rank"] for entry in row["fusion"]["fused_class_order"]]
        if sums.count(sums[1]) > 1:
            ties.append(row["seed"])
    return ties


def _load_inputs(verification, target, torch):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, data = read_file_reference(verification, proof["report"])
    comparison = json.loads(data)
    rows = comparison["cases"]
    if (comparison["deals"] != FIRST_DEALS or [row["seed"] for row in rows] != FIRST_DEALS
            or comparison["settings"] != SETTINGS or not proof["summary_recounted"] or not proof["byte_identical_reproduction"]
            or proof["deals"] != len(rows) or comparison["summary"] != _summarize(rows, methods=METHODS, pairs=PAIRS)
            or proof["fused_rank_sum_ties_at_second"] != _tie_seeds(rows)):
        raise ValueError("the preceding holdout does not match the verified fusion protocol")
    if set(DEALS).intersection(FIRST_DEALS):
        raise ValueError("replication deals overlap the preceding fusion holdout")

    scan_proof, _ = read_file_reference(source, comparison["inputs"]["opening_scan"]["verification"])
    bundle, scorer, historical_count, inputs = _load_fusion_inputs(scan_proof, target, torch, deals=DEALS)
    for name in ("comparison", "verification", "frozen_manifest"):
        path, payload = read_file_reference(source, comparison["inputs"][name])
        if _reference(path, payload, target) != inputs[name]:
            raise ValueError(f"the preceding holdout used a different verified input: {name}")
    if (historical_count != proof["prior_archived_deals_verified"] or historical_count != comparison["prior_archived_deals_verified"]
            or historical_count + len(rows) != 850):
        raise ValueError("historical evaluation archive does not account for all previous deals")
    return rows, bundle, scorer, historical_count + len(rows), {
        "prior_comparison": _reference(source, data, target), "prior_verification": _reference(verification, proof_data, target),
        "frozen_manifest": inputs["frozen_manifest"], "opening_scan": inputs["opening_scan"],
    }


def _fusion_summary(rows):
    tied = _tie_seeds(rows)
    branch_wins = {arm: [row["seed"] for row in rows if row["fusion"] is not None and row["methods"][arm]["solved"]]
                   for arm in ("fusion_action_representative", "fusion_value_representative")}
    return {"rank_sum_ties_at_second": tied,
            "branch_wins_at_tied_second": {arm: sorted(set(seeds).intersection(tied)) for arm, seeds in branch_wins.items()},
            "branch_wins_at_untied_second": {arm: sorted(set(seeds).difference(tied)) for arm, seeds in branch_wins.items()}}


def run(verification, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior, bundle, scorer, historical, inputs = _load_inputs(verification, target, torch)
    rows = _measure_batch(DEALS, bundle, scorer, output, torch)
    pooled = [*prior, *rows]
    return {"inputs": inputs, "prior_archived_deals_verified": historical, "deals": DEALS, "settings": SETTINGS,
            "summary": _summarize(rows, methods=METHODS, pairs=PAIRS),
            "pooled_summary": _summarize(pooled, methods=METHODS, pairs=PAIRS),
            "fusion_summary": _fusion_summary(rows), "pooled_fusion_summary": _fusion_summary(pooled), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the first fusion holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening rank fusion replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
