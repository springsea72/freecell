"""Replicate the frozen opening probe comparison on two more 50-deal cohorts."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_probe_budgets_holdout import (
    DEALS as FIRST_DEALS, SETTINGS, _load_inputs as _load_first_inputs, _measure, _summary,
)
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


BATCHES = {"5451_5500": list(range(5451, 5501)), "5501_5550": list(range(5501, 5551))}


def _load_inputs(verification, target, torch):
    path, first, first_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    cases = first["cases"]
    if (first["deals"] != FIRST_DEALS or [row["seed"] for row in cases] != FIRST_DEALS or first["settings"] != SETTINGS
            or first["summary"] != _summary(cases) or len(cases) != proof["deals"]
            or len(cases) != proof["independent_primary_deals"]
            or len(first["summary"]["triggered_seeds"]) != proof["independent_branch_deals"]
            or SETTINGS["diagnostic_seeds_excluded"] != proof["diagnostic_deals_excluded"]
            or [row["seed"] for row in first["diagnostics"]] != proof["diagnostic_deals_excluded"]):
        raise ValueError("the first holdout does not match the verified cohorts and fixed strategy")
    earlier = first["prior_archived_deals_verified"]
    historical = set(range(3751, 3751 + earlier)) | set(FIRST_DEALS)
    fresh = [seed for batch in BATCHES.values() for seed in batch]
    evaluation = set(fresh)
    if (earlier != proof["prior_archived_deals_verified"] or historical != set(range(3751, 5451))
            or len(fresh) != 100 or len(evaluation) != 100 or evaluation & historical):
        raise ValueError("new deals overlap historical evaluations, overlap each other or lack complete coverage")

    frozen, raw = read_file_reference(path, first["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    later_path, later_raw = read_file_reference(path, first["inputs"]["later_holdout"]["report"])
    holdout_path, holdout_raw = read_file_reference(later_path, json.loads(later_raw)["inputs"]["holdout"]["report"])
    readouts, _ = read_file_reference(holdout_path, json.loads(holdout_raw)["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(readouts, target, evaluation, _reference(frozen, raw, target))
    if list(BATCHES.items()) != [("5451_5500", list(range(5451, 5501))), ("5501_5550", list(range(5501, 5551)))]:
        raise ValueError("expected the two reserved 50-deal cohorts in increasing order")

    scan, _ = read_file_reference(path, first["inputs"]["two_budget_scan"]["verification"])
    value, scorer, _, verified, model_refs = _load_first_inputs(scan, target, torch)

    def rebase(link):
        return _reference(*read_file_reference(path, link), target)

    if verified != earlier or set(first["inputs"]) != set(model_refs):
        raise ValueError("the first holdout and its verification chain cover different inputs")
    for name, ref in first["inputs"].items():
        actual = rebase(ref) if name == "frozen_manifest" else {key: rebase(link) for key, link in ref.items()}
        if actual != model_refs[name]:
            raise ValueError("the replication did not use the frozen holdout inputs")
    return value, scorer, cases, len(historical), {**model_refs, "first_holdout": first_refs}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, first, earlier, inputs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    batches = {"5401_5450": {"deals": FIRST_DEALS, "summary": _summary(first)}}
    for name, seeds in BATCHES.items():
        batch = []
        for seed in seeds:
            try:
                batch.append(_measure(seed, value, scorer, torch, output))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(batch) % 10 == 0:
                print(f"{name}: compared {len(batch)}/{len(seeds)} deals", file=sys.stderr, flush=True)
        batches[name] = {"deals": seeds, "summary": _summary(batch)}
        rows.extend(batch)
    return {
        "inputs": inputs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
        "prior_archived_deals_verified": earlier, "batches": batches, "summary": _summary(rows),
        "pooled_deals": [row["seed"] for row in first + rows], "pooled_summary": _summary(first + rows),
        "cases": rows,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification for the 5401–5450 budget comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening probe-budget replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
