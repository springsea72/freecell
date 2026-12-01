"""Replicate the released FreeCell fusion strategies on reserved deals 5851–5900."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import (
    DEALS as PREVIOUS_CLI_DEALS, SETTINGS, _archived_case, _confirmation_batches, _measure_deals, _summary,
)
from benchmarks.compare_opening_finalist_budgets import (
    RESERVED, SETTINGS as BUDGET_SETTINGS, _inputs as _budget_inputs, _summary as _budget_summary,
)
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation
from benchmarks.validate_opening_first_probe_holdout import DEALS as FIRST_PROBE_DEALS
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


DEALS = RESERVED


def _inputs(verification, target):
    path, budgets, budget_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    if (budgets["settings"] != BUDGET_SETTINGS or budgets["reserved_validation_deals"] != RESERVED
            or budgets["summary"] != _budget_summary(budgets["cases"]) or proof["deals"] != 35
            or proof["reserved_validation_deals_used"] is not False):
        raise ValueError("the finalist-budget comparison does not match the reserved replication")
    scan_path, scan, _ = _linked_archive(path, budgets["inputs"]["scan"], target, summary_key=SUMMARY_KEY)
    cli_path, cli, cli_refs = _linked_archive(scan_path, scan["inputs"]["cli_holdout"], target, summary_key=SUMMARY_KEY)
    last_path, last, last_refs = _linked_archive(path, budgets["inputs"]["holdout"], target, summary_key=SUMMARY_KEY)
    confirmation_proof, _ = read_file_reference(cli_path, cli["inputs"]["confirmation"]["verification"])
    cohorts, _ = _confirmation_batches(confirmation_proof, target)
    prior = [_archived_case(row) for _, batch in cohorts for row in batch["cases"]]
    prior_cli = cli["cases"]
    last_cases = last["cases"]
    previous = prior + prior_cli + [_archived_case(row) for row in last_cases]
    if (cli["settings"] != SETTINGS or cli["deals"] != PREVIOUS_CLI_DEALS or last["deals"] != FIRST_PROBE_DEALS
            or [row["seed"] for row in prior_cli] != PREVIOUS_CLI_DEALS or [row["seed"] for row in last_cases] != FIRST_PROBE_DEALS
            or cli["summary"] != _summary(prior_cli) or cli["pooled_summary"] != _summary(prior + prior_cli)
            or cli["pooled_deals"] != list(range(5601, 5801))
            or [row["seed"] for row in previous] != list(range(5601, 5851))):
        raise ValueError("the prior cohorts do not match the verified 250-deal history")

    history_size = last["prior_archived_deals_verified"] + len(last_cases)
    historical = set(range(3751, 3751 + history_size))
    if historical != set(range(3751, 5851)):
        raise ValueError("the previous holdout does not account for all historical deals")
    confirmation, archived = cohorts[-1]
    _check_evaluation(confirmation, archived, target, DEALS, historical)
    if DEALS != RESERVED:
        raise ValueError("expected the reserved 5851–5900 deals in increasing order")

    second_stage_proof, _ = read_file_reference(path, budgets["inputs"]["second_stage"]["verification"])
    _, sampled, routing, verified = _budget_inputs(second_stage_proof, target)
    manifest = verified["frozen_manifest"]
    for source, report in ((cli_path, cli), (last_path, last), *cohorts):
        if _reference(*read_file_reference(source, report["inputs"]["frozen_manifest"]), target) != manifest:
            raise ValueError("the prior and new comparisons use different frozen models")
    if [row["seed"] for row in sampled] != budgets["deals"] or verified["holdout"] != last_refs:
        raise ValueError("the selected configuration refers to a different archive")
    window, window_data = read_file_reference(cli_path, cli["inputs"]["window_verification"])
    if window.resolve() != routing.input_paths[0].resolve():
        raise ValueError("the CLI replication uses another verified window")
    return window, previous, history_size, {
        "previous_cli_holdout": cli_refs, "finalist_budget_comparison": budget_refs, **verified,
        "window_verification": _reference(window, window_data, target),
    }


def run(verification, output):
    target = output / "comparison.json"
    window, previous, history_size, refs = _inputs(verification, target)
    rows = _measure_deals(DEALS, window, output)
    pooled = previous + rows
    return {
        "inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": history_size,
        "cases": rows, "summary": _summary(rows), "pooled_deals": [row["seed"] for row in pooled],
        "pooled_summary": _summary(pooled),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verified comparison of finalist probe lengths")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_json(args.output_dir / "comparison.json", run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"fusion CLI replication failed: {exc}", file=sys.stderr)
        return 1
    print(args.output_dir / "comparison.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
