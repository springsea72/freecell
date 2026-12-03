"""Compare both terminal commands on 8551–8600 and recount the three holdouts."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_later_finalist_holdout as first
from benchmarks import compare_routed_later_finalist_replication as replication
from benchmarks import verify_opening_finalist_60_cli as trial_cli
from benchmarks.calibrate_opening_fusion_route import _linked_archive
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE as TWO_STAGE, _measure
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import SENTINEL
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_opening_finalist_60


DEALS, RESERVED = replication.RESERVED, list(range(8601, 8651))
POOLED_DEALS = replication.POOLED_DEALS + DEALS
SETTINGS = {**first.SETTINGS, "terminal_trial_option": trial_cli.FLAG}


def _inputs(verification, target):
    raw = verification.read_bytes()
    receipt = json.loads(raw)
    holdout = receipt["inputs"]["independent_comparisons"]
    source, report, pooled_evidence = _linked_archive(verification, holdout, target,
                                                      summary_key="pooled_summary_independently_recounted")
    release_proof, _ = read_file_reference(verification, holdout["verification"])
    first_proof, _ = read_file_reference(source, report["inputs"]["first_holdout"]["verification"])
    routing, window, model, before, data_splits, first_rows, refs = replication._inputs(first_proof, source)
    second_rows = report["cases"]
    earlier = first_rows + second_rows
    window_from_cli, _ = read_file_reference(verification, receipt["inputs"]["window"])
    if (report != replication._report(refs, before, data_splits, first_rows, second_rows)
            or report["reserved_validation_deals"] != DEALS or report["pooled_summary"]["qualifies_for_followup"] is not True
            or not same_file_path(window, window_from_cli) or receipt["deals_checked"] != len(earlier)
            or receipt["cli_configurations_verified"] != len(earlier) * len(first.BUDGETS)
            or len(receipt["candidate_model_branches_verified"]) != len(report["pooled_summary"]["model_branch_seeds"])):
        raise ValueError("expected the accepted two-cohort terminal verification and untouched reservation")
    for method in first.BUDGETS:
        expected = report["pooled_summary"]["methods"][method]
        confirmed = receipt["methods"][method]
        if (any(confirmed[key] != expected[key] for key in ("winning_seeds", "total_expanded_nodes"))
                or [row["seed"] for row in receipt["cases"][method]] != replication.POOLED_DEALS
                or confirmed["trace_replays"] != len(expected["winning_seeds"])):
            raise ValueError("a terminal release result differs from the archived holdouts")
    load_opening_finalist_60(routing, release_proof)
    manifest = {"frozen_manifest": report["inputs"]["frozen_manifest"]}
    count, data_splits = _replication_plan(source, manifest, data_splits, before, replication.DEALS, DEALS)
    _replication_plan(source, manifest, data_splits, count, DEALS, RESERVED)
    if set(POOLED_DEALS + RESERVED).intersection(data_splits["updated_readout_training_deals"]):
        raise ValueError("a validation or reserved deal was used to fit the trial readout")
    return routing, window, model, release_proof, count, data_splits, earlier, {
        "terminal_verification": _reference(verification, raw, target), "two_holdouts": pooled_evidence,
    }


def _confirm_candidate(row, scratch, *, window, verification, target):
    method, seed = first.CANDIDATE, row["seed"]
    candidate = row["methods"][method]
    scratch.write_bytes(SENTINEL)
    metadata = {name: str(value) if value is not None else None for name, value in trial_cli._metadata(row, method).items()}
    route, first_stage, outcome = _measure(seed, TWO_STAGE, window, scratch, existing_output=SENTINEL,
                                          options=(trial_cli.FLAG, verification), extra_fields=metadata,
                                          second_probe_nodes=first.FINAL_PROBE)
    if (route, first_stage, outcome) != (candidate["route"], candidate["first_stage"], candidate["outcome"]):
        raise ValueError(f"deal {seed}: trial command differs from the independent in-process search")
    if outcome["solved"]:
        saved, expected = read_file_reference(target, candidate["winning_path"])
        actual = scratch.read_bytes()
        if actual == expected:
            return
        # Equal move lists can share a baseline archive even when their limits differ.
        control_path = row["methods"][first.CONTROL].get("winning_path")
        cap = outcome["node_limit"]
        if (candidate["winning_path"] != control_path or json.loads(actual) != {**json.loads(expected), "max_nodes": cap}):
            raise ValueError(f"deal {seed}: trial command produced a different winning trace")
        path = saved.with_name(f"{method}.json")
        with path.open("xb") as handle:
            handle.write(actual)
        candidate["winning_path"] = _reference(path, actual, target)


def _report(refs, count, data_splits, earlier, rows):
    if [row["seed"] for row in earlier + rows] != POOLED_DEALS:
        raise ValueError("all three independent cohorts must appear in order without overlap")
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": data_splits,
            "earlier_deals": replication.POOLED_DEALS, "deals": DEALS, "pooled_deals": POOLED_DEALS,
            "reserved_validation_deals": RESERVED, "earlier_summary": replication._summary(earlier), "cases": rows,
            "summary": replication._summary(rows), "pooled_summary": replication._summary(earlier + rows)}


def run(verification, output):
    target = output / "comparison.json"
    routing, window, model, release, count, data_splits, earlier, refs = _inputs(verification, target)
    print(f"verified both terminal commands and isolated {count} prior deals from {DEALS[0]}–{DEALS[-1]}", file=sys.stderr, flush=True)
    confirm = partial(_confirm_candidate, window=window, verification=release, target=target)
    rows = first._measure_deals(DEALS, routing, window, model, output, confirm_candidate=confirm)
    return _report(refs, count, data_splits, earlier, rows)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical paired terminal holdouts")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["terminal_verification"])
    routing, _, model, _, count, data_splits, earlier, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if report != _report(refs, count, data_splits, earlier, rows):
        raise ValueError("the fixed terminal settings, seed separation or pooled result differs")
    details = paired._audit_cases(comparison, reproduction, rows, routing, budgets=first.BUDGETS,
                                  candidate_audit_options=lambda row: first._audit_options(row, model))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "pooled_summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "updated_readout_fit_isolated": len(data_splits["updated_readout_training_deals"]),
            "earlier_terminal_deals_verified": len(earlier), "pooled_deals_recounted": len(earlier) + len(rows),
            "cli_configurations_verified": len(rows) * len(first.BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified terminal release over the preceding 100 deals")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"60-node terminal holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
