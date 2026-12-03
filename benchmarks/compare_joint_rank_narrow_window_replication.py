"""Replicate the fixed 2,590 window on 8751–8800 and pair both independent batches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_joint_rank_narrow_window_holdout as first
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_routed_later_finalist_replication import _verified_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


DEALS, RESERVED = first.RESERVED, list(range(8801, 8851))
POOLED_DEALS = first.DEALS + DEALS
SETTINGS = {**first.SETTINGS, "scope": "second_independent_narrow_window_pair", "pooling": "same_fixed_windows_by_seed"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    observed, _ = read_file_reference(source, report["inputs"]["observed_window_comparison"]["verification"])
    routing, model, readout, history, original_fit, prescreen, refs = first._inputs(observed, source)
    rows = report["cases"]
    trace_count = _verified_traces(source, rows)
    model_trials = sum(trial["route"] == routes.MODEL for row in rows for trial in row["methods"].values())
    observations = sum(len(stage) for row in rows for diag in row["diagnostics"].values() for stage in diag["observations"].values())
    if (report != first._report(refs, history, original_fit, prescreen, rows) or report["reserved_validation_deals"] != DEALS
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["independent_configurations_reproduced"] != len(rows) * len(first.WINDOWS)
            or receipt["observed_changed_routes_reproduced"] != len(prescreen["changed_routes_live_reproduced"])
            or receipt["finalist_pauses_reproduced"] != observations or receipt["model_branches_reprobed"] != model_trials
            or receipt["winning_traces_exact_replayed"] != trace_count or receipt["byte_identical_files"] != trace_count + 1):
        raise ValueError("expected the independently verified first narrow-window holdout and untouched next cohort")

    window_report = routing.input_paths[1]
    manifest = {"frozen_manifest": json.loads(window_report.read_bytes())["inputs"]["frozen_manifest"]}
    count, fit = _replication_plan(window_report, manifest, original_fit, history, first.DEALS, DEALS)
    _replication_plan(window_report, manifest, fit, count, DEALS, RESERVED)
    fitted = set(fit["updated_readout_training_deals"] + fit["terminal_readout_training_deals"])
    if fitted.intersection(POOLED_DEALS + RESERVED):
        raise ValueError("a pooled independent or reserved deal intersects either readout fit")
    return routing, model, readout, count, fit, rows, {"first_holdout": evidence}


def _changed_routes(rows):
    changed = []
    for row in rows:
        control, candidate = (row["methods"][method] for method in first.WINDOWS)
        if control["route"] == candidate["route"]:
            continue
        stage = control["first_stage"]
        age = control["first_stage_expanded_nodes"] - int(stage["first_peak_expansion"])
        if (control["route"], candidate["route"]) != (routes.MODEL, routes.CONTINUE) or not (
                first.WINDOWS[first.CONTROL] <= age < first.WINDOWS[first.CANDIDATE]):
            raise ValueError("a route migrated outside the fixed window-difference interval")
        before, after = control["outcome"], candidate["outcome"]
        changed.append({"seed": row["seed"], "peak_age": age, "control_route": control["route"], "candidate_route": candidate["route"],
                        "control_solved": before["solved"], "candidate_solved": after["solved"],
                        "expanded_nodes_delta": after["total_expanded_nodes"] - before["total_expanded_nodes"]})
    return changed


def _report(refs, history, fit, previous, current):
    if [row["seed"] for row in previous + current] != POOLED_DEALS:
        raise ValueError("both independent cohorts must appear in order without overlap")
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": history, "splits": fit,
            "first_deals": first.DEALS, "deals": DEALS, "pooled_deals": POOLED_DEALS, "reserved_validation_deals": RESERVED,
            "first_summary": first._summary(previous), "cases": current, "summary": first._summary(current),
            "pooled_summary": {**first._summary(previous + current), "changed_routes": _changed_routes(previous + current)}}


def run(verification, output):
    routing, model, readout, history, fit, previous, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    print(f"kept both windows fixed and isolated the second cohort from {history} prior deals", file=sys.stderr, flush=True)
    rows = []
    for seed in DEALS:
        rows.append(first._case(seed, routing, model, readout, output))
        if len(rows) % 10 == 0:
            print(f"compared both fixed windows on {len(rows)}/{len(DEALS)} second-cohort deals", file=sys.stderr, flush=True)
    return _report(refs, history, fit, previous, rows)


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical independent replication reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["first_holdout"]["verification"])
    routing, model, readout, history, fit, previous, refs = _inputs(verification, comparison)
    rows = report["cases"]
    if report != _report(refs, history, fit, previous, rows):
        raise ValueError("the fixed windows, independent partitions or pooled pairing differs")
    details = paired._audit_cases(comparison, duplicate, rows, routing, budgets=first.BUDGETS,
                                  candidate_decision=first._policy(first.CANDIDATE),
                                  method_audit_options=lambda method, row: first._audit_options(method, row, model, readout))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "pooled_summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "first_holdout_deals_verified": len(previous),
            "pooled_deals_recounted": len(previous) + len(rows), "independent_configurations_reproduced": len(rows) * len(first.WINDOWS),
            "finalist_pauses_reproduced": sum(len(stage) for row in rows for diag in row["diagnostics"].values()
                                             for stage in diag["observations"].values()), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified first independent narrow-window holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"narrow-window replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
