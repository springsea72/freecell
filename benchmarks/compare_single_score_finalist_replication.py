"""Repeat the frozen finalist comparison on 8851–8900 and pair both independent cohorts."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_single_score_finalist_holdout as first
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_routed_later_finalist_replication import _verified_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


DEALS, RESERVED = first.RESERVED, list(range(8901, 8951))
POOLED = first.DEALS + DEALS
SETTINGS = {**first.SETTINGS, "scope": "second_independent_50_single_score", "pooling": "same_fixed_methods_by_seed"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    preceding, _ = read_file_reference(source, report["inputs"]["locked_policy_comparison"]["verification"])
    routing, model, readout, history, fit, refs = first._inputs(preceding, source)
    previous = report["cases"]
    receipt = json.loads(verification.read_bytes())
    trace_count = _verified_traces(source, previous)
    model_trials = sum(trial["route"] == routes.MODEL for row in previous for trial in row["methods"].values())
    if (
        report != first._report(refs, history, fit, previous) or report["reserved_validation_deals"] != DEALS
        or report["summary"]["qualifies_for_followup"] is not True
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["independent_configurations_reproduced"] != len(previous) * len(first.BUDGETS)
        or receipt["model_branches_reprobed"] != model_trials
        or receipt["winning_traces_exact_replayed"] != trace_count
        or receipt["byte_identical_files"] != trace_count + 1
    ):
        raise ValueError("expected the independently verified first holdout and its untouched replication cohort")
    window = routing.input_paths[1]
    manifest = {"frozen_manifest": json.loads(window.read_bytes())["inputs"]["frozen_manifest"]}
    history, split = _replication_plan(window, manifest, fit, history, first.DEALS, DEALS)
    _replication_plan(window, manifest, split, history, DEALS, RESERVED)
    trained = set(split["updated_readout_training_deals"] + split["locked_40_training_deals"])
    if trained.intersection(POOLED + RESERVED):
        raise ValueError("an independent or reserved deal overlaps a fixed readout's fitting seeds")
    return routing, model, readout, history, split, previous, {"first_holdout": evidence}


def _changed_finalists(rows, seeds):
    changes = []
    for row in rows:
        if row["seed"] not in seeds:
            continue
        control, candidate = (row["methods"][method] for method in first.BUDGETS)
        before, after = control["outcome"], candidate["outcome"]
        changes.append({"seed": row["seed"], "control_selected_index": control["probes"]["selected_index"],
                        "candidate_selected_index": candidate["probes"]["selected_index"],
                        "control_solved": before["solved"], "candidate_solved": after["solved"],
                        "expanded_nodes_delta": after["total_expanded_nodes"] - before["total_expanded_nodes"]})
    return changes


def _report(refs, history, fit, previous, rows):
    if [row["seed"] for row in rows] != DEALS or [row["seed"] for row in previous + rows] != POOLED:
        raise ValueError("the two fixed cohorts must appear once and in seed order")
    joined = previous + rows
    pooled = first._summary(joined)
    pooled["changed_finalists"] = _changed_finalists(joined, set(pooled["changed_finalist_seeds"]))
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": history, "splits": fit,
            "first_deals": first.DEALS, "deals": DEALS, "pooled_deals": POOLED, "reserved_validation_deals": RESERVED,
            "first_summary": first._summary(previous), "cases": rows, "summary": first._summary(rows), "pooled_summary": pooled}


def run(verification, target):
    routing, model, readout, history, fit, previous, refs = _inputs(verification, target)
    target.parent.mkdir(parents=True, exist_ok=False)
    print(f"kept both scorers fixed and isolated 50 new deals from {history} prior deals", file=sys.stderr, flush=True)
    rows = []
    for seed in DEALS:
        rows.append(first._case(seed, routing, model, readout, target.parent))
        if len(rows) % 10 == 0:
            print(f"compared both scores on {len(rows)}/{len(DEALS)} replication deals", file=sys.stderr, flush=True)
    return _report(refs, history, fit, previous, rows)


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical replication reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["first_holdout"]["verification"])
    routing, model, readout, history, fit, previous, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if report != _report(refs, history, fit, previous, rows):
        raise ValueError("the verified partitions, case outcomes or pooled pairing differ")
    details = paired._audit_cases(comparison, duplicate, rows, routing, budgets=first.BUDGETS,
                                  method_audit_options=lambda method, row: first._audit_options(method, row, model, readout))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "pooled_summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "first_holdout_deals_verified": len(previous),
            "pooled_deals_recounted": len(previous) + len(rows),
            "independent_configurations_reproduced": len(rows) * len(first.BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified first independent finalist comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification.resolve(), comparison)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"single-score replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
