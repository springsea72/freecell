"""Replicate the fixed 60-node finalist rule and summarize both independent cohorts."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_holdout as first
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing


CONTROL = first.CONTROL
DEALS, RESERVED = first.RESERVED, list(range(8551, 8601))
POOLED_DEALS = first.DEALS + DEALS


def _verified_traces(source, cases):
    root = source.parent.resolve()
    traces = set()
    for row in cases:
        for method in row["methods"].values():
            if method["outcome"]["solved"]:
                path, _ = read_file_reference(source, method["winning_path"])
                path = path.resolve()
                if not path.is_relative_to(root / "traces" / f"seed_{row['seed']:06d}"):
                    raise ValueError("an archived win references a trace outside its deal directory")
                traces.add(path)
            elif "winning_path" in method:
                raise ValueError("an archived loss references a winning path")
    if traces != set((root / "traces").rglob("*.json")):
        raise ValueError("the first holdout trace inventory differs from its verified cases")
    return len(traces)


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    observed, _ = read_file_reference(source, report["inputs"]["observed_selection"]["verification"])
    routing, window, model, before, original_splits, refs = first._inputs(observed, source)
    cases = report["cases"]
    summary = first._summary(cases)
    traces = _verified_traces(source, cases)
    if (report["settings"] != first.SETTINGS or report["inputs"] != refs or report["deals"] != first.DEALS
            or [row["seed"] for row in cases] != first.DEALS or report["reserved_validation_deals"] != DEALS
            or report["historical_deals_isolated"] != before or report["splits"] != original_splits
            or report["summary"] != summary or summary["qualifies_for_followup"] is not True
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["cli_controls_recorded"] != len(cases) or receipt["terminal_configurations_reproduced"] != len(cases) * len(first.BUDGETS)
            or receipt["model_branches_reprobed"] != len(summary["model_branch_seeds"]) * len(first.BUDGETS)
            or receipt["updated_readout_fit_isolated"] != len(original_splits["updated_readout_training_deals"])
            or receipt["winning_traces_exact_replayed"] != traces or receipt["byte_identical_files"] != traces + 1):
        raise ValueError("expected the verified first holdout and its unchanged rule and reservation")

    _, _, _, _, manifest, *_ = load_fusion_routing(window).input_paths
    raw_manifest = manifest.read_bytes()
    model_refs = {"frozen_manifest": _reference(manifest, raw_manifest, source)}
    count, data_splits = _replication_plan(source, model_refs, original_splits, before, first.DEALS, DEALS)
    _replication_plan(source, model_refs, data_splits, count, DEALS, RESERVED)
    if set(POOLED_DEALS + RESERVED).intersection(data_splits["updated_readout_training_deals"]):
        raise ValueError("a validation or reserved deal was used to fit the updated readout")
    return routing, window, model, count, data_splits, cases, {"first_holdout": evidence,
                                                            "frozen_manifest": _reference(manifest, raw_manifest, target)}


def _summary(rows):
    summary = first._summary(rows)
    branches = set(summary["model_branch_seeds"])
    return {**summary, "model_branch_results": splits._summary([row for row in rows if row["seed"] in branches],
                                                               splits=first.BUDGETS, control=CONTROL)}


def _report(refs, count, data_splits, earlier, current):
    if [row["seed"] for row in earlier + current] != POOLED_DEALS:
        raise ValueError("both independent cohorts must appear in order without overlap")
    return {"inputs": refs, "settings": first.SETTINGS, "historical_deals_isolated": count, "splits": data_splits,
            "first_deals": first.DEALS, "deals": DEALS, "pooled_deals": POOLED_DEALS, "reserved_validation_deals": RESERVED,
            "first_summary": _summary(earlier), "cases": current, "summary": _summary(current), "pooled_summary": _summary(earlier + current)}


def run(verification, output):
    routing, window, model, count, data_splits, earlier, refs = _inputs(verification, output / "comparison.json")
    print(f"verified the fixed rule and isolated {count} previously observed deals from {DEALS[0]}–{DEALS[-1]}",
          file=sys.stderr, flush=True)
    rows = first._measure_deals(DEALS, routing, window, model, output)
    return _report(refs, count, data_splits, earlier, rows)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent replications")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["first_holdout"]["verification"])
    routing, _, model, count, data_splits, earlier, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if report != _report(refs, count, data_splits, earlier, rows):
        raise ValueError("the fixed settings, seed split or pooled result differs")
    details = paired._audit_cases(comparison, reproduction, rows, routing, budgets=first.BUDGETS,
                                  candidate_audit_options=lambda row: first._audit_options(row, model))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "pooled_summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "updated_readout_fit_isolated": len(data_splits["updated_readout_training_deals"]),
            "first_holdout_deals_verified": len(earlier), "pooled_deals_recounted": len(earlier) + len(rows),
            "cli_controls_recorded": len(DEALS), "terminal_configurations_reproduced": len(DEALS) * len(first.BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified first independent 60-node finalist holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification, output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"60-node finalist replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
