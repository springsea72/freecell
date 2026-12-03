"""Measure both search routes on every first-stage pause in the 8701–8800 comparison."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_joint_rank_narrow_window_holdout as first
from benchmarks import compare_joint_rank_narrow_window_replication as pooled
from benchmarks import compare_joint_rank_paused_routes as search
from benchmarks import compare_paused_initial_routes as routes
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_later_finalist_replication import _verified_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


DEALS, RESERVED = pooled.POOLED_DEALS, pooled.RESERVED
SETTINGS = {**search.SETTINGS, "scope": "all_narrow_window_holdout_first_stage_pauses"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="pooled_summary_independently_recounted")
    first_proof, _ = read_file_reference(source, report["inputs"]["first_holdout"]["verification"])
    routing, model, readout, history, fit, previous, refs = pooled._inputs(first_proof, source)
    current = report["cases"]
    receipt = json.loads(verification.read_bytes())
    traces = _verified_traces(source, current)
    if (
        report != pooled._report(refs, history, fit, previous, current)
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["first_holdout_deals_verified"] != len(previous)
        or receipt["pooled_deals_recounted"] != len(DEALS)
        or receipt["independent_configurations_reproduced"] != len(current) * len(first.WINDOWS)
        or receipt["winning_traces_exact_replayed"] != traces
        or receipt["byte_identical_files"] != traces + 1
    ):
        raise ValueError("expected a verified narrow-window pair for the two source cohorts")
    prior_source, _ = read_file_reference(source, refs["first_holdout"]["report"])
    cases = [
        (path, row["seed"], row["methods"][first.CONTROL], row["diagnostics"][first.CONTROL])
        for path, batch in ((prior_source, previous), (source, current))
        for row in batch
    ]
    control = report["pooled_summary"]["methods"][first.CONTROL]
    return routing, model, readout, cases, control, {"pooled_holdout": evidence}


def _exclusive_routes(rows, summary):
    only = {seed: route for route, key in ((routes.CONTINUE, "continuation_only"), (routes.MODEL, "model_branch_only"))
            for seed in summary[key]}
    cases = [
        {"seed": row["seed"], "winning_route": only[row["seed"]], "selected_route": row["selected_route"],
         "peak_age": row["expanded_since_first_peak"], "foundation_peak": row["foundation_peak"],
         "winning_total_expanded_nodes": row["routes"][only[row["seed"]]]["outcome"]["total_expanded_nodes"]}
        for row in rows if row["seed"] in only
    ]
    return sorted(cases, key=lambda row: (row["peak_age"] is None, row["peak_age"], row["seed"]))


def _report(refs, rows, first_wins, control):
    summary = routes._summary(rows, first_wins)
    control_wins = set(control["winning_seeds"])
    control_pauses = {route: control["routes"].get(route, 0) for route in routes.ROUTES}
    if (
        summary["selected_route_counts"] != control_pauses
        or set(first_wins + summary["selected_winning_seeds"]) != control_wins
        or len(rows) + control["routes"].get("first_stage", 0) != len(DEALS)
    ):
        raise ValueError("the analyzed pause inventory or selected winners differ from the pooled control")
    summary["exclusive_wins_by_peak_age"] = _exclusive_routes(rows, summary)
    summary["cohorts"] = {
        f"{batch[0]}_{batch[-1]}": routes._summary([row for row in rows if row["seed"] in batch],
                                                  [seed for seed in first_wins if seed in batch])
        for batch in (first.DEALS, pooled.DEALS)
    }
    return {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED,
            "first_stage_winning_seeds": first_wins, "cases": rows, "summary": summary}


def _build(verification, target, *, recorded=None, duplicate=None):
    routing, model, readout, cases, control, refs = _inputs(verification, target)
    rows, first_wins, new_paths = search._compare_cases(target, routing, model, readout, cases,
                                                       recorded=recorded, duplicate=duplicate)
    return _report(refs, rows, first_wins, control), new_paths


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical dual-route comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["pooled_holdout"]["verification"])
    rebuilt, traces = _build(verification, comparison, recorded=report, duplicate=duplicate)
    if rebuilt != report or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently repeated rows, summary or new wins differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "first_stages_reproduced": len(DEALS), "actual_window_routes_matched": len(report["cases"]),
            "route_trials_reproduced": len(report["cases"]) * len(routes.ROUTES),
            "new_winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8701–8800 pooled window comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"narrow-window pause comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
