"""Summarize equal-budget search comparisons across archived policy groups."""

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from artifact_integrity import manifest_file_reference
from benchmarks.policy_divergence_search import (
    ALTERNATE_RETRY_BUDGET, MAX_DEPTH, STAGED_DIRECT_BUDGET, STAGED_TOTAL_BUDGET, _decision_pair,
    _load_alternate_baseline, _load_group_cases, _matching_baseline_rows, _summarize_alternate,
)
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import symmetric_state_key
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY


METHODS = ("direct", "split", "staged", "alternate")
SETTINGS = {
    "mode": "alternate", "budgets": [STAGED_TOTAL_BUDGET], "max_depth": MAX_DEPTH,
    "collapse_symmetries": True, "direct_budget": STAGED_DIRECT_BUDGET, "retry_budget": ALTERNATE_RETRY_BUDGET,
    "search_priority": DEFAULT_SEARCH_PRIORITY, "retry_priority": BURIED_FIRST_SEARCH_PRIORITY,
}


def _tally(rows, *, methods=METHODS):
    totals = {}
    for method in methods:
        paired = Counter((row["direct"]["solved"], row[method]["solved"]) for row in rows)
        totals[method] = {
            "solved": paired[True, True] + paired[False, True],
            "expanded_nodes": sum(row[method]["expanded_nodes"] for row in rows),
        }
        if method != "direct":
            totals[method]["coverage_vs_direct"] = {
                "both": paired[True, True], "direct_only": paired[True, False],
                "method_only": paired[False, True], "neither": paired[False, False],
            }
    return totals


def _reuse_counts(identities):
    counts = Counter(identities)
    return {"distinct": len(counts), "by_occurrence_count": dict(Counter(counts.values()))}


def _load_report(summary_path, summary_payload, summary, path):
    payload = path.read_bytes()
    report = json.loads(payload)
    if report["settings"] != SETTINGS:
        raise ValueError(f"incompatible alternate search settings: {path}")
    selection = report["selection"]
    key = selection["training_seed"], selection["first_deal"]
    cases, sources, expected_selection = _load_group_cases(summary_path, summary, key)
    if selection != expected_selection or [(path.parent / ref).resolve() for ref in report["sources"]] != [
        source.resolve() for source in sources
    ]:
        raise ValueError(f"report does not identify the archived selection: {path}")
    rows = _matching_baseline_rows(report, summary_payload, cases, "alternate report")
    references = report["baseline_reports"]
    staged, baselines = _load_alternate_baseline(path.parent / references["staged"]["path"], summary_payload, cases)
    for name, (source, fingerprint) in baselines.items():
        ref = references[name]
        if ((path.parent / ref["path"]).resolve() != source.resolve()
                or any(ref.get(field) != value for field, value in fingerprint.items())):
            raise ValueError(f"baseline reference does not match {name}: {path}")
    if _summarize_alternate(report["cases"]) != report["summary"]:
        raise ValueError(f"alternate summary does not match its cases: {path}")

    measurements = []
    for case_key, row in sorted(rows.items()):
        old = staged[case_key]
        first, retry = row["direct"], row["retry"]
        expected_first = {field: value for field, value in old["direct"].items() if field != "trace"}
        if {field: value for field, value in first.items() if field != "trace"} != expected_first:
            raise ValueError(f"alternate first search differs from the staged report for {case_key}")
        prior = {**old["baseline"], "staged": {field: old[field] for field in ("solved", "expanded_nodes")}}
        solved = first["solved"] if retry is None else retry["solved"]
        expanded = first["expanded_nodes"] + (0 if retry is None else retry["expanded_nodes"])
        if (first["solved"] != (retry is None) or row["solved"] != solved or row["expanded_nodes"] != expanded
                or row["baseline"] != prior):
            raise ValueError(f"invalid retry or paired result for {case_key}")
        pair, board, _, _ = _decision_pair(cases[case_key])
        measurements.append((pair.seed, board.state_key(), {**prior, "alternate": {
            "solved": solved, "expanded_nodes": expanded,
        }}))
    return key, selection, measurements, {"size_bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def summarize_search_reports(summary_path, paths, target):
    summary_payload = summary_path.read_bytes()
    summary = json.loads(summary_payload)
    loaded = {}
    for path in paths:
        key, selection, measurements, fingerprint = _load_report(summary_path, summary_payload, summary, path)
        if key in loaded:
            raise ValueError(f"duplicate training seed and first deal: {key}")
        loaded[key] = selection, measurements, {"path": manifest_file_reference(path, target), **fingerprint}

    groups = []
    all_measurements = []
    for key in sorted(loaded):
        selection, measurements, report = loaded[key]
        groups.append({
            **selection, "divergent_cases": len(measurements),
            "methods": _tally([outcomes for _, _, outcomes in measurements]), "report": report,
        })
        all_measurements.extend(measurements)
    return {
        "source_summary": {
            "path": manifest_file_reference(summary_path, target), "size_bytes": len(summary_payload),
            "sha256": sha256(summary_payload).hexdigest(),
        },
        "settings": SETTINGS,
        "groups": groups,
        "total": {
            "divergent_cases": len(all_measurements),
            "deal_seeds": _reuse_counts(seed for seed, _, _ in all_measurements),
            "exact_positions": _reuse_counts(board for _, board, _ in all_measurements),
            "symmetric_positions": _reuse_counts(symmetric_state_key(board) for _, board, _ in all_measurements),
            "methods": _tally([outcomes for _, _, outcomes in all_measurements]),
        },
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Cross-checkpoint divergence summary")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the combined summary")
    parser.add_argument("reports", type=Path, nargs="+", help="Reports from --alternate-against")
    args = parser.parse_args(argv)
    target = args.output_dir / "summary.json"
    try:
        report = summarize_search_reports(args.summary, args.reports, target)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(target, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"search summary failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
