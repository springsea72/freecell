"""Measure winning node limits and fixed budget splits on deals 4401–4500."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.measure_initial_opening_node_limits import TOTAL_NODES, _measure_case, _summarize
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY


RANKED_METHODS = ("shared_encoder_value_first", "shared_encoder_value_second")
TWO_OPENING_FIRST_BUDGETS = (250, 500, 625, 750, 1000)
CONTINUATION_BUDGETS = (250, 500, 625)


def _load_inputs(verification, target):
    source, scan, scan_refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    common = {"first_stage_nodes": FIRST_STAGE_NODES, "search_priority": DEFAULT_SEARCH_PRIORITY,
              "collapse_symmetries": True}
    scan_settings = {**common, "first_stage_depth": INITIAL_DEPTH, "nodes_per_successor": FALLBACK_NODES,
                     "successor_depth": INITIAL_DEPTH - 1}
    comparison_settings = {**common, "direct_nodes": TOTAL_NODES, "direct_depth": INITIAL_DEPTH,
                           "nodes_per_fallback": FALLBACK_NODES, "fallback_depth": INITIAL_DEPTH - 1}
    rows = scan["cases"]
    if (any(scan["settings"].get(key) != value for key, value in scan_settings.items())
            or not proof["independently_recounted_summary"] or not proof["independently_recounted_batch_summaries"]
            or len(rows) != proof["deals"] or len(rows) != 28
            or sum(len(row["successors"]) for row in rows) != proof["independent_opening_searches"]
            or sum(len(row["solving_indices"]) for row in rows) != proof["winning_traces_verified"]
            or proof["winning_traces_verified"] != 32 or proof["archived_direct_winning_traces_verified"] != 2
            or [row["seed"] for row in rows] != scan["deals"]):
        raise ValueError("opening evidence does not match the verified two-cohort scan")

    comparisons, references = {}, {}
    for label, start in (("first", 4401), ("second", 4451)):
        receipt, _ = read_file_reference(source, scan["inputs"][f"{label}_verification"])
        path, comparison, refs = _verified_report(receipt, target)
        linked, data = read_file_reference(source, scan["inputs"][f"{label}_comparison"])
        deals = list(range(start, start + 50))
        if (path.resolve() != linked.resolve() or comparison != json.loads(data)
                or comparison["deals"] != deals or [row["seed"] for row in comparison["cases"]] != deals
                or any(comparison["settings"].get(key) != value for key, value in comparison_settings.items())):
            raise ValueError(f"verified holdout cases or search settings differ: {label}")
        comparisons.update({row["seed"]: (path, row) for row in comparison["cases"] if not row["first_stage"]["solved"]})
        references[label] = refs
    if list(comparisons) != scan["deals"] or sum(row["direct"]["solved"] for _, row in comparisons.values()) != 2:
        raise ValueError("verified holdouts do not account for all scanned first-stage misses")
    return source, rows, comparisons, {"opening_scan": scan_refs, "comparisons": references}


def _coordinate_limits(scan, measured):
    limits = {path["index"]: path["minimum_winning_limit"] for path in measured["openings"]}
    groups = defaultdict(dict)
    for branch in scan["successors"]:
        index = branch["index"]
        groups[branch["symmetry_class"]][index] = limits.get(index)
    return [
        {"symmetry_class": group, "coordinate_limits": coordinates}
        for group, coordinates in groups.items() if len(set(coordinates.values())) > 1
    ]


def _ranked_budget_splits(rows):
    def wins(row, method, limit):
        index = row["ranked_opening_indices"][method]
        return any(path["index"] == index and path["minimum_winning_limit"] <= limit for path in row["openings"])

    first, second = RANKED_METHODS
    two = []
    for limit in TWO_OPENING_FIRST_BUDGETS:
        quota = FALLBACK_NODES - limit
        first_wins = {row["seed"] for row in rows if wins(row, first, limit)}
        second_wins = {row["seed"] for row in rows if row["seed"] not in first_wins and wins(row, second, quota)}
        two.append({"first_nodes": limit, "second_nodes": quota, "first_wins": sorted(first_wins),
                    "second_wins": sorted(second_wins), "recoveries": sorted(first_wins | second_wins)})

    queues = []
    for limit in CONTINUATION_BUDGETS:
        quota = FALLBACK_NODES - limit
        direct_wins = {row["seed"] for row in rows if row["continuation"] is not None
                       and row["continuation"]["additional_node_limit"] <= limit}
        for name in RANKED_METHODS:
            branch_wins = {row["seed"] for row in rows if row["seed"] not in direct_wins and wins(row, name, quota)}
            queues.append({"continuation_nodes": limit, "opening_nodes": quota, "opening_method": name,
                           "continuation_wins": sorted(direct_wins), "opening_wins": sorted(branch_wins),
                           "recoveries": sorted(direct_wins | branch_wins)})
    return {"two_ranked_openings": two, "continuation_then_ranked_opening": queues}


def run(verification, output):
    source, scans, comparisons, inputs = _load_inputs(verification, output / "limits.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for scan in scans:
        seed = scan["seed"]
        comparison, case = comparisons[seed]
        try:
            measured = _measure_case(source, comparison, scan, case, output)
            measured["ranked_opening_indices"] = {method: scan["selections"][method] for method in RANKED_METHODS}
            measured["symmetry_classes_with_different_limits"] = _coordinate_limits(scan, measured)
        except (IndexError, KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        rows.append(measured)
        if len(rows) % 7 == 0:
            print(f"measured archived winning limits for {len(rows)}/{len(scans)} deals", file=sys.stderr, flush=True)
    summary = _summarize(rows)
    summary["symmetry_classes_with_different_limits"] = sum(len(row["symmetry_classes_with_different_limits"]) for row in rows)
    return {"inputs": inputs, "deals": [row["seed"] for row in rows], "summary": summary,
            "ranked_budget_splits": _ranked_budget_splits(rows), "cases": rows,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL_NODES, "opening_nodes": FALLBACK_NODES,
                         "direct_depth": INITIAL_DEPTH, "opening_depth": INITIAL_DEPTH - 1,
                         "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "limits.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"frozen opening value node limit analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
