"""Isolate free-cell ordering on the observed 8301–8400 model branches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_original_leader_holdout_successors as later
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import analyze_two_finalist_gate_holdout_successors as earlier
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_layouts import _map_winner, _permuted_key
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import symmetric_state_key
from solver import solve, solve_with_continuation


ORIGINAL, LEFT, RIGHT = ARMS = ("original", "occupied_left", "occupied_right")
DEALS = earlier.holdout.DEALS + later.holdout.DEALS
RESERVED = later.holdout.RESERVED
SETTINGS = {"budgets": list(map(int, scan.BUDGETS)), "branch_depth": scan.SETTINGS["depth"],
            "search_priority": scan.SETTINGS["search_priority"], "collapse_symmetries": True,
            "layout_step": 1, "column_order": "unchanged", "occupied_cells": "sort_by_card_key",
            "layouts": list(ARMS), "scope": "all_legal_openings_of_observed_model_branches"}


def _inputs(first, second, target):
    cases, refs = [], {}
    for name, proof, module in (("first_scan", first, earlier), ("second_scan", second, later)):
        _, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
        receipt = json.loads(proof.read_bytes())
        rows = report["cases"]
        summary = module._summary(rows)
        branches = [row["seed"] for row in rows]
        if (report["settings"] != module.SETTINGS or report["source_deals"] != module.holdout.DEALS
                or report["reserved_validation_deals"] != module.holdout.RESERVED or report["summary"] != summary
                or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
                or receipt["fixed_budget_outcomes_reproduced"] != summary["legal_coordinates"] * len(scan.BUDGETS)
                or branches != sorted(set(branches)) or set(branches) - set(module.holdout.DEALS)):
            raise ValueError("expected a verified two-budget coordinate scan of the observed model branches")
        cases.extend(rows)
        refs[name] = evidence
    if earlier.holdout.RESERVED != later.holdout.DEALS or set(DEALS) & set(RESERVED):
        raise ValueError("the two observed cohorts overlap the new reservation or have a gap")
    return cases, refs


def _layout(child, name):
    columns, cells, _ = child.state_key()
    column_order = tuple(range(len(columns)))
    cell_order = sorted(range(len(cells)), key=lambda index: ((cells[index] is None) == (name == LEFT), cells[index]))
    normalized = child.clone()
    normalized.free_cells = [normalized.free_cells[index] for index in cell_order]
    key = normalized.state_key()
    if key != _permuted_key(child, column_order, cell_order) or symmetric_state_key(key) != symmetric_state_key(child.state_key()):
        raise ValueError("sorting free cells changed the board or its symmetry class")
    return normalized, column_order, cell_order


def _search(board, *, fixed):
    low, high = map(int, scan.BUDGETS)
    if fixed:
        return tuple(solve(board, cap, SETTINGS["branch_depth"], collapse_symmetries=True) for cap in (low, high))
    result, queue = solve_with_continuation(board, low, SETTINGS["branch_depth"], collapse_symmetries=True)
    if (queue is not None) != (result.reason == "max_nodes_exceeded"):
        raise ValueError("the lower budget did not return its paused queue")
    return result, result if queue is None else queue.resume(high)


def _case(archived, *, fixed):
    cache, rows = {}, []
    for (_, child, identity), entry in zip(scan._coordinates(archived["seed"]), archived["successors"], strict=True):
        if any(entry[key] != value for key, value in identity.items()):
            raise ValueError("the replayed legal coordinate differs from the original scan")
        baseline = {cap: {key: value for key, value in entry["outcomes"][cap].items() if key != "trace"} for cap in scan.BUDGETS}
        if fixed:
            actual = _search(child, fixed=True)
            if baseline != dict(zip(scan.BUDGETS, map(scan._search_result, actual), strict=True)):
                raise ValueError("the archived original coordinate did not reproduce at both budgets")
        layouts = {}
        for name in (LEFT, RIGHT):
            normalized, columns, cells = _layout(child, name)
            key = normalized.state_key()
            if key not in cache:
                cache[key] = _search(normalized, fixed=fixed)
            outcomes = {}
            for cap, result in zip(scan.BUDGETS, cache[key], strict=True):
                mapped = _map_winner(child, normalized, result.moves, columns, cells) if result.solved else []
                outcomes[cap] = {**scan._search_result(result), "mapped_continuation": mapped}
            layouts[name] = {"sorted_to_original_free_cells": cells, "outcomes": outcomes}
        rows.append({**identity, "original": baseline, "layouts": layouts})
    return {"seed": archived["seed"], "shortlist": archived["shortlist"], "successors": rows,
            "actual_selected_indices": {method: trial["selected_index"] for method, trial in archived["methods"].items()}}


def _coverage(row, cap, layout):
    shortlisted = set(row["shortlist"])
    branches = row["successors"]
    selected = set(row["actual_selected_indices"].values())
    outcomes = [(entry, entry["original"][cap] if layout == ORIGINAL else entry["layouts"][layout]["outcomes"][cap]) for entry in branches]
    winners = {entry["index"] for entry, result in outcomes if result["solved"]}
    classes = {entry["symmetry_class"] for entry in branches if entry["index"] in winners}
    shortlist_classes = classes & {entry["symmetry_class"] for entry in branches if entry["index"] in shortlisted}
    return {"winning_indices": sorted(winners), "winning_classes": sorted(classes),
            "winning_shortlist_indices": sorted(winners & shortlisted), "winning_shortlist_classes": sorted(shortlist_classes),
            "winning_selected_indices": sorted(winners & selected),
            "expanded_nodes": sum(result["expanded_nodes"] for _, result in outcomes)}


def _summary(rows):
    result = {}
    for cap in scan.BUDGETS:
        coverage = [dict(seed=row["seed"], **{arm: _coverage(row, cap, arm) for arm in ARMS}) for row in rows]
        arms = {}
        for arm in ARMS:
            arms[arm] = {"winning_coordinates": sum(len(c[arm]["winning_indices"]) for c in coverage),
                         "winning_classes": sum(len(c[arm]["winning_classes"]) for c in coverage),
                         "recoverable_seeds": [c["seed"] for c in coverage if c[arm]["winning_indices"]],
                         "shortlist_winning_seeds": [c["seed"] for c in coverage if c[arm]["winning_shortlist_indices"]],
                         "selected_winning_seeds": [c["seed"] for c in coverage if c[arm]["winning_selected_indices"]],
                         "expanded_nodes": sum(c[arm]["expanded_nodes"] for c in coverage)}
        transitions = {}
        for arm in (LEFT, RIGHT):
            transitions[arm] = {key: [{"seed": c["seed"], "gained": sorted(set(c[arm][key]) - set(c[ORIGINAL][key])),
                                      "lost": sorted(set(c[ORIGINAL][key]) - set(c[arm][key]))}
                                     for c in coverage if c[arm][key] != c[ORIGINAL][key]]
                                for key in ("winning_indices", "winning_classes", "winning_shortlist_indices", "winning_selected_indices")}
        result[cap] = {"layouts": arms, "transitions": transitions, "cases": coverage}
    return {"legal_coordinates": sum(len(row["successors"]) for row in rows), "model_branches": len(rows), "budgets": result}


def _report(cases, refs, *, fixed):
    rows = []
    for archived in cases:
        rows.append(_case(archived, fixed=fixed))
        print(f"checked the two free-cell arrangements on {len(rows)}/{len(cases)} observed branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows)}


def run(first, second, output):
    cases, refs = _inputs(first, second, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    return _report(cases, refs, fixed=False)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical free-cell layout comparisons")
    report = json.loads(raw)
    first, second = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                     for key in ("first_scan", "second_scan"))
    cases, refs = _inputs(first, second, comparison)
    check = _report(cases, refs, fixed=True)
    if check != report:
        raise ValueError("the independent fixed-limit results, mapped wins or paired summary differ")
    summary = check["summary"]
    mapped = sum(entry["layouts"][arm]["winning_coordinates"] for entry in summary["budgets"].values() for arm in (LEFT, RIGHT))
    coordinate_budgets = summary["legal_coordinates"] * len(scan.BUDGETS)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "original_coordinate_budgets_reproduced": coordinate_budgets,
            "normalized_coordinate_budgets_verified": coordinate_budgets * 2, "mapped_winning_paths_replayed": mapped}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8301–8350 model-branch scan")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--second-scan", type=Path, help="verified 8351–8400 model-branch scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.second_scan is None):
        parser.error("supply --verification and --second-scan together")
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.second_scan, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"free-cell layout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
