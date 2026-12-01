"""Scan every legal opening in the eight deals where both budgeted retries failed."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import REDUCED, _check_cli_outcome
from benchmarks.analyze_opening_shorter_probe_successors import _analyze_budget, _rebase_inputs
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.replicate_selected_opening_continuation import (
    DEALS, FIRST_DEALS, METHODS, RESTART, RESUME, SETTINGS as RETRY_SETTINGS,
    _check_pooled, _inputs as _replication_inputs, _summary as _retry_summary,
)
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_selected_opening_continuation import _reproduce_primary, _resume
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import ADVANCE, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY


BUDGETS = (FALLBACK_NODES, REDUCED + FALLBACK_NODES)
RESERVED = list(range(6201, 6251))
SETTINGS = {"opening_budgets": list(BUDGETS), "depth": PROBE_DEPTH, "search_priority": DEFAULT_SEARCH_PRIORITY,
            "collapse_symmetries": True, "search_every_legal_coordinate": True}


def _inputs(verification, target):
    proof_bytes = verification.read_bytes()
    proof = json.loads(proof_bytes)
    source, report_bytes = read_file_reference(verification, proof["report"])
    report = json.loads(report_bytes)
    first_proof, _ = read_file_reference(source, report["inputs"]["previous_holdout"]["verification"])
    window, history, first_path, first, expected = _replication_inputs(first_proof, target)
    second = report["cases"]
    all_rows = first + second
    previous, current = _retry_summary(first), _retry_summary(second)
    pooled = _retry_summary(all_rows)
    _check_pooled((previous, current), pooled)
    if (report["settings"] != RETRY_SETTINGS or report["deals"] != DEALS or [r["seed"] for r in second] != DEALS
            or report["pooled_deals"] != FIRST_DEALS + DEALS or report["summary"] != current or report["pooled_summary"] != pooled
            or report["prior_archived_deals_verified"] != history or proof["prior_archived_deals_verified"] != history
            or proof["pooled_deals"] != len(all_rows) or proof["pooled_summary_independently_recounted"] is not True
            or proof["summary_independently_recounted"] is not True
            or _rebase_inputs(source, report["inputs"], target) != expected or set(report["pooled_deals"]) & set(RESERVED)):
        raise ValueError("the source does not match the independently checked paired cohorts")

    cases = []
    for path, cohort in ((first_path, first), (source, second)):
        for row in cohort:
            retries = row["retries"]
            if set(retries) == set(METHODS) and all(entry is not None and entry["outcome"]["reason"] == "max_nodes_exceeded"
                                                   for entry in retries.values()):
                if row["route"] != "model_branch" or row["primary"]["solved"] or any(retries[m]["outcome"]["solved"] for m in METHODS):
                    raise ValueError("a failed pair does not come from an exhausted model branch")
                cases.append((path, row))
    if len(cases) != pooled["head_to_head"]["neither_solved"] or len(cases) != 8:
        raise ValueError("the source does not contain the eight exhausted pairs")
    refs = {"comparison": {"verification": _reference(verification, proof_bytes, target),
                           "report": _reference(source, report_bytes, target)},
            "first_holdout": expected["previous_holdout"], "window_verification": expected["window_verification"],
            "frozen_manifest": expected["frozen_manifest"]}
    return window, cases, refs


def _coverage(scan, shortlist, finalists, selected, fused):
    winning = set(scan["solving_indices"])
    by_index = {entry["index"]: entry["symmetry_class"] for entry in scan["successors"]}
    classes = {by_index[index] for index in winning}
    return {**_analyze_budget(scan, shortlist), "promoted_winning_indices": [i for i in finalists if i in winning],
            "promoted_winning_classes": sorted(classes & {by_index[i] for i in finalists}),
            "selected_coordinate_wins": selected in winning, "selected_class_has_win": by_index[selected] in classes,
            "fusion_coordinate_wins": fused in winning, "fusion_class_has_win": by_index[fused] in classes}


def _check_selected_retry(board, row, branch, fused, selected, scans):
    total = row["primary"]["total_expanded_nodes"]
    initial = branch.result.expanded_nodes
    for method, cap, index, prior in ((RESTART, BUDGETS[0], fused, 0), (RESUME, BUDGETS[1], selected, initial)):
        entry = row["retries"][method]
        measured = scans[str(cap)]["successors"][index - 1]
        actual = measured["outcome"]
        _check_branch(entry["outcome"], actual)
        extra = actual["expanded_nodes"] - prior
        if (entry["opening"], entry["limit"], entry["extra_expanded_nodes"], entry["total_expanded_nodes"]) != (
                measured["move"], cap, extra, total + extra) or extra < 0 or actual["solved"]:
            raise ValueError("the archived retry does not match the all-coordinate scan")
        if method == RESUME:
            _check_branch(actual, _result_fields(_resume(board, branch, cap)))


def _measure(source, row, routing, output):
    seed, primary = row["seed"], row["primary"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, row["first_stage"], primary)
    value, scorer, torch = routing._opening_models()
    choices = _shortlist(board, value, scorer, torch)
    trial, result, position = _search_two_stage(choices, value, torch)
    shortlist = [identity for identity, _, _ in choices]
    finalists = [attempt["index"] for attempt in trial["second_attempts"]]
    if (position is None or branch.continuation is None or trial["phase"] != "continuation"
            or trial["selected_limit"] != REDUCED or trial["total_node_limit"] != FALLBACK_NODES
            or len(shortlist) != OPENING_CANDIDATE_LIMIT or len(finalists) != ADVANCE
            or trial["branch_expanded_nodes"] != branch.expanded_nodes or result != branch.result):
        raise ValueError("the original two-stage selection or probes did not reproduce")
    selected, fused = shortlist[position]["index"], shortlist[0]["index"]
    if choices[position][1] != branch.opening_move or choices[0][1] != routing.select_opening(board)[0]:
        raise ValueError("the diagnostic shortlist disagrees with the production opening coordinates")
    first_expanded = primary["total_expanded_nodes"] - branch.expanded_nodes
    _check_cli_outcome(source, output, primary, {"move": shortlist[position]["move"], "outcome": _result_fields(result)},
                       first_expanded, total_expanded=trial["branch_expanded_nodes"])

    legal = board.generate_legal_moves()
    scans = {str(cap): _measure_successors(seed, board, legal, output, budget=cap, trace_suffix=f"_nodes_{cap}")
             for cap in BUDGETS}
    low, high = (scans[str(cap)] for cap in BUDGETS)
    for early, late in zip(low["successors"], high["successors"], strict=True):
        if any(early[key] != late[key] for key in ("index", "move", "symmetry_class", "heuristic_rank")):
            raise ValueError("the two budgets did not use the same legal coordinates and symmetry classes")
        if early["outcome"]["solved"]:
            _check_branch(early["outcome"], late["outcome"])
    for identity in shortlist:
        actual = low["successors"][identity["index"] - 1]
        if any(actual[key] != identity[key] for key in ("index", "move", "symmetry_class")):
            raise ValueError("a shortlist representative is inconsistent with the full scan")
    _check_selected_retry(board, row, branch, fused, selected, scans)
    return {"seed": seed, "first_stage_expanded_nodes": first_expanded, "selected_index": selected, "fusion_index": fused,
            "shortlist": shortlist, "promoted_indices": finalists, "two_stage": trial, "budgets": scans,
            "coverage": {cap: _coverage(scan, shortlist, finalists, selected, fused) for cap, scan in scans.items()}}


def _summary(rows):
    by_budget = {}
    for cap in map(str, BUDGETS):
        cases = [(row["seed"], row["budgets"][cap], row["coverage"][cap]) for row in rows]
        by_budget[cap] = {"winning_coordinates": sum(len(scan["solving_indices"]) for _, scan, _ in cases),
                          "winning_classes": sum(scan["solving_symmetry_classes"] for _, scan, _ in cases),
                          "recoverable_seeds": [seed for seed, scan, _ in cases if scan["solving_indices"]],
                          "mixed_class_seeds": [seed for seed, scan, _ in cases if scan["mixed_symmetry_classes"]],
                          **{key: [seed for seed, _, cover in cases if cover[key]] for key in cases[0][2]}}
    low, high = (set(by_budget[str(cap)]["recoverable_seeds"]) for cap in BUDGETS)
    return {"deals": len(rows), "legal_coordinates": sum(len(row["budgets"][str(BUDGETS[0])]["successors"]) for row in rows),
            "by_budget": by_budget, "recoverable_only_with_larger_budget": sorted(high - low),
            "neither_budget_has_winning_coordinate": [row["seed"] for row in rows if row["seed"] not in high]}


def run(verification, output):
    target = output / "successors.json"
    window, cases, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in cases:
        try:
            rows.append(_measure(source, row, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"scanned {len(rows)}/{len(cases)} failed pairs", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification from the 6151–6200 comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"selected opening continuation failure scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
