"""Search every legal opening of the verified 7901–8000 model branches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_frontier_holdout as holdout
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_opening_first_probe_cli_successors import (
    SETTINGS as SCAN_SETTINGS, TARGET_NODES, _branch_expansions, _diagnostics, _summary, _verify_scan,
)
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES


METHODS = holdout.METHODS
STAGES = ("solved", "no_win_at_cap", "outside_shortlist_classes", "inside_class_wrong_coordinate", "not_promoted", "not_selected")
SETTINGS = {**SCAN_SETTINGS, "methods": list(METHODS), "missed_stages": list(STAGES)}
SOURCE_DEALS = holdout.DEALS + holdout.NEXT_DEALS
RESERVED = holdout.RESERVED_DEALS


def _inputs(verification, target):
    source, recent, evidence = _archive(verification, target, summary_key=holdout.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    historical, _ = read_file_reference(source, recent["inputs"]["historical_comparison"]["verification"])
    previous, _ = read_file_reference(source, recent["inputs"]["first_frontier_holdout"]["verification"])
    _, _, routing, count, splits, refs, deals, reserved, (earlier_source, earlier, first_receipt) = holdout._plan(
        historical, source, previous)
    pooled = holdout._pooled(earlier, recent)
    if (not holdout._cohort_matches(recent, refs, count, splits, deals, reserved)
            or any(recent[key] != value for key, value in pooled.items()) or pooled["pooled_deals"] != SOURCE_DEALS
            or recent["summary"] != holdout._summary(recent["cases"], candidate=holdout.CANDIDATE)
            or recent["coverage"] != holdout._coverage(recent["cases"]) or reserved != RESERVED
            or receipt["reservation_disjointness_verified"] is not True or set(SOURCE_DEALS).intersection(RESERVED)
            or receipt["terminal_trials_reproduced"] != recent["terminal_trials_checked"]
            or receipt["candidate_trials_reproduced"] != recent["candidate_trials_checked"]
            or receipt["pooled_policy_outcomes_recounted"] != len(SOURCE_DEALS) * len(METHODS)):
        raise ValueError("expected the independently verified two-cohort frontier comparison")
    for key in ("model_branch_arms_checked", "selected_queues_reproduced", "winning_traces_exact_replayed",
                "fixed_shortlist_searches_reproduced"):
        if receipt[f"pooled_{key}"] != first_receipt[key] + receipt[key]:
            raise ValueError("pooled verification counts disagree with the individual cohorts")
    cases = [(path, row) for path, batch in ((earlier_source, earlier), (source, recent))
             for row in batch["cases"] if row["route"] == "model_branch"]
    if (len(cases) != 16 or [row["seed"] for _, row in cases] != pooled["pooled_summary"]["model_branch_seeds"]
            or receipt["pooled_model_branch_arms_checked"] != len(cases) * len(METHODS)):
        raise ValueError("expected all sixteen independently verified model branches")
    for _, row in cases:
        for outcome in row["methods"].values():
            if (outcome["node_limit"], outcome["selected_opening_nodes"], outcome["opening_nodes_allocated"],
                    outcome["opening_probe_phase"], outcome["search_start_step"]) != (
                        TARGET_NODES, TARGET_NODES, FALLBACK_NODES, "continuation", 1):
                raise ValueError("a terminal configuration did not use the common continuation cap")
    evidence = {"replication": evidence, "first_holdout": holdout._references(source, refs["first_frontier_holdout"], target)}
    return cases, routing[holdout.FROZEN], receipt["pooled_selected_queues_reproduced"], evidence


def load_verified_scan(verification, target):
    """Load a verified full scan and its matched terminal trials and routing."""
    raw = verification.read_bytes()
    receipt = json.loads(raw)
    source, scan_raw = read_file_reference(verification, receipt["report"])
    report = json.loads(scan_raw)
    terminal, _ = read_file_reference(source, report["inputs"]["replication"]["verification"])
    archived, routing, queues, refs = _inputs(terminal, source)
    rows = report["cases"]
    seeds = [row["seed"] for _, row in archived]
    summary = _summary(rows, METHODS, stages=STAGES)
    if (report["inputs"] != refs or report["settings"] != SETTINGS
            or report["source_deals"] != SOURCE_DEALS or report["reserved_validation_deals"] != RESERVED
            or report["deals"] != seeds or [row["seed"] for row in rows] != seeds
            or report["summary"] != summary or receipt["first_missed_stage"] != summary["first_missed_stage"]
            or receipt["fixed_budget_outcomes_reproduced"] != summary["legal_coordinates"]
            or receipt["winning_traces_exact_replayed"] != summary["winning_coordinates"]
            or receipt["selected_terminal_outcomes_checked"] != len(seeds) * len(METHODS)
            or receipt["selected_queues_reproduced"] != queues
            or not all(receipt[key] is True for key in ("byte_identical_reproduction", "summary_independently_recounted",
                                                        "reservation_disjointness_verified"))):
        raise ValueError("expected the verified full coordinate scan of both frontier cohorts")
    if any(row["shortlist"] != case["model_diagnostics"]["shortlist"] for row, (_, case) in zip(rows, archived, strict=True)):
        raise ValueError("the scan shortlist differs from the terminal trials")
    return source, rows, archived, routing, {"verification": _reference(verification, raw, target), "scan": _reference(source, scan_raw, target)}


def _diagnose(source, row, scan, output):
    details = row["model_diagnostics"]
    first, shortlist = details["first_stage_expanded_nodes"], details["shortlist"]
    winners = set(scan["solving_indices"])
    if [index for index in shortlist if index in winners] != details["shortlist_winning_indices"]:
        raise ValueError("full scan disagrees with an archived shortlist label")
    methods = {}
    for method in METHODS:
        trial = details["methods"][method]
        promoted = [probe["opening_index"] for probe in trial["second_attempts"]]
        chosen = trial["selected_index"]
        selected = scan["successors"][chosen - 1]
        branch_cost = _branch_expansions(trial, selected["outcome"]["expanded_nodes"])
        _check_cli_outcome(source, output, row["methods"][method], selected, first, total_expanded=branch_cost)
        diagnosis = _diagnostics(scan, shortlist, promoted, chosen)
        if diagnosis["first_missed_stage"] == "outside_shortlist":
            diagnosis["first_missed_stage"] = ("inside_class_wrong_coordinate" if diagnosis["coverage"]["shortlisted_winning_classes"]
                                               else "outside_shortlist_classes")
        methods[method] = {**diagnosis, "branch_expanded_nodes": branch_cost, "total_expanded_nodes": first + branch_cost}
    return {"seed": row["seed"], "first_stage_expanded_nodes": first, "shortlist": shortlist, "scan": scan, "methods": methods}


def run(verification, output):
    target = output / "successors.json"
    cases, routing, expected_queues, refs = _inputs(verification, target)
    models = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows, staged_queues = [], 0
    for source, case in cases:
        seed = case["seed"]
        try:
            _, checked = holdout._audit_trial(case, models)
            staged_queues += checked
            board = FreeCellGame(seed=seed)
            scan = _measure_successors(seed, board, board.generate_legal_moves(), output, budget=TARGET_NODES)
            rows.append(_diagnose(source, case, scan, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        print(f"searched every legal opening on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    if staged_queues != expected_queues:
        raise ValueError("the two-cohort selected queues did not reproduce")
    return {"inputs": refs, "settings": SETTINGS, "source_deals": SOURCE_DEALS, "reserved_validation_deals": RESERVED,
            "deals": [row["seed"] for row in rows], "cases": rows, "summary": _summary(rows, METHODS, stages=STAGES)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical successor scans")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["replication"]["verification"])
    archived, routing, expected_queues, refs = _inputs(verification, comparison)
    seeds = [case["seed"] for _, case in archived]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != SOURCE_DEALS
            or report["reserved_validation_deals"] != RESERVED or report["deals"] != seeds
            or [row["seed"] for row in report["cases"]] != seeds):
        raise ValueError("the scan has different inputs, settings, or deal lists")
    models = routing._opening_models()
    traces, staged_queues, verified_rows = set(), 0, []
    for (source, case), row in zip(archived, report["cases"], strict=True):
        _, checked = holdout._audit_trial(case, models)
        staged_queues += checked
        scan = row["scan"]
        wins, _, _ = _verify_scan(comparison, reproduction, row["seed"], scan, traces)
        rebuilt = _diagnose(source, case, scan, comparison.parent)
        if rebuilt != row:
            raise ValueError("the recorded candidate, coverage or expansion count differs from the accepted probes")
        classes = {entry["index"]: entry["symmetry_class"] for entry in scan["successors"]}
        winning_classes = {classes[index] for index in wins}
        winners = set(wins)
        shortlisted = set(row["shortlist"])
        shortlisted_classes = {classes[index] for index in shortlisted}
        for trial in row["methods"].values():
            covered = (bool(wins), bool(winning_classes & shortlisted_classes), bool(winners & shortlisted),
                       bool(winners.intersection(trial["promoted_indices"])), trial["selected_index"] in winners)
            cause = next((stage for stage, passed in zip(STAGES[1:], covered, strict=True) if not passed), "solved")
            if trial["first_missed_stage"] != cause:
                raise ValueError("the first missed stage disagrees with the tested coordinate and class inventory")
        verified_rows.append(rebuilt)
    summary = _summary(verified_rows, METHODS, stages=STAGES)
    if (staged_queues != expected_queues or summary != report["summary"]
            or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the staged trials, independent summary or winning trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "byte_identical_files": 1 + len(traces), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "fixed_budget_outcomes_reproduced": summary["legal_coordinates"],
            "winning_traces_exact_replayed": len(traces), "selected_terminal_outcomes_checked": len(archived) * len(METHODS),
            "selected_queues_reproduced": staged_queues, "first_missed_stage": summary["first_missed_stage"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 7901–8000 frontier holdout replication")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "successors.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"frontier successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
