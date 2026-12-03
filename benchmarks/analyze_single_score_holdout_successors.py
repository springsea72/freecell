"""Audit both independent finalist holdouts at the live and full fallback queue caps."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_opening_finalist_joint_holdout_successors as minima
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_single_score_finalist_holdout as first
from benchmarks import compare_single_score_finalist_replication as pooled
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_later_finalist_replication import _verified_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES


CAP, FULL = str(first.late.CAPS[str(first.PROBE)]), str(FALLBACK_NODES)
BUDGETS = (CAP, FULL)
SETTINGS = {
    "budgets": list(map(int, BUDGETS)), "depth": scan.PROBE_DEPTH, "search_priority": scan.DEFAULT_SEARCH_PRIORITY,
    "collapse_symmetries": True, "higher_budget": "resume_lower_queue_if_paused", "coordinate_scope": "archived_shortlist_only",
    "methods": list(first.BUDGETS), "live_cap": int(CAP), "upper_cap_scope": "single_queue_without_competing_probes",
    "verify_minima": "winning_coordinate_and_one_below",
}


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
        or receipt["pooled_deals_recounted"] != len(previous) + len(current)
        or receipt["independent_configurations_reproduced"] != len(current) * len(first.BUDGETS)
        or receipt["winning_traces_exact_replayed"] != traces
    ):
        raise ValueError("expected the independently verified pair of holdouts and their winning paths")
    previous_source, _ = read_file_reference(source, refs["first_holdout"]["report"])
    cases = [(path, row) for path, batch in ((previous_source, previous), (source, current)) for row in batch
             if row["methods"][first.CONTROL]["route"] == routes.MODEL]
    return routing, model, readout, cases, {"pooled_holdout": evidence}


def _scan(seed, shortlist, target, *, recorded=None, duplicate=None, traces=None, budgets=BUDGETS, share_unchanged=True):
    indices = set(shortlist)
    if recorded is None:
        return [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, target.parent, budgets=budgets,
                                                        share_unchanged=share_unchanged)}
                for move, child, identity in scan._coordinates(seed) if identity["index"] in indices]
    scan._audit_coordinates(target, duplicate, recorded, traces, budgets=budgets, indices=indices, share_unchanged=share_unchanged)
    return recorded["successors"]


def _minimum_caps(seed, successors, *, recorded=None, budgets=BUDGETS):
    board = FreeCellGame(seed=seed)
    children = first.pauses._children(board, [row["index"] for row in successors])
    caps = {}
    for row in successors:
        index, failure = row["index"], 0
        for cap in budgets:
            outcome = row["outcomes"][cap]
            if outcome["solved"]:
                previous = None if recorded is None else recorded[str(index)]["minimum_nodes"]
                caps[str(index)] = {"first_winning_scan_cap": int(cap),
                                    **minima._shortest_win(children[index][0], outcome, int(cap), failure, recorded=previous)}
                break
            failure = int(cap)
    return caps


def _match_selection(source, target, trial, successor, *, cap=CAP):
    outcome = trial["outcome"]
    if (outcome["node_limit"], outcome["opening_probe_phase"]) != (int(cap), "continuation"):
        raise ValueError("the archived finalist did not run with its live continuation cap")
    expected = {**outcome, **({"trace": trial["winning_path"]} if outcome["solved"] else {})}
    cost = scan._branch_expansions(trial["probes"], successor["outcomes"][cap]["expanded_nodes"])
    scan._check_cli_outcome(source, target.parent, expected, {**successor, "outcome": successor["outcomes"][cap]},
                            trial["first_stage_expanded_nodes"], total_expanded=cost)
    return {"selected_index": successor["index"], "solved": outcome["solved"]}


def _diagnose(source, target, archived, successors, minimum_caps):
    baseline = archived["methods"][first.CONTROL]["probes"]
    shortlist = baseline["shortlist"]
    if [row["index"] for row in successors] != sorted(shortlist):
        raise ValueError("the fixed-budget scan did not cover the original shortlist exactly once")
    finalists = [row["opening_index"] for row in baseline["second_attempts"]]
    fixed = {row["index"]: row for row in successors}
    selected = {method: _match_selection(source, target, trial, fixed[trial["probes"]["selected_index"]])
                for method, trial in archived["methods"].items()}
    wins = {cap: [index for index in shortlist if fixed[index]["outcomes"][cap]["solved"]] for cap in BUDGETS}
    finalist_wins = {cap: [index for index in finalists if index in wins[cap]] for cap in BUDGETS}
    return {"seed": archived["seed"], "shortlist": shortlist, "finalists": finalists, "selected": selected,
            "wins_by_cap": wins, "finalist_wins_by_cap": finalist_wins, "minimum_caps": minimum_caps, "successors": successors}


def _summary(rows):
    live = [row["seed"] for row in rows if row["wins_by_cap"][CAP]]
    finalist_wins = [row["seed"] for row in rows if row["finalist_wins_by_cap"][CAP]]
    return {
        "model_deals": len(rows), "shortlist_coordinates": sum(len(row["shortlist"]) for row in rows),
        "winnable_by_cap": {cap: [row["seed"] for row in rows if row["wins_by_cap"][cap]] for cap in BUDGETS},
        "finalists_winnable_by_cap": {cap: [row["seed"] for row in rows if row["finalist_wins_by_cap"][cap]] for cap in BUDGETS},
        "missed_at_promotion": sorted(set(live) - set(finalist_wins)),
        "missed_at_terminal": {method: [row["seed"] for row in rows if row["finalist_wins_by_cap"][CAP]
                                        and not row["selected"][method]["solved"]] for method in first.BUDGETS},
        "winnable_only_at_diagnostic_cap": [row["seed"] for row in rows if row["wins_by_cap"][FULL] and not row["wins_by_cap"][CAP]],
        "no_win_in_scanned_candidates": [row["seed"] for row in rows if not row["wins_by_cap"][FULL]],
        "minimum_winning_caps_by_deal": {str(row["seed"]): {key: value["minimum_nodes"] for key, value in row["minimum_caps"].items()}
                                       for row in rows if row["minimum_caps"]},
    }


def _build(verification, target, *, recorded=None, duplicate=None):
    routing, model, readout, cases, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    rows, traces = [], set()
    prior = [None] * len(cases) if recorded is None else recorded["cases"]
    for (source, case), saved in zip(cases, prior, strict=True):
        seed = case["seed"]
        if saved is not None:
            if saved["seed"] != seed:
                raise ValueError("the model-branch seed inventory differs")
            board = FreeCellGame(seed=seed)
            for method in first.BUDGETS:
                splits._audit_trial(board, case["methods"][method], routing, FIRST_STAGE_NODES,
                                    **first._audit_options(method, case, model, readout))
        selected = case["methods"][first.CONTROL]["probes"]["shortlist"]
        successors = _scan(seed, selected, target, recorded=saved, duplicate=duplicate, traces=traces)
        caps = _minimum_caps(seed, successors, recorded=None if saved is None else saved["minimum_caps"])
        rows.append(_diagnose(source, target, case, successors, caps))
        if len(rows) % 5 == 0 or len(rows) == len(cases):
            print(f"checked shortlist budgets on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": pooled.POOLED, "reserved_validation_deals": pooled.RESERVED,
            "cases": rows, "summary": _summary(rows)}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical cap audits")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["pooled_holdout"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently replayed caps, stage coverage or trace inventory differ")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "byte_identical_reproduction": True,
            "holdout_model_trials_reproduced": len(report["cases"]) * len(first.BUDGETS),
            "fixed_budget_outcomes_reproduced": report["summary"]["shortlist_coordinates"] * len(BUDGETS),
            "minimum_caps_verified": sum(len(row["minimum_caps"]) for row in report["cases"]),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified pooled 8801–8900 holdouts")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "successors.json"
    try:
        if args.verification is not None:
            target, report = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"finalist holdout cap audit failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
