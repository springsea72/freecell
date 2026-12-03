"""Qualify the fixed 2,590 window, then compare it with 2,500 on untouched deals."""

import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_joint_rank_paused_routes as paused
from benchmarks import compare_joint_rank_route_window as observed
from benchmarks import compare_opening_finalist_joint_holdout as earlier
from benchmarks import compare_opening_finalist_joint_ranks as joint
from benchmarks import compare_opening_finalist_joint_root_budgets as roots
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, tail_peak_improved


CONTROL, CANDIDATE = "tail_2500", "tail_2590"
WINDOWS = {CONTROL: observed.CONTROL, CANDIDATE: 2590}
BUDGETS = dict.fromkeys(WINDOWS, FIRST_STAGE_NODES)
DEALS, RESERVED = observed.RESERVED, list(range(8751, 8801))
SETTINGS = {**joint.SETTINGS, "windows": WINDOWS, "scope": "first_independent_narrow_window_pair",
            "followup_gate": "keep_all_control_wins_and_add_a_win"}


def _prescreen(source, report, routing, model, readout):
    rows = report["earlier_cases"] + report["recent_cases"]
    first_wins, unpaused = report["first_stage_winning_seeds"], report["first_stage_only_expanded_nodes"]
    methods = {method: observed._window_result(rows, first_wins, unpaused, window) for method, window in WINDOWS.items()}
    control, trial = (set(methods[method]["winning_seeds"]) for method in WINDOWS)
    added, lost = sorted(trial - control), sorted(control - trial)
    if lost or not added:
        raise ValueError("the locked 2,590 window failed the observed-deal gate; independent deals remain reserved")
    changed = []
    for row in rows:
        next_route = observed._route(row, WINDOWS[CANDIDATE])
        if next_route == row["selected_route"]:
            continue
        observed._audit_changed_row(source, row, routing, model, readout, window=WINDOWS[CANDIDATE])
        before, after = (row["routes"][route]["outcome"] for route in (row["selected_route"], next_route))
        changed.append({"seed": row["seed"], "from_route": row["selected_route"], "to_route": next_route,
                        "peak_age": row["expanded_since_first_peak"], "control_solved": before["solved"], "candidate_solved": after["solved"],
                        "expanded_nodes_delta": after["total_expanded_nodes"] - before["total_expanded_nodes"]})
    return {"source_deal_count": len(observed.DEALS), "methods": methods, "added_wins": added, "lost_wins": lost,
            "expanded_nodes_delta": methods[CANDIDATE]["total_expanded_nodes"] - methods[CONTROL]["total_expanded_nodes"],
            "changed_routes_live_reproduced": changed}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key=paused.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    recent_path, recent, _ = _linked_archive(source, report["inputs"]["recent_routes"], target, summary_key=paused.SUMMARY_KEY)
    _, routing, model, readout, old_cases, recent_cases, recent_rows, refs = observed._inputs(
        read_file_reference(source, report["inputs"]["recent_routes"]["verification"])[0], source)
    rows = report["earlier_cases"] + report["recent_cases"]
    archived = old_cases + recent_cases
    unpaused = [case for case in archived if case[2]["first_stage"]["first_stage_reason"] != "max_nodes_exceeded"]
    first_wins = [seed for _, seed, trial, _ in unpaused if trial["outcome"]["solved"]]
    expanded = sum(trial["outcome"]["total_expanded_nodes"] for _, _, trial, _ in unpaused)
    if (report["source_deals"] != observed.DEALS or report["reserved_validation_deals"] != DEALS or report["inputs"] != refs
            or report["settings"] != observed.SETTINGS or report["summary"] != observed._summary(rows, first_wins, expanded)
            or report["first_stage_winning_seeds"] != first_wins or report["first_stage_only_expanded_nodes"] != expanded
            or report["recent_cases"] != [observed._rebase(recent_path, source, row) for row in recent_rows]
            or [row["seed"] for row in rows] != [seed for _, seed, trial, _ in archived
                                                if trial["first_stage"]["first_stage_reason"] == "max_nodes_exceeded"]
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["older_first_stages_reproduced"] != len(old_cases)
            or receipt["older_route_trials_reproduced"] != len(report["earlier_cases"]) * len(routes.ROUTES)
            or receipt["recent_route_trials_from_verified_source"] != len(recent_rows) * len(routes.ROUTES)
            or receipt["live_changed_window_trials_reproduced"] != len(report["summary"]["changed_route_seeds"])):
        raise ValueError("expected the verified 250-deal window backtest")

    scan_path, scan_report, _ = _linked_archive(recent_path, recent["inputs"]["latest_route_scan"], target, summary_key=paused.SUMMARY_KEY)
    prior, previous, prior_ref = _linked_archive(scan_path, scan_report["inputs"]["adjusted_holdout"], target, summary_key=paused.SUMMARY_KEY)
    release, release_bytes = read_file_reference(prior, previous["inputs"]["baseline_cli_verification"])
    release_report, data = read_file_reference(release, json.loads(release_bytes)["report"])
    manifest = {"frozen_manifest": json.loads(data)["inputs"]["frozen_manifest"]}
    history, fit = _replication_plan(release_report, manifest, previous["splits"], previous["historical_deals_isolated"], previous["deals"], DEALS)
    _replication_plan(release_report, manifest, fit, history, DEALS, RESERVED)
    if set(observed.DEALS + fit["updated_readout_training_deals"] + fit["terminal_readout_training_deals"]).intersection(DEALS + RESERVED):
        raise ValueError("the new or reserved deals intersect previous observations or readout fitting")
    prescreen = _prescreen(source, report, routing, model, readout)
    return routing, model, readout, history, fit, prescreen, {"observed_window_comparison": evidence, "previous_holdout": prior_ref}


def _policy(method):
    return partial(tail_peak_improved, tail_expansions=WINDOWS[method])


def _check_trial(method, trial, diagnostics):
    first_stage = trial["first_stage"]
    if first_stage["first_stage_reason"] == "max_nodes_exceeded":
        peak = first_stage["peak_foundation_cards"]
        decision = _policy(method)(None if peak == "None" else int(peak),
                                   None if first_stage["first_peak_expansion"] == "None" else int(first_stage["first_peak_expansion"]),
                                   trial["first_stage_expanded_nodes"])
        expected = routes.CONTINUE if decision else routes.MODEL
    else:
        expected = "first_stage"
    if trial["route"] != expected:
        raise ValueError("the live routing differs from the fixed window")
    roots._check_probes(roots.CONTROL, trial, diagnostics["observations"], diagnostics["updated_20"])


def _case(seed, routing, model, readout, output):
    board = FreeCellGame(seed=seed)
    methods, diagnostics, shared = {}, {}, defaultdict(list)
    for method in WINDOWS:
        scores = {}
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, should_continue=_policy(method),
                                               run_probes=joint._search(model, readout, scores))
        observed_pauses = earlier._observations(board, trial, model, readout, independent=False)
        diag = {"updated_20": _scores(trial, scores), "observations": observed_pauses}
        _check_trial(method, trial, diag)
        if result.solved:
            outcome = trial["outcome"]
            key = (outcome["node_limit"], outcome["search_start_step"])
            splits._record_path(output, seed, method, trial, result, opening, shared[key])
        methods[method], diagnostics[method] = trial, diag
    return {"seed": seed, "methods": methods, "diagnostics": diagnostics}


def _summary(rows):
    for row in rows:
        control, candidate = (row["methods"][method] for method in WINDOWS)
        if any(control[key] != candidate[key] for key in ("first_stage", "first_stage_expanded_nodes")):
            raise ValueError("the fixed windows did not share their first-stage search")
        if control["route"] == candidate["route"] and (control != candidate or row["diagnostics"][CONTROL] != row["diagnostics"][CANDIDATE]):
            raise ValueError("unchanged routing produced a different search")
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pair = summary["pairs_vs_control"][CANDIDATE]
    return {**summary, "qualifies_for_followup": bool(pair["candidate_only"]) and not pair["control_only"]}


def _report(refs, history, fit, prescreen, rows):
    if [row["seed"] for row in rows] != DEALS:
        raise ValueError("the independent deals are incomplete or out of order")
    return {"inputs": refs, "settings": SETTINGS, "observed_prescreen": prescreen, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "historical_deals_isolated": history, "splits": fit, "cases": rows, "summary": _summary(rows)}


def run(verification, output):
    routing, model, readout, history, fit, prescreen, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    print(f"verified the observed gate and isolated 50 new deals from {history} prior observations", file=sys.stderr, flush=True)
    rows = []
    for seed in DEALS:
        rows.append(_case(seed, routing, model, readout, output))
        if len(rows) % 10 == 0:
            print(f"compared both fixed windows on {len(rows)}/{len(DEALS)} independent deals", file=sys.stderr, flush=True)
    return _report(refs, history, fit, prescreen, rows)


def _audit_options(method, row, model, readout):
    trial, diag = row["methods"][method], row["diagnostics"][method]
    observed_pauses = earlier._observations(FreeCellGame(seed=row["seed"]), trial, model, readout, independent=True)
    if observed_pauses != diag["observations"]:
        raise ValueError("the independent finalist scores or pauses changed")
    _check_trial(method, trial, diag)
    return roots._audit_options(diag, trial, model, readout)


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected byte-identical independent 50-deal comparisons")
    report = json.loads(raw)
    previous, _ = read_file_reference(comparison, report["inputs"]["observed_window_comparison"]["verification"])
    routing, model, readout, history, fit, prescreen, refs = _inputs(previous, comparison)
    rows = report["cases"]
    if report != _report(refs, history, fit, prescreen, rows):
        raise ValueError("the observed gate, independent seeds or paired result differs")
    details = paired._audit_cases(comparison, duplicate, rows, routing, budgets=BUDGETS, candidate_decision=_policy(CANDIDATE),
                                  method_audit_options=lambda method, row: _audit_options(method, row, model, readout))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "observed_changed_routes_reproduced": len(prescreen["changed_routes_live_reproduced"]),
            "independent_configurations_reproduced": len(rows) * len(WINDOWS),
            "finalist_pauses_reproduced": sum(len(stage) for row in rows for diag in row["diagnostics"].values()
                                             for stage in diag["observations"].values()), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 250-deal window backtest")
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
        print(f"narrow-window joint-rank holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
