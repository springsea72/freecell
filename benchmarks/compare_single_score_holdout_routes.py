"""Pair the original queue and the 910-node model route on the observed 8801–8900 pauses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_joint_rank_paused_routes as paired_routes
from benchmarks import compare_narrow_window_promotion_partners as partners
from benchmarks import compare_single_score_finalist_holdout as joint
from benchmarks import compare_single_score_finalist_replication as pooled
from benchmarks.calibrate_opening_fusion_route import _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES


routes, splits = joint.routes, joint.splits
CAP = int(partners.CAP)
SETTINGS = {
    **joint.SETTINGS, "scope": "paired_routes_on_all_observed_first_stage_pauses",
    "routes": list(routes.ROUTES), "selection": "archived_tail_window",
    "first_stage_nodes": FIRST_STAGE_NODES, "fallback_nodes": FALLBACK_NODES,
    "peak_age_unit": "expanded_nodes", "original_queue_limit": splits.TOTAL_NODES,
}


def _inputs(proof, target):
    runtime, scanned, evidence = partners._observed(proof, target)
    cap_source, raw = read_file_reference(proof, json.loads(proof.read_bytes())["report"])
    source, report, _ = _linked_archive(cap_source, json.loads(raw)["inputs"]["pooled_holdout"], target,
                                        summary_key="pooled_summary_independently_recounted")
    first_source, first_raw = read_file_reference(source, report["inputs"]["first_holdout"]["report"])
    cases = [(path, row["seed"], row["methods"][joint.CONTROL], row["diagnostics"][joint.CONTROL])
             for path, batch in ((first_source, json.loads(first_raw)["cases"]), (source, report["cases"])) for row in batch]
    if [seed for _, seed, _, _ in cases] != pooled.POOLED or set(pooled.POOLED).intersection(pooled.RESERVED):
        raise ValueError("the paired observed cohorts overlap the fresh validation reservation")
    labeled = {seed: (fixed, panel["finalists"]) for seed, _, fixed, panel, _, _ in scanned}
    if set(labeled) != {seed for _, seed, trial, _ in cases if trial["route"] == routes.MODEL}:
        raise ValueError("the 910-node labels do not match the original model-route deals")
    return runtime, cases, labeled, {"verified_shortlist_audit": evidence}


def _diagnosis(fixed, finalists, solved):
    if solved:
        return "model_solved"
    winning = {int(index) for index, outcome in fixed.items() if outcome["solved"]}
    if not winning:
        return "no_910_node_win_in_archived_shortlist"
    return "missed_at_terminal" if winning.intersection(finalists) else "missed_at_promotion"


def _route(target, runtime, case, route, *, recorded=None, duplicate=None, traces=None):
    routing, model, readout = runtime
    source, seed, control, control_diagnostics = case
    board = FreeCellGame(seed=seed)
    archived = control.get("winning_path") if route == control["route"] else None
    if recorded is None:
        measured = {}
        trial, result, opening = splits._trial(
            board, routing, FIRST_STAGE_NODES, should_continue=routes.DECISIONS[route],
            run_probes=joint._search(model, readout, measured, joint.CONTROL), get_choices=joint.reps._rightmost_choices,
        )
        diagnostics = joint._diagnostics(board, trial, model, readout, joint._scores(trial, measured), joint.CONTROL, independent=False)
        if result.solved:
            if archived is None:
                splits._record_path(target.parent, seed, route, trial, result, opening, [])
            else:
                path, raw = read_file_reference(source, archived)
                if json.loads(raw)["moves"] != splits._path_moves(result, opening):
                    raise ValueError("the reproduced actual route changed its winning moves")
                trial["winning_path"] = _reference(path, raw, target)
    else:
        trial = recorded["routes"][route]
        diagnostics = recorded["model_diagnostics"] if route == routes.MODEL else joint._diagnostics(
            board, trial, model, readout, {}, joint.CONTROL, independent=True)
        row = {"seed": seed, "methods": {joint.CONTROL: trial}, "diagnostics": {joint.CONTROL: diagnostics}}
        result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=routes.DECISIONS[route],
                                              **joint._audit_options(joint.CONTROL, row, model, readout))
        paired_routes._check_trace(source, target, duplicate, seed, route, trial, result, opening, archived, traces)
    outcome = trial["outcome"]
    if route == routes.CONTINUE:
        if outcome["node_limit"] != splits.TOTAL_NODES or outcome["search_start_step"] != 0:
            raise ValueError("the original queue did not continue from its root within the pooled budget")
    elif outcome["opening_probe_phase"] == "continuation" and (outcome["node_limit"], outcome["opening_nodes_allocated"]) != (CAP, FALLBACK_NODES):
        raise ValueError("the model continuation changed the released 910-node allowance")
    if route == control["route"] and diagnostics != control_diagnostics:
        raise ValueError("the reproduced selected route changed its original diagnostics")
    return trial, diagnostics


def _case(target, runtime, case, labels, *, recorded=None, duplicate=None, traces=None):
    _, seed, control, _ = case
    selected = routes._window_route(control)
    if selected != control["route"]:
        raise ValueError("the archived route differs from the original window decision")
    trials = {}
    for route in (selected, next(route for route in routes.ROUTES if route != selected)):
        trial, diagnostics = _route(target, runtime, case, route, recorded=recorded, duplicate=duplicate, traces=traces)
        trials[route] = trial
        if route == routes.MODEL:
            model_diagnostics = diagnostics
    routes._check_trials(trials, control)
    stage = control["first_stage"]
    peak = stage["peak_foundation_cards"]
    model_loss_stage = None
    if labels is not None:
        fixed, finalists = labels
        model_loss_stage = _diagnosis(fixed, finalists, trials[routes.MODEL]["outcome"]["solved"])
    return {"seed": seed, "selected_route": selected, "foundation_peak": None if peak == "None" else int(peak),
            "expanded_since_first_peak": paired_routes._peak_age(control), "routes": trials,
            "model_diagnostics": model_diagnostics, "original_model_loss_stage": model_loss_stage}


def _summary(rows, first_wins):
    summary = routes._summary(rows, first_wins)
    missed = set(summary["missed_winning_seeds"])
    summary["missed_by_selected_route"] = {route: [row["seed"] for row in rows if row["seed"] in missed and row["selected_route"] == route]
                                           for route in routes.ROUTES}
    summary["root_results_for_original_model_losses"] = {
        stage: {key: [row["seed"] for row in rows if row["original_model_loss_stage"] == stage
                      and row["routes"][routes.CONTINUE]["outcome"]["solved"] is solved] for key, solved in (("solved", True), ("unsolved", False))}
        for stage in ("missed_at_promotion", "missed_at_terminal", "no_910_node_win_in_archived_shortlist")
    }
    return summary


def _build(proof, target, *, recorded=None, duplicate=None):
    runtime, cases, labeled, refs = _inputs(proof, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    else:
        for case in cases:
            paired_routes._audit_first_stage(case)
    paused, first_wins = [], []
    for case in cases:
        _, seed, control, _ = case
        if control["first_stage"]["first_stage_reason"] == "max_nodes_exceeded":
            paused.append(case)
        elif control["route"] != "first_stage":
            raise ValueError("a deal without a pause entered a continuation route")
        elif control["outcome"]["solved"]:
            first_wins.append(seed)
    old = [None] * len(paused) if recorded is None else recorded["cases"]
    rows, traces = [], set()
    for case, saved in zip(paused, old, strict=True):
        seed = case[1]
        try:
            rows.append(_case(target, runtime, case, labeled.get(seed), recorded=saved, duplicate=duplicate, traces=traces))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        if len(rows) % 10 == 0 or len(rows) == len(paused):
            print(f"compared both routes on {len(rows)}/{len(paused)} first-stage pauses", file=sys.stderr, flush=True)
    summary = _summary(rows, first_wins)
    summary["cohorts"] = {f"{batch[0]}_{batch[-1]}": _summary([row for row in rows if row["seed"] in batch],
                                                           [seed for seed in first_wins if seed in batch])
                          for batch in (joint.DEALS, pooled.DEALS)}
    if summary["current_total_wins"] != sum(control["outcome"]["solved"] for _, _, control, _ in cases):
        raise ValueError("the observed routing no longer reproduces its pooled win count")
    return {"inputs": refs, "settings": SETTINGS, "source_deals": pooled.POOLED, "reserved_validation_deals": pooled.RESERVED,
            "first_stage_winning_seeds": first_wins, "cases": rows, "summary": summary}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical comparisons of both routes")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_shortlist_audit"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if rebuilt != report or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently verified route choices, outcomes or saved traces differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "first_stages_reproduced": len(pooled.POOLED), "actual_window_routes_matched": len(report["cases"]),
            "route_trials_reproduced": len(report["cases"]) * len(routes.ROUTES),
            "new_winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--shortlist-verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.shortlist_verification is not None:
            target, report = comparison, _build(args.shortlist_verification.resolve(), comparison)[0]
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paired finalist routes failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
