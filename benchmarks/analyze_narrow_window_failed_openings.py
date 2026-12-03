"""Search every legal opening on the 8701–8800 deals where both routes failed."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_joint_rank_narrow_window_pauses as pauses
from benchmarks import compare_opening_finalist_joint_holdout as joint
from benchmarks import compare_opening_finalist_joint_root_budgets as roots
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES


CAP = str(pauses.SETTINGS["selected_queue_cap"])
BUDGETS = (CAP,)
METHODS = (routes.MODEL,)
SETTINGS = {
    **{key: scan.SETTINGS[key] for key in ("depth", "search_priority", "collapse_symmetries", "coordinate_scope", "missed_stages")},
    "budgets": [int(CAP)],
    "methods": list(METHODS),
    "scope": "both_routes_failed",
    "first_stage_nodes": FIRST_STAGE_NODES,
    "total_nodes": splits.TOTAL_NODES,
}


def _verified_pauses(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    holdout, _ = read_file_reference(source, report["inputs"]["pooled_holdout"]["verification"])
    routing, model, readout, cases, control, refs = pauses._inputs(holdout, source)
    receipt = json.loads(verification.read_bytes())
    rows = report["cases"]
    paused = [case for case in cases if case[2]["first_stage"]["first_stage_reason"] == "max_nodes_exceeded"]
    first_wins = [seed for _, seed, trial, _ in cases if trial["route"] == "first_stage" and trial["outcome"]["solved"]]
    if (
        [row["seed"] for row in rows] != [case[1] for case in paused]
        or report != pauses._report(refs, rows, first_wins, control)
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["first_stages_reproduced"] != len(cases)
        or receipt["actual_window_routes_matched"] != len(rows)
        or receipt["route_trials_reproduced"] != len(rows) * len(routes.ROUTES)
    ):
        raise ValueError("expected both independently verified search outcomes for every pause")
    for row, (_, _, trial, diagnostics) in zip(rows, paused, strict=True):
        routes._check_trials(row["routes"], trial)
        if row["selected_route"] != trial["route"] or (
            trial["route"] == routes.MODEL and row["model_diagnostics"] != diagnostics
        ):
            raise ValueError("the selected route or its archived probes differ")
    return source, routing, model, readout, rows, report["summary"]["neither_solved"], evidence


def _inputs(verification, target):
    source, routing, model, readout, rows, missed, evidence = _verified_pauses(verification, target)
    failures = [row for row in rows if row["seed"] in missed]
    return source, routing, model, readout, failures, {"dual_route_comparison": evidence}


def _diagnose(source, output, archived, successors):
    trial = archived["routes"][routes.MODEL]
    outcome = trial["outcome"]
    if (
        (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
         outcome["opening_nodes_allocated"], outcome["search_start_step"])
        != ("continuation", int(CAP), int(CAP), FALLBACK_NODES, 1)
        or any(result["outcome"]["solved"] for result in archived["routes"].values())
    ):
        raise ValueError("the recorded deal does not have two failures and the fixed terminal cap")
    probes = trial["probes"]
    first = trial["first_stage_expanded_nodes"]
    selected = scan._selected_trial(source, output, outcome, first, probes, successors, cap=CAP)
    methods = {routes.MODEL: selected}
    budget = scan._budget_summary(successors, probes["shortlist"], methods, CAP)
    return {"seed": archived["seed"], "selected_route": archived["selected_route"],
            "peak_age": archived["expanded_since_first_peak"], "first_stage_expanded_nodes": first,
            "shortlist": probes["shortlist"], "methods": methods, "successors": successors,
            "budgets": {CAP: budget}}


def _report(refs, rows):
    summary = scan._summary(rows, methods=METHODS, scan_budgets=BUDGETS)
    summary["budget_paused_coordinates"] = summary.pop("resumed_coordinates")
    del summary["newly_recoverable_seeds"], summary["selected_wins_only_at_higher_budget"]
    recoverable = set(summary["budgets"][CAP]["recoverable_seeds"])
    summary["legal_symmetry_classes"] = sum(len({branch["symmetry_class"] for branch in row["successors"]}) for row in rows)
    summary["mixed_symmetry_seeds"] = [row["seed"] for row in rows if row["budgets"][CAP]["mixed_classes"]]
    summary["recoverable_by_selected_route"] = {
        route: [row["seed"] for row in rows if row["seed"] in recoverable and row["selected_route"] == route]
        for route in routes.ROUTES
    }
    return {"inputs": refs, "settings": SETTINGS, "source_deals": [row["seed"] for row in rows],
            "reserved_validation_deals": pauses.RESERVED, "cases": rows, "summary": summary}


def run(verification, target):
    source, _, _, _, failures, refs = _inputs(verification, target)
    target.parent.mkdir(parents=True, exist_ok=False)
    rows = []
    for archived in failures:
        seed = archived["seed"]
        successors = [
            {**info, "outcomes": scan._measure(seed, info["index"], move, child, target.parent, budgets=BUDGETS)}
            for move, child, info in scan._coordinates(seed)
        ]
        rows.append(_diagnose(source, target.parent, archived, successors))
        if len(rows) % 5 == 0 or len(rows) == len(failures):
            print(f"scanned all opening coordinates on {len(rows)}/{len(failures)} deals", file=sys.stderr, flush=True)
    return _report(refs, rows)


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical all-opening scans")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["dual_route_comparison"]["verification"])
    source, routing, model, readout, failures, refs = _inputs(proof, comparison)
    traces, rows = set(), []
    for archived, row in zip(failures, report["cases"], strict=True):
        seed = archived["seed"]
        if row["seed"] != seed:
            raise ValueError("the failed-deal inventory differs")
        board = FreeCellGame(seed=seed)
        trial = archived["routes"][routes.MODEL]
        diagnostics = archived["model_diagnostics"]
        splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=routes.DECISIONS[routes.MODEL],
                            **roots._audit_options(diagnostics, trial, model, readout))
        if joint._observations(board, trial, model, readout, independent=True) != diagnostics["observations"]:
            raise ValueError("the archived model branch used different finalist pauses")
        scan._audit_coordinates(comparison, duplicate, row, traces, budgets=BUDGETS)
        rows.append(_diagnose(source, comparison.parent, archived, row["successors"]))
        if len(rows) % 5 == 0 or len(rows) == len(failures):
            print(f"audited all opening coordinates on {len(rows)}/{len(failures)} deals", file=sys.stderr, flush=True)
    if report != _report(refs, rows) or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                            for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently verified outcomes, screening coverage or traces differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "fixed_budget_outcomes_reproduced": report["summary"]["legal_coordinates"],
            "model_branch_trials_reproduced": len(rows), "byte_identical_files": len(traces) + 1,
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8701–8800 dual-route comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "successors.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification.resolve(), comparison)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"failed-deal opening scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
