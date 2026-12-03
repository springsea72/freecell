"""Compare frozen 250- and 2,500-expansion routing windows on 8251–8300."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import calibrate_paused_route_windows as calibration
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, tail_peak_improved


CONTROL, CANDIDATE = "tail_2500", "tail_250"
WINDOWS = {CONTROL: calibration.BASELINE, CANDIDATE: 250}
BUDGETS = dict.fromkeys(WINDOWS, FIRST_STAGE_NODES)
DECISION = partial(tail_peak_improved, tail_expansions=WINDOWS[CANDIDATE])
DEALS = calibration.RESERVED
RESERVED = list(range(8301, 8351))
SETTINGS = {**routes.SETTINGS, "selection": "fixed_windows", "windows": WINDOWS, "control": "--fusion-two-stage"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    route_proof, _ = read_file_reference(source, report["inputs"]["route_comparison"]["verification"])
    routing, route_path, rows, refs = calibration._inputs(route_proof, source)
    if (report["inputs"] != refs or report["settings"] != calibration.SETTINGS or report["reserved_validation_deals"] != DEALS
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["selection_cases_checked"] != len(calibration.SELECTION_DEALS) * len(calibration.WINDOWS)
            or receipt["review_cases_checked"] != len(calibration.REVIEW_DEALS) * len(WINDOWS)):
        raise ValueError("expected the verified earlier window calibration and its reserved cohort")
    selection, review = report["selection"], report["review"]
    cutoff = len(calibration.SELECTION_DEALS)
    calibration._audit_section(selection, rows[:cutoff], calibration.WINDOWS)
    order = calibration._selection_order(selection)
    if report["candidate_window"] != WINDOWS[CANDIDATE] or report["selection_order"] != order or order[0] != WINDOWS[CANDIDATE]:
        raise ValueError("the calibration did not select the fixed 250-expansion window")
    calibration._audit_section(review, rows[cutoff:], tuple(WINDOWS.values()))
    key = str(WINDOWS[CANDIDATE])
    changed = sum(len(section["methods"][key]["changed_route_seeds"]) for section in (selection, review))
    if receipt["candidate_route_switches_replayed"] != changed:
        raise ValueError("the calibration receipt did not replay all selected switches")

    routes_report = json.loads(route_path.read_bytes())
    _, raw = read_file_reference(route_path, routes_report["inputs"]["recent_budget_holdout"]["report"])
    previous = json.loads(raw)
    model_inputs = routes_report["inputs"]["holdout_inputs"]
    count, data_splits = _replication_plan(route_path, model_inputs, previous["splits"], previous["historical_deals_isolated"],
                                          previous["deals"], DEALS)
    _replication_plan(route_path, model_inputs, data_splits, count, DEALS, RESERVED)
    window, _ = read_file_reference(route_path, model_inputs["window"])
    return routing, window, count, data_splits, {"window_calibration": evidence, **_references(route_path, routes_report["inputs"], target)}


def _summary(rows):
    for row in rows:
        control, candidate = (row["methods"][method] for method in WINDOWS)
        if (control["first_stage"] != candidate["first_stage"]
                or control["first_stage_expanded_nodes"] != candidate["first_stage_expanded_nodes"]):
            raise ValueError("changing the routing window changed the shared first stage")
        if control["route"] == candidate["route"]:
            if control != candidate:
                raise ValueError("a deal on the same route changed its selected queue or outcome")
        elif (control["route"], candidate["route"]) != (routes.CONTINUE, routes.MODEL):
            raise ValueError("the smaller window changed a route other than original-queue continuation")
    return splits._summary(rows, splits=BUDGETS, control=CONTROL)


def run(verification, output):
    output = output.resolve()
    routing, window, count, data_splits, refs = _inputs(verification, output / "comparison.json")
    print(f"verified {count} historical deals and the untouched {DEALS[0]}–{DEALS[-1]} cohort", file=sys.stderr, flush=True)
    rows = paired._measure_deals(DEALS, routing, window, output, budgets=BUDGETS, candidate_decision=DECISION)
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": data_splits, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def _audit_disagreements(comparison, rows, summary, routing):
    pair = summary["pairs_vs_control"][CANDIDATE]
    differing = set(pair["candidate_only"] + pair["control_only"])
    for row in rows:
        if row["seed"] not in differing:
            continue
        board = FreeCellGame(seed=row["seed"])
        for method in WINDOWS:
            trial = row["methods"][method]
            decision = routes.DECISIONS[trial["route"]]
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=decision)
            if result.solved:
                _, raw = read_file_reference(comparison, trial["winning_path"])
                if json.loads(raw)["moves"] != splits._path_moves(result, opening):
                    raise ValueError("a win on the differing route did not reproduce")
    return len(differing) * len(WINDOWS)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical independent window holdouts")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["window_calibration"]["verification"])
    routing, _, count, data_splits, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != data_splits or [row["seed"] for row in rows] != DEALS or report["summary"] != _summary(rows)):
        raise ValueError("the verified inputs, reserved seeds, window settings or summary changed")
    details = paired._audit_cases(comparison, reproduction, rows, routing, budgets=BUDGETS, candidate_decision=DECISION)
    differences = _audit_disagreements(comparison, rows, report["summary"], routing)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "cli_controls_recorded": len(DEALS), "terminal_configurations_reproduced": len(DEALS) * len(WINDOWS),
            "disagreement_routes_replayed": differences, **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8101–8250 window calibration")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paused route window holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
