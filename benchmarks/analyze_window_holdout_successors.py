"""Check all legal openings of the 8251–8300 model branches at two budgets."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_paused_route_window_holdout as holdout
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import OPENING_CANDIDATE_LIMIT


METHOD = "frozen_model"
DEALS, RESERVED = holdout.DEALS, holdout.RESERVED
SETTINGS = {**scan.SETTINGS, "methods": [METHOD], "source_windows": holdout.WINDOWS}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    calibration, _ = read_file_reference(source, report["inputs"]["window_calibration"]["verification"])
    routing, _, count, data_splits, refs = holdout._inputs(calibration, source)
    rows = report["cases"]
    summary = holdout._summary(rows)
    pair = summary["pairs_vs_control"][holdout.CANDIDATE]
    losses = pair["control_only"]
    expected_model_trials = sum(trial["route"] == routes.MODEL for row in rows for trial in row["methods"].values())
    if (report["inputs"] != refs or report["settings"] != holdout.SETTINGS or report["deals"] != DEALS
            or [row["seed"] for row in rows] != DEALS or report["reserved_validation_deals"] != RESERVED
            or report["historical_deals_isolated"] != count or report["splits"] != data_splits or report["summary"] != summary
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["cli_controls_recorded"] != len(DEALS) or receipt["terminal_configurations_reproduced"] != 2 * len(DEALS)
            or receipt["model_branches_reprobed"] != expected_model_trials
            or receipt["disagreement_routes_replayed"] != 2 * (len(losses) + len(pair["candidate_only"]))):
        raise ValueError("expected the verified two-window holdout and its exact route trials")
    branches = []
    for row in rows:
        model = row["methods"][holdout.CANDIDATE]
        if model["route"] != routes.MODEL:
            continue
        outcome = model["outcome"]
        if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                outcome["opening_nodes_allocated"], outcome["search_start_step"]) != (
                    "continuation", int(scan.LOW), int(scan.LOW), int(scan.HIGH), 1):
            raise ValueError("a branch did not use the common model continuation limits")
        control = row["methods"][holdout.CONTROL]
        original = control if control["route"] == routes.CONTINUE else None
        branches.append((row["seed"], model, original))
    return source, routing, branches, losses, {"window_holdout": evidence, **_references(source, refs, target)}


def _diagnose(source, seed, model, original, successors, output):
    first, probes = model["first_stage_expanded_nodes"], model["probes"]
    shortlist = probes["shortlist"]
    if len(shortlist) != OPENING_CANDIDATE_LIMIT or len({successors[index - 1]["symmetry_class"] for index in shortlist}) != len(shortlist):
        raise ValueError("expected eight distinct shortlisted symmetry classes")
    expected = dict(model["outcome"])
    if expected["solved"]:
        expected["trace"] = model["winning_path"]
    trial = scan._selected_trial(source, output, expected, first, probes, successors)
    methods = {METHOD: trial}
    budgets = {cap: scan._budget_summary(successors, shortlist, methods, cap) for cap in scan.BUDGETS}
    row = {"seed": seed, "shortlist": shortlist, "first_stage_expanded_nodes": first, "methods": methods,
           "successors": successors, "budgets": budgets}
    if original is not None:
        queue = dict(original["outcome"])
        if queue["solved"]:
            queue["trace"] = _reference(*read_file_reference(source, original["winning_path"]), output / "successors.json")
        row["original_queue"] = queue
    return row


def _summary(rows, expected_losses):
    original_winners = [row["seed"] for row in rows if row.get("original_queue", {}).get("solved")]
    losses = [row["seed"] for row in rows if row["seed"] in original_winners
              and row["budgets"][scan.LOW]["methods"][METHOD]["first_missed_stage"] != "solved"]
    if losses != expected_losses:
        raise ValueError("the coordinate scan and the actual loss set disagree")
    return {**scan._summary(rows, methods=(METHOD,)),
            "rerouted_seeds": [row["seed"] for row in rows if "original_queue" in row],
            "original_queue_winning_seeds": original_winners, "window_loss_seeds": losses,
            "window_loss_stages": {cap: {str(row["seed"]): row["budgets"][cap]["methods"][METHOD]["first_missed_stage"]
                                        for row in rows if row["seed"] in losses} for cap in scan.BUDGETS}}


def run(verification, output):
    output = output.resolve()
    source, _, branches, losses, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed, model, original in branches:
        try:
            successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, output)}
                          for move, child, identity in scan._coordinates(seed)]
            rows.append(_diagnose(source, seed, model, original, successors, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        print(f"searched both budgets on {len(rows)}/{len(branches)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows, losses)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical scans")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["window_holdout"]["verification"])
    source, routing, branches, losses, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED):
        raise ValueError("the scan differs from its frozen inputs, settings or seeds")
    traces, original_wins, checked_original = set(), 0, 0
    for (seed, model, original), row in zip(branches, report["cases"], strict=True):
        if seed != row["seed"]:
            raise ValueError("the scan changed the model branch seed inventory")
        board = FreeCellGame(seed=seed)
        splits._audit_trial(board, model, routing, FIRST_STAGE_NODES, should_continue=routes.DECISIONS[routes.MODEL])
        scan._audit_coordinates(comparison, reproduction, row, traces)
        if _diagnose(source, seed, model, original, row["successors"], comparison.parent) != row:
            raise ValueError("the independently checked budgets or diagnosis differ")
        if original is None:
            continue
        result, opening = splits._audit_trial(board, original, routing, FIRST_STAGE_NODES,
                                              should_continue=routes.DECISIONS[routes.CONTINUE])
        checked_original += 1
        if result.solved:
            _, payload = read_file_reference(comparison, row["original_queue"]["trace"])
            if json.loads(payload)["moves"] != splits._path_moves(result, opening):
                raise ValueError("the original queue did not reproduce its archived winning path")
            original_wins += 1
    summary = _summary(report["cases"], losses)
    if summary != report["summary"] or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent summary or trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "byte_identical_files": len(traces) + 1, "fixed_budget_outcomes_reproduced": summary["legal_coordinates"] * len(scan.BUDGETS),
            "model_branch_trials_reproduced": len(branches), "original_queue_trials_reproduced": checked_original,
            "original_queue_wins_exact_replayed": original_wins, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified independent 8251–8300 window holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "successors.json"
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
        print(f"window holdout successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
