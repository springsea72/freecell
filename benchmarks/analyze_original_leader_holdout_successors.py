"""Recheck both routes and every legal opening on the 8351–8400 model branches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_original_leader as observed
from benchmarks import compare_routed_original_leader_holdout as holdout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES


METHODS = tuple(holdout.BUDGETS)
ROOT = "original_queue"
SETTINGS = {**scan.SETTINGS, "methods": list(METHODS), "first_stage_nodes": FIRST_STAGE_NODES,
            "total_nodes": splits.SETTINGS["total_nodes"], "original_queue": "resume_initial_pause_to_total_limit"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    prior = read_file_reference(source, report["inputs"]["original_leader_comparison"]["verification"])[0]
    routing, _, count, data_splits, refs = holdout._inputs(prior, source)
    receipt = json.loads(verification.read_bytes())
    rows = report["cases"]
    branches = [row for row in rows if row["methods"][holdout.CONTROL]["route"] == routes.MODEL]
    if (report["inputs"] != refs or report["settings"] != holdout.SETTINGS or report["deals"] != holdout.DEALS
            or [row["seed"] for row in rows] != holdout.DEALS or report["reserved_validation_deals"] != holdout.RESERVED
            or report["historical_deals_isolated"] != count or report["splits"] != data_splits or report["summary"] != holdout._summary(rows)
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["cli_controls_recorded"] != len(rows) or receipt["terminal_configurations_reproduced"] != len(rows) * len(METHODS)
            or receipt["model_branches_reprobed"] != len(branches) * len(METHODS)):
        raise ValueError("expected the verified original-leader cohort and its exact model trials")
    for row in branches:
        for trial in row["methods"].values():
            outcome = trial["outcome"]
            if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                    outcome["opening_nodes_allocated"], outcome["search_start_step"]) != ("continuation", int(scan.LOW), int(scan.LOW), int(scan.HIGH), 1):
                raise ValueError("a model branch used a different terminal continuation budget")
    return source, routing, branches, {"original_leader_holdout": evidence}


def _diagnose_routes(source, archived, root, successors, output, *, control_method, methods):
    control = archived["methods"][control_method]
    first = control["first_stage_expanded_nodes"]
    if (root["route"] != routes.CONTINUE or root["first_stage_expanded_nodes"] != first
            or root["first_stage"] != control["first_stage"] or root["outcome"]["node_limit"] != SETTINGS["total_nodes"]):
        raise ValueError("the original queue did not resume from the verified first-stage pause")
    shortlist = control["probes"]["shortlist"]
    selections = {}
    for method in methods:
        trial = archived["methods"][method]
        expected = dict(trial["outcome"])
        if expected["solved"]:
            expected["trace"] = trial["winning_path"]
        selections[method] = scan._selected_trial(source, output, expected, first, trial["probes"], successors)
    budgets = {cap: scan._budget_summary(successors, shortlist, selections, cap) for cap in scan.BUDGETS}
    return {"seed": archived["seed"], "first_stage_expanded_nodes": first, "shortlist": shortlist,
            "methods": selections, "original_queue": root, "successors": successors, "budgets": budgets}


def _diagnose(source, archived, root, successors, output):
    return {**_diagnose_routes(source, archived, root, successors, output, control_method=holdout.CONTROL, methods=METHODS),
            "swap": archived["swap"]}


def _route_summary(rows, *, methods):
    summary = scan._summary(rows, methods=methods)
    root_wins = {row["seed"] for row in rows if row["original_queue"]["outcome"]["solved"]}
    front = {}
    for cap in scan.BUDGETS:
        possible = set(summary["budgets"][cap]["recoverable_seeds"])
        front[cap] = {"original_queue_only": sorted(root_wins - possible), "opening_only": sorted(possible - root_wins),
                      "either_route": sorted(root_wins | possible), "both_routes": sorted(root_wins & possible)}
    return {**summary, "original_queue_winning_seeds": sorted(root_wins), "routes_by_opening_cap": front}


def _summary(rows):
    return {**_route_summary(rows, methods=METHODS),
            "replacement_seeds": [row["seed"] for row in rows if row["swap"] is not None]}


def _measure_branches(source, routing, branches, output, diagnose):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for archived in branches:
        seed = archived["seed"]
        root, result, opening = splits._trial(FreeCellGame(seed=seed), routing, FIRST_STAGE_NODES,
                                              should_continue=routes.DECISIONS[routes.CONTINUE])
        if result.solved:
            splits._record_path(output, seed, ROOT, root, result, opening, [])
        successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, output)}
                      for move, child, identity in scan._coordinates(seed)]
        rows.append(diagnose(source, archived, root, successors, output))
        print(f"scanned both routes on model branch {seed} ({len(rows)}/{len(branches)})", file=sys.stderr, flush=True)
    return rows


def run(verification, output):
    output = output.resolve()
    source, routing, branches, refs = _inputs(verification, output / "successors.json")
    rows = _measure_branches(source, routing, branches, output, _diagnose)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.DEALS,
            "reserved_validation_deals": holdout.RESERVED, "cases": rows, "summary": _summary(rows)}


def _audit_root(board, seed, root, routing, comparison, reproduction, traces, *, first_nodes=FIRST_STAGE_NODES):
    result, opening = splits._audit_trial(board, root, routing, first_nodes, should_continue=routes.DECISIONS[routes.CONTINUE])
    if not result.solved:
        if "winning_path" in root:
            raise ValueError("an unsuccessful original queue published a winning trace")
        return False
    path, payload = read_file_reference(comparison, root["winning_path"])
    relative = Path("traces") / f"seed_{seed:06d}" / f"{ROOT}.json"
    copy = reproduction.parent / relative
    if (path.resolve() != (comparison.parent / relative).resolve() or same_file_path(path, copy) or copy.read_bytes() != payload
            or json.loads(payload)["moves"] != splits._path_moves(result, opening)):
        raise ValueError("the original queue winning trace did not reproduce")
    _replay_winner(path, seed, SETTINGS["total_nodes"], 0, root["outcome"])
    traces.add(relative)
    return True


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical reports from two independent route scans")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["original_leader_holdout"]["verification"])[0]
    source, routing, branches, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != holdout.DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED):
        raise ValueError("the route scan changed its verified inputs or reservation")
    traces, root_wins = set(), 0
    for archived, row in zip(branches, report["cases"], strict=True):
        seed = archived["seed"]
        if seed != row["seed"]:
            raise ValueError("the route scan changed the model branch inventory")
        board = FreeCellGame(seed=seed)
        splits._audit_trial(board, archived["methods"][holdout.CONTROL], routing, FIRST_STAGE_NODES)
        splits._audit_trial(board, archived["methods"][holdout.CANDIDATE], routing, FIRST_STAGE_NODES,
                            run_probes=observed.SEARCHES[holdout.CANDIDATE], **holdout._candidate_audit(archived))
        root = row["original_queue"]
        root_wins += _audit_root(board, seed, root, routing, comparison, reproduction, traces)
        scan._audit_coordinates(comparison, reproduction, row, traces)
        if _diagnose(source, archived, root, row["successors"], comparison.parent) != row:
            raise ValueError("the independent coordinate and routing diagnosis differs")
    summary = _summary(report["cases"])
    if summary != report["summary"] or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent summary or trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "byte_identical_files": len(traces) + 1, "fixed_budget_outcomes_reproduced": summary["legal_coordinates"] * len(scan.BUDGETS),
            "model_branch_trials_reproduced": len(branches) * len(METHODS), "original_queue_trials_reproduced": len(branches),
            "original_queue_wins_exact_replayed": root_wins, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified original-leader terminal holdout for 8351–8400")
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
        print(f"original-leader route scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
