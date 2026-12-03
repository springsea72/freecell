"""Check both routes and every legal opening of the 8401–8450 model branches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_original_leader_holdout_successors as routes
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_routed_head_agreement_holdout as holdout
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES


METHODS = tuple(holdout.BUDGETS)
SETTINGS = {**routes.SETTINGS, "methods": list(METHODS)}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    prior = read_file_reference(source, report["inputs"]["agreement_comparison"]["verification"])[0]
    routing, _, models, count, data_splits, refs = holdout._inputs(prior, source)
    receipt = json.loads(verification.read_bytes())
    rows = report["cases"]
    branches = [row for row in rows if row["methods"][holdout.CONTROL]["route"] == "model_branch"]
    if (report["inputs"] != refs or report["settings"] != holdout.SETTINGS or report["deals"] != holdout.DEALS
            or [row["seed"] for row in rows] != holdout.DEALS or report["reserved_validation_deals"] != holdout.RESERVED
            or report["historical_deals_isolated"] != count or report["splits"] != data_splits or report["summary"] != holdout._summary(rows)
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["cli_controls_recorded"] != len(rows) or receipt["terminal_configurations_reproduced"] != len(rows) * len(METHODS)
            or receipt["model_branches_reprobed"] != len(branches) * len(METHODS)):
        raise ValueError("expected the verified learned-agreement cohort and both exact model trials")
    for row in branches:
        for trial in row["methods"].values():
            outcome = trial["outcome"]
            if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                    outcome["opening_nodes_allocated"], outcome["search_start_step"]) != ("continuation", int(scan.LOW), int(scan.LOW), int(scan.HIGH), 1):
                raise ValueError("a model branch used a different final continuation budget")
    return source, routing, models, branches, {"agreement_holdout": evidence}


def _diagnose(source, archived, root, successors, output):
    row = routes._diagnose_routes(source, archived, root, successors, output, control_method=holdout.CONTROL, methods=METHODS)
    row["decision"] = archived["decision"]
    return row


def _summary(rows):
    summary = routes._route_summary(rows, methods=METHODS)
    changes = []
    for row in rows:
        original, alternative = (row["methods"][method]["selected_index"] for method in METHODS)
        if original == alternative:
            continue
        selections = {method: row["methods"][method]["selected_index"] for method in METHODS}
        outcomes = {method: {cap: row["successors"][index - 1]["outcomes"][cap]["solved"] for cap in scan.BUDGETS}
                    for method, index in selections.items()}
        changes.append({"seed": row["seed"], "selected_indices": selections, "solved_by_budget": outcomes})
    return {**summary, "changed_opening_queue_checks": changes,
            "learned_disagreement_seeds": [row["seed"] for row in rows if row["decision"] is not None
                                           and row["decision"]["learned_20_leader"] != row["decision"]["learned_50_leader"]]}


def run(verification, output):
    output = output.resolve()
    source, routing, _, branches, refs = _inputs(verification, output / "successors.json")
    rows = routes._measure_branches(source, routing, branches, output, _diagnose)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.DEALS,
            "reserved_validation_deals": holdout.RESERVED, "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent branch scans")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["agreement_holdout"]["verification"])[0]
    source, routing, models, branches, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != holdout.DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED):
        raise ValueError("the scan changed its verified inputs, settings or reservation")
    traces, root_wins = set(), 0
    for archived, row in zip(branches, report["cases"], strict=True):
        seed = archived["seed"]
        if seed != row["seed"]:
            raise ValueError("the scan changed the model branch inventory")
        board = FreeCellGame(seed=seed)
        splits._audit_trial(board, archived["methods"][holdout.CONTROL], routing, FIRST_STAGE_NODES)
        splits._audit_trial(board, archived["methods"][holdout.CANDIDATE], routing, FIRST_STAGE_NODES, **holdout._audit_options(archived, models))
        root_wins += routes._audit_root(board, seed, row["original_queue"], routing, comparison, reproduction, traces)
        scan._audit_coordinates(comparison, reproduction, row, traces)
        if _diagnose(source, archived, row["original_queue"], row["successors"], comparison.parent) != row:
            raise ValueError("the independent pair of route diagnoses differs")
    summary = _summary(report["cases"])
    if summary != report["summary"] or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the summary or exact-replay trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "byte_identical_files": len(traces) + 1, "fixed_budget_outcomes_reproduced": summary["legal_coordinates"] * len(scan.BUDGETS),
            "model_branch_trials_reproduced": len(branches) * len(METHODS), "original_queue_trials_reproduced": len(branches),
            "original_queue_wins_exact_replayed": root_wins, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified learned-agreement holdout for 8401–8450")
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
        print(f"learned-agreement holdout successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
