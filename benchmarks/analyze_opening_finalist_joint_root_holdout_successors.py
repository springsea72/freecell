"""Scan all openings on the adjusted independent batch and force its changed route."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_opening_finalist_joint_holdout_successors as minima
from benchmarks import analyze_original_leader_holdout_successors as routes
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_opening_finalist_joint_holdout as scoring
from benchmarks import compare_opening_finalist_joint_ranks as joint
from benchmarks import compare_opening_finalist_joint_root_holdout as holdout
from benchmarks import compare_opening_finalist_joint_root_budgets as roots
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_paused_initial_routes import CONTINUE, DECISIONS, MODEL
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame


METHODS = tuple(holdout.BUDGETS)
FIRST_LIMITS = tuple(dict.fromkeys(holdout.BUDGETS.values()))
CAPS = {name: str(cap) for name, cap in holdout.SETTINGS["finalist_caps"].items()}
BUDGETS = tuple(str(cap) for cap in sorted({*map(int, CAPS.values()), *(splits.TOTAL_NODES - first for first in FIRST_LIMITS)}))
SETTINGS = {**scan.SETTINGS, "methods": list(METHODS), "budgets": list(map(int, BUDGETS)), "actual_finalist_caps": CAPS,
            "original_queue_first_nodes": list(FIRST_LIMITS), "total_nodes": splits.TOTAL_NODES,
            "forced_model": "adjusted_continuation_of_an_archived_model_branch",
            "trace_budget": "one_per_opening_and_cap", "minimum_winning_cap": "exact_win_and_adjacent_loss"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["observed_budget_comparison"]["verification"])
    routing, _, _, model, readout, historical, fit, refs = holdout._inputs(previous, source)
    rows = report["cases"]
    branches = [row for row in rows if any(trial["route"] == MODEL for trial in row["methods"].values())]
    count = sum(trial["route"] == MODEL for row in branches for trial in row["methods"].values())
    pauses = sum(len(stage) for row in branches for diag in row["diagnostics"].values() for stage in diag["observations"].values())
    if (report != holdout._report(refs, historical, fit, rows) or receipt["reservation_disjointness_verified"] is not True
            or receipt["cli_controls_recorded"] != len(rows) or receipt["terminal_configurations_reproduced"] != len(rows) * len(METHODS)
            or receipt["model_branches_reprobed"] != count or receipt["finalist_pauses_reproduced"] != pauses
            or receipt["promotion_readout_fit_isolated"] != len(fit["updated_readout_training_deals"])
            or receipt["terminal_readout_fit_isolated"] != len(fit["terminal_readout_training_deals"])):
        raise ValueError("expected the verified 50-deal comparison and its real model branch inventory")
    return source, routing, model, readout, branches, {"adjusted_holdout": evidence}


def _root_runs(board, routing, output, seed):
    rows, saved = {}, []
    for first in FIRST_LIMITS:
        trial, result, opening = splits._trial(board, routing, first, should_continue=DECISIONS[CONTINUE])
        if trial["route"] != CONTINUE:
            raise ValueError("a model branch had no original queue to resume")
        if result.solved:
            splits._record_path(output, seed, routes.ROOT, trial, result, opening, saved)
        rows[str(first)] = trial
    return rows


def _counterfactual(board, archived, routing, model, readout, successors, output, *, recorded=None):
    method = holdout.CANDIDATE
    actual = archived["methods"][method]
    if actual["route"] != CONTINUE:
        if recorded is not None:
            raise ValueError("a counterfactual was recorded for an unchanged model route")
        return None
    first = holdout.BUDGETS[method]
    if recorded is None:
        measured = {}
        trial, terminal, opening = splits._trial(board, routing, first, should_continue=DECISIONS[MODEL],
                                                 run_probes=joint._search(model, readout, measured))
        updated = _scores(trial, measured)
    else:
        trial = recorded["trial"]
        updated = recorded["updated_20"]
        terminal, opening = splits._audit_trial(board, trial, routing, first, should_continue=DECISIONS[MODEL],
                                                **roots._audit_options(recorded, trial, model, readout))
    if (trial["route"] != MODEL or trial["first_stage"] != actual["first_stage"]
            or trial["first_stage_expanded_nodes"] != actual["first_stage_expanded_nodes"]):
        raise ValueError("the forced model branch did not start from the actual adjusted root pause")
    observations = scoring._observations(board, trial, model, readout, independent=recorded is not None)
    roots._check_probes(method, trial, observations, updated)
    if terminal.solved:
        selected = trial["probes"]["selected_index"]
        trace = successors[selected - 1]["outcomes"][CAPS[method]]["trace"]
        _, payload = read_file_reference(output / "successors.json", trace)
        if (json.loads(payload)["moves"] != splits._path_moves(terminal, opening)
                or (recorded is not None and trial.get("winning_path") != trace)):
            raise ValueError("the forced model branch changed the fixed-cap winning path")
        trial["winning_path"] = trace
    elif "winning_path" in trial:
        raise ValueError("an unsuccessful forced model branch published a trace")
    return {"trial": trial, "updated_20": updated, "observations": observations}


def _diagnose(source, archived, root_queues, successors, opening_minima, forced, output):
    control = archived["methods"][holdout.BASELINE]
    shortlist = control["probes"]["shortlist"]
    selections, actual_routes = {}, {}
    for method in METHODS:
        trial = archived["methods"][method]
        root = root_queues[str(holdout.BUDGETS[method])]
        if (root["route"] != CONTINUE or root["outcome"]["node_limit"] != splits.TOTAL_NODES
                or any(root[key] != trial[key] for key in ("first_stage", "first_stage_expanded_nodes"))):
            raise ValueError("the original queue did not reproduce the archived first-stage pause")
        actual_routes[method] = trial["route"]
        trace_source = source
        forced_route = trial["route"] == CONTINUE
        if forced_route:
            if method != holdout.CANDIDATE or forced is None or trial["outcome"] != root["outcome"]:
                raise ValueError("the original queue differed from the adjusted holdout")
            trial, trace_source = forced["trial"], output / "successors.json"
        probes, outcome = trial["probes"], trial["outcome"]
        cap = CAPS[method]
        if (probes["shortlist"] != shortlist or outcome["opening_probe_phase"] != "continuation" or outcome["node_limit"] != int(cap)
                or outcome["selected_opening_nodes"] != int(cap) or outcome["search_start_step"] != 1
                or outcome["opening_nodes_allocated"] != splits.TOTAL_NODES - holdout.BUDGETS[method]):
            raise ValueError("the opening trial differs from the shared shortlist or real cap")
        expected = dict(outcome)
        if outcome["solved"]:
            expected["trace"] = trial["winning_path"]
        parts = scan._selected_trial(trace_source, output, expected, trial["first_stage_expanded_nodes"], probes, successors, cap=cap)
        selections[method] = {**parts, "forced": forced_route}
    budgets = {cap: scan._budget_summary(successors, shortlist, selections, cap) for cap in BUDGETS}
    return {"seed": archived["seed"], "shortlist": shortlist, "actual_routes": actual_routes, "model_selections": selections,
            "original_queues": root_queues, "successors": successors, "opening_minima": opening_minima,
            "forced_model": forced, "budgets": budgets}


def _summary(rows):
    coverage = scan._summary([{**row, "methods": row["model_selections"]} for row in rows], methods=METHODS, scan_budgets=BUDGETS)
    originals = {str(first): [row["seed"] for row in rows if row["original_queues"][str(first)]["outcome"]["solved"]]
                 for first in FIRST_LIMITS}
    forced = []
    for row in rows:
        if row["forced_model"] is not None:
            method = holdout.CANDIDATE
            cap = CAPS[method]
            forced.append({"seed": row["seed"], "cap": int(cap), "selected_index": row["model_selections"][method]["selected_index"],
                           "actual_original_queue_solved": row["original_queues"][str(holdout.BUDGETS[method])]["outcome"]["solved"],
                           "winning_indices": row["budgets"][cap]["winning_indices"], **row["budgets"][cap]["methods"][method]})
    return {**coverage, "legal_symmetry_classes": sum(len({item["symmetry_class"] for item in row["successors"]}) for row in rows),
            "original_queue_winning_seeds": originals, "forced_model_outcomes": forced,
            "earliest_opening_by_deal": {str(row["seed"]): min(item["minimum_nodes"] for item in row["opening_minima"].values())
                                         for row in rows if row["opening_minima"]}}


def _report(refs, rows):
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.DEALS, "reserved_validation_deals": holdout.RESERVED,
            "cases": rows, "summary": _summary(rows)}


def run(verification, output):
    source, routing, model, readout, branches, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for archived in branches:
        seed = archived["seed"]
        board = FreeCellGame(seed=seed)
        root_queues = _root_runs(board, routing, output, seed)
        successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, output,
                                                            budgets=BUDGETS, share_unchanged=False)}
                      for move, child, identity in scan._coordinates(seed)]
        forced = _counterfactual(board, archived, routing, model, readout, successors, output)
        rows.append(_diagnose(source, archived, root_queues, successors, minima._minima(seed, successors, budgets=BUDGETS), forced, output))
        print(f"scanned all opening coordinates and both original-queue checkpoints on deal {seed}", file=sys.stderr, flush=True)
    return _report(refs, rows)


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical scans of the adjusted holdout branches")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["adjusted_holdout"]["verification"])
    source, routing, model, readout, branches, refs = _inputs(verification, comparison)
    traces, rows = set(), []
    for archived, row in zip(branches, report["cases"], strict=True):
        seed = archived["seed"]
        if row["seed"] != seed or set(row["original_queues"]) != {str(first) for first in FIRST_LIMITS}:
            raise ValueError("the branch seeds or original-queue checkpoints differ")
        board = FreeCellGame(seed=seed)
        for method, first in holdout.BUDGETS.items():
            splits._audit_trial(board, archived["methods"][method], routing, first,
                                **holdout._audit_options(method, archived, model, readout))
        for first in FIRST_LIMITS:
            routes._audit_root(board, seed, row["original_queues"][str(first)], routing, comparison, duplicate, traces, first_nodes=first)
        scan._audit_coordinates(comparison, duplicate, row, traces, budgets=BUDGETS, share_unchanged=False)
        thresholds = minima._minima(seed, row["successors"], budgets=BUDGETS, recorded=row["opening_minima"])
        if archived["methods"][holdout.CANDIDATE]["route"] == CONTINUE and row["forced_model"] is None:
            raise ValueError("the adjusted route is missing its forced model check")
        forced = _counterfactual(board, archived, routing, model, readout, row["successors"], comparison.parent, recorded=row["forced_model"])
        rows.append(_diagnose(source, archived, row["original_queues"], row["successors"], thresholds, forced, comparison.parent))
    if _report(refs, rows) != report or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                            for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independent route, winning thresholds or trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "fixed_budget_outcomes_reproduced": report["summary"]["legal_coordinates"] * len(BUDGETS),
            "archived_trials_reproduced": len(branches) * len(METHODS), "original_queue_trials_reproduced": len(branches) * len(FIRST_LIMITS),
            "forced_model_trials_reproduced": len(report["summary"]["forced_model_outcomes"]),
            "opening_minima_reproduced": sum(len(row["opening_minima"]) for row in rows),
            "byte_identical_files": len(traces) + 1, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified three-arm comparison on 8651–8700")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "successors.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"adjusted holdout opening scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
