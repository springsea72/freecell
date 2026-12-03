"""Audit every legal opening of the 8801–8900 deals where both routes failed."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import analyze_single_score_holdout_successors as shortlist_audit
from benchmarks import compare_single_score_holdout_routes as paired
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES


BUDGETS = shortlist_audit.BUDGETS
CAP, FULL = BUDGETS
METHODS = (paired.routes.MODEL,)
SETTINGS = {
    **scan.SETTINGS, "scope": "both_routes_failed", "budgets": list(map(int, BUDGETS)),
    "methods": list(METHODS), "first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": paired.splits.TOTAL_NODES,
    "additional_budget_scope": "single_queue_without_competing_probes",
}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    cap_source, cap_report, _ = _linked_archive(source, report["inputs"]["verified_shortlist_audit"], target,
                                               summary_key="summary_independently_recounted")
    cap_proof, _ = read_file_reference(source, report["inputs"]["verified_shortlist_audit"]["verification"])
    runtime, cases, labels, refs = paired._inputs(cap_proof, source)
    receipt = json.loads(verification.read_bytes())
    rows, first_wins = report["cases"], report["first_stage_winning_seeds"]
    paused = [case for case in cases if case[2]["first_stage"]["first_stage_reason"] == "max_nodes_exceeded"]
    summary = paired._summary(rows, first_wins)
    summary["cohorts"] = {f"{batch[0]}_{batch[-1]}": paired._summary([row for row in rows if row["seed"] in batch],
                                                                  [seed for seed in first_wins if seed in batch])
                          for batch in (paired.joint.DEALS, paired.pooled.DEALS)}
    if (report["inputs"] != refs or report["settings"] != paired.SETTINGS or report["summary"] != summary
            or report["source_deals"] != paired.pooled.POOLED or report["reserved_validation_deals"] != paired.pooled.RESERVED
            or first_wins != [seed for _, seed, trial, _ in cases if trial["route"] == "first_stage" and trial["outcome"]["solved"]]
            or receipt["first_stages_reproduced"] != len(cases) or receipt["actual_window_routes_matched"] != len(rows)
            or receipt["route_trials_reproduced"] != len(rows) * len(paired.routes.ROUTES)
            or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected verified results from both routes for every observed first-stage pause")
    for row, (_, seed, trial, diagnostics) in zip(rows, paused, strict=True):
        paired.routes._check_trials(row["routes"], trial)
        if row["seed"] != seed or row["selected_route"] != trial["route"] or (
            trial["route"] == paired.routes.MODEL and row["model_diagnostics"] != diagnostics
        ):
            raise ValueError("the archived pause or selected model route differs")
    failures = [row for row in rows if row["seed"] in summary["neither_solved"]]
    if len(failures) != 25:
        raise ValueError("expected all 25 deals with neither route solved")
    known = {row["seed"]: row for row in cap_report["cases"]}
    if set(known) != labels.keys():
        raise ValueError("the independently verified shortlist inventories differ")
    return source, runtime, failures, cap_source, known, {"dual_route_comparison": evidence}


def _representatives(successors, shortlist, budget):
    winners = set(budget["winning_indices"])
    by_class = {entry["symmetry_class"]: [] for entry in successors}
    for entry in successors:
        if entry["index"] in winners:
            by_class[entry["symmetry_class"]].append(entry["index"])
    retained = {successors[index - 1]["symmetry_class"]: index for index in shortlist}
    if len(retained) != len(shortlist):
        raise ValueError("the eight shortlist coordinates do not represent distinct classes")
    return {
        "winning_coordinates_in_omitted_classes": sorted(index for key in by_class.keys() - retained.keys() for index in by_class[key]),
        "losing_representatives_with_winning_alternatives": [
            {"class": key, "representative": index, "winning_alternatives": by_class[key]}
            for key, index in retained.items() if index not in winners and by_class[key]
        ],
    }


def _check_previous(previous_source, previous, output, successors, shortlist):
    if previous["shortlist"] != shortlist:
        raise ValueError("the full scan changed the original eight shortlist coordinates")
    for original in previous["successors"]:
        measured = successors[original["index"] - 1]
        if {key: value for key, value in measured.items() if key != "outcomes"} != {
            key: value for key, value in original.items() if key != "outcomes"
        }:
            raise ValueError("the previously verified coordinates or symmetry classes differ")
        for cap in BUDGETS:
            before, after = (item["outcomes"][cap] for item in (original, measured))
            if before != after:
                raise ValueError("a previously verified shortlist outcome or trace fingerprint changed")
            if before["solved"] and read_file_reference(previous_source, before["trace"])[1] != read_file_reference(output, after["trace"])[1]:
                raise ValueError("a reproduced shortlist trace differs byte for byte")


def _diagnose(source, target, archive, successors, previous_source, previous):
    trial = archive["routes"][paired.routes.MODEL]
    outcome, probes = trial["outcome"], trial["probes"]
    if ((outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
         outcome["opening_nodes_allocated"], outcome["search_start_step"]) != ("continuation", int(CAP), int(CAP), FALLBACK_NODES, 1)
            or any(arm["outcome"]["solved"] for arm in archive["routes"].values())):
        raise ValueError("expected two failed routes and the released terminal cap")
    shortlist = probes["shortlist"]
    methods = {paired.routes.MODEL: scan._selected_trial(source, target.parent, outcome, trial["first_stage_expanded_nodes"],
                                                       probes, successors, cap=CAP)}
    if previous is not None:
        _check_previous(previous_source, previous, target, successors, shortlist)
    budgets = {}
    for cap in BUDGETS:
        budget = scan._budget_summary(successors, shortlist, methods, cap)
        budgets[cap] = {**budget, **_representatives(successors, shortlist, budget)}
    return {"seed": archive["seed"], "selected_route": archive["selected_route"],
            "peak_age": archive["expanded_since_first_peak"], "shortlist": shortlist, "methods": methods,
            "successors": successors, "budgets": budgets}


def _build(proof, target, *, recorded=None, duplicate=None):
    source, (routing, model, readout), failures, previous_source, known, refs = _inputs(proof, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    saved = [None] * len(failures) if recorded is None else recorded["cases"]
    rows, traces = [], set()
    for archive, row in zip(failures, saved, strict=True):
        seed = archive["seed"]
        if row is None:
            successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], opening, child, target.parent, budgets=BUDGETS)}
                          for opening, child, identity in scan._coordinates(seed)]
        else:
            if row["seed"] != seed:
                raise ValueError("the reproduced failed-deal inventory differs")
            trial = archive["routes"][paired.routes.MODEL]
            trial_row = {"seed": seed, "methods": {paired.joint.CONTROL: trial},
                         "diagnostics": {paired.joint.CONTROL: archive["model_diagnostics"]}}
            paired.splits._audit_trial(FreeCellGame(seed=seed), trial, routing, FIRST_STAGE_NODES,
                                       should_continue=paired.routes.DECISIONS[paired.routes.MODEL],
                                       **paired.joint._audit_options(paired.joint.CONTROL, trial_row, model, readout))
            scan._audit_coordinates(target, duplicate, row, traces, budgets=BUDGETS)
            successors = row["successors"]
        rows.append(_diagnose(source, target, archive, successors, previous_source, known.get(seed)))
        if len(rows) % 5 == 0 or len(rows) == len(failures):
            print(f"checked both caps on every opening of {len(rows)}/{len(failures)} deals", file=sys.stderr, flush=True)
    summary = scan._summary(rows, methods=METHODS, scan_budgets=BUDGETS)
    summary["legal_symmetry_classes"] = sum(len({branch["symmetry_class"] for branch in row["successors"]}) for row in rows)
    summary["previous_shortlist_coordinates_matched"] = sum(len(row["shortlist"]) for row in rows if row["seed"] in known)
    for cap in BUDGETS:
        summary["budgets"][cap].update({
            "mixed_symmetry_seeds": [row["seed"] for row in rows if row["budgets"][cap]["mixed_classes"]],
            "omitted_winning_class_seeds": [row["seed"] for row in rows if row["budgets"][cap]["winning_coordinates_in_omitted_classes"]],
            "representative_substitution_seeds": [
                row["seed"] for row in rows if row["budgets"][cap]["losing_representatives_with_winning_alternatives"]
            ],
        })
    return {"inputs": refs, "settings": SETTINGS, "source_deals": [row["seed"] for row in rows],
            "reserved_validation_deals": paired.pooled.RESERVED, "cases": rows, "summary": summary}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical all-opening scans")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["dual_route_comparison"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently reproduced outcomes, stage coverage or traces differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "fixed_budget_outcomes_reproduced": report["summary"]["legal_coordinates"] * len(BUDGETS),
            "model_branch_trials_reproduced": len(report["cases"]), "byte_identical_files": len(traces) + 1,
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path)
    task.add_argument("--compare-to", type=Path)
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
        print(f"two-budget failed-opening scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
