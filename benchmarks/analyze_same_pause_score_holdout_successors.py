"""Audit all eight candidates and both live continuation caps on the fresh 50 deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_single_score_holdout_successors as shortlist
from benchmarks import compare_same_pause_score_holdout as holdout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_later_finalist_replication import _verified_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame


CAPS = {method: str(cap) for method, cap in holdout.SETTINGS["terminal_caps"].items()}
BUDGETS = tuple(sorted(set(CAPS.values()), key=int))
LOW, HIGH = BUDGETS
SETTINGS = {
    **shortlist.SETTINGS, "budgets": list(map(int, BUDGETS)), "methods": list(CAPS),
    "actual_live_caps": CAPS, "higher_cap_scope": "released_short_probe_continuation_cap",
    "trace_scope": "each_winning_coordinate_and_cap",
}
SETTINGS.pop("live_cap")
SETTINGS.pop("upper_cap_scope")


def _inputs(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    lock, _ = read_file_reference(source, report["inputs"]["history_selected_comparison"]["verification"])
    routing, model, readout, count, partitions, refs = holdout._inputs(lock, source)
    receipt = json.loads(proof.read_bytes())
    rows = report["cases"]
    model_cases = [row for row in rows if row["methods"][holdout.CONTROL]["route"] == holdout.first.routes.MODEL]
    traces = _verified_traces(source, rows)
    if (report != holdout._report(refs, count, partitions, rows)
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["independent_configurations_reproduced"] != len(rows) * len(CAPS)
            or receipt["model_branches_reprobed"] != len(model_cases) * len(CAPS)
            or receipt["winning_traces_exact_replayed"] != traces or receipt["byte_identical_files"] != traces + 1):
        raise ValueError("expected both verified schedules for the independent cohort")
    return source, (routing, model, readout), model_cases, {"independent_holdout": evidence}


def _rank_evidence(row, finalists):
    baseline = row["diagnostics"][holdout.CONTROL]
    earlier = row["diagnostics"][holdout.CANDIDATE]
    later = {item["opening_index"]: item["frozen"] for item in baseline["observations"]["120"]}
    scores = {str(index): {**earlier[str(index)], "frozen_120": later[index]} for index in finalists}
    return {"scores": scores,
            "baseline_order": baseline["rankings"]["joint"],
            "candidate_order": sorted(finalists, key=lambda index: -scores[str(index)][holdout.CANDIDATE])}


def _diagnose(source, target, row, successors, minimum_caps):
    baseline = row["methods"][holdout.CONTROL]["probes"]
    shortlist_indices = baseline["shortlist"]
    if [coord["index"] for coord in successors] != sorted(shortlist_indices):
        raise ValueError("the scan differs from the archived shortlist")
    finalists = [probe["opening_index"] for probe in baseline["second_attempts"]]
    fixed = {coord["index"]: coord for coord in successors}
    selected = {method: shortlist._match_selection(source, target, arm, fixed[arm["probes"]["selected_index"]], cap=CAPS[method])
                for method, arm in row["methods"].items()}
    wins = {cap: [index for index in shortlist_indices if fixed[index]["outcomes"][cap]["solved"]] for cap in BUDGETS}
    promoted_wins = {cap: [index for index in finalists if index in wins[cap]] for cap in BUDGETS}
    hit = {method: {cap: selected[method]["selected_index"] in wins[cap] for cap in BUDGETS} for method in CAPS}
    return {"seed": row["seed"], "shortlist": shortlist_indices, "finalists": finalists, "selected": selected,
            "wins_by_cap": wins, "finalist_wins_by_cap": promoted_wins, "selected_wins_by_cap": hit,
            "minimum_caps": minimum_caps, "terminal_scores": _rank_evidence(row, finalists), "successors": successors}


def _summary(rows):
    return {
        "model_deals": len(rows), "shortlist_coordinates": sum(len(row["shortlist"]) for row in rows),
        "winnable_by_cap": {cap: [row["seed"] for row in rows if row["wins_by_cap"][cap]] for cap in BUDGETS},
        "finalists_winnable_by_cap": {cap: [row["seed"] for row in rows if row["finalist_wins_by_cap"][cap]] for cap in BUDGETS},
        "missed_at_promotion": {cap: [row["seed"] for row in rows if row["wins_by_cap"][cap] and not row["finalist_wins_by_cap"][cap]]
                                for cap in BUDGETS},
        "missed_at_terminal": {method: [row["seed"] for row in rows if row["finalist_wins_by_cap"][cap] and not row["selected"][method]["solved"]]
                               for method, cap in CAPS.items()},
        "winnable_only_at_higher_cap": [row["seed"] for row in rows if row["wins_by_cap"][HIGH] and not row["wins_by_cap"][LOW]],
        "no_win_in_scanned_candidates": [row["seed"] for row in rows if not row["wins_by_cap"][HIGH]],
    }


def _build(proof, target, *, recorded=None, duplicate=None):
    source, (routing, model, readout), cases, refs = _inputs(proof, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    rows, traces = [], set()
    old = [None] * len(cases) if recorded is None else recorded["cases"]
    for row, saved in zip(cases, old, strict=True):
        seed = row["seed"]
        if saved is not None:
            if saved["seed"] != seed:
                raise ValueError("the archived model-branch inventory changed")
            board = FreeCellGame(seed=seed)
            for method in CAPS:
                holdout.first.splits._audit_trial(board, row["methods"][method], routing, holdout.FIRST_STAGE_NODES,
                                                  **holdout._audit_options(method, row, model, readout))
        indices = row["methods"][holdout.CONTROL]["probes"]["shortlist"]
        successors = shortlist._scan(seed, indices, target, recorded=saved, duplicate=duplicate, traces=traces,
                                     budgets=BUDGETS, share_unchanged=False)
        minima = shortlist._minimum_caps(seed, successors, recorded=None if saved is None else saved["minimum_caps"], budgets=BUDGETS)
        rows.append(_diagnose(source, target, row, successors, minima))
        if len(rows) % 5 == 0 or len(rows) == len(cases):
            print(f"checked both live caps on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "source_deals": holdout.DEALS, "reserved_validation_deals": holdout.RESERVED,
            "cases": rows, "summary": _summary(rows)}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical independent holdout cap audits")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["independent_holdout"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the outcome, budget minima, stage coverage or traces differ from the independent replay")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "byte_identical_reproduction": True,
            "holdout_model_trials_reproduced": len(report["cases"]) * len(CAPS),
            "fixed_budget_outcomes_reproduced": report["summary"]["shortlist_coordinates"] * len(BUDGETS),
            "minimum_caps_verified": sum(len(row["minimum_caps"]) for row in report["cases"]),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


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
        print(f"same-pause holdout successor audit failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
