"""Compare wider second probes while holding the final continuation cap fixed."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_opening_representative_successors as recent
from benchmarks import compare_opening_class_representatives as representatives
from benchmarks.analyze_opening_first_probe_cli_successors import STAGES, TARGET_NODES, _diagnostics, _summary as _scan_summary
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_first_probe_readout_cli import METHODS, _references
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import opening_probe_candidates
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES
from solver import solve
from trace_io import move_to_dict


BASELINE = "two_at_50"
SCHEDULES = {BASELINE: (ADVANCE, SECOND_PROBE_NODES), "three_at_35": (3, 35), "four_at_30": (4, 30)}
SOURCES = (*representatives.SOURCES, "representative_scan")
SETTINGS = {"candidate_limit": OPENING_CANDIDATE_LIMIT, "first_scores": list(METHODS),
            "readout_sha256": MATCHED_OPENING_READOUT_SHA256, "final_score": "frozen", "branch_nodes": FALLBACK_NODES,
            "first_probe_nodes": FIRST_PROBE_NODES, "continuation_cap": TARGET_NODES, "branch_depth": PROBE_DEPTH,
            "collapse_symmetries": True, "schedules": {name: {"advance": advance, "second_probe_nodes": budget}
                                                         for name, (advance, budget) in SCHEDULES.items()}}


def _inputs(verifications, target):
    older, contexts, refs = representatives._inputs({name: verifications[name] for name in representatives.SOURCES}, target)
    verification = verifications["representative_scan"]
    source, scan, refs["representative_scan"] = _archive(verification, target, summary_key=recent.holdout.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    terminal, _ = read_file_reference(source, scan["inputs"]["replication"]["verification"])
    archived, routing, queues, upstream = recent._inputs(terminal, target)
    seeds = [row["seed"] for _, row in archived]
    if (scan["settings"] != recent.SETTINGS or scan["deals"] != seeds or [row["seed"] for row in scan["cases"]] != seeds
            or scan["reserved_validation_deals"] != recent.RESERVED or scan["source_deals"] != recent.SOURCE_DEALS
            or scan["summary"] != _scan_summary(scan["cases"], recent.METHODS)
            or _references(source, scan["inputs"], target) != upstream
            or receipt["first_missed_stage"] != scan["summary"]["first_missed_stage"]
            or receipt["selected_terminal_outcomes_checked"] != len(seeds) * len(recent.METHODS)
            or receipt["fixed_budget_outcomes_reproduced"] != scan["summary"]["legal_coordinates"]
            or receipt["selected_queues_reproduced"] != queues or receipt["reservation_disjointness_verified"] is not True
            or any(getattr(contexts[0], field).resolve() != getattr(routing, field).resolve()
                   for field in ("action_checkpoint", "value_checkpoint"))):
        raise ValueError("expected the verified representative scan with the same frozen checkpoints")
    cases = [(path, row, row["live_diagnostics"]) for path, row in older]
    for row, (_, terminal_row) in zip(scan["cases"], archived, strict=True):
        production = terminal_row["diagnostics"]
        live = {"shortlist": production["current"], "methods": {name: production["trials"][name] for name in METHODS}}
        cases.append((source, row, live))
    deals = [row["seed"] for _, row, _ in cases]
    caps = {budget + FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT * FIRST_PROBE_NODES + advance * (budget - FIRST_PROBE_NODES))
            for advance, budget in SCHEDULES.values()}
    if len(deals) != 36 or deals != sorted(set(deals)) or set(deals).intersection(recent.RESERVED) or caps != {TARGET_NODES}:
        raise ValueError("the three source cohorts, held-out reservation or shared cap changed")
    return cases, contexts, refs


def _shortlist(case, live, models):
    board = FreeCellGame(seed=case["seed"])
    choices = opening_probe_candidates(board, *models)
    if (len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(choices)
            or [choice.index for choice in choices] != live["shortlist"]):
        raise ValueError("the eight production coordinates changed")
    for choice in choices:
        coordinate = case["scan"]["successors"][choice.index - 1]
        if (coordinate["move"], coordinate["symmetry_class"]) != (move_to_dict(choice.move), choice.symmetry_class):
            raise ValueError("the candidate does not match its measured coordinate and symmetry class")
    return choices


def _coverage(source, case, indices, trial, target):
    scan = case["scan"]
    chosen = trial["selected_index"]
    advanced = [probe["opening_index"] for probe in trial["second_attempts"]]
    covered = _diagnostics(scan, indices, advanced, chosen)
    result = {"promoted_indices": advanced, "promoted_winning_indices": covered["coverage"]["promoted_winning_indices"],
              "first_missed_stage": covered["first_missed_stage"],
              "total_expanded_nodes": case["first_stage_expanded_nodes"] + trial["branch_expanded_nodes"]}
    if (trial["outcome"] or {}).get("solved"):
        trace = scan["successors"][chosen - 1]["outcome"]["trace"]
        result["fixed_budget_trace"] = _reference(*read_file_reference(source, trace), target)
    return result


def _audit_trial(source, case, live, method, schedule, trial, target):
    indices = live["shortlist"]
    chosen = trial["selected_index"]
    fixed = None if chosen is None else case["scan"]["successors"][chosen - 1]["outcome"]
    count, budget = SCHEDULES[schedule]
    representatives._verify_arm(trial, indices, fixed, continuation_cap=TARGET_NODES, second_probe_nodes=budget, advance=count)
    archived = live["methods"][method]
    if trial["first_attempts"] != archived["first_attempts"]:
        raise ValueError("changing the second probe changed the first scores, pauses or counts")
    if schedule == BASELINE and ({key: trial[key] for key in archived} != archived or
            trial["branch_expanded_nodes"] != case["methods"][method]["branch_expanded_nodes"]):
        raise ValueError("the original schedule differs from the archived two-finalist search")
    return _coverage(source, case, indices, trial, target)


def _measure(source, case, live, models, scores, target):
    choices = _shortlist(case, live, models)
    children = {choice.index - 1: choice.board for choice in choices}
    indices = live["shortlist"]
    methods = {}
    for method, score in scores.items():
        methods[method] = {}
        for name, (advance, budget) in SCHEDULES.items():
            trial = representatives._arm(children, indices, score, case["scan"], second_probe_nodes=budget, advance=advance)
            methods[method][name] = {**trial, **_audit_trial(source, case, live, method, name, trial, target)}
    winners = set(case["scan"]["solving_indices"])
    return {"seed": case["seed"], "first_stage_expanded_nodes": case["first_stage_expanded_nodes"], "shortlist": indices,
            "shortlist_winning_indices": [index for index in indices if index in winners], "methods": methods}


def _summary(rows):
    methods, pairs = {}, {}
    for method in METHODS:
        arms = methods[method] = {}
        differences = pairs[method] = {}
        for name in SCHEDULES:
            trials = [(row["seed"], row["methods"][method][name]) for row in rows]
            arms[name] = {"winning_seeds": [seed for seed, trial in trials if (trial["outcome"] or {}).get("solved")],
                          "promoted_covered_seeds": [seed for seed, trial in trials if trial["promoted_winning_indices"]],
                          "total_expanded_nodes": sum(trial["total_expanded_nodes"] for _, trial in trials),
                          "first_missed_stage": {stage: [seed for seed, trial in trials if trial["first_missed_stage"] == stage]
                                                 for stage in STAGES},
                          "phases": dict(Counter(trial["phase"] for _, trial in trials))}
            if name != BASELINE:
                control, changed = arms[BASELINE], arms[name]
                differences[name] = {"added_wins": sorted(set(changed["winning_seeds"]) - set(control["winning_seeds"])),
                                     "lost_wins": sorted(set(control["winning_seeds"]) - set(changed["winning_seeds"])),
                                     "expanded_nodes_delta": changed["total_expanded_nodes"] - control["total_expanded_nodes"]}
    return {"model_branches": len(rows), "shortlist_covered_seeds": [row["seed"] for row in rows if row["shortlist_winning_indices"]],
            "methods": methods, "paired_vs_two_at_50": pairs}


def run(verifications, output):
    target = output / "comparison.json"
    cases, routing, refs = _inputs(verifications, target)
    models = routing[0]._opening_models()
    scoring = representatives._scores(models, routing[1])
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case, live in cases:
        try:
            rows.append(_measure(source, case, live, models, scoring, target))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"compared equal-cap promotion schedules on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": recent.RESERVED, "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical promotion comparisons")
    report = json.loads(raw)
    verifications = {name: read_file_reference(comparison, report["inputs"][name]["verification"])[0] for name in SOURCES}
    cases, routing, refs = _inputs(verifications, comparison)
    seeds = [case["seed"] for _, case, _ in cases]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != seeds
            or report["reserved_validation_deals"] != recent.RESERVED or [row["seed"] for row in report["cases"]] != seeds):
        raise ValueError("the source evidence, budget schedules or evaluation seeds changed")
    models = routing[0]._opening_models()
    traces, queues, arm_count = set(), 0, 0
    for (source, case, live), row in zip(cases, report["cases"], strict=True):
        choices = _shortlist(case, live, models)
        successors = case["scan"]["successors"]
        indices = [choice.index for choice in choices]
        wins = [index for index in indices if successors[index - 1]["outcome"]["solved"]]
        if (row["shortlist"] != indices or row["shortlist_winning_indices"] != wins or row["methods"].keys() != set(METHODS)
                or row["first_stage_expanded_nodes"] != case["first_stage_expanded_nodes"]):
            raise ValueError("the reported candidate coordinates, labels or first-stage effort changed")
        children = {choice.index: choice for choice in choices}
        checked = set()
        for method, arms in row["methods"].items():
            if arms.keys() != SCHEDULES.keys():
                raise ValueError("a first scorer omitted a promotion schedule")
            for name, trial in arms.items():
                expected = _audit_trial(source, case, live, method, name, trial, comparison)
                if (any(trial[key] != value for key, value in expected.items()) or
                        ("fixed_budget_trace" in trial) != ("fixed_budget_trace" in expected)):
                    raise ValueError("the promotion coverage, costs or trace link disagree with the source searches")
                arm_count += 1
                chosen, limit = trial["selected_index"], trial["selected_limit"]
                if chosen is None:
                    continue
                entry = successors[chosen - 1]
                outcome = entry["outcome"]
                key = chosen, limit
                if key not in checked:
                    actual = solve(children[chosen].board, limit, PROBE_DEPTH, collapse_symmetries=True)
                    _check_result(actual, outcome)
                    checked.add(key)
                if "fixed_budget_trace" not in trial:
                    continue
                trace, payload = read_file_reference(comparison, trial["fixed_budget_trace"])
                if trace.resolve() not in traces:
                    if json.loads(payload)["moves"] != [entry["move"], *outcome["moves"]]:
                        raise ValueError("the fixed-budget trace has different moves")
                    _replay_winner(trace, row["seed"], TARGET_NODES, 1,
                                   {**outcome, "opening": entry["move"], "path_length": len(outcome["moves"]) + 1})
                    traces.add(trace.resolve())
        queues += len(checked)
    summary = _summary(report["cases"])
    if (summary != report["summary"] or arm_count != len(seeds) * len(METHODS) * len(SCHEDULES)):
        raise ValueError("the independent paired summary or configuration count differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "schedule_arms_checked": arm_count, "terminal_baselines_checked": len(seeds) * len(METHODS),
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, nargs=3, metavar=("OPENING_SCAN", "FINALIST_SCAN", "REPRESENTATIVE_SCAN"))
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(dict(zip(SOURCES, args.verification, strict=True)), args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"equal-cap promotion comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
