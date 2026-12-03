"""Compare equal-cap promotion schedules on the 7901–8050 model branches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_finalist_frontier_successors as earlier
from benchmarks import analyze_paired_promotion_successors as recent
from benchmarks import compare_equal_cap_opening_promotions as schedules
from benchmarks import compare_opening_class_representatives as representatives
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import solve


SOURCE_DEALS = earlier.SOURCE_DEALS + recent.holdout.DEALS
RESERVED = recent.holdout.RESERVED
SETTINGS = {key: value for key, value in schedules.SETTINGS.items() if key not in ("first_scores", "readout_sha256")}
SETTINGS["first_score"] = FROZEN


def _recent_source(verification, target):
    path, report, refs = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    holdout_proof, _ = read_file_reference(path, report["inputs"]["holdout"]["verification"])
    terminal, archived, routing, queues, upstream = recent._inputs(holdout_proof, path)
    rows = report["cases"]
    summary = recent._summary(rows)
    if (report["settings"] != recent.SETTINGS or report["inputs"] != upstream or report["source_deals"] != recent.holdout.DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != summary
            or [row["seed"] for row in rows] != [row["seed"] for row in archived]
            or receipt["fixed_budget_outcomes_reproduced"] != summary["legal_coordinates"] * len(recent.BUDGETS)
            or receipt["staged_terminal_outcomes_checked"] != len(rows) * len(recent.holdout.METHODS)
            or receipt["selected_queues_reproduced"] != queues or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the verified two-budget scan and its terminal trials")
    cases = []
    for row, terminal_row in zip(rows, archived, strict=True):
        successors = row["successors"]
        if row != recent._diagnose(terminal, terminal_row, successors, path.parent):
            raise ValueError("the scan does not match its archived terminal decisions")
        low, high = (row["budgets"][cap] for cap in recent.BUDGETS)
        scan = {"solving_indices": low["winning_indices"],
                "successors": [{**branch, "outcome": branch["outcomes"][recent.LOW]} for branch in successors]}
        if scan["solving_indices"] != [branch["index"] for branch in scan["successors"] if branch["outcome"]["solved"]]:
            raise ValueError("the fixed-cap winning labels disagree with the successor results")
        case = {**row, "scan": scan, "higher_budget_only_shortlist": [
            index for index in high["shortlist_winning_indices"] if index not in low["shortlist_winning_indices"]]}
        cases.append((path, case, terminal_row["model_diagnostics"]))
    return cases, routing, refs


def _inputs(first_proof, second_proof, target):
    first, rows, archived, routing, refs = earlier.load_verified_scan(first_proof, target)
    cases = [(first, row, terminal["model_diagnostics"]) for row, (_, terminal) in zip(rows, archived, strict=True)]
    newer, second_routing, second_refs = _recent_source(second_proof, target)
    if any(not same_file_path(getattr(routing, field), getattr(second_routing, field))
           for field in ("action_checkpoint", "value_checkpoint")):
        raise ValueError("the two scans used different frozen opening checkpoints")
    cases += newer
    seeds = [case["seed"] for _, case, _ in cases]
    caps = {budget + FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT * FIRST_PROBE_NODES + advance * (budget - FIRST_PROBE_NODES))
            for advance, budget in schedules.SCHEDULES.values()}
    if (len(rows), len(newer)) != (16, 9) or seeds != sorted(set(seeds)) or set(seeds).intersection(RESERVED) or caps != {schedules.TARGET_NODES}:
        raise ValueError("the historical cases, reserved deals or equal terminal budget differ")
    return cases, routing, {"frontier_scan": refs, "paired_promotion_scan": second_refs}


def _measure(source, case, live, models, target):
    choices = schedules._shortlist(case, live, models)
    indices = live["shortlist"]
    children = {choice.index - 1: choice.board for choice in choices}
    value, _, torch = models

    def score(_stage, nodes):
        return score_pending_openings(nodes, value, torch)

    arms = {}
    for name, (advance, budget) in schedules.SCHEDULES.items():
        trial = representatives._arm(children, indices, score, case["scan"], second_probe_nodes=budget, advance=advance)
        result = schedules._audit_trial(source, case, live, FROZEN, name, trial, target)
        arms[name] = {**trial, **result, "scored_boards": {
            "promotion": sum(probe["score"] is not None for probe in trial["first_attempts"]),
            "selection": sum(probe["score"] is not None for probe in trial["second_attempts"]),
        }}
    winners = set(case["scan"]["solving_indices"])
    ranks = representatives._rank_pending(arms[schedules.BASELINE]["first_attempts"], {i: rank for rank, i in enumerate(indices)})
    return {"seed": case["seed"], "shortlist": indices, "first_stage_expanded_nodes": case["first_stage_expanded_nodes"],
            "shortlist_winning_indices": [index for index in indices if index in winners],
            "winning_first_probe_ranks": {str(p["opening_index"]): rank for rank, p in enumerate(ranks, 1) if p["opening_index"] in winners},
            "higher_budget_only_shortlist": case.get("higher_budget_only_shortlist"), "schedules": arms}


def _summary(rows):
    arms, paired = {}, {}
    for name in schedules.SCHEDULES:
        trials = [(row["seed"], row["schedules"][name]) for row in rows]
        wins = [seed for seed, arm in trials if (arm["outcome"] or {}).get("solved")]
        arms[name] = {
            "winning_seeds": wins, "promoted_covered_seeds": [seed for seed, trial in trials if trial["promoted_winning_indices"]],
            "total_expanded_nodes": sum(trial["total_expanded_nodes"] for _, trial in trials),
            "branch_expanded_nodes": sum(trial["branch_expanded_nodes"] for _, trial in trials),
            "scored_boards": {stage: sum(trial["scored_boards"][stage] for _, trial in trials) for stage in ("promotion", "selection")},
        }
        control = arms[schedules.BASELINE]
        if name != schedules.BASELINE:
            baseline_wins = set(control["winning_seeds"])
            paired[name] = {"added_wins": sorted(set(wins) - baseline_wins), "lost_wins": sorted(baseline_wins - set(wins)),
                            "expanded_nodes_delta": arms[name]["total_expanded_nodes"] - control["total_expanded_nodes"]}
    return {"model_branches": len(rows), "shortlist_covered_seeds": [row["seed"] for row in rows if row["shortlist_winning_indices"]],
            "schedules": arms, "paired_vs_two_at_50": paired}


def run(first, second, target):
    cases, routing, refs = _inputs(first, second, target)
    models = routing._opening_models()
    rows = [_measure(source, case, live, models, target) for source, case, live in cases]
    return {"inputs": refs, "settings": SETTINGS, "source_deals": SOURCE_DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def _audit_selected_queues(comparison, case, choices, trials, traces):
    children = {choice.index: choice.board for choice in choices}
    checked = set()
    for trial in trials:
        index, limit = trial["selected_index"], trial["selected_limit"]
        if index is None:
            continue
        successor = case["scan"]["successors"][index - 1]
        outcome = successor["outcome"]
        key = index, limit
        if key not in checked:
            _check_result(solve(children[index], limit, PROBE_DEPTH, collapse_symmetries=True), outcome)
            checked.add(key)
        if outcome["solved"]:
            trace, payload = read_file_reference(comparison, trial["fixed_budget_trace"])
            if trace.resolve() not in traces:
                if json.loads(payload)["moves"] != [successor["move"], *outcome["moves"]]:
                    raise ValueError("the linked winning trace has different moves")
                _replay_winner(trace, case["seed"], schedules.TARGET_NODES, 1,
                               {**outcome, "opening": successor["move"], "path_length": len(outcome["moves"]) + 1})
                traces.add(trace.resolve())
    return len(checked)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical promotion schedule comparisons")
    report = json.loads(raw)
    first, second = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                     for key in ("frontier_scan", "paired_promotion_scan"))
    cases, routing, refs = _inputs(first, second, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != SOURCE_DEALS
            or report["reserved_validation_deals"] != RESERVED):
        raise ValueError("promotion budgets, reserved seeds or archive references changed")
    models = routing._opening_models()
    traces, queues = set(), 0
    for (source, case, live), row in zip(cases, report["cases"], strict=True):
        if row != _measure(source, case, live, models, comparison):
            raise ValueError("the live scores, promotion and terminal outcomes did not reproduce")
        choices = schedules._shortlist(case, live, models)
        queues += _audit_selected_queues(comparison, case, choices, row["schedules"].values(), traces)
    if report["summary"] != _summary(report["cases"]):
        raise ValueError("the paired win lists or search effort did not reproduce")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "schedule_arms_checked": len(cases) * len(schedules.SCHEDULES), "terminal_baselines_checked": len(cases),
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, nargs=2, metavar=("FRONTIER_SCAN", "PAIRED_PROMOTION_SCAN"))
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            if args.output_dir.exists():
                raise FileExistsError(args.output_dir)
            result = run(*args.verification, target)
            args.output_dir.mkdir(parents=True, exist_ok=False)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"recent equal-cap promotion comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
