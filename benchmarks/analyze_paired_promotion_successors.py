"""Scan every opening of the 8001–8050 model branches at two cumulative budgets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paired_promotion_holdout as holdout
from benchmarks.analyze_finalist_frontier_successors import STAGES
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_opening_first_probe_cli_successors import _branch_expansions
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_first_probe_frontier import _result as _search_result
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, solve, solve_with_continuation
from trace_io import move_to_dict


LOW, HIGH = str(holdout.CAP), str(FALLBACK_NODES)
BUDGETS = (LOW, HIGH)
SETTINGS = {
    "budgets": list(map(int, BUDGETS)), "depth": PROBE_DEPTH, "search_priority": DEFAULT_SEARCH_PRIORITY,
    "collapse_symmetries": True, "higher_budget": "resume_lower_queue_if_paused", "coordinate_scope": "all_legal_openings",
    "methods": list(holdout.METHODS), "missed_stages": list(STAGES),
}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    history, _ = read_file_reference(source, report["inputs"]["historical_comparison"]["verification"])
    routing, _, count, splits, refs = holdout._inputs(history, source)
    cases = report["cases"]
    branches = [row for row in cases if row["route"] == "model_branch"]
    summary = holdout._summary(cases, candidate=holdout.PRIORITY, second_method=holdout.PAIRED)
    if (report["settings"] != holdout.SETTINGS or report["inputs"] != refs or report["historical_deals_isolated"] != count
            or report["splits"] != splits or report["deals"] != holdout.DEALS or report["reserved_validation_deals"] != holdout.RESERVED
            or [row["seed"] for row in cases] != holdout.DEALS or report["summary"] != summary
            or report["coverage"] != holdout._coverage(cases) or report["qualified_for_followup"] != holdout._decision(summary)
            or receipt["qualified_for_followup"] != report["qualified_for_followup"] or receipt["reservation_disjointness_verified"] is not True
            or receipt["cli_controls_recorded"] != len(cases) or receipt["candidate_trials_recorded"] != len(cases) * (len(holdout.METHODS) - 1)
            or receipt["fixed_shortlist_searches_reproduced"] != len(branches) * OPENING_CANDIDATE_LIMIT):
        raise ValueError("expected the verified paired-promotion holdout and its frozen routing")
    for row in branches:
        for outcome in row["methods"].values():
            if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                    outcome["opening_nodes_allocated"], outcome["search_start_step"]) != (
                        "continuation", int(LOW), int(LOW), int(HIGH), 1):
                raise ValueError("a model branch did not use the common terminal continuation budget")
    return source, branches, routing, receipt["selected_queues_reproduced"], {
        "holdout": evidence, "holdout_inputs": _references(source, refs, target),
    }


def _move_trace(seed, index, budget):
    return Path("traces") / f"seed_{seed:06d}" / f"move_{index:03d}_nodes_{budget}.json"


def _measure(seed, index, opening, child, output, *, budgets=BUDGETS, share_unchanged=True):
    lower_cap, *higher_caps = budgets
    low, queue = solve_with_continuation(child, int(lower_cap), PROBE_DEPTH, collapse_symmetries=True)
    if (queue is not None) != (low.reason == "max_nodes_exceeded"):
        raise ValueError("the lower-budget result did not match its resumable queue")
    lower = _result(low, output / _move_trace(seed, index, lower_cap), output, seed, int(lower_cap), PROBE_DEPTH, prefix=(opening,))
    outcomes = {lower_cap: lower}
    prior, recorded = low, lower
    for cap in higher_caps:
        current = queue.resume(int(cap)) if prior.reason == "max_nodes_exceeded" else prior
        if not share_unchanged or current != prior:
            recorded = _result(current, output / _move_trace(seed, index, cap), output, seed, int(cap), PROBE_DEPTH, prefix=(opening,))
        outcomes[cap] = recorded
        prior = current
    return outcomes


def _coordinates(seed):
    board = FreeCellGame(seed=seed)
    classes = {}
    for index, opening in enumerate(board.generate_legal_moves(), 1):
        child = board.clone()
        if not child.apply_move(opening):
            raise ValueError("a generated opening is illegal")
        class_id = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        yield opening, child, {"index": index, "move": move_to_dict(opening), "symmetry_class": class_id}


def _budget_summary(successors, shortlist, methods, cap):
    by_class = defaultdict(set)
    for branch in successors:
        by_class[branch["symmetry_class"]].add(branch["outcomes"][cap]["solved"])
    winners = {row["index"] for row in successors if row["outcomes"][cap]["solved"]}
    winning_classes = {key for key, outcomes in by_class.items() if True in outcomes}
    shortlisted_classes = {successors[index - 1]["symmetry_class"] for index in shortlist}
    shortlist_wins = [index for index in shortlist if index in winners]
    shortlist_classes = sorted(winning_classes & shortlisted_classes)
    checks = (bool(winners), bool(shortlist_classes), bool(shortlist_wins))
    selectors = {}
    for method, trial in methods.items():
        promoted_wins = [index for index in trial["promoted_indices"] if index in winners]
        selected_wins = trial["selected_index"] in winners
        eligible = (*checks, bool(promoted_wins), selected_wins)
        cause = next((stage for stage, passed in zip(STAGES[1:], eligible, strict=True) if not passed), "solved")
        selectors[method] = {"promoted_winning_indices": promoted_wins, "selected_coordinate_wins": selected_wins,
                             "first_missed_stage": cause}
    return {"winning_indices": sorted(winners), "winning_classes": sorted(winning_classes),
            "mixed_classes": [key for key, outcomes in by_class.items() if len(outcomes) > 1],
            "shortlist_winning_indices": shortlist_wins, "shortlist_winning_classes": shortlist_classes,
            "expanded_nodes": sum(branch["outcomes"][cap]["expanded_nodes"] for branch in successors), "methods": selectors}


def _selected_trial(source, output, expected, first, trial, successors, *, cap=LOW):
    chosen = trial["selected_index"]
    branch = successors[chosen - 1]
    outcome = branch["outcomes"][cap]
    cost = _branch_expansions(trial, outcome["expanded_nodes"])
    _check_cli_outcome(source, output, expected, {**branch, "outcome": outcome}, first, total_expanded=cost)
    return {"selected_index": chosen, "promoted_indices": [p["opening_index"] for p in trial["second_attempts"]],
            "branch_expanded_nodes": cost, "total_expanded_nodes": first + cost}


def _diagnose(source, row, successors, output):
    details = row["model_diagnostics"]
    first, shortlist = details["first_stage_expanded_nodes"], details["shortlist"]
    trial_data = {method: _selected_trial(source, output, row["methods"][method], first, trial, successors)
                  for method, trial in details["methods"].items()}
    budgets = {cap: _budget_summary(successors, shortlist, trial_data, cap) for cap in BUDGETS}
    if budgets[LOW]["shortlist_winning_indices"] != details["shortlist_winning_indices"]:
        raise ValueError("the low-budget coordinate scan disagrees with archived shortlist wins")
    return {"seed": row["seed"], "shortlist": shortlist, "first_stage_expanded_nodes": first, "methods": trial_data,
            "successors": successors, "budgets": budgets}


def _summary(rows, *, methods=holdout.METHODS, scan_budgets=BUDGETS):
    lower_cap, higher_cap = scan_budgets[0], scan_budgets[-1]
    budgets = {}
    for cap in scan_budgets:
        candidates = [row["budgets"][cap] for row in rows]
        budgets[cap] = {
            "winning_coordinates": sum(len(row["winning_indices"]) for row in candidates),
            "winning_classes": sum(len(row["winning_classes"]) for row in candidates),
            "expanded_nodes": sum(row["expanded_nodes"] for row in candidates),
            "recoverable_seeds": [row["seed"] for row in rows if row["budgets"][cap]["winning_indices"]],
            "shortlist_class_covered_seeds": [row["seed"] for row in rows if row["budgets"][cap]["shortlist_winning_classes"]],
            "shortlist_coordinate_covered_seeds": [row["seed"] for row in rows if row["budgets"][cap]["shortlist_winning_indices"]],
            "first_missed_stages": {method: {stage: [row["seed"] for row in rows
                                                   if row["budgets"][cap]["methods"][method]["first_missed_stage"] == stage]
                                             for stage in STAGES} for method in methods},
        }
    return {"model_branches": len(rows), "legal_coordinates": sum(len(row["successors"]) for row in rows),
            "resumed_coordinates": sum(branch["outcomes"][lower_cap]["reason"] == "max_nodes_exceeded"
                                       for row in rows for branch in row["successors"]),
            "budgets": budgets,
            "newly_recoverable_seeds": [row["seed"] for row in rows
                                       if not row["budgets"][lower_cap]["winning_indices"] and row["budgets"][higher_cap]["winning_indices"]],
            "selected_wins_only_at_higher_budget": {method: [
                row["seed"] for row in rows if not row["budgets"][lower_cap]["methods"][method]["selected_coordinate_wins"]
                and row["budgets"][higher_cap]["methods"][method]["selected_coordinate_wins"]] for method in methods}}


def run(verification, output):
    output = output.resolve()
    source, archived, _, _, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in archived:
        seed = row["seed"]
        successors = [{**identity, "outcomes": _measure(seed, identity["index"], move, child, output)}
                      for move, child, identity in _coordinates(seed)]
        rows.append(_diagnose(source, row, successors, output))
        print(f"searched both budgets on {len(rows)}/{len(archived)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.DEALS, "reserved_validation_deals": holdout.RESERVED,
            "cases": rows, "summary": _summary(rows)}


def _audit_coordinates(comparison, reproduction, row, traces, *, budgets=BUDGETS, share_unchanged=True, indices=None):
    seed = row["seed"]
    coordinates = _coordinates(seed)
    if indices is not None:
        coordinates = (entry for entry in coordinates if entry[2]["index"] in indices)
    for (_, child, identity), branch in zip(coordinates, row["successors"], strict=True):
        if set(branch["outcomes"]) != set(budgets) or any(branch[k] != v for k, v in identity.items()):
            raise ValueError("the scan differs from the original legal moves or their symmetric classes")
        first_win_cap = None
        for cap in budgets:
            expected = branch["outcomes"][cap]
            actual = _search_result(solve(child, int(cap), PROBE_DEPTH, collapse_symmetries=True))
            if ({key: value for key, value in expected.items() if key != "trace"} != actual
                    or (not actual["solved"] and "trace" in expected)
                    or (share_unchanged and first_win_cap is not None and expected != branch["outcomes"][first_win_cap])):
                raise ValueError(f"seed {seed}, opening {identity['index']}: independent {cap}-node search differs")
            if actual["solved"]:
                if first_win_cap is None:
                    first_win_cap = cap
                budget = first_win_cap if share_unchanged else cap
                path, payload = read_file_reference(comparison, expected["trace"])
                relative = _move_trace(seed, identity["index"], budget)
                if path.resolve() != (comparison.parent / relative).resolve():
                    raise ValueError("a winning trace refers to another coordinate or budget")
                if relative not in traces:
                    copy = reproduction.parent / relative
                    if same_file_path(path, copy) or copy.read_bytes() != payload or json.loads(payload)["moves"] != [
                            identity["move"], *actual["moves"]]:
                        raise ValueError("the two winning traces or their search moves differ")
                    _replay_winner(path, seed, int(budget), 1,
                                   {**actual, "opening": identity["move"], "path_length": len(actual["moves"]) + 1})
                    traces.add(relative)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical scans")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["holdout"]["verification"])
    source, archived, routing, expected_queues, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != holdout.DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED):
        raise ValueError("the scan differs from its frozen inputs, settings or seeds")
    model, _, torch = routing._opening_models()
    traces, rows, queues = set(), [], 0
    for old, row in zip(archived, report["cases"], strict=True):
        if old["seed"] != row["seed"]:
            raise ValueError("the scan changed the branch seed inventory")
        _, checked = holdout._audit_trial(old, routing, model, torch)
        queues += checked
        _audit_coordinates(comparison, reproduction, row, traces)
        rebuilt = _diagnose(source, old, row["successors"], comparison.parent)
        if rebuilt != row:
            raise ValueError("the missed-stage diagnosis or branch cost differs")
        rows.append(rebuilt)
    summary = _summary(rows)
    if (queues != expected_queues or summary != report["summary"]
            or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independent outcomes, summary or trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "byte_identical_files": 1 + len(traces), "fixed_budget_outcomes_reproduced": summary["legal_coordinates"] * len(BUDGETS),
            "selected_queues_reproduced": queues, "staged_terminal_outcomes_checked": len(rows) * len(holdout.METHODS),
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8001–8050 paired promotion holdout")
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
        print(f"paired promotion successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
