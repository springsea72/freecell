"""Locate the source of wins and misses in the 150-deal finalist trial."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_opening_finalist_60_cli_holdout as holdout
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_holdout as first
from benchmarks import compare_routed_preserved_leader_heads as heads
from benchmarks import compare_routed_updated_head_rules as promotion
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import SECOND_PROBE_NODES, search_opening_probes


CONTROL, TRIAL = first.CONTROL, first.CANDIDATE
# The public trial name identifies the 60-node second probe and uses learned partner selection.
ARMS = {CONTROL: (False, SECOND_PROBE_NODES), "frozen_promotion_60": (False, first.FINAL_PROBE),
        "learned_promotion_50": (True, SECOND_PROBE_NODES), TRIAL: (True, first.FINAL_PROBE)}
CAPS = {first.FINAL_PROBE: str(first.SETTINGS["finalist_caps"][TRIAL]), SECOND_PROBE_NODES: str(first.SETTINGS["finalist_caps"][CONTROL])}
BUDGETS = tuple(CAPS.values())
SETTINGS = {**scan.SETTINGS, "budgets": list(map(int, BUDGETS)), "first_stage_nodes": FIRST_STAGE_NODES,
            "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "methods": list(ARMS),
            "arms": {method: {"promotion": "frozen_leader_plus_updated_partner" if learned else "frozen_top_two",
                              "frozen_final_probe_nodes": probe, "selected_queue_cap": int(CAPS[probe])}
                     for method, (learned, probe) in ARMS.items()}}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="pooled_summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    cli_proof, _ = read_file_reference(source, report["inputs"]["terminal_verification"])
    routing, _, model, _, count, data_splits, earlier, refs = holdout._inputs(cli_proof, source)
    rows = report["cases"]
    summary = report["pooled_summary"]
    if (report != holdout._report(refs, count, data_splits, earlier, rows)
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["earlier_terminal_deals_verified"] != len(earlier) or receipt["pooled_deals_recounted"] != len(earlier) + len(rows)
            or receipt["cli_configurations_verified"] != len(rows) * len(first.BUDGETS)
            or receipt["model_branches_reprobed"] != len(report["summary"]["model_branch_seeds"]) * len(first.BUDGETS)
            or receipt["updated_readout_fit_isolated"] != len(data_splits["updated_readout_training_deals"])):
        raise ValueError("expected the verified third holdout and all three independent cohorts")
    second_source, raw = read_file_reference(source, report["inputs"]["two_holdouts"]["report"])
    second_report = json.loads(raw)
    first_source, _ = read_file_reference(second_source, second_report["inputs"]["first_holdout"]["report"])
    branches = [(path, row) for path, group in ((first_source, earlier[:len(first.DEALS)]),
                                                (second_source, earlier[len(first.DEALS):]), (source, rows))
                for row in group if row["methods"][CONTROL]["route"] == "model_branch"]
    if ([row["seed"] for _, row in branches] != summary["model_branch_seeds"]
            or set(holdout.POOLED_DEALS).intersection(holdout.RESERVED)):
        raise ValueError("the archived model branches overlap the untouched reservation")
    return routing, model, branches, {"terminal_holdout": evidence}


def _search(model, method, measured):
    learned, probe = ARMS[method]
    search = heads._search(model, heads.FROZEN_FINAL, measured) if learned else search_opening_probes
    return partial(search, second_probe_nodes=probe)


def _without_path(trial):
    return {key: value for key, value in trial.items() if key != "winning_path"}


def _check_trial(source, archived, method, trial, result, opening, measured):
    if ARMS[method][0] and first._scores(trial, measured) != archived["updated_20"]:
        raise ValueError("the learned promotion scores differ from the terminal trial")
    if method in first.BUDGETS:
        expected = archived["methods"][method]
        if _without_path(expected) != trial:
            raise ValueError("the verified terminal configuration did not reproduce")
        if result.solved:
            _, raw = read_file_reference(source, expected["winning_path"])
            if json.loads(raw)["moves"] != splits._path_moves(result, opening):
                raise ValueError("the live search changed the verified terminal winning path")


def _diagnose(source, archived, trials, successors, output):
    original = archived["methods"][CONTROL]
    first_fields = ("route", "first_stage", "first_stage_expanded_nodes")
    shortlist = original["probes"]["shortlist"]
    first_expanded = original["first_stage_expanded_nodes"]
    selections = {}
    for method, (learned, probe) in ARMS.items():
        trial = trials[method]
        probes, outcome = trial["probes"], trial["outcome"]
        if (any(trial[field] != original[field] for field in first_fields)
                or probes["shortlist"] != shortlist or probes["first_attempts"] != original["probes"]["first_attempts"]):
            raise ValueError("an ablation changed the initial search, shortlist or first probes")
        control = archived["methods"][TRIAL if learned else CONTROL]
        expected = [item["opening_index"] for item in control["probes"]["second_attempts"]]
        actual = [item["opening_index"] for item in probes["second_attempts"]]
        if actual != (expected[:len(actual)] if outcome["opening_probe_phase"] == "second_probe_win" else expected):
            raise ValueError("the later budget changed the expected order of promotions")
        chosen, cap = probes["selected_index"], CAPS[probe]
        if outcome["opening_probe_phase"] == "continuation" and outcome["node_limit"] != int(cap):
            raise ValueError("a selected queue received a different cumulative node limit")
        if chosen is not None and successors[chosen - 1]["outcomes"][cap]["solved"] != outcome["solved"]:
            raise ValueError("a terminal result disagrees with the chosen coordinate at its cap")
        if method in first.BUDGETS:
            previous = archived["methods"][method]
            expected_outcome = dict(previous["outcome"])
            if expected_outcome["solved"]:
                expected_outcome["trace"] = previous["winning_path"]
            scan._selected_trial(source, output, expected_outcome, first_expanded, probes, successors, cap=cap)
        selections[method] = {"promoted_indices": actual, "selected_index": chosen}
    return {cap: scan._budget_summary(successors, shortlist, selections, cap) for cap in BUDGETS}


def _summary(rows):
    coverage = scan._summary(rows, methods=ARMS, scan_budgets=BUDGETS)
    wins = {method: [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]] for method in ARMS}
    costs = {method: sum(row["methods"][method]["outcome"]["total_expanded_nodes"] - row["methods"][method]["first_stage_expanded_nodes"]
                         for row in rows) for method in ARMS}
    stages = {method: coverage["budgets"][CAPS[probe]]["first_missed_stages"][method] for method, (_, probe) in ARMS.items()}
    new_wins = set(wins[TRIAL]) - set(wins[CONTROL])
    return {**coverage, "wins_by_arm": wins, "opening_expansions_by_arm": costs, "first_missed_stage_at_own_cap": stages,
            "trial_only_wins": sorted(new_wins - set(wins["frozen_promotion_60"]) - set(wins["learned_promotion_50"])),
            "trial_gains_reproduced_with_frozen_promotion_60": sorted(new_wins.intersection(wins["frozen_promotion_60"])),
            "trial_gains_reproduced_with_learned_promotion_50": sorted(new_wins.intersection(wins["learned_promotion_50"]))}


def run(verification, output):
    routing, model, cases, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, archived in cases:
        seed = archived["seed"]
        board = FreeCellGame(seed=seed)
        trials = {}
        for method in ARMS:
            measured = {}
            trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured))
            _check_trial(source, archived, method, trial, result, opening, measured)
            trials[method] = trial
        successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, output,
                                                            budgets=BUDGETS, share_unchanged=False)}
                      for move, child, identity in scan._coordinates(seed)]
        budgets = _diagnose(source, archived, trials, successors, output)
        rows.append({"seed": seed, "methods": trials, "successors": successors, "budgets": budgets})
        print(f"scanned all openings and all four rules on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.POOLED_DEALS,
            "reserved_validation_deals": holdout.RESERVED, "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent scans")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["terminal_holdout"]["verification"])
    routing, model, cases, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != holdout.POOLED_DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED):
        raise ValueError("the verified sources, budget or untouched reservation differ")
    traces = set()
    for (source, archived), row in zip(cases, report["cases"], strict=True):
        if row["seed"] != archived["seed"] or set(row["methods"]) != set(ARMS):
            raise ValueError("the model-branch inventory or factorial comparison differs")
        board = FreeCellGame(seed=row["seed"])
        baseline = archived["methods"][CONTROL]
        for method, (learned, probe) in ARMS.items():
            measured = {}
            trial = row["methods"][method]
            expected = promotion._expected_promotion(baseline, archived["updated_20"], True)[1] if learned else None
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured),
                                                   promoted_opening_indices=expected, second_probe_nodes=probe)
            _check_trial(source, archived, method, trial, result, opening, measured)
        scan._audit_coordinates(comparison, reproduction, row, traces, budgets=BUDGETS, share_unchanged=False)
        if row["budgets"] != _diagnose(source, archived, row["methods"], row["successors"], comparison.parent):
            raise ValueError("the independent winning-coordinate diagnosis differs")
    summary = _summary(report["cases"])
    if summary != report["summary"] or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the summary or winning trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "byte_identical_files": len(traces) + 1, "fixed_budget_outcomes_reproduced": summary["legal_coordinates"] * len(BUDGETS),
            "model_branch_trials_reproduced": len(cases) * len(ARMS), "terminal_endpoint_trials_reproduced": len(cases) * len(first.BUDGETS),
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 150-deal terminal comparison")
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
        print(f"60-node finalist analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
