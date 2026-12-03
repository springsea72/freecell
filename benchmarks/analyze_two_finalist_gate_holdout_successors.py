"""Check all legal openings on the model branches of the 8301–8350 holdout."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import analyze_window_holdout_successors as openings
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_two_finalist_score_gate_holdout as holdout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES


SETTINGS = {**scan.SETTINGS, "methods": [openings.METHOD], "readout_recheck": "other_finalist_wins_at_1080",
            "fixed_gate": holdout.THRESHOLD}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    gate, previous = (read_file_reference(source, report["inputs"][name]["verification"])[0]
                      for name in ("gate_calibration", "previous_holdout"))
    routing, _, learned_probes, refs, count, data_splits = holdout._inputs(gate, previous, source)
    rows = report["cases"]
    branches = [row for row in rows if row["methods"][holdout.CONTROL]["route"] == "model_branch"]
    if (report["inputs"] != refs or report["settings"] != holdout.SETTINGS or report["deals"] != holdout.DEALS
            or [row["seed"] for row in rows] != holdout.DEALS or report["reserved_validation_deals"] != holdout.RESERVED
            or report["historical_deals_isolated"] != count or report["splits"] != data_splits
            or report["summary"] != holdout._summary(rows) or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["cli_controls_recorded"] != len(rows)
            or receipt["terminal_configurations_reproduced"] != 2 * len(rows) or receipt["model_branches_reprobed"] != 2 * len(branches)):
        raise ValueError("expected the verified 8301–8350 holdout and its exact model branches")
    for row in branches:
        trial = row["methods"][holdout.CONTROL]
        outcome = trial["outcome"]
        if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                outcome["opening_nodes_allocated"], outcome["search_start_step"]) != ("continuation", int(scan.LOW), int(scan.LOW), int(scan.HIGH), 1):
            raise ValueError("a model branch used a different continuation budget")
    return source, routing, learned_probes, branches, {"score_gate_holdout": evidence, "holdout_inputs": _references(source, refs, target)}


def _diagnose(source, archived, successors, output, routing, learned_probes):
    seed = archived["seed"]
    frozen = archived["methods"][holdout.CONTROL]
    row = openings._diagnose(source, seed, frozen, None, successors, output)
    selected = row["methods"][openings.METHOD]["selected_index"]
    winning_finalists = row["budgets"][scan.LOW]["methods"][openings.METHOD]["promoted_winning_indices"]
    alternatives = [index for index in winning_finalists if index != selected]
    row["readout_recheck"] = None
    if alternatives:
        trial, _, _ = splits._trial(FreeCellGame(seed=seed), routing, FIRST_STAGE_NODES,
                                     run_probes=partial(learned_probes, max_frozen_gap=None))
        expected = frozen["probes"]
        probes = trial["probes"]
        if (probes["shortlist"] != expected["shortlist"] or probes["first_attempts"] != expected["first_attempts"]
                or [{**entry, "score": original["score"]} for entry, original in zip(probes["second_attempts"], expected["second_attempts"], strict=True)]
                != expected["second_attempts"] or trial["first_stage"] != frozen["first_stage"]
                or trial["first_stage_expanded_nodes"] != frozen["first_stage_expanded_nodes"]):
            raise ValueError("the ungated readout changed the opening probes or the first stage")
        index = probes["selected_index"]
        actual = successors[index - 1]["outcomes"][scan.LOW]
        if (index != holdout._winner(probes) or trial["outcome"]["node_limit"] != int(scan.LOW)
                or trial["outcome"]["solved"] != actual["solved"] or trial["outcome"]["expanded_nodes"] != actual["expanded_nodes"]
                or trial["outcome"]["reason"] != actual["reason"]):
            raise ValueError("ungated scoring did not reproduce its selected fixed-budget queue")
        row["readout_recheck"] = {"ungated_scores": probes["second_attempts"], "ungated_selected_index": index,
                                  "ungated_solved": actual["solved"], "other_winning_indices": alternatives,
                                  "frozen_gap": archived["gate"]["frozen_gap"], "gate_permitted": archived["gate"]["learning_permitted"]}
    return row


def _summary(rows):
    return {**scan._summary(rows, methods=(openings.METHOD,)),
            "ungated_readout_checked_seeds": [row["seed"] for row in rows if row["readout_recheck"] is not None],
            "ungated_readout_recovered_seeds": [row["seed"] for row in rows if row["readout_recheck"] is not None
                                                 and row["readout_recheck"]["ungated_solved"]
                                                 and not row["budgets"][scan.LOW]["methods"][openings.METHOD]["selected_coordinate_wins"]]}


def run(verification, output):
    output = output.resolve()
    source, routing, learned_probes, branches, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for archived in branches:
        seed = archived["seed"]
        successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, output)}
                      for move, child, identity in scan._coordinates(seed)]
        rows.append(_diagnose(source, archived, successors, output, routing, learned_probes))
        print(f"scanned both limits on model branch {seed} ({len(rows)}/{len(branches)})", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.DEALS,
            "reserved_validation_deals": holdout.RESERVED, "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical reports from two independent scans")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["score_gate_holdout"]["verification"])
    source, routing, learned_probes, branches, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != holdout.DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED):
        raise ValueError("the scan changed its verified inputs or reservation")
    traces = set()
    for archived, row in zip(branches, report["cases"], strict=True):
        seed = archived["seed"]
        if seed != row["seed"]:
            raise ValueError("the scan changed the model branch inventory")
        splits._audit_trial(FreeCellGame(seed=seed), archived["methods"][holdout.CONTROL], routing, FIRST_STAGE_NODES)
        scan._audit_coordinates(comparison, reproduction, row, traces)
        if _diagnose(source, archived, row["successors"], comparison.parent, routing, learned_probes) != row:
            raise ValueError("the independent stage diagnosis or ungated readout recheck differs")
    summary = _summary(report["cases"])
    if summary != report["summary"] or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent summary or trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "byte_identical_files": len(traces) + 1, "fixed_budget_outcomes_reproduced": summary["legal_coordinates"] * len(scan.BUDGETS),
            "model_branch_trials_reproduced": len(branches), "ungated_trials_reproduced": len(summary["ungated_readout_checked_seeds"]),
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified score-gate holdout for 8301–8350")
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
        print(f"score gate successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
