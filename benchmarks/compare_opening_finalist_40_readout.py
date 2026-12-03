"""Compare frozen and transferred learned scores on the same 40-node finalist pauses."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_opening_finalist_60_cli_holdout as holdout
from benchmarks import compare_opening_finalist_equal_cap as equal
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks import compare_routed_preserved_leader_heads as heads
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import SECOND_PROBE_NODES


FROZEN, LEARNED = "frozen_40", "learned_50_on_40"
METHODS = {FROZEN: (heads.FROZEN_FINAL, "frozen"), LEARNED: (heads.LEARNED_FINAL, "updated")}
_, COUNT, PROBE = equal.SCHEDULES[equal.LEARNED_THREE]
SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": equal.SETTINGS["total_nodes"],
            "promotion": equal.SETTINGS["arms"][equal.LEARNED_THREE]["promotion"], "finalist_count": COUNT,
            "finalist_probe_nodes": PROBE, "selected_queue_cap": equal.CAP,
            "learned_checkpoint_probe_nodes": SECOND_PROBE_NODES, "terminal_scoring": list(METHODS)}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    scan_proof, _ = read_file_reference(source, report["inputs"]["terminal_successor_scan"]["verification"])
    scan_source, routing, model, cases, scanned, refs = equal._inputs(scan_proof, source)
    rows = report["cases"]
    summary = equal._summary(rows)
    wins = sum(len(method["winning_seeds"]) for method in summary["methods"].values())
    if (report["inputs"] != refs or report["settings"] != equal.SETTINGS or report["source_deals"] != holdout.POOLED_DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED
            or [row["seed"] for row in rows] != [case["seed"] for case in cases] or report["summary"] != summary
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["model_branches_reproduced"] != len(rows) or receipt["schedule_trials_reproduced"] != len(rows) * len(equal.SCHEDULES)
            or receipt["winning_paths_matched_to_verified_coordinates"] != wins):
        raise ValueError("expected the verified three-finalist comparison and untouched reservation")
    return scan_source, routing, model, cases, scanned, rows, summary["methods"][equal.CONTROL], {"equal_cap_comparison": evidence}


def _search(model, method, measured):
    scorer, _ = METHODS[method]
    return partial(heads._search(model, scorer, measured), advance=COUNT, second_probe_nodes=PROBE)


def _observations(board, prior_trial, model, *, independent):
    indices = [item["opening_index"] for item in prior_trial["probes"]["second_attempts"]]
    children = pauses._children(board, indices)
    return pauses._pauses(children, indices, model, independent=independent, probe_limits=(PROBE,))[str(PROBE)]


def _check_trial(source, target, archived, scanned, baseline, snapshots, method, trial, result, opening, measured):
    coverage = equal._check_trial(source, target, archived, scanned, equal.LEARNED_THREE, trial, result, opening, measured)
    if method == FROZEN and trial != baseline:
        raise ValueError("the frozen finalist policy differs from the verified three-finalist trial")
    _, score = METHODS[method]
    phase = trial["outcome"]["opening_probe_phase"]
    expected = [{"score": snapshot[score] if phase == "continuation" else None,
                 **{key: snapshot[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")}}
                for snapshot in snapshots]
    if trial["probes"]["second_attempts"] != expected:
        raise ValueError("the terminal scores or queue pauses differ from the common observations")
    return coverage


def _summary(rows, released):
    arms = {}
    for method in METHODS:
        arms[method] = {
            "winning_seeds": [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]],
            "promoted_covered_seeds": [row["seed"] for row in rows if row["coverage"][method]["promoted_winning_indices"]],
            "opening_expanded_nodes": sum(row["methods"][method]["outcome"]["total_expanded_nodes"]
                                          - row["methods"][method]["first_stage_expanded_nodes"] for row in rows),
            "first_missed_stage": {stage: [row["seed"] for row in rows if row["coverage"][method]["first_missed_stage"] == stage]
                                   for stage in scan.STAGES},
        }
    trial = arms[LEARNED]

    def pair(control):
        before, after = set(control["winning_seeds"]), set(trial["winning_seeds"])
        return {"added_wins": sorted(after - before), "lost_wins": sorted(before - after),
                "expanded_nodes_delta": trial["opening_expanded_nodes"] - control["opening_expanded_nodes"]}

    released_pair = pair(released)
    return {"model_branches": len(rows), "methods": arms, "learned_vs_three_frozen": pair(arms[FROZEN]),
            "released_two_finalist_summary": released, "learned_vs_released_schedule": released_pair,
            "changed_opening_seeds": [row["seed"] for row in rows if row["methods"][FROZEN]["probes"]["selected_index"]
                                      != row["methods"][LEARNED]["probes"]["selected_index"]],
            "qualifies_for_followup": bool(released_pair["added_wins"]) and not released_pair["lost_wins"]}


def run(verification, output):
    target = output / "comparison.json"
    source, routing, model, cases, scanned, previous, released, refs = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for archived, prior, equal_cap in zip(cases, scanned, previous, strict=True):
        board = FreeCellGame(seed=archived["seed"])
        baseline = equal_cap["methods"][equal.LEARNED_THREE]
        observations = _observations(board, baseline, model, independent=False)
        trials, coverage = {}, {}
        for method in METHODS:
            measured = {}
            trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured))
            coverage[method] = _check_trial(source, target, archived, prior, baseline, observations, method, trial, result, opening, measured)
            trials[method] = trial
        rows.append({"seed": archived["seed"], "methods": trials, "coverage": coverage, "finalist_observations": observations})
        print(f"compared frozen and learned finalist scores on {len(rows)}/{len(scanned)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.POOLED_DEALS,
            "reserved_validation_deals": holdout.RESERVED, "cases": rows, "summary": _summary(rows, released)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical reports from two independent scoring comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["equal_cap_comparison"]["verification"])
    source, routing, model, cases, scanned, previous, released, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["settings"] != SETTINGS or report["inputs"] != refs or report["source_deals"] != holdout.POOLED_DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED or report["summary"] != _summary(rows, released)):
        raise ValueError("the finalist settings, summary or untouched reservation differ")
    for archived, prior, equal_cap, row in zip(cases, scanned, previous, rows, strict=True):
        if row["seed"] != archived["seed"] or set(row["methods"]) != set(METHODS) or set(row["coverage"]) != set(METHODS):
            raise ValueError("the model-branch inventory or finalist scoring comparison differs")
        board = FreeCellGame(seed=row["seed"])
        baseline = equal_cap["methods"][equal.LEARNED_THREE]
        observations = _observations(board, baseline, model, independent=True)
        if observations != row["finalist_observations"]:
            raise ValueError("independent fixed-limit probes changed the observed scores or pauses")
        expected = equal._promoted(prior["methods"][equal.CONTROL], archived["updated_20"], equal.LEARNED_THREE)
        for method in METHODS:
            measured = {}
            trial = row["methods"][method]
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured),
                                                   advance=COUNT, second_probe_nodes=PROBE, promoted_opening_indices=expected)
            if row["coverage"][method] != _check_trial(source, comparison, archived, prior, baseline, observations, method, trial, result, opening, measured):
                raise ValueError("the reproduced finalist coverage differs")
    wins = sum(len(method["winning_seeds"]) for method in report["summary"]["methods"].values())
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "model_branches_reproduced": len(rows), "terminal_trials_reproduced": len(rows) * len(METHODS),
            "fixed_limit_finalist_observations_reproduced": sum(len(row["finalist_observations"]) for row in rows),
            "winning_paths_matched_to_verified_coordinates": wins}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified equal-cap two- versus three-finalist comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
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
        print(f"40-node finalist score comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
