"""Compare two and three promoted opening queues at the same 1,070-node finalist cap."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_opening_finalist_60_cli_holdout as observed
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_opening_finalist_60_cli_holdout as holdout
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_holdout as first
from benchmarks import compare_routed_preserved_leader_heads as heads
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, search_opening_probes


CONTROL = observed.TRIAL
FROZEN_THREE, LEARNED_THREE = "frozen_three_40", "learned_three_40"
SCHEDULES = {CONTROL: (True, ADVANCE, first.FINAL_PROBE), FROZEN_THREE: (False, 3, 40), LEARNED_THREE: (True, 3, 40)}
CAP = int(observed.CAPS[first.FINAL_PROBE])
SETTINGS = {"total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
            "candidate_limit": OPENING_CANDIDATE_LIMIT, "first_probe_nodes": FIRST_PROBE_NODES, "selected_queue_cap": CAP,
            "arms": {method: {"promotion": "frozen_leader_with_updated_partners" if learned else "frozen_scores",
                              "finalist_count": count, "frozen_final_probe_nodes": probe}
                     for method, (learned, count, probe) in SCHEDULES.items()}}
if any(FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - count) * FIRST_PROBE_NODES - (count - 1) * probe != CAP
       for _, count, probe in SCHEDULES.values()):
    raise ValueError("all schedules must leave the same cumulative finalist cap")


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    holdout_proof, _ = read_file_reference(source, report["inputs"]["terminal_holdout"]["verification"])
    routing, model, cases, refs = observed._inputs(holdout_proof, source)
    rows = report["cases"]
    summary = observed._summary(rows)
    if (report["inputs"] != refs or report["settings"] != observed.SETTINGS or report["source_deals"] != holdout.POOLED_DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED
            or [row["seed"] for row in rows] != [case["seed"] for _, case in cases]
            or report["summary"] != summary or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["model_branch_trials_reproduced"] != len(rows) * len(observed.ARMS)
            or receipt["fixed_budget_outcomes_reproduced"] != summary["legal_coordinates"] * len(observed.BUDGETS)):
        raise ValueError("expected the verified coordinate scan and its untouched reservation")
    for (prior, archived), row in zip(cases, rows, strict=True):
        if observed._diagnose(prior, archived, row["methods"], row["successors"], source.parent) != row["budgets"]:
            raise ValueError("the archived shortlist coverage or terminal outcomes differ")
    return source, routing, model, [archived for _, archived in cases], rows, {"terminal_successor_scan": evidence}


def _search(model, method, measured):
    learned, advance, probe = SCHEDULES[method]
    search = heads._search(model, heads.FROZEN_FINAL, measured) if learned else search_opening_probes
    return partial(search, advance=advance, second_probe_nodes=probe)


def _promoted(baseline, learned_scores, method):
    learned, count, _ = SCHEDULES[method]
    first_probes = [entry for entry in baseline["probes"]["first_attempts"] if entry["score"] is not None]
    positions = {index: rank for rank, index in enumerate(baseline["probes"]["shortlist"])}
    scores = {entry["opening_index"]: entry["score"] for entry in first_probes}
    frozen = sorted(scores, key=lambda index: (-scores[index], positions[index]))
    if not learned or not frozen:
        return frozen[:count]
    leader = frozen[0]
    others = sorted(frozen[1:], key=lambda index: (-learned_scores[str(index)], positions[index]))
    return [leader, *others[:count - 1]]


def _check_trial(source, target, archived, scanned, method, trial, result, opening, measured):
    baseline = scanned["methods"][CONTROL]
    probes, outcome = trial["probes"], trial["outcome"]
    if (any(trial[key] != baseline[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))
            or any(probes[key] != baseline["probes"][key] for key in ("shortlist", "first_attempts"))):
        raise ValueError("changing the schedule altered the route, shortlist or first probes")
    if method == CONTROL and trial != baseline:
        raise ValueError("the released two-finalist schedule differs from its prior verification")
    if SCHEDULES[method][0] and first._scores(trial, measured) != archived["updated_20"]:
        raise ValueError("the updated readout scores changed")
    promoted = [item["opening_index"] for item in probes["second_attempts"]]
    expected = _promoted(baseline, archived["updated_20"], method)
    if promoted != (expected[:len(promoted)] if outcome["opening_probe_phase"] == "second_probe_win" else expected):
        raise ValueError("the second-probe queues do not match the selected promotion rule")
    chosen = probes["selected_index"]
    if outcome["opening_probe_phase"] == "continuation" and outcome["node_limit"] != CAP:
        raise ValueError("the selected queue did not retain the common finalist cap")
    fixed = scanned["successors"][chosen - 1]["outcomes"][str(CAP)] if chosen is not None else None
    if fixed is not None and {k: v for k, v in fixed.items() if k != "trace"} != splits._result_fields(result):
        raise ValueError("the live search differs from the independent fixed-cap coordinate search")
    selection = {"promoted_indices": promoted, "selected_index": chosen}
    coverage = scan._budget_summary(scanned["successors"], probes["shortlist"], {method: selection}, str(CAP))["methods"][method]
    if result.solved:
        trace, raw = read_file_reference(source, fixed["trace"])
        if json.loads(raw)["moves"] != splits._path_moves(result, opening):
            raise ValueError("the live winner changed its archived fixed-budget path")
        coverage["fixed_budget_winning_path"] = _reference(trace, raw, target)
    return coverage


def _summary(rows):
    arms = {}
    for method in SCHEDULES:
        arms[method] = {
            "winning_seeds": [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]],
            "promoted_covered_seeds": [row["seed"] for row in rows if row["coverage"][method]["promoted_winning_indices"]],
            "opening_expanded_nodes": sum(row["methods"][method]["outcome"]["total_expanded_nodes"]
                                          - row["methods"][method]["first_stage_expanded_nodes"] for row in rows),
            "first_missed_stage": {stage: [row["seed"] for row in rows if row["coverage"][method]["first_missed_stage"] == stage]
                                   for stage in scan.STAGES},
        }
    control = arms[CONTROL]
    wins = set(control["winning_seeds"])
    pairs = {method: {"added_wins": sorted(set(arm["winning_seeds"]) - wins), "lost_wins": sorted(wins - set(arm["winning_seeds"])),
                      "expanded_nodes_delta": arm["opening_expanded_nodes"] - control["opening_expanded_nodes"]}
             for method, arm in arms.items() if method != CONTROL}
    return {"model_branches": len(rows), "methods": arms, "pairs_vs_released_schedule": pairs,
            "qualifies_for_followup": [method for method, delta in pairs.items() if delta["added_wins"] and not delta["lost_wins"]]}


def run(verification, output):
    target = output / "comparison.json"
    source, routing, model, cases, scanned, refs = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for archived, prior in zip(cases, scanned, strict=True):
        board = FreeCellGame(seed=archived["seed"])
        trials, coverage = {}, {}
        for method in SCHEDULES:
            measured = {}
            trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured))
            coverage[method] = _check_trial(source, target, archived, prior, method, trial, result, opening, measured)
            trials[method] = trial
        rows.append({"seed": archived["seed"], "methods": trials, "coverage": coverage})
        print(f"verified equal finalist caps on {len(rows)}/{len(scanned)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.POOLED_DEALS,
            "reserved_validation_deals": holdout.RESERVED, "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical schedules comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["terminal_successor_scan"]["verification"])
    source, routing, model, cases, scanned, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["settings"] != SETTINGS or report["inputs"] != refs or report["source_deals"] != holdout.POOLED_DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED or report["summary"] != _summary(rows)):
        raise ValueError("the equal-cap settings, summary or untouched reservation differ")
    for archived, prior, row in zip(cases, scanned, rows, strict=True):
        if row["seed"] != archived["seed"] or set(row["methods"]) != set(SCHEDULES) or set(row["coverage"]) != set(SCHEDULES):
            raise ValueError("the model-branch inventory or demonstrated schedules differ")
        board = FreeCellGame(seed=row["seed"])
        for method, (_, count, probe) in SCHEDULES.items():
            measured = {}
            trial = row["methods"][method]
            expected = _promoted(prior["methods"][CONTROL], archived["updated_20"], method)
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured),
                                                   advance=count, second_probe_nodes=probe, promoted_opening_indices=expected)
            if row["coverage"][method] != _check_trial(source, comparison, archived, prior, method, trial, result, opening, measured):
                raise ValueError("the recomputed winning-coordinate coverage differs")
    wins = sum(len(method["winning_seeds"]) for method in report["summary"]["methods"].values())
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "model_branches_reproduced": len(rows), "schedule_trials_reproduced": len(rows) * len(SCHEDULES),
            "winning_paths_matched_to_verified_coordinates": wins}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified coordinate scan from the preceding 150 deals")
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
        print(f"equal-cap finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
