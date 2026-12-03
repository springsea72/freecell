"""Run the locked 40-node joint finalist rule on the untouched 8901–8950 cohort."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_same_pause_finalist_scores as same
from benchmarks import compare_single_score_finalist_holdout as first
from benchmarks import compare_single_score_finalist_replication as prior
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES


DEALS, RESERVED = prior.RESERVED, list(range(8951, 9001))
CONTROL, CANDIDATE = first.CONTROL, same.JOINT
BUDGETS = dict.fromkeys((CONTROL, CANDIDATE), FIRST_STAGE_NODES)
SETTINGS = {
    **same.SETTINGS, "scope": "first_independent_holdout_of_same_pause_joint_rank",
    "terminal_probes": {CONTROL: first.PROBE, CANDIDATE: same.PROBE},
    "terminal_caps": {CONTROL: first.late.CAPS[str(first.PROBE)], CANDIDATE: same.CAP},
    "route": "existing_tail_window", "gate": "retain_all_control_wins_and_add_one",
}


def _inputs(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    receipt = json.loads(proof.read_bytes())
    path, raw = read_file_reference(source, report["selection"])
    lock = json.loads(raw)
    historical = report["historical"]["summary"]
    qualified = [method for method in same.CHALLENGERS if historical[method]["added"] and not historical[method]["lost"]]
    winner = min(qualified, default=same.BASELINE, key=lambda method: (-len(historical[method]["wins"]), historical[method]["expanded_nodes"],
                                                                       same.CHALLENGERS.index(method)))
    observed = report["observed_8801_8900"]["summary"][winner]
    early = report["review_8701_8800"]["summary"][winner]
    if (report["settings"] != same.SETTINGS or report["reserved_validation_deals"] != DEALS
            or report["selected"] != winner or winner != CANDIDATE or lock != {"selected": winner, "eligible": qualified}
            or not observed["routed_added"] or observed["routed_lost"] or early["routed_lost"]
            or report["qualifies_for_fresh_validation"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["selection_reproduced_before_observation"] is not True
            or receipt["same_pause_trials_reproduced"] != len(same.CHALLENGERS) * sum(len(report[name]["cases"]) for name in same.GROUPS)):
        raise ValueError("expected the history-selected same-pause rule that passed the observation gate")
    linked = (
        ("short_probe_comparison", "summary_independently_recounted"), ("all_openings", "summary_independently_recounted"),
        ("dual_route_comparison", "summary_independently_recounted"), ("verified_shortlist_audit", "summary_independently_recounted"),
        ("pooled_holdout", "pooled_summary_independently_recounted"),
    )
    previous_source, previous_report = source, report
    for key, summary_key in linked:
        previous_source, previous_report, _ = _linked_archive(previous_source, previous_report["inputs"][key], target, summary_key=summary_key)
    previous_proof, _ = read_file_reference(previous_source, previous_report["inputs"]["first_holdout"]["verification"])
    routing, model, readout, history, fit, earlier, refs = prior._inputs(previous_proof, previous_source)
    if previous_report != prior._report(refs, history, fit, earlier, previous_report["cases"]) or previous_report["reserved_validation_deals"] != DEALS:
        raise ValueError("the prior pooled archive does not bind these exact reserved seeds")
    window = routing.input_paths[1]
    manifest = {"frozen_manifest": json.loads(window.read_bytes())["inputs"]["frozen_manifest"]}
    count, splits = _replication_plan(window, manifest, fit, history, prior.DEALS, DEALS)
    _replication_plan(window, manifest, splits, count, DEALS, RESERVED)
    training = set(splits["updated_readout_training_deals"] + splits["locked_40_training_deals"])
    prior_pauses = {row["seed"] for name in same.GROUPS for row in report[name]["cases"]}
    if (training | prior_pauses).intersection(DEALS + RESERVED):
        raise ValueError("a new or reserved seed overlaps prior fitting or observed pauses")
    return routing, model, readout, count, splits, {"history_selected_comparison": evidence,
                                                    "locked_rule": _reference(path, raw, target)}


def _options(method, model, readout, measured):
    if method == CONTROL:
        return first._search(model, readout, measured, CONTROL)
    return same._search(CANDIDATE, model, readout, measured)


def _case(seed, routing, model, readout, output):
    board = FreeCellGame(seed=seed)
    trials, diagnostics, paths = {}, {}, defaultdict(list)
    for method in BUDGETS:
        measured = {}
        trial, result, opening = first.splits._trial(
            board, routing, FIRST_STAGE_NODES, run_probes=_options(method, model, readout, measured), get_choices=first.reps._rightmost_choices,
        )
        if method == CONTROL:
            diagnostics[method] = first._diagnostics(board, trial, model, readout, first._scores(trial, measured), CONTROL, independent=False)
        else:
            diagnostics[method] = same._indexed_scores(trial.get("probes", {}).get("shortlist", []), measured)
        if result.solved:
            outcome = trial["outcome"]
            first.splits._record_path(output, seed, method, trial, result, opening, paths[outcome["node_limit"], outcome["search_start_step"]])
        trials[method] = trial
    return {"seed": seed, "methods": trials, "diagnostics": diagnostics}


def _comparison_summary(rows):
    changes, model_deals = [], []
    for row in rows:
        baseline, candidate = (row["methods"][method] for method in BUDGETS)
        if any(baseline[key] != candidate[key] for key in ("first_stage", "first_stage_expanded_nodes", "route")):
            raise ValueError("the short terminal rule altered the first stage or route")
        if baseline["route"] != first.routes.MODEL:
            if baseline != candidate or row["diagnostics"][CANDIDATE]:
                raise ValueError("the rule changed a deal outside the model route")
            continue
        model_deals.append(row["seed"])
        old, new = baseline["probes"], candidate["probes"]
        if any(old[key] != new[key] for key in ("shortlist", "first_attempts")):
            raise ValueError("the policies entered the terminal probes with different opening candidates")
        promoted = first.ranks.equal._promoted(baseline, row["diagnostics"][CONTROL]["updated_20"], first.ranks.equal.LEARNED_THREE)
        observed = [item["opening_index"] for item in new["second_attempts"]]
        outcome = candidate["outcome"]
        phase = outcome["opening_probe_phase"]
        if observed != (promoted[:len(observed)] if phase == "second_probe_win" else promoted):
            raise ValueError("the 40-node scoring rule altered the fixed first-probe promotion")
        scores = row["diagnostics"][CANDIDATE]
        if phase == "continuation":
            pending = [entry for entry in new["second_attempts"] if entry["pause_source"] is not None]
            if ((outcome["node_limit"], outcome["opening_nodes_allocated"]) != (same.CAP, FALLBACK_NODES)
                    or set(scores) != {str(entry["opening_index"]) for entry in pending}
                    or any(scores[str(entry["opening_index"])][CANDIDATE] != entry["score"] for entry in pending)):
                raise ValueError("joint-scored finalists did not retain the same opening budget and recorded scores")
        elif scores:
            raise ValueError("a decisive early probe unexpectedly recorded terminal scores")
        if old["selected_index"] != new["selected_index"]:
            changes.append({"seed": row["seed"], "baseline_selected": old["selected_index"], "candidate_selected": new["selected_index"],
                            "baseline_solved": baseline["outcome"]["solved"], "candidate_solved": outcome["solved"]})
    summary = first.splits._summary(rows, splits=BUDGETS, control=CONTROL)
    paired = summary["pairs_vs_control"][CANDIDATE]
    return {**summary, "model_branch_seeds": model_deals, "changed_finalists": changes,
            "qualifies_for_replication": bool(paired["candidate_only"] and not paired["control_only"])}


def _report(refs, count, partitions, rows):
    if [row["seed"] for row in rows] != DEALS:
        raise ValueError("the independent cohort must contain all 50 fixed seeds in order")
    return {"settings": SETTINGS, "inputs": refs, "historical_deals_isolated": count, "splits": partitions,
            "deals": DEALS, "reserved_validation_deals": RESERVED, "cases": rows, "summary": _comparison_summary(rows)}


def _audit_options(method, row, model, readout):
    if method == CONTROL:
        return first._audit_options(CONTROL, row, model, readout)
    trial = row["methods"][method]
    measured = {}
    run = _options(method, model, readout, measured)

    def check(boards, frozen, **options):
        result = run(boards, frozen, **options)
        if same._indexed_scores(trial["probes"]["shortlist"], measured) != row["diagnostics"][method]:
            raise ValueError("the independent 40-node raw readouts differ")
        return result

    options = {"get_choices": first.reps._rightmost_choices, "run_probes": check, "advance": first.ranks.three.COUNT,
               "second_probe_nodes": same.PROBE}
    if trial["route"] == first.routes.MODEL:
        options["promoted_opening_indices"] = first.ranks.equal._promoted(
            row["methods"][CONTROL], row["diagnostics"][CONTROL]["updated_20"], first.ranks.equal.LEARNED_THREE)
    return options


def run(proof, target):
    routing, model, readout, count, partitions, refs = _inputs(proof, target)
    target.parent.mkdir(parents=True, exist_ok=False)
    print(f"isolated 50 reserved deals from {count} historical deals and the frozen training sets", file=sys.stderr, flush=True)
    rows = []
    for seed in DEALS:
        rows.append(_case(seed, routing, model, readout, target.parent))
        if len(rows) % 10 == 0:
            print(f"compared both finalist schedules on {len(rows)}/50 untouched deals", file=sys.stderr, flush=True)
    return _report(refs, count, partitions, rows)


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected the byte-identical independent holdout comparison")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["history_selected_comparison"]["verification"])
    routing, model, readout, count, partitions, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if report != _report(refs, count, partitions, rows):
        raise ValueError("the independently reconstructed partitions or paired summary differ")
    details = first.paired._audit_cases(comparison, duplicate, rows, routing, budgets=BUDGETS,
                                       method_audit_options=lambda method, row: _audit_options(method, row, model, readout))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "independent_configurations_reproduced": len(rows) * len(BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification.resolve(), comparison)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"same-pause finalist holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
