"""Compare locked 40-only and joint finalist selection on untouched deals 8801–8850."""

import argparse
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_joint_rank_narrow_window_replication as pool
from benchmarks import compare_narrow_window_later_finalist_probes as late
from benchmarks import compare_narrow_window_opening_representatives as reps
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks import compare_single_score_finalists as prior
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import FIRST_PROBE_NODES


DEALS, RESERVED = pool.RESERVED, list(range(8851, 8901))
CONTROL, CANDIDATE = prior.CONTROL, "score_40"
BUDGETS = dict.fromkeys((CONTROL, CANDIDATE), FIRST_STAGE_NODES)
PROBE = prior.PROBE
SETTINGS = {**late.SETTINGS, "scope": "first_independent_50_single_score", "methods": list(BUDGETS),
            "scoring_pause_nodes": [ranks.EARLIER, PROBE], "selected_queue_caps": {str(PROBE): late.CAPS[str(PROBE)]},
            "selection": "current_tail_window_then_frozen_promotion", "gate": "keep_all_control_wins_and_add_a_win"}


def _cohort(review_source, report, routing, target):
    source, archive = review_source, report
    for key in ("promotion_slot_comparison", "representative_comparison", "failed_opening_scan", "dual_route_comparison"):
        source, raw = read_file_reference(source, archive["inputs"][key]["report"])
        archive = json.loads(raw)
    pooled_proof, _ = read_file_reference(source, archive["inputs"]["pooled_holdout"]["verification"])
    pooled_source, pooled, evidence = _archive(pooled_proof, target, summary_key="pooled_summary_independently_recounted")
    first_proof, _ = read_file_reference(pooled_source, pooled["inputs"]["first_holdout"]["verification"])
    prior_routing, _, _, count, fit, previous, refs = pool._inputs(first_proof, pooled_source)
    if (
        pooled != pool._report(refs, count, fit, previous, pooled["cases"])
        or pooled["reserved_validation_deals"] != DEALS
        or not same_file_path(routing.input_paths[1], prior_routing.input_paths[1])
    ):
        raise ValueError("the previously reserved 50 deals or the frozen routing lineage changed")
    window_report = routing.input_paths[1]
    manifest = {"frozen_manifest": json.loads(window_report.read_bytes())["inputs"]["frozen_manifest"]}
    history, split = _replication_plan(window_report, manifest, fit, count, pooled["deals"], DEALS)
    _replication_plan(window_report, manifest, split, history, DEALS, RESERVED)
    return history, split, evidence


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    review_proof, _ = read_file_reference(source, report["inputs"]["observation_joint_comparison"]["verification"])
    review_source, review_report, _ = _archive(review_proof, target, summary_key="summary_independently_recounted")
    fit_proof, _ = read_file_reference(review_source, review_report["inputs"]["frozen_readout_comparison"]["verification"])
    routing, model, readout, _, refs = late._inputs(fit_proof, review_source)
    actual_path, weights = read_file_reference(source, report["inputs"]["locked_40_readout"])
    weights_path, _ = read_file_reference(review_source, refs["locked_readout"])
    locked_path, locked_bytes = read_file_reference(source, report["selection"])
    historical, review = report["historical"], report["observation"]
    selection = json.loads(locked_bytes)
    if (
        report["settings"] != prior.SETTINGS or report["selected_method"] != CANDIDATE
        or selection != prior._select(historical["summary"]) or selection["selected_method"] != CANDIDATE
        or not set(review["summary"][CONTROL]["original_panel_winning_seeds"]) <= set(review["summary"][CANDIDATE]["original_panel_winning_seeds"])
        or report["reserved_validation_deals"] != DEALS or not same_file_path(actual_path, weights_path)
        or receipt["selection_reproduced_before_observation"] is not True or receipt["reservation_disjointness_verified"] is not True
        or receipt["historical_trials_reproduced"] != sum(len(row["panels"]) for row in historical["cases"]) * len(prior.METHODS)
        or receipt["observation_trials_reproduced"] != sum(len(row["panels"]) for row in review["cases"])
    ):
        raise ValueError("expected the historically locked single-score finalist and preservation of prior observed wins")
    history, split, previous = _cohort(review_source, review_report, routing, target)
    earlier_fit = json.loads(weights)["training_seeds"]
    updated_fit = split["updated_readout_training_deals"]
    historical_seeds = {row["seed"] for row in historical["cases"]}
    review_seeds = {row["seed"] for row in review["cases"]}
    if (set(earlier_fit + updated_fit) | historical_seeds | review_seeds).intersection(DEALS + RESERVED):
        raise ValueError("the new or reserved deal range intersects score fitting or policy selection")
    return routing, model, readout, history, {**split, "locked_40_training_deals": earlier_fit}, {
        "locked_policy_comparison": evidence, "previous_verified_reservation": previous,
        "locked_40_readout": _reference(actual_path, weights, target), "selection": _reference(locked_path, locked_bytes, target),
    }


def _search(model, readout, measured, method):
    options = {}
    if method == CANDIDATE:
        def earlier_only(_positions, earlier, _later):
            return earlier
        options["combine_finalist_scores"] = earlier_only
    return ranks._search(model, readout, measured, second_probe_nodes=PROBE, **options)


def _diagnostics(board, trial, model, readout, updated, method, *, independent):
    if trial["route"] != routes.MODEL:
        return {"updated_20": {}, "observations": {}, "rankings": {}}
    probes, outcome = trial["probes"], trial["outcome"]
    phase = outcome["opening_probe_phase"]
    promoted = [attempt["opening_index"] for attempt in probes["second_attempts"]]
    expected = ranks.equal._promoted(trial, updated, ranks.equal.LEARNED_THREE)
    if promoted != (expected[:len(promoted)] if phase == "second_probe_win" else expected):
        raise ValueError("a finalist scoring rule changed the fixed 20-node promotion")
    observations = pauses._pauses(pauses._children(board, promoted), promoted, model, independent=independent,
                                 probe_limits=(ranks.EARLIER, PROBE), finalist_readout=readout)
    if phase == "continuation":
        cap = FALLBACK_NODES - len(probes["first_attempts"]) * FIRST_PROBE_NODES - len(promoted) * (PROBE - FIRST_PROBE_NODES) + PROBE
        rankings = ranks._rankings(observations, probes["shortlist"], second_probe_nodes=PROBE)
        order = rankings["joint" if method == CONTROL else str(ranks.EARLIER)]
        scores = ({index: -position for position, index in enumerate(order, 1)} if method == CONTROL else
                  {row["opening_index"]: row["learned"] for row in observations[str(ranks.EARLIER)]})
        if (outcome["node_limit"], outcome["opening_nodes_allocated"]) != (cap, FALLBACK_NODES) or (
            not order or probes["selected_index"] != order[0]
        ):
            raise ValueError("the selected finalist or budget changed")
        for attempt in probes["second_attempts"]:
            score = scores.get(attempt["opening_index"]) if attempt["pause_source"] is not None else None
            actual = attempt["score"]
            if (actual != score if actual is None or score is None else not isclose(actual, score, rel_tol=0, abs_tol=1e-6)):
                raise ValueError("the live finalist scores differ from the independently rebuilt observations")
    else:
        rankings = {}
    return {"updated_20": updated, "observations": observations, "rankings": rankings}


def _case(seed, routing, model, readout, output):
    board = FreeCellGame(seed=seed)
    trials, diagnostics, shared = {}, {}, defaultdict(list)
    for method in BUDGETS:
        measured = {}
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(model, readout, measured, method),
                                               get_choices=reps._rightmost_choices)
        diagnostics[method] = _diagnostics(board, trial, model, readout, _scores(trial, measured), method, independent=False)
        if result.solved:
            outcome = trial["outcome"]
            key = (outcome["node_limit"], outcome["search_start_step"])
            splits._record_path(output, seed, method, trial, result, opening, shared[key])
        trials[method] = trial
    return {"seed": seed, "methods": trials, "diagnostics": diagnostics}


def _summary(rows):
    changes = []
    for row in rows:
        control, candidate = (row["methods"][method] for method in BUDGETS)
        if any(control[key] != candidate[key] for key in ("first_stage", "first_stage_expanded_nodes", "route")):
            raise ValueError("the finalist scorer changed the pre-model route")
        if control["route"] != routes.MODEL:
            if control != candidate:
                raise ValueError("a result outside the model route differs")
            continue
        first, second = control["probes"], candidate["probes"]
        before, after = row["diagnostics"][CONTROL], row["diagnostics"][CANDIDATE]
        if (any(first[key] != second[key] for key in ("shortlist", "first_attempts")) or
                before["updated_20"] != after["updated_20"] or before["observations"] != after["observations"]):
            raise ValueError("the contender changed the shortlist, first scorer or finalist pause results")
        if first["selected_index"] != second["selected_index"]:
            changes.append(row["seed"])
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pair = summary["pairs_vs_control"][CANDIDATE]
    return {**summary, "changed_finalist_seeds": changes, "qualifies_for_followup": bool(pair["candidate_only"] and not pair["control_only"])}


def _report(refs, history, fit, rows):
    if [row["seed"] for row in rows] != DEALS:
        raise ValueError("the independent 50-deal cohort is incomplete or out of order")
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": history, "splits": fit, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def run(proof, target):
    routing, model, readout, history, fit, refs = _inputs(proof, target)
    target.parent.mkdir(parents=True, exist_ok=False)
    print(f"locked both scorers and isolated 50 new deals from {history} prior deals", file=sys.stderr, flush=True)
    rows = []
    for seed in DEALS:
        rows.append(_case(seed, routing, model, readout, target.parent))
        if len(rows) % 10 == 0:
            print(f"compared both scores on {len(rows)}/{len(DEALS)} new deals", file=sys.stderr, flush=True)
    return _report(refs, history, fit, rows)


def _audit_options(method, row, model, readout):
    trial, recorded = row["methods"][method], row["diagnostics"][method]
    if _diagnostics(FreeCellGame(seed=row["seed"]), trial, model, readout, recorded["updated_20"], method, independent=True) != recorded:
        raise ValueError("the independent finalist observations or scores differ")
    measured = {}
    search = _search(model, readout, measured, method)
    def recheck(boards, frozen, **options):
        result = search(boards, frozen, **options)
        if _scores(trial, measured) != recorded["updated_20"]:
            raise ValueError("the independently rebuilt first-probe scores differ")
        return result
    return {"run_probes": recheck, "get_choices": reps._rightmost_choices, "second_probe_nodes": PROBE,
            "advance": ranks.three.COUNT, "promoted_opening_indices": ranks.equal._promoted(
                trial, recorded["updated_20"], ranks.equal.LEARNED_THREE) if trial["route"] == routes.MODEL else None}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical holdout reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["locked_policy_comparison"]["verification"])
    routing, model, readout, history, fit, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if report != _report(refs, history, fit, rows):
        raise ValueError("the verified settings, splits or paired results differ")
    details = paired._audit_cases(comparison, duplicate, rows, routing, budgets=BUDGETS,
                                  method_audit_options=lambda method, row: _audit_options(method, row, model, readout))
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "reservation_disjointness_verified": True,
            "independent_configurations_reproduced": len(rows) * len(BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified historical selection and observation preservation")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", required=True, type=Path)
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
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"single-score independent holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
