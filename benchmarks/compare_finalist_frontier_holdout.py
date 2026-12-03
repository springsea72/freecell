"""Test three-board mean finalist scoring on reserved deals."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_frontier_scores as historical
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_equal_cap_opening_promotion_holdout import _winning_indices
from benchmarks.compare_matched_opening_finalist_holdout import _audit_cohort, _capture_candidate, _outcome, _probes, _summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, METHODS as CONTROLS, _case, _diagnose_branch, _references
from benchmarks.compare_opening_representatives_holdout import _audit_branch_queues
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_fusion import opening_probe_candidates
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes
from solver import solve_with_continuation


CANDIDATE = "frozen_20_frontier_mean_3"
METHODS = (*CONTROLS, CANDIDATE)
DEALS = historical.RESERVED
NEXT_DEALS = list(range(7951, 8001))
TARGET_NODES = historical.TARGET_NODES
SUMMARY_KEY = "summary_independently_recounted"
SETTINGS = {"terminal_controls": list(CONTROLS), "candidate": CANDIDATE, "candidate_first_score": FROZEN,
            "candidate_final_rule": historical.MEAN, "sample_size": historical.SAMPLE_SIZE, "final_cap": TARGET_NODES,
            "first_probe_nodes": FIRST_PROBE_NODES, "second_probe_nodes": SECOND_PROBE_NODES,
            "finalists": ADVANCE, "candidate_limit": OPENING_CANDIDATE_LIMIT,
            "readout_sha256": MATCHED_OPENING_READOUT_SHA256, "first_stage_nodes": FIRST_STAGE_NODES,
            "branch_nodes": FALLBACK_NODES, "tail_expansions": FUSION_TAIL_EXPANSIONS, "retry_options": []}


def _inputs(verification, target):
    path, report, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    previous_proof, _ = read_file_reference(path, report["inputs"]["promotion_holdouts"]["verification"])
    cases, contexts, refs = historical._inputs(previous_proof, path)
    seeds = [row["seed"] for _, row, _ in cases]
    selected = report["summary"]["first_scores"][FROZEN]["rules"][historical.MEAN]
    if (report["inputs"] != refs or report["settings"] != historical.SETTINGS or report["deals"] != seeds
            or [row["seed"] for row in report["cases"]] != seeds or report["reserved_validation_deals"] != DEALS
            or report["summary"] != historical._summary(report["cases"]) or selected["lost_wins"] or not selected["added_wins"]
            or receipt["continuations_checked"] != len(seeds) * len(CONTROLS) * len(historical.RULES)
            or receipt["terminal_baselines_checked"] != len(seeds) * len(CONTROLS)
            or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("the holdout expects the verified finalist comparison and its locked mean rule")
    previous_path, payload = read_file_reference(path, refs["promotion_holdouts"]["report"])
    previous = json.loads(payload)
    models = {key: _references(previous_path, previous["inputs"][key], target) for key in ("window", "fit", "frozen_manifest")}
    count, splits = _replication_plan(target, models, previous["splits"], previous["historical_deals_isolated"], previous["deals"], DEALS)
    _replication_plan(target, models, splits, count, DEALS, NEXT_DEALS)
    if count != 4150 or set(seeds).intersection(DEALS + NEXT_DEALS):
        raise ValueError("the holdout or its next reservation overlaps the historical comparison")
    window, _ = read_file_reference(target, models["window"])
    fit, _ = read_file_reference(target, models["fit"])
    return window, fit, dict(zip(CONTROLS, contexts, strict=True)), count, splits, {
        "historical_comparison": evidence, "previous_holdout": _reference(previous_path, payload, target), **models,
    }


def _scored_counts(trials, samples):
    counts = {method: sum(probe["score"] is not None for probe in trials[method]["second_attempts"]) for method in CONTROLS}
    return {**counts, CANDIDATE: sum(len(sample) for sample in samples.values())}


def _branch_details(captured, sampled, controls, first_expanded):
    choices, search = captured
    indices = [choice.index for choice in choices]
    frozen = controls["methods"][FROZEN]
    first, second = _probes(choices, search.first), _probes(choices, search.second)
    samples = dict(zip((str(probe["opening_index"]) for probe in second if probe["score"] is not None), sampled, strict=True))
    restored = [probe if probe["score"] is None else {**probe, "score": samples[str(probe["opening_index"])][0]["value"]}
                for probe in second]
    if (len(indices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(indices)
            or indices != controls["shortlist"] or first != frozen["first_attempts"] or restored != frozen["second_attempts"]):
        raise ValueError("the mean rule changed the shortlist, first probes or underlying finalist queues")
    trial = {"first_attempts": first, "second_attempts": second,
             "selected_index": None if search.chosen is None else indices[search.chosen]}
    trials = {**controls["methods"], CANDIDATE: trial}
    return {**controls, "methods": trials, "first_stage_expanded_nodes": first_expanded,
            "candidate_finalist_samples": samples, "finalist_boards_scored": _scored_counts(trials, samples),
            "shortlist_winning_indices": _winning_indices(choices)}


def _coverage(rows):
    branches = [row for row in rows if row["route"] == "model_branch"]
    coverage, scored = {}, {}
    for method in METHODS:
        covered, boards = [], 0
        for row in branches:
            details = row["model_diagnostics"]
            advanced = {probe["opening_index"] for probe in details["methods"][method]["second_attempts"]}
            if advanced.intersection(details["shortlist_winning_indices"]):
                covered.append(row["seed"])
            boards += details["finalist_boards_scored"][method]
        coverage[method], scored[method] = covered, boards
    return {"shortlist_covered_seeds": [row["seed"] for row in branches if row["model_diagnostics"]["shortlist_winning_indices"]],
            "promoted_covered_seeds": coverage, "finalist_boards_scored": scored}


def run(verification, output):
    output = output.resolve()
    target = output / "comparison.json"
    window, fit, routing, count, splits, refs = _inputs(verification, target)
    value, _, torch = routing[FROZEN]._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in DEALS:
            try:
                row = _case(seed, window, fit, output, scratch)
                sampled = []

                def score_pauses(pauses):
                    samples = historical._samples(pauses, value, torch)
                    sampled.extend(samples)
                    return [historical._sample_score(historical.MEAN, sample) for sample in samples]

                probes = partial(search_opening_probes, pause_scorers={SECOND_PROBE_NODES: score_pauses})
                live, captured = _capture_candidate(FreeCellGame(seed=seed), routing[FROZEN], probes)
                row["methods"][CANDIDATE] = _outcome(row, live, output, scratch, method=CANDIDATE)
                if captured is not None:
                    controls = _diagnose_branch(row, routing, target)
                    row["model_diagnostics"] = _branch_details(captured, sampled, controls, live.first.expanded_nodes)
                rows.append(row)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared frontier means on {len(rows)}/{len(DEALS)} reserved deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": splits, "deals": DEALS,
            "reserved_validation_deals": NEXT_DEALS, "cases": rows, "summary": _summary(rows, candidate=CANDIDATE),
            "coverage": _coverage(rows), "terminal_trials_checked": len(rows) * len(CONTROLS), "candidate_trials_checked": len(rows),
            "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}


def _audit_samples(trial, choices, value, torch):
    pauses = []
    pending = [entry for entry in trial["second_attempts"] if entry["score"] is not None]
    for entry in pending:
        child = choices[entry["opening_index"]].board
        _, queue = solve_with_continuation(child, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True)
        if queue is None:
            raise ValueError("a recorded finalist did not pause at the first probe")
        captured = []
        result = queue.resume(SECOND_PROBE_NODES, on_pause=captured.append)
        pause, = captured
        if (result.reason, result.expanded_nodes) != (entry["reason"], entry["expanded_nodes"]):
            raise ValueError("independent finalist probe returned a different pause or expansion count")
        pauses.append(pause)
    samples = historical._samples(pauses, value, torch)
    if [historical._sample_score(historical.MEAN, records) for records in samples] != [entry["score"] for entry in pending]:
        raise ValueError("the mean scores disagree with the independently sampled finalist queues")
    return {str(entry["opening_index"]): records for entry, records in zip(pending, samples, strict=True)}


def _audit_trial(row, models):
    board = FreeCellGame(seed=row["seed"])
    choices = opening_probe_candidates(board, *models)
    shortlist = [choice.index for choice in choices]
    details = row["model_diagnostics"]
    trials = details["methods"]
    if (len(shortlist) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(shortlist)
            or details["shortlist"] != shortlist or trials.keys() != set(METHODS)
            or details["shortlist_winning_indices"] != _winning_indices(choices)):
        raise ValueError("the verified shortlist, candidate coordinates or winning labels differ")
    value, _, torch = models
    candidate = trials[CANDIDATE]
    samples = _audit_samples(candidate, {choice.index: choice for choice in choices}, value, torch)
    restored = [probe if probe["score"] is None else {**probe, "score": samples[str(probe["opening_index"])][0]["value"]}
                for probe in candidate["second_attempts"]]
    if (candidate["first_attempts"] != trials[FROZEN]["first_attempts"] or restored != trials[FROZEN]["second_attempts"]
            or samples != details["candidate_finalist_samples"] or details["finalist_boards_scored"] != _scored_counts(trials, samples)):
        raise ValueError("the mean rule changed the frozen probes, sampled boards or scoring cost")
    for method, trial in trials.items():
        outcome = row["methods"][method]
        if (outcome["opening_probe_phase"] == "continuation" and len(trial["second_attempts"]) == ADVANCE
                and outcome["node_limit"] != TARGET_NODES):
            raise ValueError("a complete probe schedule did not leave the common final cap")
    checked = _audit_branch_queues(row, board, details["first_stage_expanded_nodes"], dict.fromkeys(METHODS, shortlist), trials)
    return candidate["selected_index"] != trials[FROZEN]["selected_index"], checked


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical holdout reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["historical_comparison"]["verification"])
    _, _, routing, count, splits, refs = _inputs(verification, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["historical_deals_isolated"] != count
            or report["splits"] != splits or report["deals"] != DEALS or [row["seed"] for row in rows] != DEALS
            or report["reserved_validation_deals"] != NEXT_DEALS or report["terminal_trials_checked"] != len(DEALS) * len(CONTROLS)
            or report["candidate_trials_checked"] != len(DEALS)):
        raise ValueError("holdout settings, evidence or reserved deals changed")
    check_trial = partial(_audit_trial, models=routing[FROZEN]._opening_models())
    changed, selected, traces = _audit_cohort(comparison, report, reproduction, candidate=CANDIDATE, check_trial=check_trial)
    coverage = _coverage(rows)
    if report["coverage"] != coverage or changed != report["summary"]["pairs"][f"{CANDIDATE}_vs_{FROZEN}"]["changed_opening_seeds"]:
        raise ValueError("the independently checked selection, promotion coverage or scoring cost differs")
    branches = len(report["summary"]["model_branch_seeds"])
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            SUMMARY_KEY: True, "reservation_disjointness_verified": True, "byte_identical_files": 1 + traces,
            "terminal_trials_reproduced": report["terminal_trials_checked"], "candidate_trials_reproduced": report["candidate_trials_checked"],
            "fixed_shortlist_searches_reproduced": branches * OPENING_CANDIDATE_LIMIT, "selected_queues_reproduced": selected,
            "model_branch_arms_checked": branches * len(METHODS), "winning_traces_exact_replayed": traces,
            "finalist_boards_scored": coverage["finalist_boards_scored"], "changed_opening_seeds_vs_frozen": changed,
            "failed_outputs_preserved": report["failed_outputs_preserved"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 49-deal finalist frontier comparison")
    task.add_argument("--compare-to", type=Path, help="independently reproduced comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"finalist frontier holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
