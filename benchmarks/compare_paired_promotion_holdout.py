"""Compare paired promotion and disagreement selection on reserved deals 8001–8050."""

import argparse
from functools import partial
from statistics import fmean
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_frontier_scores as frontier
from benchmarks import compare_first_probe_frontier as promotion
from benchmarks import compare_paired_finalist_frontier as historical
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_equal_cap_opening_promotion_holdout import _winning_indices
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE as TERMINAL_MODE, _measure
from benchmarks.compare_matched_opening_finalist_holdout import _audit_cohort, _capture_candidate, _outcome, _probes, _summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, _references
from benchmarks.compare_opening_representatives_holdout import _audit_branch_queues
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import SENTINEL
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_probe_search import ADVANCE, OPENING_CANDIDATE_LIMIT, search_opening_probes


PAIRED = promotion.PAIRED
PRIORITY = "prefer_mean_leader_on_disagreement"
METHODS = (FROZEN, PAIRED, PRIORITY)
CAP = promotion.CAP
DEALS = list(range(8001, 8051))
RESERVED = list(range(8051, 8101))
SETTINGS = {
    **promotion.PAIRED_SETTINGS, "methods": list(METHODS), "command_control": "--fusion-two-stage",
    "disagreement_selection": {"prefer": "mean_leader_if_still_pending", "fallback": "frozen_single_board"},
    "retry_options": [], "advance_to_followup": "at_least_one_added_win_and_no_lost_wins",
}


def _inputs(verification, target):
    source, previous, refs = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    paired_proof, _ = read_file_reference(source, previous["source"]["promotion"]["verification"])
    _, scan_path, cases, routing, evidence = historical._source(paired_proof, target)
    prior_seeds = [row["seed"] for row, _, _ in cases]
    if (previous["settings"] != historical.SETTINGS or previous["reserved_validation_deals"] != DEALS
            or previous["summary"] != promotion._summary(previous["cases"])
            or [row["seed"] for row in previous["cases"]] != prior_seeds
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["fixed_finalists_checked"] != len(prior_seeds) * ADVANCE
            or receipt["staged_trials_reproduced"] != len(prior_seeds) * len(historical.METHODS)
            or _references(source, previous["source"], target) != evidence):
        raise ValueError("expected the verified historical finalist comparison and its reserved deals")
    scan = json.loads(scan_path.read_bytes())
    terminal_proof, _ = read_file_reference(scan_path, scan["inputs"]["replication"]["verification"])
    terminal_path, terminal, terminal_refs = _archive(terminal_proof, target, summary_key="summary_independently_recounted")
    linked = {name: _references(terminal_path, terminal["inputs"][name], target) for name in ("window", "frozen_manifest")}
    count, splits = _replication_plan(target, linked, terminal["splits"], terminal["historical_deals_isolated"],
                                      terminal["deals"], DEALS)
    _replication_plan(target, linked, splits, count, DEALS, RESERVED)
    if (terminal["pooled_deals"] != previous["source_deals"] or terminal["reserved_validation_deals"] != DEALS
            or set(prior_seeds).intersection(DEALS + RESERVED)):
        raise ValueError("reserved deals overlap the historical comparison")
    window, _ = read_file_reference(target, linked["window"])
    return routing, window, count, splits, {"historical_comparison": refs, "latest_terminal_cohort": terminal_refs, **linked}


def _preferred_position(first, samples):
    pending = [probe.position for probe in first if probe.pending is not None]
    groups = dict(zip(pending, samples, strict=True))
    if not pending:
        return None
    single = max(pending, key=lambda position: groups[position][0]["value"])
    mean = max(pending, key=lambda position: frontier._sample_score(promotion.MEAN, groups[position]))
    return mean if single != mean else None


def _live_trials(board, routing, model, torch, *, capture_frozen):
    captured = {}
    if capture_frozen:
        captured[FROZEN] = (*_capture_candidate(board, routing, search_opening_probes), [])
    for arm in (PAIRED, PRIORITY):
        samples = []
        preference = partial(_preferred_position, samples=samples) if arm == PRIORITY else None
        probes = partial(promotion._sampled_search, model=model, torch=torch, samples=samples,
                         promotion_scores=promotion._paired_scores, preferred_finalist=preference)
        captured[arm] = (*_capture_candidate(board, routing, probes), samples)
    return captured


def _diagnostics(captured):
    control, (choices, _), _ = captured[FROZEN]
    shortlist = [choice.index for choice in choices]
    if len(shortlist) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(shortlist):
        raise ValueError("expected the eight distinct original-coordinate candidates")
    methods, first_samples = {}, {}
    for arm, (live, (current_choices, trial), samples) in captured.items():
        if [choice.index for choice in current_choices] != shortlist or live.first.expanded_nodes != control.first.expanded_nodes:
            raise ValueError("a rule changed the original shortlist or first-stage search")
        first, second = _probes(choices, trial.first), _probes(choices, trial.second)
        chosen = None if trial.chosen is None else shortlist[trial.chosen]
        methods[arm] = {"first_attempts": first, "second_attempts": second, "selected_index": chosen}
        if arm == FROZEN:
            continue
        pending = [probe["opening_index"] for probe in first if probe["score"] is not None]
        sampled = dict(zip(pending, samples, strict=True))
        restored = [probe if probe["score"] is None else {**probe, "score": sampled[probe["opening_index"]][0]["value"]}
                    for probe in first]
        if restored != methods[FROZEN]["first_attempts"]:
            raise ValueError("paired promotion changed the first probes or their leading-board scores")
        if arm == PAIRED:
            first_samples = sampled
        elif (sampled != first_samples or first != methods[PAIRED]["first_attempts"] or second != methods[PAIRED]["second_attempts"]):
            raise ValueError("disagreement selection changed a probe, promotion or frozen finalist score")

    preferred = None
    if first_samples:
        # Recompute both rankings from the archived score representation, in shortlist order.
        active = [index for index in shortlist if index in first_samples]
        frozen = max(active, key=lambda index: first_samples[index][0]["value"])
        mean = max(active, key=lambda index: fmean(entry["value"] for entry in first_samples[index]))
        expected = (frozen, mean) if mean != frozen else tuple(
            sorted(active, key=lambda index: -first_samples[index][0]["value"])[:ADVANCE])
        actual = [entry["opening_index"] for entry in methods[PAIRED]["second_attempts"]]
        if actual != list(expected[:len(actual)]):
            raise ValueError("the actual paired promotions differ from the two rankings")
        if mean != frozen:
            preferred = mean
    pending_finalists = {entry["opening_index"] for entry in methods[PRIORITY]["second_attempts"] if entry["score"] is not None}
    usable = preferred if preferred in pending_finalists else None
    _, (_, priority_trial), priority_samples = captured[PRIORITY]
    live_position = _preferred_position(priority_trial.first, priority_samples) if first_samples else None
    if ((None if live_position is None else shortlist[live_position]) != preferred or
            methods[PRIORITY]["selected_index"] != (usable if usable is not None else methods[PAIRED]["selected_index"])):
        raise ValueError("the terminal did not prefer the surviving mean leader or follow the frozen fallback")
    counts = {method: {
        "promotion": sum(entry["score"] is not None for entry in methods[FROZEN]["first_attempts"]) if method == FROZEN
        else sum(map(len, first_samples.values())),
        "selection": sum(entry["score"] is not None for entry in trial["second_attempts"]),
    } for method, trial in methods.items()}
    return {"shortlist": shortlist, "first_stage_expanded_nodes": control.first.expanded_nodes,
            "shortlist_winning_indices": _winning_indices(choices), "methods": methods, "scored_boards": counts,
            "first_probe_samples": {str(k): v for k, v in first_samples.items()}, "mean_leader_on_disagreement": preferred,
            "applied_priority": usable}


def _terminal_case(seed, window, output, scratch, *, trace_method=FROZEN):
    scratch.write_bytes(SENTINEL)
    route, first_stage, outcome = _measure(seed, TERMINAL_MODE, window, scratch, existing_output=SENTINEL)
    if outcome["solved"]:
        path = output / "traces" / f"seed_{seed:06d}" / f"{trace_method}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = scratch.read_bytes()
        path.write_bytes(raw)
        outcome["trace"] = _reference(path, raw, output / "comparison.json")
    return {"seed": seed, "route": route, "first_stage": first_stage, "methods": {FROZEN: outcome}}


def _case(seed, routing, window, model, torch, output, scratch):
    row = _terminal_case(seed, window, output, scratch)
    route, outcome = row["route"], row["methods"][FROZEN]
    captured = _live_trials(FreeCellGame(seed=seed), routing, model, torch, capture_frozen=route == "model_branch")
    for arm, (live, _, _) in captured.items():
        measured = _outcome(row, live, output, scratch, method=arm, outside_model_control=FROZEN)
        if arm == FROZEN and measured != outcome:
            raise ValueError("live frozen model branch differs from the shipping CLI")
        row["methods"][arm] = measured
    if route == "model_branch":
        row["model_diagnostics"] = _diagnostics(captured)
    return row


def _coverage(rows):
    branches = [row for row in rows if row["route"] == "model_branch"]
    coverage = {method: {"promoted_covered_seeds": [], "scored_boards": {"promotion": 0, "selection": 0}} for method in METHODS}
    for row in branches:
        details = row["model_diagnostics"]
        winners = set(details["shortlist_winning_indices"])
        for method, trial in details["methods"].items():
            if winners.intersection(entry["opening_index"] for entry in trial["second_attempts"]):
                coverage[method]["promoted_covered_seeds"].append(row["seed"])
            for stage, count in details["scored_boards"][method].items():
                coverage[method]["scored_boards"][stage] += count
    return {"methods": coverage, "shortlist_covered_seeds": [row["seed"] for row in branches if row["model_diagnostics"]["shortlist_winning_indices"]],
            "disagreement_seeds": [row["seed"] for row in branches if row["model_diagnostics"]["mean_leader_on_disagreement"] is not None],
            "priority_applied_seeds": [row["seed"] for row in branches if row["model_diagnostics"]["applied_priority"] is not None]}


def _decision(summary):
    frozen = set(summary["methods"][FROZEN]["winning_seeds"])
    return [method for method in (PAIRED, PRIORITY) if frozen < set(summary["methods"][method]["winning_seeds"])]


def run(verification, output):
    output = output.resolve()
    target = output / "comparison.json"
    routing, window, count, splits, refs = _inputs(verification, target)
    print(f"verified {count} historical deals and locked holdout/reservation isolation", file=sys.stderr, flush=True)
    model, _, torch = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in DEALS:
            try:
                rows.append(_case(seed, routing, window, model, torch, output, scratch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared {len(rows)}/{len(DEALS)} reserved deals", file=sys.stderr, flush=True)
    summary = _summary(rows, candidate=PRIORITY, second_method=PAIRED)
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": splits, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": summary, "coverage": _coverage(rows),
            "qualified_for_followup": _decision(summary),
            "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}


def _audit_trial(row, routing, model, torch):
    board = FreeCellGame(seed=row["seed"])
    measured = _diagnostics(_live_trials(board, routing, model, torch, capture_frozen=True))
    if measured != row["model_diagnostics"]:
        raise ValueError("independent probes differ from the recorded scores, promotions or live priority")
    trials = measured["methods"]
    shortlist = measured["shortlist"]
    options = {}
    for arm, trial in trials.items():
        continuation_cap = CAP if len(trial["second_attempts"]) == ADVANCE else None
        preferred = measured["applied_priority"] if arm == PRIORITY else None
        options[arm] = {"continuation_cap": continuation_cap, "preferred_opening_index": preferred}
    queues = _audit_branch_queues(row, board, measured["first_stage_expanded_nodes"], dict.fromkeys(METHODS, shortlist), trials,
                                  probe_options=options)
    first, second = (trials[method]["second_attempts"] for method in (FROZEN, PAIRED))
    return [p["opening_index"] for p in first] != [p["opening_index"] for p in second], queues


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical holdout comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["historical_comparison"]["verification"])
    routing, _, count, splits, refs = _inputs(verification, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != splits or [row["seed"] for row in report["cases"]] != DEALS):
        raise ValueError("the evaluation differs from the locked settings or reserved seeds")
    model, _, torch = routing._opening_models()
    audit = partial(_audit_trial, routing=routing, model=model, torch=torch)
    changed, queues, traces = _audit_cohort(comparison, report, reproduction, candidate=PRIORITY, check_trial=audit, second_method=PAIRED)
    if report["coverage"] != _coverage(report["cases"]) or report["qualified_for_followup"] != _decision(report["summary"]):
        raise ValueError("the verified outcomes disagree with the coverage or predeclared followup criterion")
    branches = len(report["summary"]["model_branch_seeds"])
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "cli_controls_recorded": len(DEALS), "candidate_trials_recorded": len(DEALS) * (len(METHODS) - 1),
            "fixed_shortlist_searches_reproduced": branches * OPENING_CANDIDATE_LIMIT, "selected_queues_reproduced": queues,
            "byte_identical_files": traces + 1, "winning_traces_exact_replayed": traces, "changed_promotion_seeds": changed,
            "qualified_for_followup": report["qualified_for_followup"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified historical paired finalist comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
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
        print(f"paired promotion holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
