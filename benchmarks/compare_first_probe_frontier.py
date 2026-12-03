"""Compare frozen single-board, three-board and paired opening promotions."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_finalist_frontier_successors as baseline
from benchmarks import compare_finalist_frontier_scores as frontier
from benchmarks.analyze_opening_first_probe_cli_successors import _branch_expansions
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_matched_opening_finalist_holdout import _capture_candidate, _probes
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import (
    ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes,
)
from solver import solve
from trace_io import move_to_dict


SINGLE, MEAN = METHODS = (frontier.SINGLE, frontier.MEAN)
PAIRED = "single_leader_with_mean_leader"
CAP = baseline.TARGET_NODES
SETTINGS = {
    **baseline.SCAN_SETTINGS, "first_score_rules": list(METHODS), "second_score_rule": SINGLE,
    "first_probe_nodes": FIRST_PROBE_NODES, "second_probe_nodes": SECOND_PROBE_NODES,
    "branch_nodes": FALLBACK_NODES, "candidate_limit": OPENING_CANDIDATE_LIMIT, "finalists": ADVANCE,
    "sample_size": frontier.SAMPLE_SIZE, "tie_break": "original_shortlist_order",
}
PAIRED_SETTINGS = {
    **SETTINGS, "first_score_rules": [*METHODS, PAIRED],
    "paired_promotion": {"first": "single_leader", "second_on_agreement": "single_runner_up", "second_on_disagreement": "mean_leader"},
}


def _result(result):
    return {**asdict(result), "moves": list(map(move_to_dict, result.moves))}


def _paired_scores(samples):
    # The search callback sorts by descending score. Return scores encoding promotion order.
    order = sorted(range(len(samples)), key=lambda index: -samples[index][0]["value"])
    if len(order) > 1:
        mean_leader = max(range(len(samples)), key=lambda index: frontier._sample_score(MEAN, samples[index]))
        if mean_leader != order[0]:
            order.remove(mean_leader)
            order.insert(1, mean_leader)
    scores = [0.0] * len(samples)
    for rank, index in enumerate(order):
        scores[index] = -float(rank)
    return scores


def _sampled_search(boards, score_nodes, *, model, torch, samples, promotion_scores, pause_scorers=None, **options):
    def score_pauses(pauses):
        groups = frontier._samples(pauses, model, torch)
        samples.extend(groups)
        return promotion_scores(groups)

    scorers = {**(pause_scorers or {}), FIRST_PROBE_NODES: score_pauses}
    return search_opening_probes(boards, score_nodes, pause_scorers=scorers, **options)


def _trial(choices, search, row, scan, source, target):
    first, second = _probes(choices, search.first), _probes(choices, search.second)
    if (search.phase, search.limit, search.spent, len(first), len(second)) != (
            "continuation", CAP, FALLBACK_NODES, OPENING_CANDIDATE_LIMIT, ADVANCE):
        raise ValueError("the trial did not run the common two-stage continuation schedule")
    order = sorted((entry for entry in first if entry["score"] is not None), key=lambda entry: -entry["score"])
    rank = [entry["opening_index"] for entry in order]
    promoted = [entry["opening_index"] for entry in second]
    chosen = choices[search.chosen].index
    finalists = [entry for entry in second if entry["score"] is not None]
    positions = {choice.index: position for position, choice in enumerate(choices)}
    winner = min(finalists, key=lambda entry: (-entry["score"], positions[entry["opening_index"]]))
    if promoted != rank[:ADVANCE] or chosen != winner["opening_index"]:
        raise ValueError("the selected or promoted queue differs from its scores and original tie order")
    selected = scan["scan"]["successors"][chosen - 1]
    outcome = _result(search.result)
    expected = selected["outcome"]
    if expected != {**outcome, **({"trace": expected["trace"]} if outcome["solved"] else {})}:
        raise ValueError("the resumed queue differs from its independently verified fixed-cap original-coordinate search")
    if outcome["solved"]:
        outcome["trace"] = _reference(*read_file_reference(source, expected["trace"]), target)
    trial = {"first_attempts": first, "second_attempts": second, "selected_index": chosen}
    if _branch_expansions(trial, outcome["expanded_nodes"]) != search.expanded:
        raise ValueError("the actual expansions do not match the eight probe queues")
    wins = row["model_diagnostics"]["shortlist_winning_indices"]
    return {**trial, "ranked_indices": rank, "promoted_winning_indices": [index for index in promoted if index in wins],
            "branch_expanded_nodes": search.expanded, "outcome": outcome}


def _measure(scan, row, routing, model, torch, source, target, *, include_paired=False):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    live, captured = _capture_candidate(board, routing, search_opening_probes)
    if captured is None or live.first.expanded_nodes != scan["first_stage_expanded_nodes"]:
        raise ValueError("the frozen root search did not reproduce the archived model branch")
    choices, control = captured
    indices = [choice.index for choice in choices]
    details = row["model_diagnostics"]
    if (indices != details["shortlist"] or len({choice.symmetry_class for choice in choices}) != len(indices)
            or details["shortlist_winning_indices"] != [index for index in indices if index in scan["scan"]["solving_indices"]]):
        raise ValueError("the original shortlist, coordinates or winning labels changed")
    single = _trial(choices, control, row, scan, source, target)
    if (any(single[key] != expected for key, expected in details["methods"][FROZEN].items())
            or live.first.expanded_nodes + single["branch_expanded_nodes"] != row["methods"][FROZEN]["total_expanded_nodes"]):
        raise ValueError("the live single-board baseline differs from the verified terminal baseline")
    sampled = []

    def score(_budget, nodes):
        return score_pending_openings(nodes, model, torch)

    candidate = _sampled_search((choice.board for choice in choices), score, model=model, torch=torch, samples=sampled,
                                promotion_scores=lambda groups: [frontier._sample_score(MEAN, group) for group in groups])
    mean = _trial(choices, candidate, row, scan, source, target)
    scored = (probe["opening_index"] for probe in mean["first_attempts"] if probe["score"] is not None)
    samples = dict(zip(scored, sampled, strict=True))
    restored = [probe if probe["score"] is None else {**probe, "score": samples[probe["opening_index"]][0]["value"]}
                for probe in mean["first_attempts"]]
    if restored != single["first_attempts"]:
        raise ValueError("sampling three boards changed the first probes or their leading-board scores")
    trials = {SINGLE: single, MEAN: mean}
    if include_paired:
        paired_samples = []
        search = _sampled_search((choice.board for choice in choices), score, model=model, torch=torch, samples=paired_samples,
                                 promotion_scores=_paired_scores)
        paired = _trial(choices, search, row, scan, source, target)
        if paired_samples != sampled or [entry["opening_index"] for entry in paired["first_attempts"]] != indices:
            raise ValueError("the paired rule did not use the same first-probe samples")
        single_order, mean_leader = single["ranked_indices"], mean["ranked_indices"][0]
        expected = single_order[:2] if mean_leader == single_order[0] else [single_order[0], mean_leader]
        if [entry["opening_index"] for entry in paired["second_attempts"]] != expected:
            raise ValueError("the two live promotions differ from the independently ranked controls")
        trials[PAIRED] = paired
    for method, trial in trials.items():
        trial["scored_boards"] = {
            "promotion": len(samples) if method == SINGLE else sum(map(len, samples.values())),
            "selection": sum(probe["score"] is not None for probe in trial["second_attempts"]),
        }
    return {"seed": seed, "shortlist": indices, "shortlist_winning_indices": details["shortlist_winning_indices"],
            "first_stage_expanded_nodes": live.first.expanded_nodes, "first_probe_samples": {str(k): v for k, v in samples.items()},
            "methods": trials}


def _summary(rows, *, methods=METHODS):
    baseline_wins = {row["seed"] for row in rows if row["methods"][SINGLE]["outcome"]["solved"]}
    results = {}
    for method in methods:
        trials = [row["methods"][method] for row in rows]
        wins = {row["seed"] for row, trial in zip(rows, trials, strict=True) if trial["outcome"]["solved"]}
        results[method] = {
            "winning_seeds": sorted(wins), "added_wins": sorted(wins - baseline_wins), "lost_wins": sorted(baseline_wins - wins),
            "promoted_winning_seeds": [row["seed"] for row, trial in zip(rows, trials, strict=True) if trial["promoted_winning_indices"]],
            "promoted_winning_coordinates": sum(len(trial["promoted_winning_indices"]) for trial in trials),
            "branch_expanded_nodes": sum(trial["branch_expanded_nodes"] for trial in trials),
            "scored_boards": {stage: sum(trial["scored_boards"][stage] for trial in trials) for stage in ("promotion", "selection")},
        }
    return {"shortlist_covered_seeds": [row["seed"] for row in rows if row["shortlist_winning_indices"]], "methods": results}


def _comparison(verification, target, *, include_paired=False):
    source, scanned, archived, routing, refs = baseline.load_verified_scan(verification, target)
    model, _, torch = routing._opening_models()
    rows = [_measure(scan, row, routing, model, torch, source, target, include_paired=include_paired)
            for scan, (_, row) in zip(scanned, archived, strict=True)]
    methods = (*METHODS, PAIRED) if include_paired else METHODS
    settings = PAIRED_SETTINGS if include_paired else SETTINGS
    return {"source": refs, "settings": settings, "source_deals": baseline.SOURCE_DEALS,
            "reserved_validation_deals": baseline.RESERVED, "cases": rows, "summary": _summary(rows, methods=methods)}


def _paired_comparison(verification, target):
    previous, archive, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    if (receipt["reservation_disjointness_verified"] is not True
            or receipt["staged_trials_reproduced"] != len(archive["cases"]) * len(METHODS)):
        raise ValueError("expected the verified two-rule promotion comparison")
    scan, _ = read_file_reference(previous, archive["source"]["verification"])
    report = _comparison(scan, target, include_paired=True)
    controls = [{**row, "methods": {method: row["methods"][method] for method in METHODS}} for row in report["cases"]]
    archive["source"] = _references(previous, archive["source"], target)
    for row in archive["cases"]:
        for trial in row["methods"].values():
            outcome = trial["outcome"]
            if outcome["solved"]:
                outcome["trace"] = _reference(*read_file_reference(previous, outcome["trace"]), target)
    if archive != {**report, "settings": SETTINGS, "cases": controls, "summary": _summary(controls)}:
        raise ValueError("the existing two rules differ from the verified comparison")
    return {**report, "previous_promotion_comparison": evidence}


def _audit_selected_queues(comparison, cases):
    traces, queues = set(), 0
    for row in cases:
        game = FreeCellGame(seed=row["seed"])
        legal = game.generate_legal_moves()
        selected = {}
        for trial in row["methods"].values():
            index, outcome = trial["selected_index"], trial["outcome"]
            if index not in selected:
                child = game.clone()
                if not child.apply_move(legal[index - 1]):
                    raise ValueError("a selected opening failed original-coordinate replay")
                selected[index] = _result(solve(child, CAP, PROBE_DEPTH, collapse_symmetries=True))
            if selected[index] != {key: value for key, value in outcome.items() if key != "trace"}:
                raise ValueError("a selected queue differs from the fresh fixed-cap solve")
            if outcome["solved"]:
                path, _ = read_file_reference(comparison, outcome["trace"])
                if path not in traces:
                    _replay_winner(path, row["seed"], CAP, 1, {**outcome, "opening": move_to_dict(legal[index - 1]),
                                                             "path_length": len(outcome["moves"]) + 1})
                    traces.add(path)
        queues += len(selected)
    return {"selected_queues_reproduced": queues, "winning_traces_exact_replayed": len(traces)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical comparisons")
    report = json.loads(raw)
    if "previous_promotion_comparison" in report:
        verification, _ = read_file_reference(comparison, report["previous_promotion_comparison"]["verification"])
        rebuilt = _paired_comparison(verification, comparison)
    else:
        verification, _ = read_file_reference(comparison, report["source"]["verification"])
        rebuilt = _comparison(verification, comparison)
    if report != rebuilt:
        raise ValueError("live probes do not reproduce the recorded ranking, coverage or cost")
    cases = report["cases"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "staged_trials_reproduced": sum(len(row["methods"]) for row in cases), **_audit_selected_queues(comparison, cases)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 7901–8000 full successor scan")
    task.add_argument("--paired-promotion", type=Path, help="verified single-board versus three-board promotion comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None or args.paired_promotion is not None:
            target = comparison
            if args.output_dir.exists():
                raise FileExistsError(args.output_dir)
            result = (_comparison(args.verification, comparison) if args.verification is not None
                      else _paired_comparison(args.paired_promotion, comparison))
            args.output_dir.mkdir(parents=True, exist_ok=False)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"first-probe frontier comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
