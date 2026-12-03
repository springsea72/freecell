"""Compare single-board and three-board frozen scores on the same finalists."""

import argparse
import json
from pathlib import Path
from statistics import fmean
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_equal_cap_opening_promotion_holdout as holdout
from benchmarks import compare_equal_cap_opening_promotions as historical
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_opening_first_probe_cli_successors import _branch_expansions
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_holdout import _probes
from benchmarks.compare_opening_class_representatives import _scores
from benchmarks.compare_opening_first_probe_readout_cli import METHODS
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.compare_opening_queue_mean import pending_sample
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import opening_probe_candidates, score_pending_openings
from opening_probe_search import (
    ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes,
)
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


SINGLE, MEAN, MAXIMUM = RULES = ("single", "frontier_mean_3", "frontier_max_3")
SAMPLE_SIZE = 3
TARGET_NODES = historical.TARGET_NODES
RESERVED = holdout.RESERVED_DEALS
SETTINGS = {"first_scores": list(METHODS), "readout_sha256": holdout.MATCHED_OPENING_READOUT_SHA256,
            "final_rules": list(RULES), "sample_size": SAMPLE_SIZE, "tie_break": "original_shortlist_order",
            "candidate_limit": OPENING_CANDIDATE_LIMIT, "first_probe_nodes": FIRST_PROBE_NODES,
            "second_probe_nodes": SECOND_PROBE_NODES, "finalists": ADVANCE, "branch_nodes": FALLBACK_NODES,
            "continuation_cap": TARGET_NODES, "branch_depth": PROBE_DEPTH, "collapse_symmetries": True}


def _inputs(verification, target):
    source, latest, evidence = _archive(verification, target, summary_key=holdout.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    first_proof, _ = read_file_reference(source, latest["inputs"]["first_promotion_holdout"]["verification"])
    history_proof, _ = read_file_reference(source, latest["inputs"]["historical_comparison"]["verification"])
    _, _, _, count, splits, refs, deals, reserved, (earlier_source, earlier, earlier_proof) = holdout._plan(history_proof, source, first_proof)
    pooled = holdout._pooled(earlier, latest)
    if (not holdout._cohort_matches(latest, refs, count, splits, deals, reserved) or reserved != RESERVED
            or any(latest[key] != value for key, value in pooled.items())
            or latest["summary"] != holdout._summary(latest["cases"], candidate=holdout.CANDIDATE)
            or latest["coverage"] != holdout._coverage(latest["cases"])
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["pooled_policy_outcomes_recounted"] != len(pooled["pooled_deals"]) * len(holdout.METHODS)
            or any(receipt[f"pooled_{key}"] != receipt[key] + earlier_proof[key] for key in (
                "model_branch_arms_checked", "selected_queues_reproduced", "winning_traces_exact_replayed"))):
        raise ValueError("expected the independently verified promotion holdout cohorts")
    hist_path, hist_raw = read_file_reference(source, refs["historical_comparison"]["report"])
    hist = json.loads(hist_raw)
    verifications = {name: read_file_reference(hist_path, hist["inputs"][name]["verification"])[0] for name in historical.SOURCES}
    historical_cases, contexts, _ = historical._inputs(verifications, target)
    independent = [(path, row, row["model_diagnostics"]) for path, batch in ((earlier_source, earlier), (source, latest))
                   for row in batch["cases"] if row["route"] == "model_branch"]
    cases = historical_cases + independent
    seeds = [row["seed"] for _, row, _ in cases]
    if (len(historical_cases) != 36 or len(independent) != 13 or seeds != sorted(set(seeds)) or set(seeds).intersection(RESERVED)
            or [row["seed"] for _, row, _ in independent] != pooled["pooled_summary"]["model_branch_seeds"]
            or receipt["pooled_model_branch_arms_checked"] != len(independent) * len(holdout.METHODS)):
        raise ValueError("the 49 historical and independent model branches changed")
    return cases, contexts, {"promotion_holdouts": evidence, "historical_schedule_comparison": _reference(
        hist_path, hist_raw, target)}


def _shortlist(case, live, models):
    if "scan" in case:
        return historical._shortlist(case, live, models)
    choices = opening_probe_candidates(FreeCellGame(seed=case["seed"]), *models)
    if (len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(choices)
            or [choice.index for choice in choices] != live["shortlist"]):
        raise ValueError("the holdout shortlist differs from the eight production candidates")
    return choices


def _first_expanded(case, live):
    return case["first_stage_expanded_nodes"] if "scan" in case else live["first_stage_expanded_nodes"]


def _samples(pauses, value, torch):
    groups = [pending_sample(pause, SAMPLE_SIZE) for pause in pauses]
    # Score the leading boards with the same batch as the production 50-node rule.
    heads = score_pending_openings([group[0][0] for group in groups], value, torch)
    tails = iter(score_pending_openings([node for group in groups for node, _ in group[1:]], value, torch))
    return [[{**_pending_record(node, source), "value": head if position == 0 else next(tails)}
             for position, (node, source) in enumerate(group)] for head, group in zip(heads, groups, strict=True)]


def _sample_score(rule, sample):
    values = [record["value"] for record in sample]
    if rule == SINGLE:
        return values[0]
    if rule == MEAN:
        return fmean(values)
    return max(values)


def _archive_fixed(source, case, live, index, branch, output):
    outcome = branch["outcome"]
    if "scan" not in case:
        if outcome["solved"] != (index in live["shortlist_winning_indices"]):
            raise ValueError("a finalist disagrees with its verified shortlist label")
        return
    archived = case["scan"]["successors"][index - 1]["outcome"]
    if {key: value for key, value in outcome.items() if key != "trace"} != {key: value for key, value in archived.items() if key != "trace"}:
        raise ValueError("a finalist disagrees with its verified all-coordinate search")
    if outcome["solved"] and read_file_reference(source, archived["trace"])[1] != (output / outcome["trace"]["path"]).read_bytes():
        raise ValueError("the finalist victory differs from its verified all-coordinate trace")


def _control(source, case, live, method, trial, branch, output):
    if "scan" in case:
        expected = case["methods"][method]
        if (trial["branch_expanded_nodes"], trial["total_expanded_nodes"]) != (
                expected["branch_expanded_nodes"], expected["total_expanded_nodes"]):
            raise ValueError("the single-board search disagrees with its archived expansion totals")
    else:
        _check_cli_outcome(source, output, case["methods"][method], branch, _first_expanded(case, live),
                           total_expanded=trial["branch_expanded_nodes"])
    if trial["selected_index"] != live["methods"][method]["selected_index"]:
        raise ValueError("the single-board rule chose a different finalist from the archive")


def _trial(rule, samples, positions, archived, fixed, first_expanded):
    scores = {index: _sample_score(rule, sample) for index, sample in samples.items()}
    order = sorted(scores, key=lambda index: (-scores[index], positions[index]))
    selected = order[0]
    outcome = fixed[str(selected)]["outcome"]
    cost = _branch_expansions({**archived, "selected_index": selected}, outcome["expanded_nodes"])
    return {"final_scores": {str(index): score for index, score in scores.items()}, "selection_order": order,
            "selected_index": selected, "branch_expanded_nodes": cost, "total_expanded_nodes": first_expanded + cost,
            "solved": outcome["solved"]}


def _measure_method(source, case, live, method, choices, fixed, value, torch, score, output):
    archived = live["methods"][method]
    finalists = [entry["opening_index"] for entry in archived["second_attempts"]]
    if len(finalists) != ADVANCE:
        raise ValueError("the archived method did not promote two finalists")
    positions = {choice.index: position for position, choice in enumerate(choices)}
    methods, samples = {}, None
    for rule in RULES:
        captured = []

        def score_pauses(pauses):
            records = _samples(pauses, value, torch)
            captured.append(records)
            return [_sample_score(rule, sample) for sample in records]

        search = search_opening_probes((choice.board for choice in choices), score, pause_scorers={SECOND_PROBE_NODES: score_pauses})
        if (search.phase, search.limit, search.spent) != ("continuation", TARGET_NODES, FALLBACK_NODES):
            raise ValueError("the replay did not reach the original final continuation budget")
        records, = captured
        measured = dict(zip(finalists, records, strict=True))
        restored = [{**entry, "score": sample[0]["value"]} for entry, sample in zip(_probes(choices, search.second), records, strict=True)]
        if _probes(choices, search.first) != archived["first_attempts"] or restored != archived["second_attempts"]:
            raise ValueError("the final scoring rule changed the first scores or underlying finalist probes")
        if samples is not None and samples != measured:
            raise ValueError("the finalist snapshots differ between scoring rules")
        samples = measured
        trial = _trial(rule, samples, positions, archived, fixed, _first_expanded(case, live))
        if (trial["selected_index"], trial["branch_expanded_nodes"]) != (choices[search.chosen].index, search.expanded):
            raise ValueError("the live continuation disagrees with the score ordering or expansion ledger")
        branch = fixed[str(trial["selected_index"])]
        _check_result(search.result, branch["outcome"])
        if rule == SINGLE:
            _control(source, case, live, method, trial, branch, output)
        methods[rule] = trial
    return {"promoted_indices": finalists, "winning_indices": [i for i in finalists if fixed[str(i)]["outcome"]["solved"]],
            "samples": {str(i): sample for i, sample in samples.items()}, "methods": methods}


def _measure(source, case, live, models, scoring, output):
    seed = case["seed"]
    choices = _shortlist(case, live, models)
    promoted = {entry["opening_index"] for method in METHODS for entry in live["methods"][method]["second_attempts"]}
    fixed = {}
    for choice in choices:
        if choice.index not in promoted:
            continue
        result = solve(choice.board, TARGET_NODES, PROBE_DEPTH, collapse_symmetries=True)
        path = output / "traces" / f"seed_{seed:06d}" / f"move_{choice.index:03d}.json"
        branch = {"move": move_to_dict(choice.move), "outcome": _result(result, path, output, seed, TARGET_NODES,
                                                                       PROBE_DEPTH, prefix=(choice.move,))}
        _archive_fixed(source, case, live, choice.index, branch, output)
        fixed[str(choice.index)] = branch
    if len(fixed) != len(promoted):
        raise ValueError("a promoted coordinate is missing from the legal shortlist")
    value, _, torch = models
    methods = {method: _measure_method(source, case, live, method, choices, fixed, value, torch, scoring[method], output)
               for method in METHODS}
    return {"seed": seed, "shortlist": live["shortlist"], "fixed_finalists": fixed, "first_scores": methods}


def _summary(rows):
    methods = {}
    for method in METHODS:
        groups = [(row["seed"], row["first_scores"][method]) for row in rows]
        baseline = {seed for seed, group in groups if group["methods"][SINGLE]["solved"]}
        rules = {}
        for rule in RULES:
            wins = {seed for seed, group in groups if group["methods"][rule]["solved"]}
            rules[rule] = {"winning_seeds": sorted(wins), "added_wins": sorted(wins - baseline), "lost_wins": sorted(baseline - wins),
                           "changed_selections": [seed for seed, group in groups if group["methods"][rule]["selected_index"]
                                                  != group["methods"][SINGLE]["selected_index"]],
                           "total_expanded_nodes": sum(group["methods"][rule]["total_expanded_nodes"] for _, group in groups)}
        methods[method] = {"promoted_covered_seeds": [seed for seed, group in groups if group["winning_indices"]], "rules": rules}
    return {"model_branches": len(rows), "first_scores": methods}


def run(verification, output):
    target = output / "comparison.json"
    cases, contexts, refs = _inputs(verification, target)
    models = contexts[0]._opening_models()
    scoring = _scores(models, contexts[1])
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case, live in cases:
        try:
            rows.append(_measure(source, case, live, models, scoring, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {case['seed']}: {exc}") from exc
        if len(rows) % 10 == 0 or len(rows) == len(cases):
            print(f"compared frozen frontier scores on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def _audit_fixed(comparison, reproduction, source, case, live, row, choices, traces):
    promoted = {entry["opening_index"] for method in METHODS for entry in live["methods"][method]["second_attempts"]}
    fixed = row["fixed_finalists"]
    if fixed.keys() != {str(index) for index in promoted}:
        raise ValueError("the fixed-budget outcomes must cover every distinct promoted coordinate")
    pauses = {}
    for index in sorted(promoted):
        choice = choices[index]
        branch = fixed[str(index)]
        if branch["move"] != move_to_dict(choice.move):
            raise ValueError("the finalist outcome refers to a different legal move")
        outcome = branch["outcome"]
        _check_result(solve(choice.board, TARGET_NODES, PROBE_DEPTH, collapse_symmetries=True), outcome)
        _archive_fixed(source, case, live, index, branch, comparison.parent)
        _, queue = solve_with_continuation(choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True)
        if queue is None:
            raise ValueError("a recorded finalist did not pause at the first probe")
        captured = []
        result = queue.resume(SECOND_PROBE_NODES, on_pause=captured.append)
        pause, = captured
        pauses[index] = (pause, result.expanded_nodes)
        if not outcome["solved"]:
            if "trace" in outcome or outcome["moves"]:
                raise ValueError("a losing finalist recorded a winning path")
            continue
        trace, payload = read_file_reference(comparison, outcome["trace"])
        relative = trace.resolve().relative_to(comparison.parent.resolve())
        copy = reproduction.parent / relative
        if relative in traces or same_file_path(trace, copy) or copy.read_bytes() != payload:
            raise ValueError("a finalist trace has a different or shared reproduction")
        if json.loads(payload)["moves"] != [branch["move"], *outcome["moves"]]:
            raise ValueError("the recorded trace does not match the separate finalist search")
        _replay_winner(trace, case["seed"], TARGET_NODES, 1,
                       {**outcome, "opening": branch["move"], "path_length": len(outcome["moves"]) + 1})
        traces.add(relative)
    return pauses


def _audit_methods(comparison, source, case, live, row, pauses, models):
    value, _, torch = models
    positions = {index: rank for rank, index in enumerate(row["shortlist"])}
    if row["first_scores"].keys() != set(METHODS):
        raise ValueError("a model branch is missing a first-stage scorer")
    for method, group in row["first_scores"].items():
        archived = live["methods"][method]
        finalists = [entry["opening_index"] for entry in archived["second_attempts"]]
        records = _samples([pauses[index][0] for index in finalists], value, torch)
        samples = dict(zip(finalists, records, strict=True))
        fixed = row["fixed_finalists"]
        if (len(finalists) != ADVANCE or group["promoted_indices"] != finalists or group["methods"].keys() != set(RULES)
                or group["samples"] != {str(index): sample for index, sample in samples.items()}
                or group["winning_indices"] != [index for index in finalists if fixed[str(index)]["outcome"]["solved"]]
                or any((sample[0]["value"], pauses[index][1]) != (entry["score"], entry["expanded_nodes"])
                       for index, sample, entry in zip(finalists, records, archived["second_attempts"], strict=True))):
            raise ValueError("the independently reconstructed scores, samples or finalist coverage differs")
        for rule, trial in group["methods"].items():
            expected = _trial(rule, samples, positions, archived, fixed, _first_expanded(case, live))
            if trial != expected:
                raise ValueError("the finalist selection or effort disagrees with the reconstructed ranking")
            if rule == SINGLE:
                _control(source, case, live, method, trial, fixed[str(trial["selected_index"])], comparison.parent)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical finalist comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["promotion_holdouts"]["verification"])
    cases, contexts, refs = _inputs(verification, comparison)
    seeds = [row["seed"] for _, row, _ in cases]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != seeds
            or report["reserved_validation_deals"] != RESERVED or [row["seed"] for row in report["cases"]] != seeds):
        raise ValueError("the finalist comparison changed its source evidence, settings or seeds")
    models = contexts[0]._opening_models()
    traces, checked = set(), 0
    for (source, case, live), row in zip(cases, report["cases"], strict=True):
        choices = _shortlist(case, live, models)
        if row["shortlist"] != live["shortlist"]:
            raise ValueError("the reported shortlist differs from the archived order")
        pauses = _audit_fixed(comparison, reproduction, source, case, live, row, {choice.index: choice for choice in choices}, traces)
        checked += len(pauses)
        _audit_methods(comparison, source, case, live, row, pauses, models)
    if (_summary(report["cases"]) != report["summary"]
            or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the summary or trace inventory differs from the verified outcomes")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "byte_identical_files": len(traces) + 1, "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "continuations_checked": len(seeds) * len(METHODS) * len(RULES),
            "terminal_baselines_checked": len(seeds) * len(METHODS), "distinct_finalist_searches_reproduced": checked,
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 100-deal independent promotion comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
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
        print(f"finalist frontier comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
