"""Calibrate equal-budget retry rules for untouched first-probe queues on historical deals."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.analyze_selected_opening_continuation_failures import (
    RESERVED, SETTINGS as SCAN_SETTINGS, _inputs as _failure_inputs, _summary as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.replicate_selected_opening_continuation import _check_trace
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.validate_selected_opening_continuation import RESTART, RESUME, _record_retry, _reproduce_primary, _resume
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import opening_probe_candidates, score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, search_opening_probes
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


PAUSED_VALUE, CANDIDATE_ORDER = UNPROMOTED_METHODS = ("unpromoted_value", "unpromoted_order")
METHODS = (RESUME, RESTART, *UNPROMOTED_METHODS)
UNPROMOTED_LIMIT = FIRST_PROBE_NODES + FALLBACK_NODES
SETTINGS = {"methods": list(METHODS), "retry_trigger": "unsolved_model_branch",
            "additional_nodes": FALLBACK_NODES, "first_probe_limit": FIRST_PROBE_NODES,
            "unpromoted_cumulative_limit": UNPROMOTED_LIMIT, "exclude": ["promoted", "fusion_first"],
            "value_tie_break": "candidate_order", "depth": PROBE_DEPTH, "collapse_symmetries": True,
            "search_priority": DEFAULT_SEARCH_PRIORITY}


def _inputs(verification, target):
    scan_path, scan, scan_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    comparison_proof, _ = read_file_reference(scan_path, scan["inputs"]["comparison"]["verification"])
    window, failed_pairs, checked_refs = _failure_inputs(comparison_proof, target)
    cases = scan["cases"]
    if (scan["settings"] != SCAN_SETTINGS or scan["reserved_validation_deals"] != RESERVED
            or scan["deals"] != [row["seed"] for row in cases] or scan["deals"] != [row["seed"] for _, row in failed_pairs]
            or scan["summary"] != _scan_summary(cases) or proof["counts"]["failed_pairs"] != len(cases)
            or proof["counts"]["archived_retries_matched"] != 2 * len(cases)
            or _rebase_inputs(scan_path, scan["inputs"], target) != checked_refs):
        raise ValueError("the scan does not match the verified exhausted pairs and frozen inputs")

    first_path, first_data = read_file_reference(target, checked_refs["first_holdout"]["report"])
    second_path, second_data = read_file_reference(target, checked_refs["comparison"]["report"])
    first, second = json.loads(first_data), json.loads(second_data)
    pairs = [(path, row) for path, cohort in ((first_path, first), (second_path, second))
             for row in cohort["cases"] if row["route"] == "model_branch" and not row["primary"]["solved"]]
    prior = second["pooled_summary"]
    if ([row["seed"] for _, row in pairs] != prior["eligible_seeds"] or len(pairs) != 11
            or prior["unavailable_resume_seeds"] or set(second["pooled_deals"]) & set(RESERVED)
            or any(set(row["retries"]) != {RESUME, RESTART} or row["retries"][RESUME] is None for _, row in pairs)):
        raise ValueError("expected all eleven historical model-branch failures with paired retries")
    return window, pairs, {row["seed"]: row for row in cases}, prior, {"failure_scan": scan_refs, **checked_refs}


def _unpromoted_choices(search):
    eligible = [attempt for attempt in search.first
                if attempt.position != 0 and attempt.position in search.unpromoted_continuations]
    if not eligible:
        return eligible, dict.fromkeys(UNPROMOTED_METHODS)
    highest = min(eligible, key=lambda attempt: (-attempt.value, attempt.position))
    return eligible, {PAUSED_VALUE: highest, CANDIDATE_ORDER: eligible[0]}


def _baseline(source, output, row, method, candidate, result, limit, prior_expanded):
    identity = {"index": candidate.index, "symmetry_class": candidate.symmetry_class}
    if source is None:
        recorded = _record_retry(row["seed"], method, candidate.move, result, limit, prior_expanded, row["primary"], output)
        return {**recorded, **identity}
    recorded = row["retries"][method]
    outcome = recorded["outcome"]
    _check_result(result, outcome)
    extra = result.expanded_nodes - prior_expanded
    if (extra < 0 or recorded["extra_expanded_nodes"] != extra or recorded["limit"] != limit
            or recorded["opening"] != move_to_dict(candidate.move)
            or ("trace" in outcome) != result.solved
            or recorded["total_expanded_nodes"] != row["primary"]["total_expanded_nodes"] + extra):
        raise ValueError("the replayed historical retry differs in opening or counted budget")
    if result.solved:
        _check_trace(source, outcome["trace"], row["seed"], limit, (candidate.move,), result)
        trace = _reference(*read_file_reference(source, outcome["trace"]), output / "comparison.json")
        outcome = {**outcome, "trace": trace}
    return {**recorded, **identity, "outcome": outcome}


def _check_scan(scan, shortlist, search, finalists):
    probes = [item["probe"] for item in scan["two_stage"]["first_attempts"]]
    if (scan["shortlist"] != shortlist or scan["promoted_indices"] != finalists
            or scan["selected_index"] != shortlist[search.chosen]["index"] or scan["fusion_index"] != shortlist[0]["index"]
            or probes != [_result_fields(attempt.result) for attempt in search.first]):
        raise ValueError("the first probes, promotions or coordinates differ from the historical full scan")
    for old, attempt in zip(scan["two_stage"]["first_attempts"], search.first, strict=True):
        pending = old["pending"]
        if (None if pending is None else pending.get("value")) != attempt.value:
            raise ValueError("the archived first-probe value changed")


def _resume_alternatives(seed, primary, choices, search, rules, output):
    trials, continued = {}, {}
    for name, attempt in rules.items():
        if attempt is None:
            trials[name] = None
            continue
        position = attempt.position
        if position not in continued:
            candidate = choices[position]
            if (attempt.result != solve(candidate.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True)
                    or attempt.result.reason != "max_nodes_exceeded"):
                raise ValueError("the unpromoted queue differs from its first-probe pause")
            result = search.unpromoted_continuations[position].resume(UNPROMOTED_LIMIT)
            if result != solve(candidate.board, UNPROMOTED_LIMIT, PROBE_DEPTH, collapse_symmetries=True):
                raise ValueError("the retained queue differs from a fresh cumulative search")
            retry = _record_retry(seed, name, candidate.move, result, UNPROMOTED_LIMIT, attempt.result.expanded_nodes, primary, output)
            continued[position] = {**retry, "index": candidate.index, "symmetry_class": candidate.symmetry_class,
                                   "initial_limit": FIRST_PROBE_NODES, "initial_expanded_nodes": attempt.result.expanded_nodes}
        trials[name] = continued[position]
    return trials


def _probe_retry(board, row, routing):
    branch = _reproduce_primary(board, routing, row["first_stage"], row["primary"])
    value, scorer, torch = routing._opening_models()
    choices = opening_probe_candidates(board, value, scorer, torch)
    search = search_opening_probes((choice.board for choice in choices),
                                   lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                                   retain_unpromoted=True)
    selected = None if search.chosen is None else choices[search.chosen]
    if (search.phase != branch.phase or search.limit != branch.selected_limit or search.spent != branch.node_limit
            or search.expanded != branch.expanded_nodes or choices[0].move != routing.select_opening(board)[0]
            or (selected is None) != (branch.opening_move is None)
            or (selected is not None and (search.result != branch.result or selected.move != branch.opening_move))):
        raise ValueError("the retained alternatives changed the original primary search or fusion opening")
    expected_retained = {attempt.position for attempt in search.first if attempt.pending is not None}
    expected_retained -= {attempt.position for attempt in search.second}
    if branch.continuation is None:
        expected_retained.clear()
    if search.unpromoted_continuations.keys() != expected_retained:
        raise ValueError("retained queues do not match the untouched paused first probes")
    return branch, choices, search


def _baseline_retries(source, row, board, branch, choices, search, output):
    resume = None
    if branch.continuation is not None:
        selected_limit = branch.selected_limit + FALLBACK_NODES
        continued = _resume(board, branch, selected_limit)
        resume = _baseline(source, output, row, RESUME, choices[search.chosen], continued, selected_limit,
                           branch.result.expanded_nodes)
    restart = solve(choices[0].board, FALLBACK_NODES, PROBE_DEPTH, collapse_symmetries=True)
    return {RESUME: resume, RESTART: _baseline(source, output, row, RESTART, choices[0], restart, FALLBACK_NODES, 0)}


def _describe_probes(row, choices, search, eligible, scan):
    shortlist = [{"index": c.index, "move": move_to_dict(c.move), "symmetry_class": c.symmetry_class,
                  "value_rank": c.value_rank} for c in choices]
    finalists = [choices[attempt.position].index for attempt in search.second]
    if scan is not None:
        _check_scan(scan, shortlist, search, finalists)
    selected = None if search.chosen is None else choices[search.chosen].index
    first = [{**identity, "score": attempt.value, "source": attempt.source, "outcome": _result_fields(attempt.result)}
             for attempt, identity in zip(search.first, shortlist, strict=True)]
    return {"seed": row["seed"], "primary_expanded_nodes": row["primary"]["total_expanded_nodes"], "first_probes": first,
            "promoted_indices": finalists, "selected_index": selected, "fusion_index": choices[0].index,
            "eligible_indices": [choices[attempt.position].index for attempt in eligible]}


def _measure(source, row, scan, routing, output):
    board = FreeCellGame(seed=row["seed"])
    branch, choices, search = _probe_retry(board, row, routing)
    eligible, rules = _unpromoted_choices(search)
    observed = _describe_probes(row, choices, search, eligible, scan)
    baselines = _baseline_retries(source, row, board, branch, choices, search, output)
    alternatives = _resume_alternatives(row["seed"], row["primary"], choices, search, rules, output)
    return {**observed, "methods": {**baselines, **alternatives}}


def _summary(rows, prior):
    primary_wins = len(prior["primary_solved_seeds"])
    primary_cost = prior["primary_expanded_nodes"]
    methods = {}
    for method in METHODS:
        trials = [(row["seed"], row["methods"][method]) for row in rows if row["methods"][method] is not None]
        wins = [seed for seed, entry in trials if entry["outcome"]["solved"]]
        extra = sum(entry["extra_expanded_nodes"] for _, entry in trials)
        methods[method] = {"attempted_seeds": [seed for seed, _ in trials], "additional_wins": wins,
                           "deals_solved_after_retry": primary_wins + len(wins),
                           "extra_expanded_nodes": extra, "total_expanded_nodes": primary_cost + extra}
    pairs = {}
    for left, right in combinations(METHODS, 2):
        a, b = (set(methods[method]["additional_wins"]) for method in (left, right))
        pairs[f"{left}_vs_{right}"] = {"left_only": sorted(a - b), "right_only": sorted(b - a), "both_solved": sorted(a & b),
                                      "neither_solved": len(rows) - len(a | b)}
    return {"primary_solved": primary_wins, "primary_expanded_nodes": primary_cost, "historical_deals": prior["deals"],
            "retry_deals": len(rows), "methods": methods, "pairs": pairs,
            "same_unpromoted_queue_seeds": [row["seed"] for row in rows if row["methods"][PAUSED_VALUE] is not None
                                            and row["methods"][PAUSED_VALUE] == row["methods"][CANDIDATE_ORDER]]}


def run(verification, output):
    window, pairs, scans, prior, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in pairs:
        try:
            rows.append(_measure(source, row, scans.get(row["seed"]), routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"calibrated {len(rows)}/{len(pairs)} model branches", file=sys.stderr, flush=True)
    summary = _summary(rows, prior)
    for name in (RESUME, RESTART):
        baseline = summary["methods"][name]
        if (baseline["deals_solved_after_retry"] != prior["retries"][name]["solved"]
                or any(baseline[key] != prior["retries"][name][key]
                       for key in ("attempted_seeds", "additional_wins", "extra_expanded_nodes", "total_expanded_nodes"))):
            raise ValueError("the historical retry totals did not reproduce")
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": summary}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified eight-deal exhaustive scan")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"unpromoted opening retry calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
