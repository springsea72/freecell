"""Validate the frozen 50-node retry probe on reserved deals 6251–6300."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.calibrate_unpromoted_opening_retry import _describe_probes, _probe_retry, _unpromoted_choices
from benchmarks.calibrate_unpromoted_reprobe import (
    CONTROL_METHODS, PROBE_LIMITS, RESERVED, SETTINGS as CALIBRATION_SETTINGS,
    _inputs as _calibration_inputs, _reprobe, _summary as _calibration_summary,
)
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.replicate_selected_opening_continuation import _check_trace
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_selected_opening_continuation import _inputs as _original_inputs
from benchmarks.validate_unpromoted_opening_retry import (
    _measure as _measure_controls, _summary as _control_summary, audit as _audit_controls,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, paused_opening_node
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


DEALS = RESERVED.copy()
CANDIDATE = "reprobe_50"
PROBE_LIMIT = PROBE_LIMITS[CANDIDATE]
METHODS = (*CONTROL_METHODS, CANDIDATE)
SETTINGS = {**CALIBRATION_SETTINGS, "methods": list(METHODS), "reprobe_limits": {CANDIDATE: PROBE_LIMIT}}


def _inputs(verification, target):
    source, calibration, calibration_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    coverage, _ = read_file_reference(source, calibration["inputs"]["coverage"]["verification"])
    window, paired, refs = _calibration_inputs(coverage, target)
    rows = calibration["cases"]
    if (calibration["settings"] != CALIBRATION_SETTINGS or calibration["reserved_validation_deals"] != RESERVED
            or calibration["deals"] != [row["seed"] for row in rows] or calibration["deals"] != [row["seed"] for row, _, _ in paired]
            or calibration["summary"] != _calibration_summary(rows) or calibration["summary"]["selected_reprobe"] != CANDIDATE
            or proof["selected_reprobe"] != CANDIDATE or proof["reserved_validation_deals_used"] is not False
            or proof["counts"]["historical_failed_model_branches"] != len(rows)
            or _rebase_inputs(source, calibration["inputs"], target) != refs):
        raise ValueError("the source does not match the independently verified 50-node rule and reserved deals")

    holdout, raw = read_file_reference(target, refs["holdout"]["report"])
    previous = json.loads(raw)
    first, first_raw = read_file_reference(holdout, previous["inputs"]["first_holdout"]["report"])
    _, paired_raw = read_file_reference(holdout, previous["inputs"]["comparison"]["report"])
    opening_scan, _ = read_file_reference(first, json.loads(first_raw)["inputs"]["opening_scan"]["verification"])
    historical = json.loads(paired_raw)["pooled_deals"] + previous["deals"]
    checked_window, count, _, _ = _original_inputs(opening_scan, target, deals=DEALS, earlier_holdout=historical)
    if (DEALS != RESERVED or historical != list(range(6101, 6251)) or count != 2500
            or checked_window.resolve() != window.resolve()):
        raise ValueError("expected the isolated 6251–6300 deals and the calibrated routing")
    return window, count, {"reprobe_calibration": calibration_refs, **refs}


def _measure(seed, window, routing, score, output):
    row = _measure_controls(seed, window, routing, output)
    trial = None
    if row["retry"] is not None:
        board = FreeCellGame(seed=seed)
        _, choices, search = _probe_retry(board, row, routing)
        eligible, _ = _unpromoted_choices(search)
        if any(row["retry"][key] != entry for key, entry in _describe_probes(row, choices, search, eligible, None).items()):
            raise ValueError("the candidate and controls did not start from the same retained first probes")
        trial = _reprobe(seed, row["primary"], CANDIDATE, PROBE_LIMIT, choices, eligible, search, score, output)
    return {**row, "reprobe": trial}


def _paired(wins, controls):
    return {"candidate_only": sorted(wins - controls), "control_only": sorted(controls - wins), "both": sorted(wins & controls)}


def _summary(rows):
    controls = _control_summary(rows)
    trials = [(row["seed"], row["reprobe"]) for row in rows if row["reprobe"] is not None]
    wins = {seed for seed, trial in trials if trial["outcome"] is not None and trial["outcome"]["solved"]}
    extra = sum(trial["extra_expanded_nodes"] for _, trial in trials)
    candidate = {"attempted_seeds": [seed for seed, trial in trials if trial["probes"]], "additional_wins": sorted(wins),
                 "deals_solved_after_retry": controls["primary_solved"] + len(wins), "extra_expanded_nodes": extra,
                 "total_expanded_nodes": controls["primary_expanded_nodes"] + extra,
                 "probe_extra_expanded_nodes": sum(trial["probe_extra_expanded_nodes"] for _, trial in trials)}
    wins_by_control = {name: set(entry["additional_wins"]) for name, entry in controls["methods"].items()}
    return {"deals": controls["deals"], "primary_solved_seeds": controls["primary_solved_seeds"],
            "primary_expanded_nodes": controls["primary_expanded_nodes"], "retry_seeds": controls["retry_seeds"],
            "methods": {**controls["methods"], CANDIDATE: candidate},
            "versus_each_control": {method: _paired(wins, others) for method, others in wins_by_control.items()},
            "versus_any_control": _paired(wins, set().union(*wins_by_control.values()))}


def _audit_reprobe(report, row, score):
    trial = row["reprobe"]
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    moves = board.generate_legal_moves()
    eligible = row["retry"]["eligible_indices"]
    first = {p["index"]: p for p in row["retry"]["first_probes"]}
    increment = PROBE_LIMIT - FIRST_PROBE_NODES
    planned = FIRST_PROBE_NODES + FALLBACK_NODES - increment * (len(eligible) - 1) if eligible else None
    if trial["probe_limit"] != PROBE_LIMIT or trial["planned_final_limit"] != planned:
        raise ValueError("the cumulative retry cap differs from the independent budget calculation")

    measured, waiting = [], []
    children = {}
    selected, outcome, limit, phase = None, None, None, "no_resumable_queue"
    for index in eligible:
        child = board.clone()
        move = moves[index - 1]
        if not child.apply_move(move):
            raise ValueError("the archived candidate points to an illegal first move")
        children[index] = child
        pauses = []
        result, _ = solve_with_continuation(child, PROBE_LIMIT, PROBE_DEPTH, collapse_symmetries=True, on_pause=pauses.append)
        node, source = paused_opening_node(result, pauses)
        prior = first[index]["outcome"]["expanded_nodes"]
        recorded = trial["probes"][len(measured)]
        extra = result.expanded_nodes - prior
        _check_result(result, recorded["outcome"])
        if ((recorded["index"], recorded["prior_expanded_nodes"], recorded["extra_expanded_nodes"], recorded["paused"]) != (
                index, prior, extra, _pending_record(node, source)) or extra < 0
                or (node is None and recorded["score"] is not None)):
            raise ValueError("the independent re-probe differs in first move, snapshot or expansion counts")
        measured.append(extra)
        if result.solved:
            selected, outcome, limit, phase = index, result, PROBE_LIMIT, "reprobe_win"
            break
        if node is not None:
            waiting.append((index, node, result.expanded_nodes, recorded["score"]))

    probe_spend = increment * len(measured)
    probe_expansions = sum(measured)
    allocated, extra = probe_spend, probe_expansions
    if selected is None and waiting:
        scores = list(score([node for _, node, _, _ in waiting]))
        if scores != [value for _, _, _, value in waiting]:
            raise ValueError("the retained re-probe estimates differ from independently scored snapshots")
        selected, _, before, _ = max(waiting, key=lambda item: item[3])
        limit, phase = planned, "final_continuation"
        outcome = solve(children[selected], limit, PROBE_DEPTH, collapse_symmetries=True)
        extra += outcome.expanded_nodes - before
        allocated += limit - PROBE_LIMIT
    elif any(value is not None for _, _, _, value in waiting):
        raise ValueError("a finished re-probe should have no ranking scores")
    opening = None if selected is None else moves[selected - 1]
    expected = {"phase": phase, "selected_index": selected, "selected_limit": limit,
                "selected_opening": None if opening is None else move_to_dict(opening), "additional_nodes_allocated": allocated,
                "probe_additional_nodes_allocated": probe_spend, "probe_extra_expanded_nodes": probe_expansions,
                "extra_expanded_nodes": extra, "total_expanded_nodes": row["primary"]["total_expanded_nodes"] + extra}
    if len(measured) != len(trial["probes"]) or any(trial[key] != value for key, value in expected.items()) or allocated > FALLBACK_NODES:
        raise ValueError("re-probe retry does not match its cumulative limit, allocation or final choice")
    if outcome is None:
        if trial["outcome"] is not None:
            raise ValueError("the re-probe reports a result without an available queue")
        return False, len(measured), extra
    _check_result(outcome, trial["outcome"])
    if ("trace" in trial["outcome"]) != outcome.solved:
        raise ValueError("re-probe trace availability disagrees with the verified outcome")
    if outcome.solved:
        _check_trace(report, trial["outcome"]["trace"], seed, limit, (opening,), outcome)
    return outcome.solved, len(measured), extra


def audit(report, data, routing):
    summary = data["summary"]
    control_data = {**data, "summary": _control_summary(data["cases"])}
    checks = _audit_controls(report, control_data, routing)
    value, _, torch = routing._opening_models()

    def score(nodes):
        return score_pending_openings(nodes, value, torch)

    verified, wins, probes, expected_extra = [], [], 0, 0
    for row in data["cases"]:
        active = row["retry"] is not None
        if active != (row["reprobe"] is not None):
            raise ValueError("the 50-node retry was applied to a different route")
        if active:
            won, measured, extra = _audit_reprobe(report, row, score)
            verified.append(row["seed"])
            if won:
                wins.append(row["seed"])
            probes += measured
            expected_extra += extra
    if (verified != summary["retry_seeds"] or wins != summary["methods"][CANDIDATE]["additional_wins"]
            or expected_extra != summary["methods"][CANDIDATE]["extra_expanded_nodes"] or summary != _summary(data["cases"])):
        raise ValueError("the independently checked retry totals differ from the paired report")
    return {**checks, "fixed_reprobe_trials_checked": len(verified), "fixed_reprobe_snapshots_checked": probes,
            "exact_winning_traces": checks["exact_winning_traces"] + len(wins)}


def run(verification, output):
    window, count, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    value, _, torch = routing._opening_models()

    def score(nodes):
        return score_pending_openings(nodes, value, torch)

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, window, routing, score, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "primary_candidate": CANDIDATE,
            "prior_archived_deals_verified": count, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified historical re-probe calibration")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"unpromoted opening re-probe holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
