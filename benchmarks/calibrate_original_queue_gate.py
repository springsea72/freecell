"""Measure pause signals for extending the original queue past 5,000 nodes."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import (
    BASE, SETTINGS as CALIBRATION_SETTINGS, _fresh, _load_cases, _summary as _extension_summary,
)
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_extension_cli import _inputs as _routed_inputs
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import (
    FIRST_STAGE_NODES, INITIAL_DEPTH, TOP_PENDING, FoundationRoutedResult, can_move_home, foundation_cards,
    pending_head, tail_peak_improved,
)
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES
from solver import FoundationStats, solve_with_continuation


HISTORY = list(range(6301, 6551))
RESERVED = list(range(6551, 6601))
RECENT_WINDOWS = (250, 500, 1000, 2000)
PEAK_FLOORS = (24, 30, 36, 42)
EXPECTED_WINS = (6384, 6427, 6530, 6541)
SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "pause_limit": BASE, "extended_limit": EXTENDED_INITIAL_QUEUE_NODES,
            "depth": INITIAL_DEPTH, "original_tail_expansions": FUSION_TAIL_EXPANSIONS, "pending_head_size": TOP_PENDING,
            "recent_windows": list(RECENT_WINDOWS), "peak_floors": list(PEAK_FLOORS),
            "selection_order": ["wins_descending", "extra_expansions_ascending", "rule_order"]}


def _inputs(verification, target):
    window, newer, refs = _routed_inputs(verification, target)
    latest = json.loads(verification.read_bytes())
    calibration, raw = read_file_reference(verification, latest["inputs"]["calibration"])
    data = json.loads(raw)
    terminal, _ = read_file_reference(calibration, data["inputs"]["terminal_holdout"])
    previous, misses, earlier_refs = _load_cases(terminal, calibration)
    previous_window, _ = read_file_reference(calibration, earlier_refs["frozen_window"])
    profiles = data["cases"]
    if (data["settings"] != CALIBRATION_SETTINGS or data["inputs"] != earlier_refs
            or data["historical_deals"] != [row["seed"] for row in previous]
            or [row["seed"] for row in misses] != [profile["seed"] for profile in profiles]
            or data["summary"] != _extension_summary(previous, profiles) or previous_window.resolve() != window.resolve()):
        raise ValueError("the earlier extension profiles do not match the frozen cohorts")
    if [row["seed"] for row in previous] + [row["seed"] for _, row in newer] != HISTORY:
        raise ValueError("the five cohorts are incomplete or overlap the independent deals")

    cases = []
    for row, profile in zip(misses, profiles, strict=True):
        trial = profile["profiles"][-1]
        if trial["node_limit"] != EXTENDED_INITIAL_QUEUE_NODES or trial["result"]["solved"] != (profile["minimum"] is not None):
            raise ValueError("an old extension profile used a different cap or trace")
        cases.append((calibration, row, trial, profile["minimum"]))
    for source, row in newer:
        trial = row["original_queue_extension"]
        expected = row["route"] == "continuation" and row["primary"]["reason"] == "max_nodes_exceeded"
        if (trial is not None) != expected:
            raise ValueError("a holdout did not extend the original queue at the recorded pause")
        if trial is not None:
            outcome = trial["outcome"]
            if outcome["node_limit"] != EXTENDED_INITIAL_QUEUE_NODES or outcome["search_start_step"] != 0 or row["stages"]:
                raise ValueError("an independent extension used different search settings")
            cases.append((source, row, {**trial, "result": outcome}, outcome if outcome["solved"] else None))
    return cases, {**refs, "historical_extension_profiles": _reference(calibration, raw, target)}


def _position(node):
    return {"foundation_cards": foundation_cards(node.state_key), "can_move_home": can_move_home(node.state_key)}


def _snapshot(pause, stats):
    peak, peak_step = stats.peak_cards, stats.first_peak_expansion
    pending = [_position(node) for node in pending_head(pause)]
    return {"expanded_nodes": pause.expanded_nodes, "peak_foundation_cards": peak, "first_peak_expansion": peak_step,
            "expansions_since_peak": pause.expanded_nodes - peak_step, "during_expansion": pause.during_expansion,
            "active": _position(pause.active), "frontier_size": len(pause.frontier), "pending_head": pending,
            "pending_peak": max((node["foundation_cards"] for node in pending), default=None),
            "pending_near_peak_home": any(node["foundation_cards"] >= peak - 1 and node["can_move_home"] for node in pending)}


def _rules(snapshot):
    peak = snapshot["peak_foundation_cards"]
    pending_peak = snapshot["pending_peak"]
    near_home = snapshot["pending_near_peak_home"]
    recent = {window: peak > 0 and snapshot["expansions_since_peak"] < window for window in RECENT_WINDOWS}
    return {"always": True, "never": False,
            **{f"recent_peak_{window}": passed for window, passed in recent.items()},
            **{f"peak_at_least_{floor}": peak >= floor for floor in PEAK_FLOORS},
            "pending_new_peak": pending_peak is not None and pending_peak > peak,
            "pending_near_peak_home": near_home,
            **{f"recent_{window}_or_pending_home": passed or near_home for window, passed in recent.items()}}


def _pause_at_base(row):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats)
    peak, peak_step = stats.peak_cards, stats.first_peak_expansion
    if queue is None or not tail_peak_improved(peak, peak_step, first.expanded_nodes, tail_expansions=FUSION_TAIL_EXPANSIONS):
        raise ValueError("the archived deal did not follow the original queue")
    pauses = []
    base = queue.resume(BASE, on_pause=pauses.append)
    routed = FoundationRoutedResult(first, peak, "continuation", base, first_peak_expansion=peak_step, continuation=queue)
    _check_primary(routed, "continuation", row["first_stage"], row["primary"])
    if (base.reason != "max_nodes_exceeded" or len(pauses) != 1 or pauses[0].expanded_nodes != base.expanded_nodes
            or stats.peak_cards is None or stats.first_peak_expansion is None):
        raise ValueError("the 5,000-node search did not expose the expected pause")
    return board, base, queue, _snapshot(pauses.pop(), stats)


def _measure(source, row, expected, winning, target):
    seed = row["seed"]
    board, base, queue, snapshot = _pause_at_base(row)
    outcome = queue.resume(EXTENDED_INITIAL_QUEUE_NODES, on_pause=None)
    measured = _result_fields(outcome)
    extra = outcome.expanded_nodes - base.expanded_nodes
    if (outcome != _fresh(board, EXTENDED_INITIAL_QUEUE_NODES) or extra != expected["extra_expanded_nodes"]
            or any(value != expected["result"].get(key) for key, value in measured.items() if key != "moves")
            or ("moves" in expected["result"] and measured["moves"] != expected["result"]["moves"])
            or outcome.solved != (winning is not None)):
        raise ValueError("the extension differed from the archive or the fresh capped search")
    trace = None
    if winning is not None:
        path, raw = read_file_reference(source, winning["trace"])
        limit = winning["node_limit"]
        _replay_winner(path, seed, limit, 0, {**measured, "path_length": len(outcome.moves), "opening": None})
        trace = {**_reference(path, raw, target), "node_limit": limit}
    return {"seed": seed, "pause": snapshot, "extra_expanded_nodes": extra, "solved": outcome.solved,
            "reason": outcome.reason, "trace": trace}


def _summary(rows):
    decisions = [(row, _rules(row["pause"])) for row in rows]
    winners = [row["seed"] for row in rows if row["solved"]]
    total = sum(row["extra_expanded_nodes"] for row in rows)
    results = {}
    for name in _rules(rows[0]["pause"]):
        attempted = [row for row, rules in decisions if rules[name]]
        wins = [row["seed"] for row in attempted if row["solved"]]
        cost = sum(row["extra_expanded_nodes"] for row in attempted)
        results[name] = {"attempted_seeds": [row["seed"] for row in attempted], "winning_seeds": wins,
                         "missed_wins": [seed for seed in winners if seed not in wins],
                         "extra_expanded_nodes": cost, "avoided_expanded_nodes": total - cost}
    return results


def run(verification, target):
    cases, refs = _inputs(verification, target)
    rows = []
    for source, row, expected, winning in cases:
        try:
            rows.append(_measure(source, row, expected, winning, target))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
    summary = _summary(rows)
    if tuple(summary["always"]["winning_seeds"]) != EXPECTED_WINS:
        raise ValueError("the four previously validated winning routes did not reproduce")
    selected = min(summary, key=lambda name: (-len(summary[name]["winning_seeds"]), summary[name]["extra_expanded_nodes"]))
    return {"inputs": refs, "settings": SETTINGS, "historical_deals": HISTORY, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": summary, "selected_rule": selected, "fresh_extension_matches": len(rows),
            "exact_replayed_winning_traces": len(EXPECTED_WINS)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6501–6550 routed extension cohort")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.verification, args.output))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original queue extension signal calibration failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
