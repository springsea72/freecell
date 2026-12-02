"""Measure four extensions of the retained initial queue on historical failures."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_retry_split_cli import (
    DEALS as TERMINAL_DEALS, SETTINGS as TERMINAL_SETTINGS, _archived, _inputs as _terminal_inputs, _summary as _split_summary,
)
from benchmarks.measure_winning_node_limits import _first_winning_limit
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, solve_tail_progress_initial
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import save_trace


BASE = FIRST_STAGE_NODES + FALLBACK_NODES
ADDITIONS = (500, 750, 1000, 1250)
COHORTS = [(start, start + 49) for start in range(6301, 6451, 50)]
RESERVED = list(range(6451, 6501))
SETTINGS = {"base_nodes": BASE, "additional_nodes": list(ADDITIONS), "depth": INITIAL_DEPTH,
            "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY,
            "tail_expansions": FUSION_TAIL_EXPANSIONS, "route": "continuation",
            "selection_order": ["wins_descending", "additional_expansions_ascending", "allocation_ascending"]}


def _load_cases(verification, target):
    raw = verification.read_bytes()
    terminal = json.loads(raw)
    previous, _ = read_file_reference(verification, terminal["inputs"]["previous_comparison"]["verification"])
    window, archived, count, refs = _terminal_inputs(previous, verification)
    window_ref = _reference(window, window.read_bytes(), verification)
    latest = terminal["cases"]
    previous_rows = [_archived(row) for _, row in archived]
    if (terminal["settings"] != TERMINAL_SETTINGS or terminal["deals"] != TERMINAL_DEALS
            or terminal["historical_deals_verified"] != count
            or terminal["inputs"] != {"previous_comparison": refs, "window": window_ref}
            or [row["seed"] for row in latest] != TERMINAL_DEALS or terminal["summary"] != _split_summary(latest)
            or terminal["prior_100_summary"] != _split_summary(previous_rows)
            or terminal["pooled_summary"] != _split_summary(previous_rows + latest)):
        raise ValueError("terminal verification does not match the frozen three-cohort comparison")
    history = [row for _, row in archived] + latest
    if [row["seed"] for row in history] != list(range(6301, 6451)):
        raise ValueError("the historical cohorts were missing, duplicated or included reserved deals")
    cases = [row for row in history if row["route"] == "continuation" and not row["primary"]["solved"]]
    if any(row["primary"]["reason"] != "max_nodes_exceeded" or row["primary"]["node_limit"] != BASE for row in cases):
        raise ValueError("an archived original queue did not stop at its baseline node limit")
    return history, cases, {"terminal_holdout": _reference(verification, raw, target),
                            "frozen_window": _reference(window, window.read_bytes(), target)}


def _reject_model_branch(_board, *, cancel_requested):
    raise ValueError("the archived failure did not route to the original queue")


def _fresh(board, limit):
    return solve(board, limit, INITIAL_DEPTH, collapse_symmetries=True)


def _minimum(board, seed, first_winning_cap, first_winning_result, output):
    limit, below, won = _first_winning_limit(board, INITIAL_DEPTH, BASE, first_winning_cap, None)
    if (won != first_winning_result or won.generated_nodes + 1 != limit or below.solved
            or _fresh(board, limit - 1) != below or _fresh(board, limit + 1) != won):
        raise ValueError("independent adjacent-node searches disagreed with the sequential budget scan")
    target = output / "verification.json"
    trace = output / "traces" / f"seed_{seed:06d}" / "minimum.json"
    save_trace(trace, seed, limit, INITIAL_DEPTH, won, collapse_symmetries=True, search_start_step=0)
    exact = {**_result_fields(won), "path_length": len(won.moves), "opening": None}
    _replay_winner(trace, seed, limit, 0, exact)
    return {"node_limit": limit, "additional_limit": limit - BASE, "unsolved_limits_scanned": limit - BASE - 1,
            "below_limit": _result_fields(below), "winning_result": _result_fields(won),
            "trace": _reference(trace, trace.read_bytes(), target)}


def _profile(row, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS,
                                         opening_search=_reject_model_branch, retain_continuation=True)
    base = routed.result
    _check_primary(routed, "continuation", row["first_stage"], row["primary"])
    if routed.continuation is None or base.solved or base.generated_nodes + 1 != BASE or _fresh(board, BASE) != base:
        raise ValueError("the original queue did not agree with the independently reconstructed baseline")

    result, minimum = base, None
    profiles = []
    for additional in ADDITIONS:
        limit = BASE + additional
        if result.reason == "max_nodes_exceeded":
            result = routed.continuation.resume(limit)
        if _fresh(board, limit) != result or result.expanded_nodes < base.expanded_nodes:
            raise ValueError(f"the retained and fresh searches disagreed at {limit} nodes")
        if result.solved and minimum is None:
            minimum = _minimum(board, seed, limit, result, output)
        profiles.append({"node_limit": limit, "extra_expanded_nodes": result.expanded_nodes - base.expanded_nodes,
                         "result": _result_fields(result)})
    return {"seed": seed, "first_stage": row["first_stage"], "baseline": _result_fields(base),
            "profiles": profiles, "minimum": minimum}


def _summary(history, cases):
    stats = []
    for index, extra in enumerate(ADDITIONS):
        wins = [row["seed"] for row in cases if row["profiles"][index]["result"]["solved"]]
        expanded = sum(row["profiles"][index]["extra_expanded_nodes"] for row in cases)
        stats.append({"additional_limit": extra, "additional_allocated_nodes": extra * len(cases),
                      "additional_expanded_nodes": expanded, "additional_wins": wins})
    return {"deals": len(history), "baseline_wins": sum(row["primary"]["solved"] for row in history),
            "continuation_failures": [row["seed"] for row in cases], "allocations": stats}


def run(verification, output):
    history, selected, sources = _load_cases(verification, output / "verification.json")
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for row in selected:
        try:
            cases.append(_profile(row, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
    totals = _summary(history, cases)
    winner = min(totals["allocations"], key=lambda row: (-len(row["additional_wins"]),
                                                        row["additional_expanded_nodes"], row["additional_limit"]))
    cohorts = {f"{start}_{end}": _summary([row for row in history if start <= row["seed"] <= end],
                                          [row for row in cases if start <= row["seed"] <= end]) for start, end in COHORTS}
    return {"inputs": sources, "settings": SETTINGS, "historical_deals": [row["seed"] for row in history],
            "reserved_validation_deals": RESERVED, "cases": cases, "summary": totals, "cohorts": cohorts,
            "selected_additional_limit": winner["additional_limit"],
            "fresh_searches_matched": len(cases) * (1 + len(ADDITIONS)),
            "exact_replayed_minimum_traces": sum(case["minimum"] is not None for case in cases)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="paired 6401–6450 terminal holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"initial queue extension calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
