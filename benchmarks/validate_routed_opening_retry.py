"""Compare fixed split and route-specific retries on reserved 50-deal cohorts."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import (
    ADDITIONS, BASE, RESERVED, SETTINGS as CALIBRATION_SETTINGS, _fresh, _load_cases, _reject_model_branch,
    _summary as _calibration_summary,
)
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_retry_split_cli import (
    SETTINGS as SPLIT_SETTINGS, _compare, _scan_source, _summary as _split_summary,
)
from benchmarks.validate_selected_opening_continuation import _check_primary, _inputs as _check_isolation
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH, solve_tail_progress_initial
from replay import SEARCH_COUNT_FIELDS
from trace_io import save_trace


DEALS = RESERVED.copy()
REPLICATION_DEALS = list(range(6501, 6551))
SETTINGS = {**SPLIT_SETTINGS, "original_queue_base_nodes": BASE, "original_queue_extra_nodes": FALLBACK_NODES,
            "original_queue_retry_trigger": "continuation_max_nodes_exceeded"}


def _inputs(verification, target, deals, *, previous_deals=()):
    raw = verification.read_bytes()
    calibration = json.loads(raw)
    terminal, terminal_raw = read_file_reference(verification, calibration["inputs"]["terminal_holdout"])
    window, window_raw = read_file_reference(verification, calibration["inputs"]["frozen_window"])
    history, eligible, refs = _load_cases(terminal, verification)
    profiles = calibration["cases"]
    if (calibration["settings"] != CALIBRATION_SETTINGS or calibration["reserved_validation_deals"] != DEALS
            or calibration["inputs"] != refs or calibration["historical_deals"] != [row["seed"] for row in history]
            or [row["seed"] for row in profiles] != [row["seed"] for row in eligible]
            or calibration["summary"] != _calibration_summary(history, profiles)
            or calibration["fresh_searches_matched"] != len(eligible) * (1 + len(ADDITIONS))):
        raise ValueError("the allocation was not calibrated on the verified historical deals")
    winner = min(calibration["summary"]["allocations"], key=lambda row: (-len(row["additional_wins"]),
                                                                   row["additional_expanded_nodes"], row["additional_limit"]))
    if winner["additional_limit"] != FALLBACK_NODES or calibration["selected_additional_limit"] != FALLBACK_NODES:
        raise ValueError("the calibration did not select the frozen 1,250-node extension")
    for row in profiles:
        if row["minimum"] is not None:
            read_file_reference(verification, row["minimum"]["trace"])

    previous, _ = read_file_reference(terminal, json.loads(terminal_raw)["inputs"]["previous_comparison"]["verification"])
    historical = [*range(6101, 6301), *calibration["historical_deals"], *previous_deals]
    checked_window, count, _, _ = _check_isolation(_scan_source(previous), target, deals=deals,
                                                  earlier_holdout=historical)
    if checked_window.resolve() != window.resolve() or count != 2700 + len(previous_deals):
        raise ValueError("the holdout overlaps the calibration or changes the frozen routing")
    return window, count, {"calibration": _reference(verification, raw, target),
                           "frozen_window": _reference(window, window_raw, target)}


def _extend_original_queue(row, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS,
                                         opening_search=_reject_model_branch, retain_continuation=True)
    _check_primary(routed, "continuation", row["first_stage"], row["primary"])
    if routed.continuation is None or routed.result.generated_nodes + 1 != BASE:
        raise ValueError("the CLI did not leave a paused original queue at 5,000 nodes")
    limit = BASE + FALLBACK_NODES
    result = routed.continuation.resume(limit)
    extra = result.expanded_nodes - routed.result.expanded_nodes
    if result != _fresh(board, limit) or extra < 0 or not 0 <= result.generated_nodes < limit:
        raise ValueError("the original queue extension disagrees with the independent capped search")
    counts = {key: getattr(result, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes")}
    outcome = {**counts, "solved": result.solved, "reason": result.reason, "opening": None, "search_start_step": 0,
               "total_expanded_nodes": result.expanded_nodes, "node_limit": limit, "path_length": len(result.moves)}
    if result.solved:
        trace = output / "traces" / f"seed_{seed:06d}" / "extended_original_queue.json"
        save_trace(trace, seed, limit, INITIAL_DEPTH, result, collapse_symmetries=True, search_start_step=0)
        _replay_winner(trace, seed, limit, 0, outcome)
        outcome["trace"] = _reference(trace, trace.read_bytes(), output / "verification.json")
    return {"nodes_allocated": FALLBACK_NODES, "extra_expanded_nodes": extra, "outcome": outcome}


def _case(seed, window, routing, output):
    row = _compare(seed, window, routing, output)
    extension = None
    if row["route"] == "continuation" and row["primary"]["reason"] == "max_nodes_exceeded":
        if row["stages"] or row["additional_nodes_allocated"] or row["split"]["solved"]:
            raise ValueError("the two retry routes overlapped")
        extension = _extend_original_queue(row, output)
    combined = row["split"] if extension is None else extension["outcome"]
    return {**row, "original_queue_extension": extension, "combined": combined}


def _summary(rows):
    split = _split_summary(rows)
    extended = [(row["seed"], row["original_queue_extension"]) for row in rows if row["original_queue_extension"] is not None]
    wins = [seed for seed, attempt in extended if attempt["outcome"]["solved"]]
    extra = sum(attempt["extra_expanded_nodes"] for _, attempt in extended)
    combined_wins = [row["seed"] for row in rows if row["combined"]["solved"] and not row["primary"]["solved"]]
    combined_nodes = sum(row["combined"]["total_expanded_nodes"] for row in rows)
    combined_solved = sum(row["combined"]["solved"] for row in rows)
    if (set(seed for seed, _ in extended).intersection(split["attempted_seeds"])
            or combined_nodes != split["split"]["total_expanded_nodes"] + extra
            or combined_solved != split["split"]["solved"] + len(wins)
            or combined_wins != sorted(split["additional_wins"] + wins) or split["losses"]):
        raise ValueError("combined results disagree with the sum of the disjoint retry routes")
    return {"baseline_and_split": split,
            "extension": {"attempted_seeds": [seed for seed, _ in extended], "fresh_searches_matched": len(extended),
                          "winning_seeds": wins, "extra_expanded_nodes": extra,
                          "additional_nodes_allocated": sum(attempt["nodes_allocated"] for _, attempt in extended)},
            "combined": {"solved": combined_solved, "total_expanded_nodes": combined_nodes,
                         "extra_expanded_nodes": split["extra_expanded_nodes"] + extra, "additional_wins": combined_wins}}


def _winning_traces(rows):
    return [row[method]["trace"] for row in rows for method in ("primary", "split", "combined") if row[method]["solved"]]


def _load_first_holdout(source, verification, target):
    raw = source.read_bytes()
    report = json.loads(raw)
    calibration, _ = read_file_reference(source, report["inputs"]["calibration"])
    if calibration.resolve() != verification.resolve():
        raise ValueError("the first holdout used a different allocation calibration")
    rows = report["cases"]
    traces = {trace["path"] for trace in _winning_traces(rows)}
    if (report["settings"] != SETTINGS or report["deals"] != DEALS or [row["seed"] for row in rows] != DEALS
            or report["historical_deals_verified"] != 2700 or report["summary"] != _summary(rows)
            or report["exact_replayed_winning_traces"] != len(traces) or "pooled_summary" in report):
        raise ValueError("expected the first verified 50-deal comparison")
    for trace in _winning_traces(rows):
        read_file_reference(source, trace)
    window, window_raw = read_file_reference(source, report["inputs"]["frozen_window"])
    return rows, _reference(source, raw, target), _reference(window, window_raw, target)


def _check_pooled(first, second, pooled):
    for group in ("extension", "combined"):
        for key, value in pooled[group].items():
            if value != first[group][key] + second[group][key]:
                raise ValueError(f"pooled {group} counts differ from the sum of the two cohorts")
    first_split, second_split, joint = (part["baseline_and_split"] for part in (first, second, pooled))
    for method in ("primary", "split"):
        for key, value in joint[method].items():
            if value != first_split[method][key] + second_split[method][key]:
                raise ValueError(f"pooled {method} counts differ from the sum of the two cohorts")
    for key in ("deals", "additional_wins", "attempted_seeds", "extra_expanded_nodes", "additional_nodes_allocated"):
        if joint[key] != first_split[key] + second_split[key]:
            raise ValueError(f"pooled split evidence differs from the two cohorts: {key}")
    for stage, result in joint["stages"].items():
        for key, value in result.items():
            if value != first_split["stages"][stage][key] + second_split["stages"][stage][key]:
                raise ValueError(f"pooled {stage} evidence differs from the two cohorts")


def run(verification, output, *, first_holdout=None):
    target = output / "verification.json"
    deals = DEALS if first_holdout is None else REPLICATION_DEALS
    prior_rows = []
    if first_holdout is not None:
        prior_rows, prior_ref, prior_window = _load_first_holdout(first_holdout, verification, target)
    previous_deals = [row["seed"] for row in prior_rows]
    window, count, refs = _inputs(verification, target, deals, previous_deals=previous_deals)
    if prior_rows:
        if refs["frozen_window"] != prior_window:
            raise ValueError("the first holdout used different routing inputs")
        refs["first_holdout"] = prior_ref
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_case(seed, window, routing, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    summary = _summary(rows)
    report = {"inputs": refs, "settings": SETTINGS, "deals": deals, "historical_deals_verified": count,
              "cases": rows, "summary": summary, "exact_replayed_winning_traces": len({trace["path"] for trace in _winning_traces(rows)})}
    if prior_rows:
        prior_summary, pooled = _summary(prior_rows), _summary(prior_rows + rows)
        _check_pooled(prior_summary, summary, pooled)
        report.update(first_summary=prior_summary, pooled_deals=previous_deals + deals, pooled_summary=pooled)
    return report


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="historical original-queue extension calibration")
    parser.add_argument("--first-holdout", type=Path, help="verified 6451–6500 receipt for the 6501–6550 replication")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir, first_holdout=args.first_holdout))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"routed retry holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
