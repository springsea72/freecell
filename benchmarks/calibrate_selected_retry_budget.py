"""Compare opening retries across 6301–6750 and freeze an independent test on 6751–6800."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.validate_combined_retries_cli import (
    DEALS as FIRST_COMBINED_DEALS, METHODS as COMBINED_METHODS, REPLICATION_DEALS as SECOND_COMBINED_DEALS,
    SETTINGS as COMBINED_SETTINGS, _check_pooled, _inputs as _reserved_inputs, _load_first_holdout,
    _summary as _combined_summary, _winning_traces,
)
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_selected_opening_continuation import _reproduce_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from opening_retry import OpeningRetryStage, RESTART_FUSION, RESUME_SELECTED, SPLIT_RETRY_SHARES, split_opening_retry
from replay import reproduce_search
from solver import solve
from trace_io import move_to_dict, save_trace


HISTORY = list(range(6301, 6751))
RESERVED = list(range(6751, 6801))
SPLIT, SHORT, FULL = METHODS = ("split_700_550", "selected_700", "selected_1250")
PROBE_DEPTH = INITIAL_DEPTH - 1
SETTINGS = {
    "split_shares": list(SPLIT_RETRY_SHARES), "selected_additions": {SHORT: SPLIT_RETRY_SHARES[0], FULL: FALLBACK_NODES},
    "same_opening_or_no_alternative": FALLBACK_NODES, "no_retained_queue": "stock_split_fallback",
    "depth_after_opening": PROBE_DEPTH, "collapse_symmetries": True,
    "selection_order": ["most_wins", "fewest_extra_expansions", "fewest_allocated_nodes", "method_order"],
    "method_order": list(METHODS),
}


def _read_report(path, ref):
    source, payload = read_file_reference(path, ref)
    return source, json.loads(payload)


def _history(verification, target):
    raw = verification.read_bytes()
    latest = json.loads(raw)
    refs = latest["inputs"]
    terminal, terminal_doc = _read_report(verification, refs["terminal_verification"])
    first_path, _ = read_file_reference(verification, refs["first_holdout"])
    first, first_ref, first_window = _load_first_holdout(first_path, terminal, target)
    second = latest["cases"]
    second_traces = {trace["path"] for trace in _winning_traces(second)}
    if (latest["settings"] != COMBINED_SETTINGS or latest["deals"] != SECOND_COMBINED_DEALS
            or [row["seed"] for row in second] != SECOND_COMBINED_DEALS
            or latest["pooled_deals"] != FIRST_COMBINED_DEALS + SECOND_COMBINED_DEALS
            or latest["historical_deals_verified"] != 2950 or latest["first_summary"] != _combined_summary(first)
            or latest["summary"] != _combined_summary(second) or latest["pooled_summary"] != _combined_summary(first + second)
            or latest["terminal_trials_checked"] != len(second) * len(COMBINED_METHODS)
            or latest["exact_replayed_winning_traces"] != len(second_traces)):
        raise ValueError("expected the second verified combined retry cohort")
    _check_pooled(latest["first_summary"], latest["summary"], latest["pooled_summary"])
    window, count, isolation = _reserved_inputs(terminal, target, RESERVED, earlier_holdout=latest["pooled_deals"])
    latest_window, window_raw = read_file_reference(verification, refs["window"])
    if count != 3000 or latest_window.resolve() != window.resolve() or isolation["window"] != first_window:
        raise ValueError("reserved deals or routing differ from the isolated archive")

    gate_two, gate_doc = _read_report(terminal, terminal_doc["inputs"]["second_holdout"])
    gate_one = _read_report(gate_two, gate_doc["inputs"]["first_holdout"])
    calibration, calibration_doc = _read_report(gate_two, gate_doc["inputs"]["calibration"])
    routed_one = _read_report(calibration, calibration_doc["inputs"]["first_holdout"])
    routed_two = _read_report(calibration, calibration_doc["inputs"]["second_holdout"])
    profiles, profile_doc = _read_report(calibration, calibration_doc["inputs"]["historical_extension_profiles"])
    split_cli, cli_doc = _read_report(profiles, profile_doc["inputs"]["terminal_holdout"])
    split_two, split_doc = _read_report(split_cli, cli_doc["inputs"]["previous_comparison"]["report"])
    split_one = _read_report(split_two, split_doc["inputs"]["first_split_holdout"]["report"])
    cohorts = [split_one, (split_two, split_doc), (split_cli, cli_doc), routed_one, routed_two, gate_one, (gate_two, gate_doc),
               (first_path, {"cases": first, "deals": FIRST_COMBINED_DEALS}), (verification, latest)]
    for start, (_, doc) in zip(range(6301, 6751, 50), cohorts, strict=True):
        expected = list(range(start, start + 50))
        if doc["deals"] != expected or [row["seed"] for row in doc["cases"]] != expected:
            raise ValueError(f"historical cohort {start} had missing, overlapping or reordered deals")
    return window, cohorts, {"cohorts": [_reference(source, source.read_bytes(), target) for source, _ in cohorts],
                             "first_combined": first_ref, "last_combined": _reference(verification, raw, target),
                             "window": _reference(window, window_raw, target)}, count


def _archived_stages(row):
    if "conditional_extend" in row:
        return None, None
    trial = row["split"]
    if "always_and_split" in row:
        return ([], None) if trial is None else (trial["stages"], trial["outcome"].get("trace"))
    if "stages" in row:
        return row["stages"], trial.get("trace")
    if trial is None:
        return [], None
    stages = []
    for method in (RESUME_SELECTED, RESTART_FUSION):
        if method not in trial["stages"]:
            continue
        stage = trial["stages"][method]
        chained = row["primary"]["node_limit"] if method == RESUME_SELECTED else 0
        stages.append({"method": method, "opening": stage["opening"], "node_limit": stage["limit"],
                       "nodes_allocated": stage["limit"] - chained, "expanded_nodes": stage["extra_expanded_nodes"],
                       "reason": stage["outcome"]["reason"]})
    return stages, trial["stages"][stages[-1]["method"]]["outcome"].get("trace")


def _selected_controls(branch, fused, same, split):
    if branch.continuation is None or same or fused is None:
        return {SHORT: split, FULL: split}
    short_cap = branch.selected_limit + SPLIT_RETRY_SHARES[0]
    full_cap = branch.selected_limit + FALLBACK_NODES
    short = branch.continuation.resume(short_cap, on_pause=None)
    full = branch.continuation.resume(full_cap, on_pause=None) if short.reason == "max_nodes_exceeded" else short
    return {
        SHORT: (OpeningRetryStage(RESUME_SELECTED, branch.opening_move, short_cap, SPLIT_RETRY_SHARES[0],
                                  short.expanded_nodes - branch.result.expanded_nodes, short),),
        FULL: (OpeningRetryStage(RESUME_SELECTED, branch.opening_move, full_cap, FALLBACK_NODES,
                                 full.expanded_nodes - branch.result.expanded_nodes, full),),
    }


def _stage_record(board, stage, seed, output, traces):
    child = board.clone()
    if (not child.apply_move(stage.move) or stage.expanded_nodes < 0
            or stage.result != solve(child, stage.node_limit, PROBE_DEPTH, collapse_symmetries=True)):
        raise ValueError("the retained stage did not match a fresh search from its legal opening and cumulative limit")
    record = {"method": stage.method, "opening": move_to_dict(stage.move), "node_limit": stage.node_limit,
              "nodes_allocated": stage.additional_nodes, "expanded_nodes": stage.expanded_nodes, "reason": stage.result.reason}
    if stage.result.solved:
        key = (stage.method, stage.node_limit)
        if key not in traces:
            path = output / "traces" / f"seed_{seed:06d}" / f"{stage.method}_{stage.node_limit}.json"
            result = replace(stage.result, moves=[stage.move, *stage.result.moves])
            save_trace(path, seed, stage.node_limit, PROBE_DEPTH, result, collapse_symmetries=True, search_start_step=1)
            payload = path.read_bytes()
            if reproduce_search(json.loads(payload)) != result:
                raise ValueError("a saved retry trace did not replay from its exact search position")
            traces[key] = _reference(path, payload, output / "verification.json")
        record["trace"] = traces[key]
    return record


def _retry_trials(row, routing, output):
    seed, primary = row["seed"], row["primary"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, row["first_stage"], primary)
    fused = routing.select_opening(board)
    same = fused is not None and branch.opening_move == fused[0]
    split = split_opening_retry(branch, fused)
    if not split:
        return same, {}, {}
    control = _reproduce_primary(board, routing, row["first_stage"], primary)
    methods = {SPLIT: split, **_selected_controls(control, fused, same, split)}
    if methods[SPLIT][0] != methods[SHORT][0]:
        raise ValueError("the first split stage differed from its isolated selected-queue control")
    traces = {}
    trials = {name: [_stage_record(board, stage, seed, output, traces) for stage in stages] for name, stages in methods.items()}
    return same, methods, trials


def _compare(source, row, routing, output):
    same, methods, trials = _retry_trials(row, routing, output)
    if not trials:
        raise ValueError("an archived model-branch failure had no legal split retry")
    archived, archived_trace = _archived_stages(row)
    if archived is not None:
        live = [{key: value for key, value in stage.items() if key != "trace"} for stage in trials[SPLIT]]
        if live != archived or (archived_trace is not None) != methods[SPLIT][-1].result.solved:
            raise ValueError("the split stages changed from their archive")
        if archived_trace is not None:
            _, raw = read_file_reference(source, archived_trace)
            _, actual = read_file_reference(output / "verification.json", trials[SPLIT][-1]["trace"])
            if raw != actual:
                raise ValueError("the split winner trace changed from its archive")
    return {"seed": row["seed"], "primary": row["primary"], "same_opening": same, "split_archive_matched": archived is not None,
            "trials": trials}


def _summary(all_rows, rows):
    base_wins = sum(row["primary"]["solved"] for row in all_rows)
    base_expansions = sum(row["primary"]["total_expanded_nodes"] for row in all_rows)
    methods = {}
    for name in METHODS:
        trials = [(row["seed"], row["trials"][name]) for row in rows]
        winners = [seed for seed, stages in trials if stages[-1]["reason"] == "won"]
        stages = {}
        for method in (RESUME_SELECTED, RESTART_FUSION):
            executed = [(seed, stage) for seed, trial in trials for stage in trial if stage["method"] == method]
            stages[method] = {"attempted_seeds": [seed for seed, _ in executed],
                              "winning_seeds": [seed for seed, stage in executed if stage["reason"] == "won"],
                              "extra_expanded_nodes": sum(stage["expanded_nodes"] for _, stage in executed)}
        extra = sum(stage["extra_expanded_nodes"] for stage in stages.values())
        methods[name] = {"additional_wins": winners, "solved": base_wins + len(winners), "extra_expanded_nodes": extra,
                         "total_expanded_nodes": base_expansions + extra,
                         "nodes_allocated": sum(stage["nodes_allocated"] for _, trial in trials for stage in trial),
                         "stages": stages}
    split_wins = set(methods[SPLIT]["additional_wins"])
    return {"primary_solved": base_wins, "primary_expanded_nodes": base_expansions, "methods": methods,
            "paired_against_split": {method: _paired(set(methods[method]["additional_wins"]), split_wins) for method in (SHORT, FULL)}}


def _candidate(summary):
    methods = summary["methods"]
    return min(METHODS, key=lambda name: (-methods[name]["solved"], methods[name]["extra_expanded_nodes"],
                                          methods[name]["nodes_allocated"], METHODS.index(name)))


def run(verification, output):
    target = output / "verification.json"
    window, cohorts, refs, isolated = _history(verification, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, doc in cohorts:
        for row in doc["cases"]:
            chosen = row["route"] == "model_branch" and not row["primary"]["solved"]
            archived, _ = _archived_stages(row)
            if archived is not None and bool(archived) != chosen:
                raise ValueError(f"seed {row['seed']}: archived split and baseline eligibility differ")
            if chosen:
                try:
                    rows.append(_compare(source, row, routing, output))
                except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                    raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"checked opening retries through seed {doc['deals'][-1]}", file=sys.stderr, flush=True)
    all_rows = [row for _, doc in cohorts for row in doc["cases"]]
    summary = _summary(all_rows, rows)
    candidate = _candidate(summary)
    traces = {s["trace"]["path"] for row in rows for trial in row["trials"].values() for s in trial if "trace" in s}
    return {"inputs": refs, "settings": SETTINGS, "historical_deals": HISTORY,
            "routes": dict(Counter(row["route"] for row in all_rows)), "cases": rows, "summary": summary,
            "exact_replayed_winning_traces": len(traces),
            "holdout_plan": {"deals": RESERVED, "candidate": candidate, "control": SPLIT, "methods": list(METHODS),
                             "original_queue_rule": COMBINED_SETTINGS["frozen_rule"], "historical_deals_isolated": isolated}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="second combined terminal holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"selected retry budget calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
