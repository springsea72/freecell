"""Validate the fixed 5,000-node pause rule on reserved deals 6551–6600."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import _fresh
from benchmarks.calibrate_original_queue_gate import (
    EXPECTED_WINS, HISTORY, RESERVED, SETTINGS, _inputs as _calibration_inputs, _pause_at_base, _rules,
    _summary as _calibration_summary,
)
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure
from benchmarks.compare_opening_retry_split_cli import _scan_source
from benchmarks.validate_selected_opening_continuation import _inputs as _check_isolation
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_extension_cli import _check_case
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES
from replay import SEARCH_COUNT_FIELDS
from trace_io import save_trace


FROZEN_RULE = "recent_2000_or_pending_home"
METHODS = ("primary", "always_extend", "conditional_extend")


def _inputs(verification, target):
    raw = verification.read_bytes()
    calibration = json.loads(raw)
    second, _ = read_file_reference(verification, calibration["inputs"]["second_holdout"])
    historical, refs = _calibration_inputs(second, verification)
    cases = calibration["cases"]
    summary = _calibration_summary(cases)
    chosen = min(summary, key=lambda name: (-len(summary[name]["winning_seeds"]), summary[name]["extra_expanded_nodes"]))
    if (calibration["settings"] != SETTINGS or calibration["historical_deals"] != HISTORY
            or calibration["reserved_validation_deals"] != RESERVED or calibration["inputs"] != refs
            or calibration["summary"] != summary or calibration["selected_rule"] != chosen or chosen != FROZEN_RULE
            or tuple(summary[chosen]["winning_seeds"]) != EXPECTED_WINS or summary[chosen]["avoided_expanded_nodes"] <= 0
            or calibration["fresh_extension_matches"] != len(historical)
            or calibration["exact_replayed_winning_traces"] != len(EXPECTED_WINS)
            or [(row["seed"], row["extra_expanded_nodes"], row["solved"]) for row in cases]
            != [(row["seed"], expected["extra_expanded_nodes"], winning is not None)
                for _, row, expected, winning in historical]):
        raise ValueError("expected the fixed rule from the verified five-cohort calibration")
    for row in cases:
        if row["trace"] is not None:
            read_file_reference(verification, row["trace"])

    window, window_raw = read_file_reference(verification, refs["window"])
    profiles, profile_raw = read_file_reference(verification, refs["historical_extension_profiles"])
    terminal, terminal_raw = read_file_reference(profiles, json.loads(profile_raw)["inputs"]["terminal_holdout"])
    prior, _ = read_file_reference(terminal, json.loads(terminal_raw)["inputs"]["previous_comparison"]["verification"])
    checked, count, _, _ = _check_isolation(_scan_source(prior), target, deals=RESERVED,
                                            earlier_holdout=[*range(6101, 6301), *HISTORY])
    if checked.resolve() != window.resolve() or count != 2800:
        raise ValueError("the holdout did not follow the frozen routing and disjoint historical seeds")
    return window, count, {"calibration": _reference(verification, raw, target),
                           "window": _reference(window, window_raw, target)}


def _extension(row, directory, target):
    board, base, queue, snapshot = _pause_at_base(row)
    limit = EXTENDED_INITIAL_QUEUE_NODES
    result = queue.resume(limit, on_pause=None)
    extra = result.expanded_nodes - base.expanded_nodes
    if result != _fresh(board, limit) or extra < 0 or result.generated_nodes >= limit:
        raise ValueError("observing the pause changed the capped search")
    stats = {key: getattr(result, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes")}
    outcome = {**stats, "solved": result.solved, "reason": result.reason, "node_limit": limit, "path_length": len(result.moves),
               "search_start_step": 0, "opening": None, "total_expanded_nodes": result.expanded_nodes}
    if result.solved:
        path = directory / "extended.json"
        save_trace(path, row["seed"], limit, INITIAL_DEPTH, result, collapse_symmetries=True, search_start_step=0)
        outcome["trace"] = _reference(path, path.read_bytes(), target)
    return snapshot, {"nodes_allocated": FALLBACK_NODES, "extra_expanded_nodes": extra, "outcome": outcome}


def _case(seed, window, output, scratch):
    target = output / "verification.json"
    directory = output / "traces" / f"seed_{seed:06d}"
    primary_path = directory / "primary.json"
    route, progress, base = _measure(seed, CANDIDATE, window, primary_path)
    if base["solved"]:
        base["trace"] = _reference(primary_path, primary_path.read_bytes(), target)
    row = {"seed": seed, "route": route, "first_stage": progress, "primary": base}
    pause, extension = None, None
    if route == "continuation" and base["reason"] == "max_nodes_exceeded":
        pause, extension = _extension(row, directory, target)
    decision = pause is not None and _rules(pause)[FROZEN_RULE]
    always = extension["outcome"] if extension is not None else base
    _check_case(window, target, {**row, "original_queue_extension": extension}, "extension_only", scratch, target)
    return {**row, "pause": pause, "gate_passed": decision, "always_extend": always,
            "conditional_extend": always if decision else base}


def _summary(rows):
    eligible = [row for row in rows if row["pause"] is not None]
    triggered = [row for row in eligible if row["gate_passed"]]
    skipped = [row for row in eligible if not row["gate_passed"]]
    totals = {method: {"winning_seeds": [row["seed"] for row in rows if row[method]["solved"]],
                       "total_expanded_nodes": sum(row[method]["total_expanded_nodes"] for row in rows)} for method in METHODS}
    for arm in totals.values():
        arm["solved"] = len(arm["winning_seeds"])
        arm["extra_expanded_nodes"] = arm["total_expanded_nodes"] - totals["primary"]["total_expanded_nodes"]
    avoided = sum(row["always_extend"]["total_expanded_nodes"] - row["primary"]["total_expanded_nodes"] for row in skipped)
    if avoided != totals["always_extend"]["extra_expanded_nodes"] - totals["conditional_extend"]["extra_expanded_nodes"]:
        raise ValueError("saved expansions did not match the skipped trials")
    return {"routes": dict(Counter(row["route"] for row in rows)), "methods": totals,
            "eligible_seeds": [row["seed"] for row in eligible], "triggered_seeds": [row["seed"] for row in triggered],
            "skipped_seeds": [row["seed"] for row in skipped], "skipped_wins": [row["seed"] for row in skipped if row["always_extend"]["solved"]],
            "avoided_expanded_nodes": avoided}


def run(verification, output):
    target = output / "verification.json"
    window, count, refs = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as scratch:
        for seed in RESERVED:
            try:
                rows.append(_case(seed, window, output, Path(scratch) / "terminal.json"))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"verified {len(rows)}/{len(RESERVED)} holdout deals", file=sys.stderr, flush=True)
    summary = _summary(rows)
    traces = {row[method]["trace"]["path"] for row in rows for method in METHODS if row[method]["solved"]}
    return {"inputs": refs, "settings": SETTINGS, "frozen_rule": FROZEN_RULE, "historical_deals_verified": count,
            "deals": RESERVED, "cases": rows, "summary": summary, "terminal_pairs_checked": len(rows),
            "fresh_extension_matches": len(summary["eligible_seeds"]), "exact_replayed_winning_traces": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6301–6550 pause-rule calibration")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original queue gate holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
