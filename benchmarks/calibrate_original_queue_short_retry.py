"""Compare three short extensions for original queues newly selected by the wider window."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import BASE, _fresh
from benchmarks.calibrate_original_queue_gate import _rules
from benchmarks.calibrate_original_queue_gate_widening import (
    BASELINE, MISSED_SEED, _extension_rows, _inputs as _historical_inputs, _observe, _read, _totals,
)
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_combined_retries_cli import _inputs as _reserve
from benchmarks.validate_original_queue_gate import FROZEN_RULE
from benchmarks.validate_selected_opening_700_cli_holdout import (
    DEALS as LAST_DEALS, SETTINGS as LAST_SETTINGS, _inputs as _latest_inputs, _summary as _latest_summary, _winning_traces,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import INITIAL_DEPTH
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES
from trace_io import save_trace


HISTORY = list(range(6301, 6951))
RESERVED = list(range(6951, 7001))
SHORT_LIMITS = (5500, 5600, 5750)
WIDE_WINDOW = 3000
SETTINGS = {"pause_limit": BASE, "existing_rule": FROZEN_RULE, "existing": BASELINE,
            "extended_limit": EXTENDED_INITIAL_QUEUE_NODES, "short_limits": list(SHORT_LIMITS),
            "short_peak_age": {"start_inclusive": BASELINE["peak_window"], "end_exclusive": WIDE_WINDOW},
            "selection_order": ["most_wins", "fewest_extra_expansions", "smallest_short_limit"]}


def _inputs(verification, target):
    raw = verification.read_bytes()
    latest = json.loads(raw)
    previous, previous_doc = _read(verification, latest["inputs"]["previous_holdout"])
    terminal, _ = read_file_reference(verification, latest["inputs"]["terminal"])
    window, count, refs = _latest_inputs(previous, terminal, verification)
    rows = latest["cases"]
    if (latest["settings"] != LAST_SETTINGS or latest["inputs"] != refs or latest["deals"] != LAST_DEALS
            or [row["seed"] for row in rows] != LAST_DEALS or latest["historical_deals_isolated"] != count
            or latest["summary"] != _latest_summary(rows) or latest["terminal_trials_checked"] != len(rows) * 3
            or latest["exact_replayed_winning_traces"] != len(_winning_traces(rows))):
        raise ValueError("expected the released-options 6901–6950 archive")
    calibration, widening = _read(previous, previous_doc["inputs"]["calibration"])
    budget, _ = read_file_reference(calibration, widening["inputs"]["budget_second"])
    older, expected_refs, _ = _historical_inputs(budget, calibration)
    if widening["inputs"] != expected_refs:
        raise ValueError("the widening calibration inputs changed")
    earlier_band = _extension_rows(previous, previous_doc["cases"], lambda row: row["always_extend"])
    later_band = _extension_rows(verification, rows, lambda row: row["original_queue_extension"]["outcome"])
    cases = older + earlier_band + later_band
    seeds = [row["seed"] for row, *_ in cases]
    if sorted(set(seeds)) != seeds or len(cases) != 100:
        raise ValueError("expected 100 distinct archived original-queue pauses")

    anchor, combined = _read(calibration, widening["inputs"]["combined_second"])
    terminal_anchor, _ = read_file_reference(anchor, combined["inputs"]["terminal_verification"])
    checked, isolated, _ = _reserve(terminal_anchor, target, RESERVED, earlier_holdout=list(range(6651, 6951)))
    if checked.resolve() != window.resolve() or isolated != 3200:
        raise ValueError("the next independent deals overlap previous evidence or changed routing")
    return cases, isolated, {
        "latest_holdout": _reference(verification, raw, target), "widening_holdout": _reference(previous, previous.read_bytes(), target),
        "widening_calibration": _reference(calibration, calibration.read_bytes(), target),
        "window": _reference(window, window.read_bytes(), target),
    }


def _newly_selected(snapshot):
    return (not _rules(snapshot)[FROZEN_RULE] and snapshot["peak_foundation_cards"] > 0
            and BASELINE["peak_window"] <= snapshot["expansions_since_peak"] < WIDE_WINDOW)


def _trial_record(seed, limit, result, base, output):
    extra = result.expanded_nodes - base.expanded_nodes
    if extra < 0 or result.generated_nodes >= limit:
        raise ValueError("the measured extension exceeded its cap or reduced prior work")
    data = {key: value for key, value in _result_fields(result).items() if key != "moves"}
    record = {**data, "node_limit": limit, "extra_expanded_nodes": extra, "path_length": len(result.moves)}
    if result.solved:
        path = output / "traces" / f"seed_{seed:06d}" / f"short_{limit}.json"
        save_trace(path, seed, limit, INITIAL_DEPTH, result, collapse_symmetries=True, search_start_step=0)
        _replay_winner(path, seed, limit, 0, {**record, "opening": None})
        record["trace"] = _reference(path, path.read_bytes(), output / "verification.json")
    return record


def _measure(row, expected_pause, expected, extra, trace, source, output):
    seed = row["seed"]
    board, routed, _, snapshot = _observe(row)
    if snapshot != expected_pause:
        raise ValueError("the reproduced 5,000-node pause changed from the archive")
    result = routed.result
    trials = {}
    eligible = _newly_selected(snapshot)
    caps = (*SHORT_LIMITS, EXTENDED_INITIAL_QUEUE_NODES) if eligible else (EXTENDED_INITIAL_QUEUE_NODES,)
    for limit in caps:
        if result.reason == "max_nodes_exceeded":
            result = routed.continuation.resume(limit, on_pause=None)
        if result != _fresh(board, limit):
            raise ValueError(f"the retained queue differed from a fresh search at {limit} nodes")
        if limit != EXTENDED_INITIAL_QUEUE_NODES:
            trials[str(limit)] = _trial_record(seed, limit, result, routed.result, output)
    measured = _result_fields(result)
    if (result.expanded_nodes - routed.result.expanded_nodes != extra
            or any(measured[key] != expected[key] for key in measured.keys() & expected.keys())
            or result.solved != (trace is not None)):
        raise ValueError("the complete queue result differed from the verified historical result")

    complete = {"node_limit": EXTENDED_INITIAL_QUEUE_NODES, "solved": result.solved, "reason": result.reason,
                "extra_expanded_nodes": extra}
    if trace is not None:
        path, raw = read_file_reference(source, trace)
        cap = trace.get("node_limit", EXTENDED_INITIAL_QUEUE_NODES)
        _replay_winner(path, seed, cap, 0, {**measured, "path_length": len(result.moves), "opening": None})
        complete["trace"] = {**_reference(path, raw, output / "verification.json"), "node_limit": cap}
    return {"seed": seed, "pause": snapshot, "existing_passed": _rules(snapshot)[FROZEN_RULE],
            "short_passed": eligible, "short_trials": trials, "complete": complete}


def _summary(rows):
    complete = [dict(seed=row["seed"], **row["complete"]) for row in rows]
    winners = {row["seed"] for row in complete if row["solved"]}
    full_cost = sum(row["extra_expanded_nodes"] for row in complete)
    existing = [dict(seed=row["seed"], **row["complete"]) for row in rows if row["existing_passed"]]
    additional = [row for row in rows if row["short_passed"]]
    wide = existing + [dict(seed=row["seed"], **row["complete"]) for row in additional]
    existing_total = _totals(existing, winners, full_cost)
    wide_total = _totals(sorted(wide, key=lambda row: row["seed"]), winners, full_cost)
    trials = {}
    for limit in SHORT_LIMITS:
        patched = [dict(seed=row["seed"], **row["short_trials"][str(limit)]) for row in additional]
        outcome = _totals(sorted(existing + patched, key=lambda row: row["seed"]), winners, full_cost)
        outcome.update(short_limit=limit, short_winning_seeds=[row["seed"] for row in patched if row["solved"]],
                       short_expanded_nodes=sum(row["extra_expanded_nodes"] for row in patched),
                       saved_vs_wide=wide_total["extra_expanded_nodes"] - outcome["extra_expanded_nodes"],
                       extra_vs_existing=outcome["extra_expanded_nodes"] - existing_total["extra_expanded_nodes"])
        trials[str(limit)] = outcome
    selected = min(trials.values(), key=lambda entry: (-len(entry["winning_seeds"]), entry["extra_expanded_nodes"], entry["short_limit"]))
    return {"always": _totals(complete, winners, full_cost), "existing": existing_total, "wide": wide_total,
            "short_seeds": [row["seed"] for row in additional], "short": trials, "selected": selected}


def run(verification, output):
    target = output / "verification.json"
    cases, count, refs = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(*case, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case[0]['seed']}: {exc}") from exc
        if len(rows) % 20 == 0:
            print(f"verified archived queues and short caps on {len(rows)}/{len(cases)} pauses", file=sys.stderr, flush=True)
    summary = _summary(rows)
    if summary["existing"]["missed_wins"] != [MISSED_SEED] or summary["selected"]["missed_wins"]:
        raise ValueError("the missed win or the full-win short candidate did not reproduce")
    traces = [stage for row in rows for stage in row["short_trials"].values() if stage["solved"]]
    return {"inputs": refs, "historical_deals": HISTORY, "settings": SETTINGS, "cases": rows, "summary": summary,
            "full_searches_checked": len(rows), "short_searches_checked": len(summary["short_seeds"]) * len(SHORT_LIMITS),
            "exact_full_archive_traces": len(summary["always"]["winning_seeds"]), "exact_short_traces": len(traces),
            "holdout_plan": {"deals": RESERVED, "historical_deals_isolated": count, "short_limit": summary["selected"]["short_limit"],
                             "extended_limit": EXTENDED_INITIAL_QUEUE_NODES, "wide_window": WIDE_WINDOW,
                             "existing_rule": FROZEN_RULE}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6901–6950 terminal report")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original-queue short retry calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
