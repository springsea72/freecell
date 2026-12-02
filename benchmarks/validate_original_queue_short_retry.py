"""Verify the frozen 5,600-node supplement on two independent cohorts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import _fresh
from benchmarks.calibrate_original_queue_gate import _rules
from benchmarks.calibrate_original_queue_gate_widening import _observe, _read
from benchmarks.calibrate_original_queue_short_retry import (
    HISTORY, RESERVED, SHORT_LIMITS, SETTINGS, WIDE_WINDOW, _inputs as _history, _newly_selected, _summary as _historical_summary,
    _trial_record,
)
from benchmarks.validate_combined_retries_cli import _inputs as _reserve
from benchmarks.validate_original_queue_gate import FROZEN_RULE, _case as _terminal_controls
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_progress_cli import _check_progress, _trial
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES
from replay import SEARCH_COUNT_FIELDS
from trace_io import moves_from_trace


PRIMARY, COMPLETE, EXISTING, WIDE, SHORT = METHODS = (
    "primary", "always_extend", "conditional_extend", "wide_extend", "short_extend",
)
REPLICATION_DEALS = list(range(7001, 7051))


def _inputs(verification, target):
    raw = verification.read_bytes()
    archive = json.loads(raw)
    latest, _ = read_file_reference(verification, archive["inputs"]["latest_holdout"])
    prior, count, refs = _history(latest, verification)
    want = [(row["seed"], pause, cost, trace is not None) for row, pause, _, cost, trace, _ in prior]
    rows = archive["cases"]
    got = [(row["seed"], row["pause"], row["complete"]["extra_expanded_nodes"], row["complete"]["solved"]) for row in rows]
    if (archive["inputs"] != refs or archive["settings"] != SETTINGS or archive["historical_deals"] != HISTORY or got != want
            or archive["full_searches_checked"] != len(prior)):
        raise ValueError("the short-retry calibration differs from the verified history")
    summary = _historical_summary(rows)
    plan = {"deals": RESERVED, "historical_deals_isolated": count, "short_limit": summary["selected"]["short_limit"],
            "extended_limit": EXTENDED_INITIAL_QUEUE_NODES, "wide_window": WIDE_WINDOW, "existing_rule": FROZEN_RULE}
    if (archive["summary"] != summary or archive["holdout_plan"] != plan or count != 3200 or plan["short_limit"] != 5600
            or archive["short_searches_checked"] != len(summary["short_seeds"]) * len(SHORT_LIMITS)):
        raise ValueError("expected the frozen 5,600-node policy and isolated deals")
    full = [row["complete"]["trace"] for row in rows if row["complete"]["solved"]]
    short = [attempt["trace"] for row in rows for attempt in row["short_trials"].values() if attempt["solved"]]
    if len(full) != archive["exact_full_archive_traces"] or len(short) != archive["exact_short_traces"]:
        raise ValueError("calibration traces did not match their archived counts")
    for trace in full + short:
        read_file_reference(verification, trace)
    window, payload = read_file_reference(verification, refs["window"])
    return window, {"calibration": _reference(verification, raw, target), "window": _reference(window, payload, target)}, plan


def _short_trial(row, limit, output):
    board, routed, _, snapshot = _observe(row)
    if snapshot != row["pause"] or not _newly_selected(snapshot):
        raise ValueError("the retained short-trial queue had a different pause")
    queue = routed.continuation
    short = queue.resume(limit, on_pause=None)
    if short != _fresh(board, limit):
        raise ValueError("the short continuation differed from a one-shot search")
    full = queue.resume(EXTENDED_INITIAL_QUEUE_NODES, on_pause=None) if short.reason == "max_nodes_exceeded" else short
    expected = row[COMPLETE]
    if any(getattr(full, key) != expected[key] for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "solved", "reason")):
        raise ValueError("the same queue at the full cap differed from the verified complete route")
    if full.solved:
        _, payload = read_file_reference(output / "verification.json", expected["trace"])
        if full.moves != moves_from_trace(json.loads(payload)):
            raise ValueError("the same queue at the full cap changed the winning path")
    result = _trial_record(row["seed"], limit, short, routed.result, output)
    return {**result, "search_start_step": 0, "opening": None, "total_expanded_nodes": short.expanded_nodes}


def _case(seed, window, limit, output, scratch):
    target = output / "verification.json"
    row = _terminal_controls(seed, window, output, scratch)
    conditional = row[EXISTING]
    current = _trial(row, conditional, extended=row["gate_passed"], combined=False)
    _check_progress(window, target, current, conditional, scratch, target)
    added = row["pause"] is not None and _newly_selected(row["pause"])
    short = _short_trial(row, limit, output) if added else conditional
    return {**row, "short_passed": added, WIDE: row[COMPLETE] if added else conditional, SHORT: short}


def _selected(row, method):
    if method == COMPLETE:
        return row["pause"] is not None
    if method == EXISTING:
        return row["gate_passed"]
    if method in (WIDE, SHORT):
        return row["gate_passed"] or row["short_passed"]
    return False


def _summary(rows):
    baseline_wins = {row["seed"] for row in rows if row[PRIMARY]["solved"]}
    baseline_cost = sum(row[PRIMARY]["total_expanded_nodes"] for row in rows)
    total_full = sum(row[COMPLETE]["total_expanded_nodes"] for row in rows)
    paused = [row for row in rows if row["pause"] is not None]
    attempts = {}
    for method in METHODS:
        costs = sum(row[method]["total_expanded_nodes"] for row in rows)
        wins = [row["seed"] for row in rows if row[method]["solved"]]
        chosen = [row for row in paused if _selected(row, method)]
        skipped = [row for row in paused if not _selected(row, method)]
        if not baseline_wins <= set(wins) or costs < baseline_cost or costs > total_full:
            raise ValueError("a policy lost a baseline win or reported impossible expansion totals")
        if (costs - baseline_cost != sum(row[method]["total_expanded_nodes"] - row[PRIMARY]["total_expanded_nodes"] for row in chosen)
                or any(row[method] != row[PRIMARY] for row in skipped)):
            raise ValueError("a policy changed a skipped result or attributed work to the wrong route")
        attempts[method] = {
            "winning_seeds": wins, "solved": len(wins), "additional_wins": sorted(set(wins) - baseline_wins),
            "total_expanded_nodes": costs, "extra_expanded_nodes": costs - baseline_cost, "avoided_expanded_nodes": total_full - costs,
            "attempted_seeds": [row["seed"] for row in chosen], "skipped_seeds": [row["seed"] for row in skipped],
            "skipped_wins": [row["seed"] for row in skipped if row[COMPLETE]["solved"]],
            "budget_missed_wins": [row["seed"] for row in chosen if row[COMPLETE]["solved"] and not row[method]["solved"]],
        }
    newly = [row for row in paused if row["short_passed"]]
    short_extra = sum(row[SHORT]["total_expanded_nodes"] - row[PRIMARY]["total_expanded_nodes"] for row in newly)
    wide_extra = sum(row[WIDE]["total_expanded_nodes"] - row[PRIMARY]["total_expanded_nodes"] for row in newly)
    if (attempts[WIDE]["total_expanded_nodes"] - attempts[SHORT]["total_expanded_nodes"] != wide_extra - short_extra
            or attempts[SHORT]["total_expanded_nodes"] - attempts[EXISTING]["total_expanded_nodes"] != short_extra):
        raise ValueError("newly triggered work did not reconcile with policy totals")
    return {
        "routes": dict(Counter(row["route"] for row in rows)), "eligible_seeds": [row["seed"] for row in paused], "methods": attempts,
        "supplement": {"seeds": [row["seed"] for row in newly], "wide_wins": [row["seed"] for row in newly if row[WIDE]["solved"]],
                       "short_wins": [row["seed"] for row in newly if row[SHORT]["solved"]],
                       "wide_expanded_nodes": wide_extra, "short_expanded_nodes": short_extra,
                       "saved_vs_wide": wide_extra - short_extra},
    }


def _winning_traces(rows):
    traces = {}
    for row in rows:
        for method in METHODS:
            outcome = row[method]
            if outcome["solved"]:
                ref = outcome["trace"]
                if traces.setdefault(ref["path"], ref) != ref:
                    raise ValueError("a winning trace had conflicting fingerprints")
    return traces


def _first_holdout(source, target, refs, plan):
    raw = source.read_bytes()
    data = json.loads(raw)
    for name in ("calibration", "window"):
        path, payload = read_file_reference(source, data["inputs"][name])
        if _reference(path, payload, target) != refs[name]:
            raise ValueError(f"the first cohort used a different {name}")
    rows = data["cases"]
    traces = _winning_traces(rows)
    if (data["holdout_plan"] != plan or data["settings"] != SETTINGS or [row["seed"] for row in rows] != plan["deals"]
            or data["summary"] != _summary(rows) or data["terminal_trials_checked"] != len(rows) * 3
            or data["short_trials_checked"] != len(data["summary"]["supplement"]["seeds"])
            or data["exact_replayed_winning_traces"] != len(traces) or "pooled_summary" in data):
        raise ValueError("expected the verified first 50-deal short-retry comparison")
    for row in rows:
        base, pause = row[PRIMARY], row["pause"]
        eligible = row["route"] == "continuation" and base["reason"] == "max_nodes_exceeded"
        current = pause is not None and _rules(pause)[FROZEN_RULE]
        short = pause is not None and _newly_selected(pause)
        if ((pause is not None) != eligible or row["gate_passed"] != current or row["short_passed"] != short
                or row[EXISTING] != (row[COMPLETE] if current else base)
                or row[WIDE] != (row[COMPLETE] if current or short else base)
                or (short and (row[SHORT]["node_limit"] != plan["short_limit"] or row[SHORT]["search_start_step"] != 0))
                or (not short and row[SHORT] != row[EXISTING])):
            raise ValueError(f"seed {row['seed']}: the archived route, decision or budget changed")
    for trace in traces.values():
        read_file_reference(source, trace)
    return rows, _reference(source, raw, target)


def _replication_plan(verification, window, plan, target):
    archive = json.loads(verification.read_bytes())
    widening, widening_doc = _read(verification, archive["inputs"]["widening_calibration"])
    anchor, combined = _read(widening, widening_doc["inputs"]["combined_second"])
    terminal, _ = read_file_reference(anchor, combined["inputs"]["terminal_verification"])
    checked, count, _ = _reserve(terminal, target, REPLICATION_DEALS, earlier_holdout=[*range(6651, 6951), *plan["deals"]])
    if checked.resolve() != window.resolve() or count != plan["historical_deals_isolated"] + len(plan["deals"]):
        raise ValueError("the second cohort overlaps historical evidence or uses different routing")
    return {**plan, "deals": REPLICATION_DEALS, "historical_deals_isolated": count}


def _check_pooled(first, second, pooled):
    if pooled["routes"] != dict(Counter(first["routes"]) + Counter(second["routes"])):
        raise ValueError("pooled route counts differ from the two cohorts")
    if pooled["eligible_seeds"] != first["eligible_seeds"] + second["eligible_seeds"]:
        raise ValueError("pooled pauses differ from the two cohorts")
    for method in METHODS:
        for key, value in pooled["methods"][method].items():
            if value != first["methods"][method][key] + second["methods"][method][key]:
                raise ValueError(f"pooled {method} totals differ from the two cohorts: {key}")
    for key, value in pooled["supplement"].items():
        if value != first["supplement"][key] + second["supplement"][key]:
            raise ValueError(f"pooled short retry totals differ from the two cohorts: {key}")


def run(verification, output, *, first_holdout=None):
    target = output / "verification.json"
    window, refs, plan = _inputs(verification, target)
    prior = []
    if first_holdout is not None:
        prior, refs["first_holdout"] = _first_holdout(first_holdout, target, refs, plan)
        plan = _replication_plan(verification, window, plan, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as directory:
        scratch = Path(directory) / "terminal.json"
        for seed in plan["deals"]:
            try:
                rows.append(_case(seed, window, plan["short_limit"], output, scratch))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"checked all three terminal controls and both candidates on {len(rows)}/{len(plan['deals'])} deals",
                      file=sys.stderr, flush=True)
    summary = _summary(rows)
    report = {"inputs": refs, "holdout_plan": plan, "settings": SETTINGS, "cases": rows, "summary": summary,
              "terminal_trials_checked": 3 * len(rows), "short_trials_checked": len(summary["supplement"]["seeds"]),
              "exact_replayed_winning_traces": len(_winning_traces(rows))}
    if prior:
        joined = prior + rows
        first_summary, pooled = _summary(prior), _summary(joined)
        _check_pooled(first_summary, summary, pooled)
        report.update(first_summary=first_summary, pooled_deals=[row["seed"] for row in joined], pooled_summary=pooled)
    return report


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified short original-queue calibration")
    parser.add_argument("--first-holdout", type=Path, help="verified 6951–7000 report for the 7001–7050 replication")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir, first_holdout=args.first_holdout))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"short original-queue holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
