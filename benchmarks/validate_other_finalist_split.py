"""Validate the frozen 300/950 retry on two independent cohorts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_original_queue_gate import _rules
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.compare_other_finalist_split import (
    BUDGET_FIELDS, CANDIDATE, METHODS as RETRIES, RESERVED as DEALS, SETTINGS as CALIBRATION_SETTINGS,
    _candidate, _inputs as _calibration_inputs, _measure as _historical_measure, _record, _summary as _calibration_summary,
)
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_selected_opening_700_cli_holdout import SHORT, SPLIT, SETTINGS as CLI_SETTINGS, _case as _released_case
from benchmarks.validate_selected_opening_continuation import _reproduce_primary
from benchmarks.validate_selected_retry_budget import _opening_outcome, _winning_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_retry import split_opening_retry


BASE = "primary"
METHODS = (BASE, *RETRIES)
REPLICATION_DEALS = list(range(7151, 7201))
SETTINGS = {"published_cli": CLI_SETTINGS, "calibration": CALIBRATION_SETTINGS,
            "candidate_entry": "python_benchmark", "unavailable_other_finalist": "use_published_split"}


def _inputs(verification, target):
    path, calibration, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    first, _ = read_file_reference(path, calibration["inputs"]["equal_retry"]["verification"])
    prior, window, inputs, expected = _calibration_inputs(first, target)
    rows = calibration["cases"]
    actual = {name: (_reference(*read_file_reference(path, link), target) if "path" in link else
                     {key: _reference(*read_file_reference(path, ref), target) for key, ref in link.items()})
              for name, link in calibration["inputs"].items()}
    if (calibration["settings"] != CALIBRATION_SETTINGS or calibration["summary"] != _calibration_summary(rows)
            or actual != expected or calibration["deals"] != [row["seed"] for row in rows]
            or calibration["deals"] != [r["seed"] for _, r in inputs]
            or calibration["reserved_validation_deals"] != DEALS or proof["reserved_validation_deals_used"] is not False
            or proof["policy_outcomes_reproduced"] != len(rows) * len(RETRIES)):
        raise ValueError("expected the independently reproduced frozen split calibration")
    for row in rows:
        for outcome in row["methods"].values():
            if outcome["solved"]:
                read_file_reference(path, outcome["stages"][-1]["trace"])

    holdout, raw = read_file_reference(path, calibration["inputs"]["holdout"]["report"])
    history = json.loads(raw)
    count = history["historical_deals_isolated"] + len(history["deals"])
    if (count != 3350 or history["deals"] != list(range(7051, 7101)) or DEALS != list(range(7101, 7151))
            or set(DEALS).intersection(range(3751, 3751 + count))
            or set(DEALS).intersection(history["splits"]["readout_training_deals"] + history["splits"]["readout_review_deals"])):
        raise ValueError("the reserved deals intersect an earlier evaluation, training, or review split")
    manifest, manifest_raw = read_file_reference(holdout, history["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, manifest_raw, set(DEALS))
    controls = {r["seed"]: (case, archived, r) for (case, archived), r in zip(inputs, rows, strict=True)
                if r["seed"] in (6932, 6934)}
    return prior, window, controls, count, {"calibration": refs, **actual, "frozen_manifest": _reference(manifest, manifest_raw, target)}


def _check_released(row, method, budget, output):
    published = row["opening_trials"][method]
    if (published["additional_nodes_allocated"] != budget["additional_nodes_allocated"]
            or len(published["stages"]) != len(budget["stages"])
            or any(any(stage[key] != value for key, value in recorded.items())
                   for stage, recorded in zip(budget["stages"], published["stages"], strict=True))):
        raise ValueError("the retained control did not reproduce the released terminal stages")
    final = budget["stages"][-1]
    _check_cli_outcome(output / "comparison.json", output, published["outcome"],
                       {"move": final["opening"], "outcome": final["outcome"]}, row["primary"]["total_expanded_nodes"],
                       total_expanded=budget["extra_expanded_nodes"])


def _branch(row, routing, models, output):
    board = FreeCellGame(seed=row["seed"])
    branch = _reproduce_primary(board, routing, row["first_stage"], row["primary"])
    fused = routing.select_opening(board)
    selected_before = branch.result
    published = split_opening_retry(branch, fused)
    traces = {}
    split = _record(board, row, published, selected_before, None, output, traces)
    short = _record(board, row, published[:1], selected_before, None, output, traces)
    budgets = {SHORT: short, SPLIT: split}
    for method, budget in budgets.items():
        _check_released(row, method, budget, output)
    if row["same_opening"]:
        return "same_opening", {**budgets, CANDIDATE: split}, row["outcomes"][SPLIT]

    value, action, torch = models
    choices = _shortlist(board, value, action, torch)
    trial, result, position = _search_two_stage(choices, value, torch)
    if position is not None and (result != selected_before or choices[position][1] != branch.opening_move):
        raise ValueError("the diagnostic probes did not reproduce the selected queue")
    alternatives = [item for item in trial["second_attempts"]
                    if item["index"] != trial["selected_index"] and item["pending"] is not None]
    if branch.continuation is None or position is None or len(alternatives) != 1:
        return "published_fallback", {**budgets, CANDIDATE: split}, row["outcomes"][SPLIT]
    other, = alternatives
    move = next(move for item, move, _ in choices if item["index"] == other["index"])
    first = next(item for item in trial["first_attempts"] if item["index"] == other["index"])
    snapshot = {key: field for key, field in other["pending"].items() if key != "value"}
    retained = _reproduce_primary(board, routing, row["first_stage"], row["primary"])
    stages, at_fifty = _candidate(retained, board, move, {"other_first_probe": first, "other_second_probe": other,
                                                         "reproduced_other_pause": snapshot})
    budget = _record(board, row, stages, selected_before, at_fifty, output, traces)
    candidate = _opening_outcome(row["primary"], stages[-1], budget["stages"])["outcome"]
    return "other_finalist", {**budgets, CANDIDATE: budget}, candidate


def _case(seed, window, routing, models, output, scratch):
    row = _released_case(seed, window, routing, output, scratch)
    reason, budgets, candidate = None, {}, row["outcomes"][SPLIT]
    if row["opening_trials"]:
        reason, budgets, candidate = _branch(row, routing, models, output)
    return {**row, "candidate_route": reason, "opening_budgets": budgets,
            "outcomes": {**row["outcomes"], CANDIDATE: candidate}}


def _summary(rows):
    base_wins = {row["seed"] for row in rows if row["primary"]["solved"]}
    base_cost = sum(row["primary"]["total_expanded_nodes"] for row in rows)
    triggered = [row for row in rows if row["gate_passed"]]
    eligible = [row for row in rows if row["pause"] is not None]
    model_branches = [row for row in rows if row["opening_budgets"]]
    results = {}
    for method in METHODS:
        outcomes = [(row, row["primary"] if method == BASE else row["outcomes"][method]) for row in rows]
        wins = {row["seed"] for row, outcome in outcomes if outcome["solved"]}
        cost = sum(outcome["total_expanded_nodes"] for _, outcome in outcomes)
        budgets = [row["opening_budgets"][method] for row in model_branches] if method != BASE else []
        original_extra = sum(row["original_queue_extension"]["extra_expanded_nodes"] for row in triggered) if method != BASE else 0
        model_extra = sum(budget["extra_expanded_nodes"] for budget in budgets)
        if cost != base_cost + original_extra + model_extra or not base_wins <= wins:
            raise ValueError("the four outcomes did not preserve baseline wins or reconcile their route costs")
        results[method] = {"solved": len(wins), "winning_seeds": sorted(wins), "total_expanded_nodes": cost,
                           "extra_expanded_nodes": cost - base_cost, "original_queue_extra_expanded_nodes": original_extra,
                           "model_extra_expanded_nodes": model_extra, "paired_vs_primary": _paired(wins, base_wins),
                           "model_retry_budget": {key: sum(budget[key] for budget in budgets) for key in BUDGET_FIELDS}}
    wins = set(results[CANDIDATE]["winning_seeds"])
    return {"methods": results, "routes": dict(Counter(row["route"] for row in rows)),
            "candidate_vs_published": {method: _paired(wins, set(results[method]["winning_seeds"])) for method in (SHORT, SPLIT)},
            "original_queue_eligible_seeds": [row["seed"] for row in eligible],
            "original_queue_triggered_seeds": [row["seed"] for row in triggered],
            "original_queue_added_wins": [row["seed"] for row in triggered if row["original_queue_extension"]["outcome"]["solved"]],
            "original_queue_retry_budget": {
                "additional_nodes_allocated": len(triggered) * FALLBACK_NODES,
                "additional_nodes_used": sum(row["original_queue_extension"]["outcome"]["generated_nodes"]
                                             - row["primary"]["generated_nodes"] for row in triggered),
            },
            "model_retry_seeds": [row["seed"] for row in model_branches],
            "candidate_routes": {route: [row["seed"] for row in model_branches if row["candidate_route"] == route]
                                 for route in ("same_opening", "other_finalist", "published_fallback")}}


def _first_holdout(verification, target, refs, historical_count):
    source, report, archive = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    actual = {name: (_reference(*read_file_reference(source, link), target) if "path" in link else
                     {key: _reference(*read_file_reference(source, ref), target) for key, ref in link.items()})
              for name, link in report["inputs"].items()}
    rows = report["cases"]
    traces = _winning_traces(rows)
    if (actual != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["historical_deals_isolated"] != historical_count or [row["seed"] for row in rows] != DEALS
            or report["summary"] != _summary(rows) or report["terminal_trials_checked"] != 3 * len(rows)
            or report["exact_replayed_holdout_traces"] != len(traces) or "pooled_summary" in report
            or proof["partition_seed_disjointness_verified"] is not True
            or proof["terminal_trials_reproduced"] != 3 * len(rows) or proof["paired_policy_outcomes_reproduced"] != 4 * len(rows)
            or proof["exact_replayed_holdout_traces"] != len(traces) or proof["historical_controls_separate"] != [6932, 6934]):
        raise ValueError("expected the verified first 50-deal split-retry holdout")

    for row in rows:
        pause, baseline = row["pause"], row["primary"]
        eligible = row["route"] == "continuation" and baseline["reason"] == "max_nodes_exceeded"
        triggered = pause is not None and _rules(pause)[CLI_SETTINGS["original_queue_rule"]]
        if (pause is not None) != eligible or row["gate_passed"] != triggered:
            raise ValueError(f"seed {row['seed']}: the first holdout used a different original-queue decision")
        if not row["opening_budgets"]:
            expected = row["original_queue_extension"]["outcome"] if triggered else baseline
            if any(row["outcomes"][method] != expected for method in RETRIES):
                raise ValueError(f"seed {row['seed']}: the first holdout changed a shared result")

    pilots = {trace["path"]: trace for row in report["historical_controls"] for retry in row["methods"].values()
              for stage in retry["stages"] if (trace := stage.get("trace")) is not None}
    if len(pilots) != proof["exact_replayed_historical_traces"]:
        raise ValueError("the first holdout has different historical traces")
    for trace in (*traces.values(), *pilots.values()):
        read_file_reference(source, trace)
    return report, archive


def _replication_plan(target, refs, count):
    _, payload = read_file_reference(target, refs["holdout"]["report"])
    history = json.loads(payload)
    earlier = set(range(3751, 3751 + count)) | set(DEALS)
    new = set(REPLICATION_DEALS)
    if (earlier != set(range(3751, 7151)) or len(new) != 50 or sorted(new) != list(range(7151, 7201))
            or earlier & new or new.intersection(history["splits"]["readout_training_deals"] + history["splits"]["readout_review_deals"])):
        raise ValueError("the replication must follow the isolated earlier cohorts and readout splits")
    manifest, raw = read_file_reference(target, refs["frozen_manifest"])
    _check_model_splits(manifest, raw, new)
    return len(earlier)


def _check_pooled(first, second, pooled):
    def added(left, right):
        return {key: left[key] + right[key] for key in left}

    if pooled["routes"] != dict(Counter(first["routes"]) + Counter(second["routes"])):
        raise ValueError("the pooled route counts differ from the two cohorts")
    for key in ("original_queue_eligible_seeds", "original_queue_triggered_seeds", "original_queue_added_wins", "model_retry_seeds"):
        if pooled[key] != first[key] + second[key]:
            raise ValueError(f"the pooled seed list differs from the two cohorts: {key}")
    for key in ("original_queue_retry_budget", "candidate_routes"):
        if pooled[key] != added(first[key], second[key]):
            raise ValueError(f"the pooled route details differ from the two cohorts: {key}")
    for method in METHODS:
        early, late, combined = (summary["methods"][method] for summary in (first, second, pooled))
        for key, value in combined.items():
            if value != (added(early[key], late[key]) if isinstance(value, dict) else early[key] + late[key]):
                raise ValueError(f"the pooled {method} results differ from the cohorts: {key}")
    for method in (SHORT, SPLIT):
        if pooled["candidate_vs_published"][method] != added(first["candidate_vs_published"][method],
                                                            second["candidate_vs_published"][method]):
            raise ValueError("the pooled head-to-head results differ from the two cohorts")


def run(verification, output, *, first_holdout=None):
    target = output / "comparison.json"
    prior, window, controls, count, refs = _inputs(verification, target)
    deals, first = DEALS, None
    if first_holdout is not None:
        first, refs["first_holdout"] = _first_holdout(first_holdout, target, refs, count)
        count = _replication_plan(target, refs, count)
        deals = REPLICATION_DEALS
    routing = load_fusion_routing(window)
    models = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    history = []
    for case, archived, recorded in controls.values():
        row = _historical_measure(prior, case, archived, routing, output)
        if row != recorded:
            raise ValueError("the frozen historical control did not reproduce")
        history.append(row)
    if first is not None and history != first["historical_controls"]:
        raise ValueError("the two cohorts have different historical controls")
    rows = []
    with TemporaryDirectory(dir=output) as directory:
        scratch = Path(directory) / "terminal.json"
        for seed in deals:
            try:
                rows.append(_case(seed, window, routing, models, output, scratch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"checked all four policies on {len(rows)}/{len(deals)} independent deals", file=sys.stderr, flush=True)
    summary = _summary(rows)
    report = {"inputs": refs, "settings": SETTINGS, "deals": deals, "historical_deals_isolated": count, "historical_controls": history,
              "cases": rows, "summary": summary, "terminal_trials_checked": 3 * len(rows),
              "exact_replayed_holdout_traces": len(_winning_traces(rows))}
    if first is not None:
        joined = first["cases"] + rows
        pooled = _summary(joined)
        _check_pooled(first["summary"], summary, pooled)
        report.update(first_summary=first["summary"], pooled_deals=[row["seed"] for row in joined], pooled_summary=pooled,
                      pooled_terminal_trials_checked=first["terminal_trials_checked"] + report["terminal_trials_checked"],
                      pooled_exact_replayed_holdout_traces=first["exact_replayed_holdout_traces"] + report["exact_replayed_holdout_traces"])
    return report


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 300/950 historical comparison")
    parser.add_argument("--first-holdout", type=Path, help="verified 7101–7150 comparison for the 7151–7200 replication")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir, first_holdout=args.first_holdout))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"other finalist split holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
