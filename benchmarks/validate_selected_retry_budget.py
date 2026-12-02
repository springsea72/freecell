"""Check the frozen selected-queue retries on the reserved 6751–6800 deals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_original_queue_gate import _rules
from benchmarks.calibrate_selected_retry_budget import (
    FULL, HISTORY, METHODS, RESERVED, SETTINGS, SPLIT, _candidate, _history, _retry_trials, _summary as _historical_summary,
)
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure, _replay_winner
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_original_queue_gate import FROZEN_RULE, _extension
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_progress_cli import _check_progress
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from initial_branch_search import FALLBACK_NODES
from replay import SEARCH_COUNT_FIELDS


BASE = "primary"
ARMS = (BASE, *METHODS)


def _inputs(verification, target):
    raw = verification.read_bytes()
    archive = json.loads(raw)
    anchor, _ = read_file_reference(verification, archive["inputs"]["last_combined"])
    window, cohorts, refs, count = _history(anchor, verification)
    historical = [row for _, doc in cohorts for row in doc["cases"]]
    expected = [(row["seed"], row["primary"]) for row in historical if row["route"] == "model_branch" and not row["primary"]["solved"]]
    rows = archive["cases"]
    if (archive["settings"] != SETTINGS or archive["inputs"] != refs or archive["historical_deals"] != HISTORY
            or [(row["seed"], row["primary"]) for row in rows] != expected
            or archive["routes"] != dict(Counter(row["route"] for row in historical))):
        raise ValueError("calibration differs from the verified historical cohorts or frozen settings")
    summary = _historical_summary(historical, rows)
    plan = {"deals": RESERVED, "candidate": _candidate(summary), "control": SPLIT, "methods": list(METHODS),
            "original_queue_rule": FROZEN_RULE, "historical_deals_isolated": count}
    if archive["summary"] != summary or archive["holdout_plan"] != plan or plan["candidate"] != FULL or count != 3000:
        raise ValueError("calibration does not select the frozen candidate on the isolated deals")
    traces = set()
    for row in rows:
        for stages in row["trials"].values():
            for stage in stages:
                if "trace" in stage and stage["trace"]["path"] not in traces:
                    read_file_reference(verification, stage["trace"])
                    traces.add(stage["trace"]["path"])
    if len(traces) != archive["exact_replayed_winning_traces"]:
        raise ValueError("calibration traces differ from the exact replay count")
    return window, {"calibration": _reference(verification, raw, target),
                    "window": _reference(window, window.read_bytes(), target)}, plan


def _opening_outcome(base, final, stages):
    extra = sum(stage["expanded_nodes"] for stage in stages)
    allocation = sum(stage["nodes_allocated"] for stage in stages)
    if not 0 < allocation <= FALLBACK_NODES or extra < 0:
        raise ValueError("an opening retry used an invalid budget")
    result = final.result
    outcome = {key: getattr(result, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved")}
    outcome.update(opening=stages[-1]["opening"], node_limit=final.node_limit, search_start_step=1,
                   path_length=len(result.moves) + 1 if result.solved else 0,
                   total_expanded_nodes=base["total_expanded_nodes"] + extra)
    if result.solved:
        outcome["trace"] = stages[-1]["trace"]
    return {"stages": stages, "extra_expanded_nodes": extra, "additional_nodes_allocated": allocation, "outcome": outcome}


def _case(seed, window, routing, output, scratch):
    target = output / "verification.json"
    directory = output / "traces" / f"seed_{seed:06d}"
    trace = directory / "primary.json"
    route, first_stage, base = _measure(seed, CANDIDATE, window, trace)
    if base["solved"]:
        base["trace"] = _reference(trace, trace.read_bytes(), target)
    row = {"seed": seed, "route": route, "first_stage": first_stage, "primary": base}
    same, pause, extension, trials = False, None, None, {}
    if route == "continuation" and base["reason"] == "max_nodes_exceeded":
        pause, extension = _extension(row, directory, target)
        outcome = extension["outcome"]
        if outcome["solved"]:
            path, _ = read_file_reference(target, outcome["trace"])
            _replay_winner(path, seed, outcome["node_limit"], 0, outcome)
    elif route == "model_branch" and not base["solved"]:
        same, live, stages = _retry_trials(row, routing, output)
        trials = {name: _opening_outcome(base, live[name][-1], trial) for name, trial in stages.items()}

    decision = pause is not None and _rules(pause)[FROZEN_RULE]
    shared = extension["outcome"] if decision else base
    outcomes = {name: trials[name]["outcome"] if trials else shared for name in METHODS}
    stock = {**row, "pause": pause, "gate_passed": decision, "original_queue_extension": extension if decision else None,
             "combined": outcomes[SPLIT], "stages": []}
    if trials:
        stock.update(trials[SPLIT])
    _check_progress(window, target, stock, outcomes[SPLIT], scratch, target, combined=True)
    return {**row, "pause": pause, "gate_passed": decision, "original_queue_extension": extension,
            "same_opening": same, "opening_trials": trials, "outcomes": outcomes}


def _method_outcomes(rows, method):
    winning, original_wins, model_wins = [], [], []
    original_attempts, model_attempts = [], []
    extra_original, extra_model = 0, 0
    total = 0
    for row in rows:
        seed, base = row["seed"], row["primary"]
        outcome = base if method == BASE else row["outcomes"][method]
        extra = outcome["total_expanded_nodes"] - base["total_expanded_nodes"]
        total += outcome["total_expanded_nodes"]
        if outcome["solved"]:
            winning.append(seed)
        if extra < 0 or (base["solved"] and base != outcome):
            raise ValueError("a retry reduced the search count or discarded an original win")
        if method != BASE and row["gate_passed"]:
            original_attempts.append(seed)
            extra_original += extra
            if outcome["solved"]:
                original_wins.append(seed)
        elif method != BASE and row["opening_trials"]:
            model_attempts.append(seed)
            extra_model += extra
            if outcome["solved"]:
                model_wins.append(seed)
        elif outcome != base:
            raise ValueError("a retry changed an ineligible outcome")
    return {
        "winning_seeds": winning, "solved": len(winning), "additional_wins": sorted(original_wins + model_wins),
        "total_expanded_nodes": total, "extra_expanded_nodes": extra_original + extra_model,
        "original_queue": {"attempted_seeds": original_attempts, "winning_seeds": original_wins, "extra_expanded_nodes": extra_original},
        "model_branch": {"attempted_seeds": model_attempts, "winning_seeds": model_wins, "extra_expanded_nodes": extra_model},
    }


def _summary(rows):
    methods = {name: _method_outcomes(rows, name) for name in ARMS}
    baseline = methods[BASE]["total_expanded_nodes"]
    if any(data["total_expanded_nodes"] != baseline + data["extra_expanded_nodes"] for data in methods.values()):
        raise ValueError("route costs did not add up to total expansions")
    conditional = methods[SPLIT]["original_queue"]
    if any(methods[name]["original_queue"] != conditional for name in METHODS):
        raise ValueError("the model budget affected the shared original-queue rule")
    attempted = [row for row in rows if row["original_queue_extension"] is not None]
    skipped = [row for row in attempted if not row["gate_passed"]]
    stock_wins = set(methods[SPLIT]["winning_seeds"])
    opening_rows = [row for row in rows if row["opening_trials"]]
    opening = _historical_summary(rows, [{"seed": row["seed"], "trials": {name: trial["stages"] for name, trial in row["opening_trials"].items()}}
                                        for row in opening_rows])
    for name in METHODS:
        model = methods[name]["model_branch"]
        recounted = opening["methods"][name]
        if (model["winning_seeds"] != recounted["additional_wins"]
                or model["extra_expanded_nodes"] != recounted["extra_expanded_nodes"]):
            raise ValueError("the model outcomes disagreed with the per-stage totals")
    return {
        "routes": dict(Counter(row["route"] for row in rows)), "methods": methods,
        "paired_against_split": {name: _paired(set(methods[name]["winning_seeds"]), stock_wins)
                                 for name in METHODS if name != SPLIT},
        "opening": {"same_opening_seeds": [row["seed"] for row in opening_rows if row["same_opening"]],
                    "methods": {name: {key: opening["methods"][name][key] for key in ("nodes_allocated", "stages")}
                                for name in METHODS}},
        "original_queue": {"eligible_seeds": [row["seed"] for row in attempted], "skipped_seeds": [row["seed"] for row in skipped],
                           "skipped_wins": [row["seed"] for row in skipped if row["original_queue_extension"]["outcome"]["solved"]],
                           "avoided_expanded_nodes": sum(row["original_queue_extension"]["extra_expanded_nodes"] for row in skipped)},
    }


def run(verification, output):
    target = output / "verification.json"
    window, refs, plan = _inputs(verification, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "terminal.json"
        for seed in plan["deals"]:
            try:
                rows.append(_case(seed, window, routing, output, scratch))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"checked both terminal commands and three retry budgets on {len(rows)}/{len(plan['deals'])} deals",
                      file=sys.stderr, flush=True)
    summary = _summary(rows)
    traces = set()
    for row in rows:
        trials = [row["primary"], *row["outcomes"].values()]
        if row["original_queue_extension"] is not None:
            trials.append(row["original_queue_extension"]["outcome"])
        traces.update(outcome["trace"]["path"] for outcome in trials if outcome["solved"])
    return {"inputs": refs, "holdout_plan": plan, "settings": SETTINGS, "cases": rows, "summary": summary,
            "terminal_trials_checked": len(rows) * 2, "exact_replayed_winning_traces": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified historical retry budget calibration")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"selected retry budget holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
