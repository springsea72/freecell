"""Compare 30-node finalist scores with the four promoted queues held fixed."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_equal_cap_opening_promotions as schedules
from benchmarks import compare_opening_class_representatives as representatives
from benchmarks import compare_paired_finalist_frontier as finalists
from benchmarks import compare_recent_equal_cap_promotions as wide
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_finalist_frontier_scores import SAMPLE_SIZE
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_fusion import score_pending_openings


TWO, FOUR = schedules.BASELINE, "four_at_30"
SINGLE, MEAN = METHODS = finalists.METHODS
SETTINGS = {
    **wide.SETTINGS, "schedules": {name: wide.SETTINGS["schedules"][name] for name in (TWO, FOUR)},
    "final_score": list(METHODS), "sample_size": SAMPLE_SIZE,
}


def _inputs(verification, target):
    previous, prior, refs = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    first, second = (read_file_reference(previous, prior["inputs"][key]["verification"])[0]
                     for key in ("frontier_scan", "paired_promotion_scan"))
    cases, routing, scans = wide._inputs(first, second, target)
    rows = prior["cases"]
    if (prior["settings"] != wide.SETTINGS or prior["source_deals"] != wide.SOURCE_DEALS or prior["reserved_validation_deals"] != wide.RESERVED
            or _references(previous, prior["inputs"], target) != scans or prior["summary"] != wide._summary(rows)
            or [row["seed"] for row in rows] != [case["seed"] for _, case, _ in cases]
            or receipt["reservation_disjointness_verified"] is not True or receipt["terminal_baselines_checked"] != len(cases)
            or receipt["schedule_arms_checked"] != len(cases) * len(schedules.SCHEDULES)):
        raise ValueError("expected the verified same-budget promotion comparison and its two scans")
    return previous, list(zip(cases, rows, strict=True)), routing, {"promotion_schedules": refs, **scans}


def _rebased_arm(previous, arm, target):
    if "fixed_budget_trace" not in arm:
        return arm
    return {**arm, "fixed_budget_trace": _reference(*read_file_reference(previous, arm["fixed_budget_trace"]), target)}


def _measure(previous, source, case, live, prior, models, target):
    choices = schedules._shortlist(case, live, models)
    indices = [choice.index for choice in choices]
    if indices != prior["shortlist"] or prior["first_stage_expanded_nodes"] != case["first_stage_expanded_nodes"]:
        raise ValueError("the original candidate order or first-stage work changed")
    children = {choice.index - 1: choice.board for choice in choices}
    model, _, torch = models
    count, budget = schedules.SCHEDULES[FOUR]

    def score(_budget, nodes):
        return score_pending_openings(nodes, model, torch)

    original = _rebased_arm(previous, prior["schedules"][TWO], target)
    original_check = schedules._audit_trial(source, case, live, FROZEN, TWO, original, target)
    if any(original[key] != value for key, value in original_check.items()):
        raise ValueError("the archived two-finalist baseline no longer matches the scan")
    single = representatives._arm(children, indices, score, case["scan"], advance=count, second_probe_nodes=budget)
    single.update(schedules._audit_trial(source, case, live, FROZEN, FOUR, single, target))
    single["scored_boards"] = {
        "promotion": sum(probe["score"] is not None for probe in single["first_attempts"]),
        "selection": sum(probe["score"] is not None for probe in single["second_attempts"]),
    }
    if single != _rebased_arm(previous, prior["schedules"][FOUR], target):
        raise ValueError("the live four-finalist baseline differs from the archived run")
    samples = []
    mean_score = partial(finalists._finalist_samples, model=model, torch=torch, records=samples)
    mean = representatives._arm(children, indices, score, case["scan"], advance=count, second_probe_nodes=budget,
                                pause_scorers={budget: mean_score})
    mean.update(schedules._audit_trial(source, case, live, FROZEN, FOUR, mean, target))
    pending = (entry["opening_index"] for entry in mean["second_attempts"] if entry["score"] is not None)
    groups = dict(zip(pending, samples, strict=True))
    restored = [entry if entry["score"] is None else {**entry, "score": groups[entry["opening_index"]][0]["value"]}
                for entry in mean["second_attempts"]]
    if mean["first_attempts"] != single["first_attempts"] or restored != single["second_attempts"]:
        raise ValueError("the mean rule changed the first probes, promoted queue order or leading finalist scores")
    mean["scored_boards"] = {**single["scored_boards"], "selection": sum(map(len, samples))}
    return {"seed": case["seed"], "shortlist": indices, "archived_two_at_50": original,
            "four_at_30": {SINGLE: single, MEAN: mean}, "finalist_samples": {str(index): group for index, group in groups.items()}}


def _summary(rows):
    references = [row["archived_two_at_50"] for row in rows]
    arms = {TWO: references, **{method: [row["four_at_30"][method] for row in rows] for method in METHODS}}
    summary = {}
    for name, trials in arms.items():
        summary[name] = {
            "winning_seeds": [row["seed"] for row, trial in zip(rows, trials, strict=True) if (trial["outcome"] or {}).get("solved")],
            "branch_expanded_nodes": sum(trial["branch_expanded_nodes"] for trial in trials),
            "total_expanded_nodes": sum(trial["total_expanded_nodes"] for trial in trials),
            "scored_boards": {stage: sum(trial["scored_boards"][stage] for trial in trials) for stage in ("promotion", "selection")},
        }
    differences = {}
    for control, changed in ((TWO, SINGLE), (TWO, MEAN), (SINGLE, MEAN)):
        a, b = summary[control], summary[changed]
        before, after = (set(arm["winning_seeds"]) for arm in (a, b))
        differences[f"{changed}_vs_{control}"] = {"added_wins": sorted(after - before), "lost_wins": sorted(before - after),
                                                  "expanded_nodes_delta": b["total_expanded_nodes"] - a["total_expanded_nodes"]}
    return {"model_branches": len(rows), "methods": summary, "pairs": differences}


def run(verification, target):
    previous, cases, routing, refs = _inputs(verification, target)
    models = routing._opening_models()
    rows = [_measure(previous, *case, prior, models, target) for case, prior in cases]
    return {"inputs": refs, "settings": SETTINGS, "source_deals": wide.SOURCE_DEALS, "reserved_validation_deals": wide.RESERVED,
            "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical finalist comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["promotion_schedules"]["verification"])
    previous, cases, routing, refs = _inputs(verification, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != wide.SOURCE_DEALS
            or report["reserved_validation_deals"] != wide.RESERVED):
        raise ValueError("settings, archive references or reserved deals changed")
    models = routing._opening_models()
    traces, queues = set(), 0
    for ((source, case, live), prior), row in zip(cases, report["cases"], strict=True):
        if row != _measure(previous, source, case, live, prior, models, comparison):
            raise ValueError("the live finalist scores, selection or work did not reproduce")
        choices = schedules._shortlist(case, live, models)
        queues += wide._audit_selected_queues(comparison, case, choices, row["four_at_30"].values(), traces)
    if report["summary"] != _summary(report["cases"]):
        raise ValueError("the archived summary does not match the reproduced cases")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "four_finalist_trials_checked": len(cases) * len(METHODS), "two_finalist_references_checked": len(cases),
            "fixed_finalists_checked": sum(len(row["four_at_30"][SINGLE]["second_attempts"]) for row in report["cases"]),
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 7901–8050 promotion schedule comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            if args.output_dir.exists():
                raise FileExistsError(args.output_dir)
            result = run(args.verification, target)
            args.output_dir.mkdir(parents=True, exist_ok=False)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"four-finalist frontier comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
