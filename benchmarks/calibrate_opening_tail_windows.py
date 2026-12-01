"""Compare fixed foundation-peak windows on verified archived deals 4651–4900."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_queue_routes import (
    METHODS, RULES, SETTINGS as QUEUE_SETTINGS, _continue_rules, _summary,
)
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks import compare_opening_pending_home_holdout as pending
from benchmarks import compare_opening_queue_routes_holdout as tail
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TAIL_EXPANSIONS, TOP_PENDING
from solver import DEFAULT_SEARCH_PRIORITY


WINDOWS = (250, 500, 750, 1250, 2000, 2500, 2750, 3000)
WINDOW_RULES = tuple(f"tail_{window}" for window in WINDOWS)
ALL_RULES = (*RULES, *WINDOW_RULES)
SETTINGS = {"windows": list(WINDOWS), "window_end_exclusive": True, "requires_positive_peak": True,
            "first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES,
            "opening_nodes": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "opening_depth": INITIAL_DEPTH - 1,
            "pending_head_limit": TOP_PENDING, "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
            "selection_deals": [4651, 4800], "review_deals": [4801, 4900]}
SCAN_SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                 "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                 "pending_head_limit": TOP_PENDING, "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}


def _verified_scan(scan_archive, comparison, holdout, target):
    scan_path, scan, scan_refs = scan_archive
    source, report, refs = comparison
    source_ref = _reference(*read_file_reference(scan_path, scan["inputs"]["report"]), target)
    if source_ref != refs["report"] or scan["settings"] != SCAN_SETTINGS:
        raise ValueError("the full opening scan uses a different comparison or budget")
    if (report["deals"] != holdout.DEALS or [row["seed"] for row in report["cases"]] != holdout.DEALS
            or report["settings"] != holdout.SETTINGS):
        raise ValueError("the verified comparison uses different deals or a different route")
    metrics = _summarize(report["cases"], methods=holdout.METHODS, pairs=holdout.PAIRS)
    if any(report["summary"][key] != value for key, value in metrics.items()):
        raise ValueError("the archived comparison summary differs from its cases")
    _, manifest_bytes = read_file_reference(source, report["inputs"]["frozen_manifest"])
    misses = {row["seed"]: row for row in report["cases"] if not row["first_stage"]["solved"]}
    if scan["deals"] != list(misses) or [row["seed"] for row in scan["cases"]] != list(misses) or len(misses) != 16:
        raise ValueError("the opening scan does not cover the verified first-stage misses")
    return report, scan, manifest_bytes, {"report": refs, "scan": scan_refs}


def _review_rows(report, scan):
    by_seed = {row["seed"]: row for row in scan["cases"]}
    rows = []
    for case in report["cases"]:
        seed = case["seed"]
        if case["first_stage"]["solved"]:
            stage = {"route": "first_stage", "solved": True, "expanded_nodes": case["first_stage"]["expanded_nodes"]}
            rows.append({"seed": seed, "pause": None, "routes": dict.fromkeys(METHODS, stage)})
            continue
        measured = by_seed[seed]
        direct = {key: case["methods"]["direct"][key] for key in ("solved", "expanded_nodes")}
        fusion = {key: case["methods"]["fusion_first"][key] for key in ("solved", "expanded_nodes")}
        if (measured["continuation"] != direct
                or measured["routes"]["continue"] != {"route": "continue", **direct}
                or measured["routes"]["fusion_first"] != {"route": "fusion_first", **fusion}):
            raise ValueError(f"archived routes differ from the evaluated paths for seed {seed}")
        rows.append(measured)
    if _summary(rows) != scan["summary"]["routing"]:
        raise ValueError("archived route summary differs from the opening scan")
    return rows


def _load_inputs(verification, target):
    last_scan = _archive(verification, target, summary_key="summary_independently_recounted")
    last = _linked_archive(last_scan[0], last_scan[1]["inputs"], target, summary_key="summary_independently_recounted")
    earlier_scan = _linked_archive(last[0], last[1]["inputs"]["opening_scan"], target, summary_key="summary_independently_recounted")
    earlier = _linked_archive(earlier_scan[0], earlier_scan[1]["inputs"], target, summary_key="summary_independently_recounted")
    historic = _linked_archive(earlier[0], earlier[1]["inputs"]["calibration"], target,
                               summary_key="summary_independently_recounted")
    older = historic[1]
    historic_rows = [row for cohort in older["cohorts"] for row in cohort["cases"]]
    if (older["settings"] != QUEUE_SETTINGS or [row["seed"] for row in historic_rows] != list(range(4651, 4801))
            or [len(cohort["cases"]) for cohort in older["cohorts"]] != [50, 50, 50]
            or older["selection"] != _summary(historic_rows[:100]) or older["review"] != _summary(historic_rows[100:])
            or any(cohort["summary"] != _summary(cohort["cases"]) for cohort in older["cohorts"])):
        raise ValueError("the historical calibration does not describe the verified 150-deal results")
    manifest, raw = read_file_reference(historic[0], older["frozen_manifest"])
    batches = [cohort["cases"] for cohort in older["cohorts"]]
    review = []
    for scan, comparison, holdout in ((earlier_scan, earlier, tail), (last_scan, last, pending)):
        report, full, saved_manifest, refs = _verified_scan(scan, comparison, holdout, target)
        if raw != saved_manifest:
            raise ValueError("the review cohorts used a different frozen model")
        batches.append(_review_rows(report, full))
        review.append(refs)
    return batches, {"historical_calibration": historic[2], "review": review, "frozen_manifest": _reference(manifest, raw, target)}


def _apply_windows(row):
    routes = row["routes"]
    pause = row["pause"]
    if pause is None:
        additional = dict.fromkeys(WINDOW_RULES, routes["fusion_first"])
        return {"seed": row["seed"], "pause": None, "routes": {**routes, **additional}}
    peak, age = pause["first_stage_peak"], pause["expansions_since_first_peak"]
    tail_signal = bool(peak) and age < TAIL_EXPANSIONS
    if tail_signal != pause["signals"]["tail_peak"] or age < 0:
        raise ValueError(f"seed {row['seed']}: inconsistent archived peak")
    for name, keep in _continue_rules(pause["signals"]).items():
        if routes[name] != routes["continue" if keep else "fusion_first"]:
            raise ValueError(f"seed {row['seed']}: archived route differs from its queue signal")
    additional = {name: routes["continue" if peak and age < window else "fusion_first"]
                  for name, window in zip(WINDOW_RULES, WINDOWS, strict=True)}
    snapshot = {key: pause[key] for key in ("first_stage_peak", "first_peak_expansion", "expansions_since_first_peak", "signals")}
    return {"seed": row["seed"], "pause": snapshot, "continuation": {"solved": routes["continue"]["solved"]},
            "opening": {"outcome": {"solved": routes["fusion_first"]["solved"]}}, "routes": {**routes, **additional}}


def run(verification, output):
    batches, sources = _load_inputs(verification, output / "comparison.json")
    evaluated = [[_apply_windows(row) for row in sample] for sample in batches]
    selection = _summary([row for sample in evaluated[:3] for row in sample], rules=ALL_RULES)
    review = _summary([row for sample in evaluated[3:] for row in sample], rules=ALL_RULES)
    order = sorted(WINDOWS, key=lambda window: (-selection["methods"][f"tail_{window}"]["solved"],
                                                selection["methods"][f"tail_{window}"]["expanded_nodes"], window))
    output.mkdir(parents=True, exist_ok=False)
    return {"inputs": sources, "settings": SETTINGS, "candidate_window": order[0], "selection_order": order,
            "selection": selection, "review": review,
            "cohorts": [{"deals": [sample[0]["seed"], sample[-1]["seed"]], "cases": sample,
                         "summary": _summary(sample, rules=ALL_RULES)} for sample in evaluated]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4851–4900 opening scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening tail window calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
