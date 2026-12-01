"""Calibrate a peak-card floor for the 2,500-expansion route on archived deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_queue_routes import _summary
from benchmarks.calibrate_opening_tail_windows import ALL_RULES, SETTINGS as WINDOW_SETTINGS
from benchmarks.compare_opening_tail_window_holdout import (
    BASELINE as SHORT_WINDOW, CANDIDATE as WINDOW, CANDIDATE_WINDOW, DEALS as FIRST_HOLDOUT,
    SETTINGS as HOLDOUT_SETTINGS, _summarize_windows,
)
from benchmarks.replicate_opening_tail_window_holdout import DEALS as SECOND_HOLDOUT
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TAIL_EXPANSIONS
from solver import DEFAULT_SEARCH_PRIORITY


SUMMARY_KEY = "summary_independently_recounted"
FLOORS = tuple(range(1, 53))
FROZEN_RULE = "tail_with_peak_floor"
PATHS = ("continue", "fusion_first")
SETTINGS = {"tail_expansions": CANDIDATE_WINDOW, "window_end_exclusive": True,
            "inclusive_peak_floors": list(FLOORS), "first_stage_nodes": FIRST_STAGE_NODES,
            "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "opening_nodes": FALLBACK_NODES,
            "direct_depth": INITIAL_DEPTH, "opening_depth": INITIAL_DEPTH - 1,
            "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
            "selection_deals": [4651, 4800], "review_deals": [4801, 5000],
            "selection_order": ["wins_descending", "expanded_nodes_ascending", "peak_floor_ascending"]}


def _archived_historical_row(row):
    pause = row["pause"]
    state = None if pause is None else (pause["first_stage_peak"], pause["expansions_since_first_peak"])
    routes = {name: row["routes"][name] for name in PATHS}
    normalized = {"seed": row["seed"], "peak_and_age": state, "routes": routes}
    if _pick(normalized, 1) != row["routes"][WINDOW]:
        raise ValueError(f"seed {row['seed']}: historical 2,500 window decision does not match its first-stage peak")
    return normalized


def _archived_holdout_row(case):
    first_stage = case["first_stage"]
    methods = case["methods"]
    state = None
    if not first_stage["solved"]:
        state = (case["first_stage_peak"], first_stage["expanded_nodes"] - case["first_peak_expansion"])
    routes = {path: {"route": path if state is not None else "first_stage",
                     **{key: methods[method][key] for key in ("solved", "expanded_nodes")}}
              for path, method in zip(PATHS, ("direct", "fusion_first"), strict=True)}
    row = {"seed": case["seed"], "peak_and_age": state, "routes": routes}
    for method, window in ((SHORT_WINDOW, TAIL_EXPANSIONS), (WINDOW, CANDIDATE_WINDOW)):
        real = methods[method]
        path = {"continuation": "continue", "model_branch": "fusion_first", "first_stage": "first_stage"}[real["route"]]
        expected = _pick(row, 1, window)
        if expected != {"route": path, "solved": real["solved"], "expanded_nodes": real["expanded_nodes"]}:
            raise ValueError(f"seed {case['seed']}: holdout {method} decision does not match its first-stage peak")
    return row


def _validated_holdout(archive, deals, calibration, target):
    path, report, refs = archive
    cases = report["cases"]
    proof, raw = read_file_reference(target, refs["verification"])
    verification = json.loads(raw)
    link = report["inputs"]["window_calibration"]
    manifest = _reference(*read_file_reference(path, report["inputs"]["frozen_manifest"]), target)
    if (report["deals"] != deals or [case["seed"] for case in cases] != deals or report["settings"] != HOLDOUT_SETTINGS
            or report["summary"] != _summarize_windows(cases) or verification["deals"] != len(deals)
            or verification["single_route_executions_verified"] != 2 * len(deals)
            or manifest != _reference(*read_file_reference(calibration[0], calibration[1]["inputs"]["frozen_manifest"]), target)
            or {key: _reference(*read_file_reference(path, ref), target) for key, ref in link.items()} != calibration[2]):
        raise ValueError(f"{proof}: holdout and calibration sources or settings differ")
    return cases


def _load_rows(verification, target):
    second = _archive(verification, target, summary_key=SUMMARY_KEY)
    path, report, refs = second
    first = _linked_archive(path, report["inputs"]["first_comparison"], target, summary_key=SUMMARY_KEY)
    calibration = _linked_archive(path, report["inputs"]["window_calibration"], target, summary_key=SUMMARY_KEY)
    past = calibration[1]
    historical = [row for batch in past["cohorts"] for row in batch["cases"]]
    split = 150
    if (past["settings"] != WINDOW_SETTINGS or past["candidate_window"] != report["selected_window"]
            or report["selected_window"] != CANDIDATE_WINDOW
            or [row["seed"] for row in historical] != list(range(4651, 4901))
            or _summary(historical[:split], rules=ALL_RULES) != past["selection"]
            or _summary(historical[split:], rules=ALL_RULES) != past["review"]):
        raise ValueError("the verified calibration does not match the established window or deal split")
    held = _validated_holdout(first, FIRST_HOLDOUT, calibration, target) + _validated_holdout(second, SECOND_HOLDOUT, calibration, target)
    if report["pooled_deals"] != FIRST_HOLDOUT + SECOND_HOLDOUT or report["pooled_summary"] != _summarize_windows(held):
        raise ValueError("the verified holdouts do not match the pooled reference")
    rows = [_archived_historical_row(row) for row in historical] + [_archived_holdout_row(case) for case in held]
    return rows[:split], rows[split:], {"historical": calibration[2], "first_holdout": first[2], "second_holdout": refs}


def _pick(row, floor, window=CANDIDATE_WINDOW):
    state = row["peak_and_age"]
    if state is None:
        return row["routes"]["continue"]
    peak, age = state
    if not 0 <= peak < 52 or age < 0:
        raise ValueError(f"seed {row['seed']}: invalid first-stage peak or age")
    return row["routes"]["continue" if peak >= floor and age < window else "fusion_first"]


def _result(rows, routes):
    wins, queues, nodes = [], [], 0
    for row, decision in zip(rows, routes, strict=True):
        if decision["solved"]:
            wins.append(row["seed"])
        if decision["route"] == "continue":
            queues.append(row["seed"])
        nodes += decision["expanded_nodes"]
    return {"solved": len(wins), "solved_seeds": wins, "queue_seeds": queues, "expanded_nodes": nodes}


def _summary_for(rows, floor):
    methods = {path: _result(rows, (row["routes"][path] for row in rows)) for path in PATHS}
    methods[WINDOW] = _result(rows, (_pick(row, 1) for row in rows))
    candidate = _result(rows, (_pick(row, floor) for row in rows))
    wins, queues = set(candidate["solved_seeds"]), set(candidate["queue_seeds"])
    paired = {name: {"baseline_only_seeds": sorted(set(metrics["solved_seeds"]) - wins),
                     "candidate_only_seeds": sorted(wins - set(metrics["solved_seeds"])),
                     "queue_changes": sorted(set(metrics["queue_seeds"]) ^ queues),
                     "expanded_nodes_delta": candidate["expanded_nodes"] - metrics["expanded_nodes"]}
              for name, metrics in methods.items()}
    return {"deals": len(rows), "first_stage_solved": sum(row["peak_and_age"] is None for row in rows),
            "methods": {**methods, FROZEN_RULE: candidate}, "paired": paired}


def run(verification, output):
    selection, review, inputs = _load_rows(verification, output / "comparison.json")
    scores = {floor: _result(selection, (_pick(row, floor) for row in selection)) for floor in FLOORS}
    floor = min(FLOORS, key=lambda value: (-scores[value]["solved"], scores[value]["expanded_nodes"], value))
    batches = [review[start:start + len(FIRST_HOLDOUT)] for start in range(0, len(review), len(FIRST_HOLDOUT))]
    output.mkdir(parents=True, exist_ok=False)
    return {"inputs": inputs, "settings": SETTINGS, "selected_peak_floor": floor,
            "calibration_by_floor": [{"peak_floor": value, **scores[value]} for value in FLOORS],
            "selection": _summary_for(selection, floor), "review": _summary_for(review, floor),
            "review_cohorts": [{"seeds": [batch[0]["seed"], batch[-1]["seed"]], **_summary_for(batch, floor)} for batch in batches],
            "cases": [{**row, "decisions": {WINDOW: _pick(row, 1), FROZEN_RULE: _pick(row, floor)}}
                      for row in (*selection, *review)]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4951–5000 window holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening tail peak floor calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
