"""Measure all eligible first-probe retries and the five failed holdout deals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.calibrate_unpromoted_opening_retry import (
    METHODS, PAUSED_VALUE, RESTART, RESUME, SETTINGS as RETRY_SETTINGS, UNPROMOTED_LIMIT, UNPROMOTED_METHODS,
    _baseline_retries, _describe_probes, _inputs as _calibration_inputs, _probe_retry, _resume_alternatives, _unpromoted_choices,
)
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.validate_unpromoted_opening_retry import DEALS, _inputs as _holdout_inputs, _summary as _holdout_summary
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame


RESERVED = list(range(6251, 6301))
SETTINGS = {"retry": RETRY_SETTINGS, "all_legal_coordinates_on_holdout_failures": True,
            "legal_coordinate_limit": UNPROMOTED_LIMIT}


def _inputs(verification, target):
    source, holdout, holdout_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    calibration_proof, _ = read_file_reference(source, holdout["inputs"]["calibration"]["verification"])
    window, history, refs = _holdout_inputs(calibration_proof, target)
    cases = holdout["cases"]
    fresh = [row for row in cases if row["retry"] is not None]
    if (holdout["deals"] != DEALS or [row["seed"] for row in cases] != DEALS or holdout["settings"] != RETRY_SETTINGS
            or holdout["primary_candidate"] != PAUSED_VALUE or holdout["prior_archived_deals_verified"] != history
            or holdout["summary"] != _holdout_summary(cases) or _rebase_inputs(source, holdout["inputs"], target) != refs
            or proof["counts"]["primary_searches_checked"] != len(cases) or proof["reserved_deal_count"] != len(DEALS)
            or proof["counts"]["retry_outcomes_independently_checked"] != dict.fromkeys(METHODS, len(fresh))
            or len(fresh) != 5 or set(DEALS) & set(RESERVED)):
        raise ValueError("the source is not the verified independent four-retry comparison")
    for row in fresh:
        methods = row["retry"]["methods"]
        if (row["route"] != "model_branch" or row["primary"]["solved"] or set(methods) != set(METHODS)
                or any(entry is None or entry["outcome"]["reason"] != "max_nodes_exceeded" or entry["outcome"]["solved"]
                       for entry in methods.values())):
            raise ValueError("expected the five holdout deals with all four retries exhausted")

    calibration, raw = read_file_reference(target, refs["calibration"]["report"])
    old = json.loads(raw)
    scan_proof, _ = read_file_reference(calibration, old["inputs"]["failure_scan"]["verification"])
    _, paired, scans, _, _ = _calibration_inputs(scan_proof, target)
    archived = [(calibration, original, expected, scans.get(original["seed"]), False)
                for (_, original), expected in zip(paired, old["cases"], strict=True)]
    new = [(source, row, row["retry"], None, True) for row in fresh]
    return window, archived + new, {"holdout": holdout_refs, "calibration": refs["calibration"],
                                   "window_verification": refs["window_verification"], "frozen_manifest": refs["frozen_manifest"]}


def _match_trial(source, expected, output, measured):
    if (expected is None) != (measured is None):
        raise ValueError("measured retry availability differs from the archive")
    if expected is None:
        return
    if {k: v for k, v in expected.items() if k != "outcome"} != {k: v for k, v in measured.items() if k != "outcome"}:
        raise ValueError("the retry opening, budget or expansion count changed")
    old, new = expected["outcome"], measured["outcome"]
    _check_branch(old, new)
    if ("trace" in old) != old["solved"] or ("trace" in new) != new["solved"]:
        raise ValueError("the retry outcome has inconsistent trace availability")
    if old["solved"]:
        _, a = read_file_reference(source, old["trace"])
        _, b = read_file_reference(output / "coverage.json", new["trace"])
        if a != b:
            raise ValueError("an actual retry winning trace changed")


def _legal_coverage(board, seed, observed, queues, output):
    scan = _measure_successors(seed, board, board.generate_legal_moves(), output, budget=UNPROMOTED_LIMIT,
                               trace_suffix=f"_nodes_{UNPROMOTED_LIMIT}")
    legal = {item["index"]: item for item in scan["successors"]}
    for queue in queues:
        tested = legal[queue["index"]]
        if queue["opening"] != tested["move"] or queue["symmetry_class"] != tested["symmetry_class"]:
            raise ValueError("the retained queue does not match its legal coordinate")
        _check_branch(queue["outcome"], tested["outcome"])
        if tested["outcome"]["solved"]:
            _, paused = read_file_reference(output / "coverage.json", queue["outcome"]["trace"])
            _, fresh = read_file_reference(output / "coverage.json", tested["outcome"]["trace"])
            if paused != fresh:
                raise ValueError("the retained and fresh searches saved different winning paths")

    winning = set(scan["solving_indices"])
    shortlisted = [p["index"] for p in observed["first_probes"]]
    eligible = set(observed["eligible_indices"])
    picked_classes = {p["symmetry_class"] for p in observed["first_probes"]}
    winning_classes = {legal[index]["symmetry_class"] for index in winning}
    if winning & eligible:
        diagnosis = "eligible_win_missed"
    elif winning.intersection(shortlisted):
        diagnosis = "shortlisted_win_excluded_from_retry"
    elif winning:
        diagnosis = "winning_coordinate_outside_shortlist"
    else:
        diagnosis = "no_win_at_equal_budget"
    return {**scan, "shortlisted_winning_indices": [index for index in shortlisted if index in winning],
            "shortlisted_winning_classes": sorted(picked_classes & winning_classes),
            "eligible_winning_indices": sorted(winning & eligible), "diagnosis": diagnosis}


def _measure(source, row, expected, scan, is_holdout, routing, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    branch, choices, search = _probe_retry(board, row, routing)
    eligible, picked = _unpromoted_choices(search)
    observed = _describe_probes(row, choices, search, eligible, scan)
    if any(expected[k] != v for k, v in observed.items()):
        raise ValueError("the historical shortlist, probe results or retry selection did not reproduce")

    replay_row = {**row, "retries": expected["methods"]}
    baselines = _baseline_retries(source, replay_row, board, branch, choices, search, output)
    for method, measured in baselines.items():
        _match_trial(source, expected["methods"][method], output, measured)
    names = {attempt.position: f"unpromoted_{choices[attempt.position].index:03d}" for attempt in eligible}
    attempts = {names[attempt.position]: attempt for attempt in eligible}
    resumed = _resume_alternatives(seed, row["primary"], choices, search, attempts, output)
    queues = list(resumed.values())
    for method, attempt in picked.items():
        actual = None if attempt is None else resumed[names[attempt.position]]
        _match_trial(source, expected["methods"][method], output, actual)
    winners = [entry["index"] for entry in queues if entry["outcome"]["solved"]]
    legal = _legal_coverage(board, seed, observed, queues, output) if is_holdout else None
    if legal is not None and set(legal["eligible_winning_indices"]) != set(winners):
        raise ValueError("the complete legal scan disagrees on the eligible winning queues")
    return {**observed, "holdout": is_holdout, "queues": queues, "winning_eligible_indices": winners,
            "archived_methods": {method: None if entry is None else {"index": entry["index"],
                                 "won": entry["outcome"]["solved"], "extra_expanded_nodes": entry["extra_expanded_nodes"]}
                                 for method, entry in expected["methods"].items()}, "all_legal": legal}


def _summary(rows):
    viable = [row for row in rows if row["winning_eligible_indices"]]
    legal = [(row["seed"], row["all_legal"]) for row in rows if row["all_legal"] is not None]
    def won(row, method):
        entry = row["archived_methods"][method]
        return entry is not None and entry["won"]

    return {"deals": len(rows), "eligible_queues": sum(len(row["queues"]) for row in rows),
            "winning_queues": sum(len(row["winning_eligible_indices"]) for row in rows),
            "seeds_with_eligible_win": [row["seed"] for row in viable],
            "missed_by_both_unpromoted_rules": [row["seed"] for row in viable if not any(won(row, m) for m in UNPROMOTED_METHODS)],
            "eligible_win_without_control_win": [row["seed"] for row in viable if not any(won(row, m) for m in (RESUME, RESTART))],
            "holdout_legal_coordinates": sum(len(scan["successors"]) for _, scan in legal),
            "holdout_winning_coordinates": sum(len(scan["solving_indices"]) for _, scan in legal),
            "holdout_diagnoses": dict(Counter(scan["diagnosis"] for _, scan in legal)),
            "holdout_with_legal_win": [seed for seed, scan in legal if scan["solving_indices"]]}


def run(verification, output):
    window, cases, refs = _inputs(verification, output / "coverage.json")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row, expected, scan, is_holdout in cases:
        try:
            rows.append(_measure(source, row, expected, scan, is_holdout, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"scanned {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6201–6250 unpromoted-retry comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "coverage.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"unpromoted opening coverage failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
