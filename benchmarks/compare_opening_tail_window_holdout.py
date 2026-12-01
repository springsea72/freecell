"""Verify the frozen 2,500-expansion window on reserved deals 4901–4950."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_queue_routes import _summary
from benchmarks.calibrate_opening_tail_windows import ALL_RULES, SETTINGS as CALIBRATION_SETTINGS, WINDOWS
from benchmarks.calibrate_opening_tail_windows import _apply_windows, _load_inputs as _load_calibration_sources
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_pending_home_holdout import _load_inputs as _load_frozen_models
from benchmarks.compare_opening_queue_routes_holdout import SETTINGS as FUSION_SETTINGS, _check_routed, _fusion_opening
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
import initial_branch_search as search
from learned_policy import _import_torch
from solver import SearchContinuation


DEALS = list(range(4901, 4951))
CANDIDATE_WINDOW = 2500
CANDIDATE = f"tail_{CANDIDATE_WINDOW}"
BASELINE = f"tail_{search.TAIL_EXPANSIONS}"
METHODS = ("direct", "fusion_first", BASELINE, CANDIDATE)
PAIRS = {f"candidate_vs_{name}": (name, CANDIDATE) for name in METHODS[1:-1]}
SETTINGS = {**FUSION_SETTINGS, "candidate": CANDIDATE, "candidate_tail_expansions": CANDIDATE_WINDOW}


def _load_inputs(verification, target, torch):
    source, calibrated, refs = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    rows = [row for cohort in calibrated["cohorts"] for row in cohort["cases"]]
    selection_deals, review_deals = list(range(4651, 4801)), list(range(4801, 4901))
    selection = _summary(rows[:150], rules=ALL_RULES)
    order = sorted(WINDOWS, key=lambda window: (-selection["methods"][f"tail_{window}"]["solved"],
                                                selection["methods"][f"tail_{window}"]["expanded_nodes"], window))
    if (calibrated["settings"] != CALIBRATION_SETTINGS or [row["seed"] for row in rows] != selection_deals + review_deals
            or calibrated["selection"] != selection or calibrated["review"] != _summary(rows[150:], rules=ALL_RULES)
            or calibrated["selection_order"] != order or proof["deals"] != 250 or proof["selection_deals"] != selection_deals
            or proof["review_deals"] != review_deals or proof["window_decisions_verified"] != 560
            or not (order[0] == proof["candidate_window"] == calibrated["candidate_window"] == CANDIDATE_WINDOW)):
        raise ValueError("the archive does not match the frozen window and selection protocol")

    last = calibrated["inputs"]["review"][-1]
    scan_proof, _ = read_file_reference(source, last["scan"]["verification"])
    archived, inputs = _load_calibration_sources(scan_proof, target)
    for batch, cohort in zip(archived, calibrated["cohorts"], strict=True):
        if [_apply_windows(row) for row in batch] != cohort["cases"]:
            raise ValueError("the window calibration does not match the verified source rows")
    previous_path, previous, previous_refs = _linked_archive(source, last["report"], target,
                                                               summary_key="summary_independently_recounted")
    if previous_refs != inputs["review"][-1]["report"]:
        raise ValueError("the window calibration references a different prior holdout")
    prior_proof, _ = read_file_reference(previous_path, previous["inputs"]["opening_scan"]["verification"])
    value, scorer, prior_count, frozen = _load_frozen_models(prior_proof, target, torch)
    manifest, raw = read_file_reference(source, calibrated["inputs"]["frozen_manifest"])
    if (_reference(manifest, raw, target) != inputs["frozen_manifest"] or inputs["frozen_manifest"] != frozen["frozen_manifest"]
            or previous["prior_archived_deals_verified"] != prior_count):
        raise ValueError("the window calibration uses a different model or deal count")
    historical = set(range(3751, 3751 + prior_count)) | set(previous["deals"])
    evaluation = set(DEALS)
    if (historical != set(range(3751, 4901)) or len(DEALS) != 50 or len(evaluation) != 50
            or historical.intersection(evaluation)):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    _check_model_splits(manifest, raw, evaluation)
    return value, scorer, len(historical), {"window_calibration": refs, "previous_comparison": previous_refs,
                                             "frozen_manifest": inputs["frozen_manifest"]}


def _routed(board, selector, window, *, retain_continuation=False):
    opening_selector = Mock(wraps=selector)
    with (
        patch.object(search, "solve_with_continuation", wraps=search.solve_with_continuation) as first_call,
        patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume_call,
        patch.object(search, "solve", wraps=search.solve) as branch_call,
    ):
        result = search.solve_tail_progress_initial(board, opening_selector=opening_selector, tail_expansions=window,
                                                    retain_continuation=retain_continuation)
    counts = {"first": first_call.call_count, "resume": resume_call.call_count, "branch": branch_call.call_count,
              "opening_selector": opening_selector.call_count}
    is_branch = result.route == "model_branch"
    if counts != {"first": 1, "resume": int(result.route == "continuation"),
                  "branch": int(is_branch), "opening_selector": int(is_branch)}:
        raise ValueError("the routed search made an unexpected search or scoring call")
    return result, counts


def _measure(seed, value, scorer, output, torch):
    def fusion(board):
        return _fusion_opening(board, value, scorer, torch)

    row = _search_selected_deal(seed, output, ("fusion_first",), lambda board: (("fusion_first", fusion(board)),))
    board = FreeCellGame(seed=seed)
    baseline, baseline_calls = _routed(board, fusion, search.TAIL_EXPANSIONS)
    candidate, candidate_calls = _routed(board, fusion, CANDIDATE_WINDOW)
    old_peak = baseline.peak_foundation_cards, baseline.first_peak_expansion
    if old_peak != (candidate.peak_foundation_cards, candidate.first_peak_expansion):
        raise ValueError("the two windows measured different first-stage peaks")
    row["methods"][BASELINE] = _check_routed(baseline, row, "fusion_first", "model_branch")
    row["methods"][CANDIDATE] = _check_routed(candidate, row, "fusion_first", "model_branch", tail_expansions=CANDIDATE_WINDOW)
    return {**row, "first_stage_peak": old_peak[0], "first_peak_expansion": old_peak[1],
            "search_calls": {BASELINE: baseline_calls, CANDIDATE: candidate_calls}}


def _measure_batch(deals, value, scorer, output, torch):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_measure(seed, value, scorer, output, torch))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    return rows


def _summarize_windows(rows):
    summary = _summarize(rows, methods=METHODS, pairs=PAIRS)
    summary["routes"] = {
        name: {route: [row["seed"] for row in rows if row["methods"][name]["route"] == route]
               for route in ("first_stage", "continuation", "model_branch")} for name in (BASELINE, CANDIDATE)
    }
    return summary


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, previous, inputs = _load_inputs(verification, output / "comparison.json", torch)
    rows = _measure_batch(DEALS, value, scorer, output, torch)
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS, "settings": SETTINGS,
            "summary": _summarize_windows(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4651–4900 window calibration")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening tail window holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
