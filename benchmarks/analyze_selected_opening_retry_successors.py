"""Search every opening for the five failed 6051–6100 retry deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_opening_probe_holdout_successors import _compare_outcome
from benchmarks.analyze_opening_shorter_probe_successors import _analyze_budget, _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_selected_opening_retry_priorities import (
    DEALS, PRIORITIES, SETTINGS as RETRY_SETTINGS, _inputs as _retry_inputs, _summary as _retry_summary,
)
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import PROBE_DEPTH
from solver import FoundationStats, solve


RESERVED = list(range(6101, 6151))
SETTINGS = {"retry_limit": FALLBACK_NODES, "depth": PROBE_DEPTH, "collapse_symmetries": True,
            "priorities": list(PRIORITIES), "search_every_legal_coordinate": True}


def _inputs(verification, target):
    source, archive, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    calibration, _ = read_file_reference(source, archive["inputs"]["fixed_opening_calibration"]["verification"])
    window, history, pilot, expected = _retry_inputs(calibration, target)
    rows = archive["cases"]
    selected = [row for row in rows if row["route"] == "model_branch" and not row["primary"]["solved"]]
    if (_rebase_inputs(source, archive["inputs"], target) != expected or archive["settings"] != RETRY_SETTINGS
            or archive["deals"] != DEALS or [row["seed"] for row in rows] != DEALS or archive["historical_pilot"] != pilot
            or archive["prior_archived_deals_verified"] != history or archive["summary"] != _retry_summary(rows)
            or len(selected) != 5 or [row["seed"] for row in selected] != archive["summary"]["eligible_seeds"]
            or proof["byte_identical_reproduction"] is not True or proof["historical_pilot_independently_recounted"] is not True
            or proof["counts"] != {"primary_console_runs_independently_checked": len(rows), "retry_searches_independently_replayed": 2 * len(selected)}
            or proof["routes"]["model_branch"] != len(selected) or set(DEALS).intersection(RESERVED)):
        raise ValueError("the source does not match the five verified model-branch retries")
    if any(set(row["retries"]) != set(PRIORITIES) or any(entry["outcome"]["solved"] for entry in row["retries"].values()) for row in selected):
        raise ValueError("the source differs from the paired failed-retry result")
    return window, source, selected, {"holdout": refs, "window_verification": expected["window_verification"],
                                       "frozen_manifest": expected["frozen_manifest"]}


def _measure(source, row, value, scorer, torch, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    progress = {"first_stage_reason": first.reason, "peak_foundation_cards": str(stats.peak_cards),
                "first_peak_expansion": str(stats.first_peak_expansion)}
    if (progress != row["first_stage"] or first.reason != "max_nodes_exceeded"
            or tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=FUSION_TAIL_EXPANSIONS)):
        raise ValueError("the archived root no longer takes the model branch")

    choices = _shortlist(board, value, scorer, torch)
    shortlist = [identity for identity, _, _ in choices]
    fused = shortlist[0]
    if fused["move"] != row["retry_opening"]:
        raise ValueError("the frozen fusion representative changed")
    trial, live, position = _search_two_stage(choices, value, torch)
    primary = row["primary"]
    if ((trial["phase"], trial["total_node_limit"], trial["selected_limit"]) != (
            primary["opening_probe_phase"], primary["opening_nodes_allocated"], primary["selected_opening_nodes"])
            or trial["selected_limit"] != primary["node_limit"] or trial["solved"] or position is None):
        raise ValueError("the two-stage primary differs from the archived budget or selection")
    selected = shortlist[position]
    _check_cli_outcome(source, output, primary, {"move": selected["move"], "outcome": _result_fields(live)}, first.expanded_nodes,
                       total_expanded=trial["branch_expanded_nodes"])

    legal = board.generate_legal_moves()
    scans = {priority: _measure_successors(seed, board, legal, output, budget=FALLBACK_NODES, priority=priority,
                                          trace_suffix=f"_{priority}") for priority in PRIORITIES}
    default_entries, alternate_entries = (scans[priority]["successors"] for priority in PRIORITIES)
    for a, b in zip(default_entries, alternate_entries, strict=True):
        if any(a[key] != b[key] for key in ("index", "move", "symmetry_class", "heuristic_rank")):
            raise ValueError("the search priorities did not use the same coordinates and symmetry classes")
    for identity in shortlist:
        actual = default_entries[identity["index"] - 1]
        if any(actual[key] != identity[key] for key in ("index", "move", "symmetry_class")):
            raise ValueError("the archived pool differs from the legal coordinates")

    coverage = {}
    for priority, scan in scans.items():
        archived = row["retries"][priority]
        retry = scan["successors"][fused["index"] - 1]
        _compare_outcome(source, archived["outcome"], output, retry["outcome"])
        extra = retry["outcome"]["expanded_nodes"]
        if (archived["limit"], archived["extra_expanded_nodes"], archived["total_expanded_nodes"]) != (
                FALLBACK_NODES, extra, primary["total_expanded_nodes"] + extra):
            raise ValueError("the fused retry differs in budget or node count")
        wins = scan["solving_indices"]
        classes = {scan["successors"][index - 1]["symmetry_class"] for index in wins}
        coverage[priority] = {**_analyze_budget(scan, shortlist), "fusion_class_has_win": fused["symmetry_class"] in classes,
                              "primary_selected_wins": selected["index"] in wins}
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes,
            "shortlist": shortlist, "fused_index": fused["index"], "primary_selected_index": selected["index"],
            "primary_selected_limit": trial["selected_limit"], "priorities": scans, "coverage": coverage}


def _summary(rows):
    recoverable = {}
    for priority in PRIORITIES:
        scans = [(row["seed"], row["priorities"][priority], row["coverage"][priority]) for row in rows]
        recoverable[priority] = {"winning_coordinates": sum(len(scan["solving_indices"]) for _, scan, _ in scans),
                                 "winning_classes": sum(scan["solving_symmetry_classes"] for _, scan, _ in scans),
                                 "recoverable_seeds": [seed for seed, scan, _ in scans if scan["solving_indices"]],
                                 "shortlist_covered_seeds": [seed for seed, _, pool in scans if pool["shortlisted_winning_indices"]],
                                 "fusion_class_covered_seeds": [seed for seed, _, pool in scans if pool["fusion_class_has_win"]],
                                 "primary_selected_winning_seeds": [seed for seed, _, pool in scans if pool["primary_selected_wins"]]}
    first, second = (set(recoverable[priority]["recoverable_seeds"]) for priority in PRIORITIES)
    return {"deals": len(rows), "legal_coordinates": sum(len(row["priorities"][PRIORITIES[0]]["successors"]) for row in rows),
            "priorities": recoverable, "default_only": sorted(first - second), "buried_only": sorted(second - first),
            "both": sorted(first & second), "neither": [row["seed"] for row in rows if row["seed"] not in first | second]}


def run(verification, output):
    window, source, cases, refs = _inputs(verification, output / "successors.json")
    value, scorer, torch = load_fusion_routing(window)._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(source, case, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, IndexError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"scanned {len(rows)}/{len(cases)} retry deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 6051–6100 retry holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    path = args.output_dir / "successors.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening retry successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
