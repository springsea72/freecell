"""Locate opening-search losses on the ten model-branch deals from 5951–6050."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_opening_probe_holdout_successors import _compare_outcome
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import BASELINE as FUSION, CANDIDATE as FROZEN
from benchmarks.compare_opening_pause_value_holdout import _summary as _holdout_summary
from benchmarks.compare_opening_shorter_probes import CAPS, CONTROL as CALIBRATION_CONTROL, THRESHOLD_SEED
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_opening_shorter_probes_holdout import (
    ARMS, CANDIDATE, CONTROL, DEALS, SCHEDULES, SETTINGS as HOLDOUT_SETTINGS, _inputs as _holdout_inputs,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import ADVANCE, OPENING_CANDIDATE_LIMIT
from solver import FoundationStats, solve


CALIBRATION_NAMES = {CONTROL: CALIBRATION_CONTROL, CANDIDATE: "10_30"}
SELECTED_CAPS = {name: CAPS[calibration] for name, calibration in CALIBRATION_NAMES.items()}
BUDGETS = (*SELECTED_CAPS.values(), FALLBACK_NODES)
RESERVED = list(range(6051, 6101))
SETTINGS = {"holdout": HOLDOUT_SETTINGS, "opening_budgets": list(BUDGETS), "search_every_legal_coordinate": True}
CAUSES = ("solved", "no_win_at_full_budget", "reduced_budget", "outside_shortlist", "not_promoted", "not_selected")


def _rebase_inputs(source, refs, target):
    return {name: (_reference(*read_file_reference(source, ref), target) if "path" in ref else
                   {key: _reference(*read_file_reference(source, link), target) for key, link in ref.items()})
            for name, ref in refs.items()}


def _inputs(verification, target):
    source, holdout, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    calibration_proof, _ = read_file_reference(source, holdout["inputs"]["short_probe_calibration"]["verification"])
    window, historical, expected = _holdout_inputs(calibration_proof, target)
    cases = holdout["cases"]
    late = [row for row in cases if row["primary"]["route"] == "model_branch"]
    if (_rebase_inputs(source, holdout["inputs"], target) != expected or holdout["settings"] != HOLDOUT_SETTINGS
            or holdout["deals"] != DEALS or [row["seed"] for row in cases] != DEALS or holdout["primary_candidate"] != CANDIDATE
            or holdout["summary"] != _holdout_summary(cases, arms=ARMS) or holdout["prior_archived_deals_verified"] != historical
            or [row["seed"] for row in late] != holdout["summary"]["triggered_seeds"] or len(late) != 3
            or proof["counts"]["actual_branches"] != len(late) or proof["independent_primary_deals"] != len(cases)
            or proof["byte_identical_reproduction"] is not True):
        raise ValueError("the latest holdout does not match its verified routes and inputs")

    calibrated_path, calibrated, calibrated_refs = _linked_archive(source, holdout["inputs"]["short_probe_calibration"], target, summary_key=SUMMARY_KEY)
    cli_path, cli, cli_refs = _linked_archive(source, holdout["inputs"]["cli_comparison"], target, summary_key=SUMMARY_KEY)
    earlier = [row for row in cli["cases"] if row["route"] == "model_branch"]
    prepared = {row["seed"]: row for row in calibrated["cases"]}
    seeds = [row["seed"] for row in earlier]
    if (seeds != cli["summary"]["triggered_seeds"] or len(seeds) != 7 or not set(seeds) <= prepared.keys()
            or set(seeds + holdout["summary"]["triggered_seeds"]).intersection(RESERVED)):
        raise ValueError("the archives do not cover ten distinct model-branch deals")
    rows = [(cli_path, row, calibrated_path, prepared[row["seed"]]) for row in earlier]
    rows.extend((source, row, source, row) for row in late)
    return window, rows, {"holdout": refs, "calibration": calibrated_refs, "cli_comparison": cli_refs,
                          "window_verification": expected["window_verification"], "frozen_manifest": expected["frozen_manifest"]}


def _analyze_budget(scan, shortlist):
    wins = set(scan["solving_indices"])
    classes = {item["symmetry_class"] for item in scan["successors"] if item["index"] in wins}
    return {"shortlisted_winning_indices": [item["index"] for item in shortlist if item["index"] in wins],
            "shortlisted_winning_classes": sorted(classes.intersection(item["symmetry_class"] for item in shortlist))}


def _cause(solved, at_full, at_cap, shortlisted, promoted):
    if solved:
        return "solved"
    if not at_full:
        return "no_win_at_full_budget"
    if not at_cap:
        return "reduced_budget"
    if not shortlisted:
        return "outside_shortlist"
    return "not_selected" if promoted else "not_promoted"


def _audit_coverage(source, output, archive, choices, scans):
    if set(archive["coverage"]["by_budget"]) != set(map(str, SELECTED_CAPS.values())):
        raise ValueError("the archived candidate pools used different final limits")
    for cap, entries in archive["coverage"]["by_budget"].items():
        for identity, item in zip(choices, entries, strict=True):
            actual = scans[cap]["successors"][item["index"] - 1]
            if identity != {key: item[key] for key in identity}:
                raise ValueError("the full scan has a different candidate pool")
            _compare_outcome(source, item["outcome"], output, actual["outcome"])


def _selector(source, archive, name, choices, scans, coverage, value, torch, output):
    is_cli = "shortlist" in archive
    saved = archive["methods"][CALIBRATION_NAMES[name] if is_cli else name]
    first_nodes, second_nodes = SCHEDULES[name]
    trial, result, _ = _search_two_stage(choices, value, torch, first_probe_nodes=first_nodes, second_probe_nodes=second_nodes)
    cap = SELECTED_CAPS[name]
    if (trial["phase"] != "continuation" or trial["selected_limit"] != cap or trial["total_node_limit"] != FALLBACK_NODES
            or len(trial["first_attempts"]) != OPENING_CANDIDATE_LIMIT or len(trial["second_attempts"]) != ADVANCE
            or any(saved[key] != entry for key, entry in trial.items())):
        raise ValueError("the two-stage search differs from the archived probes or budget")
    selected = trial["selected_index"]
    scan = scans[str(cap)]
    _check_result(result, scan["successors"][selected - 1]["outcome"])
    _compare_outcome(source, saved["outcome"], output, scan["successors"][selected - 1]["outcome"])
    if is_cli:
        for index, outcome in saved["finalist_coverage"].items():
            _check_branch(outcome, scan["successors"][int(index) - 1]["outcome"])

    ranking = sorted(trial["first_attempts"], key=lambda item: -item["pending"]["value"])
    ranks = {item["index"]: rank for rank, item in enumerate(ranking, 1)}
    promoted = [item["index"] for item in trial["second_attempts"]]
    shortlisted = coverage[str(cap)]["shortlisted_winning_indices"]
    advanced = [index for index in shortlisted if index in promoted]
    expected_wins = saved["winning_finalists"] if is_cli else saved["advanced_winning_indices"]
    if promoted != list(ranks)[:ADVANCE] or set(advanced) != set(expected_wins) or (not is_cli and shortlisted != saved["winning_indices"]):
        raise ValueError("the archived and scanned winning promotions differ")
    at_full = scans[str(FALLBACK_NODES)]["solving_indices"]
    chosen_winning_caps = [budget for budget in BUDGETS if selected in scans[str(budget)]["solving_indices"]]
    return {"selected_index": selected, "selected_cap": cap, "solved": result.solved,
            "first_probe_order": list(ranks), "promoted_indices": promoted, "promoted_wins": advanced,
            "winning_first_probe_ranks": [{"index": index, "rank": ranks[index]} for index in shortlisted],
            "selected_winning_caps": chosen_winning_caps,
            "outcome": _cause(result.solved, at_full, scan["solving_indices"], shortlisted, advanced)}


def _measure(source, primary, archive_source, archive, value, scorer, torch, output):
    seed = primary["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if first.reason != "max_nodes_exceeded" or tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes,
                                                                 tail_expansions=FUSION_TAIL_EXPANSIONS):
        raise ValueError("the initial search no longer takes the model branch")

    legal = board.generate_legal_moves()
    scans = {str(cap): _measure_successors(seed, board, legal, output, budget=cap, trace_suffix=f"_nodes_{cap}") for cap in BUDGETS}
    for first_cap, second_cap in zip(BUDGETS, BUDGETS[1:]):
        for earlier, later in zip(scans[str(first_cap)]["successors"], scans[str(second_cap)]["successors"], strict=True):
            if any(earlier[key] != later[key] for key in ("index", "move", "symmetry_class", "heuristic_rank")):
                raise ValueError("the three budgets used different legal coordinates")
            if earlier["outcome"]["solved"]:
                _check_branch(earlier["outcome"], later["outcome"])

    choices = _shortlist(board, value, scorer, torch)
    shortlist = [identity for identity, _, _ in choices]
    high = scans[str(FALLBACK_NODES)]
    for item in shortlist:
        branch = high["successors"][item["index"] - 1]
        if any(item[key] != branch[key] for key in ("index", "move", "symmetry_class")):
            raise ValueError("a live candidate differs from the full coordinate scan")
    fused = high["successors"][shortlist[0]["index"] - 1]
    if "route" in primary:
        if primary["first_stage"] != {"first_stage_reason": first.reason, "peak_foundation_cards": str(stats.peak_cards),
                                     "first_peak_expansion": str(stats.first_peak_expansion)} or shortlist != archive["shortlist"]:
            raise ValueError("the archived CLI root or candidate pool changed")
        baseline = primary["methods"][FUSION]
        _check_cli_outcome(source, output, baseline, fused, first.expanded_nodes, total_expanded=fused["outcome"]["expanded_nodes"])
    else:
        _check_result(first, primary["first_stage"])
        baseline = primary["primary"]
        if (fused["move"] != baseline["opening"] or baseline["limit"] != FALLBACK_NODES
                or (stats.peak_cards, stats.first_peak_expansion) != (primary["peak_foundation_cards"], primary["first_peak_expansion"])
                or baseline["total_expanded_nodes"] != first.expanded_nodes + fused["outcome"]["expanded_nodes"]):
            raise ValueError("the archived primary route differs from the full scan")
        _compare_outcome(source, baseline["outcome"], output, fused["outcome"])
        _audit_coverage(archive_source, output, archive, shortlist, scans)

    coverage = {cap: _analyze_budget(scan, shortlist) for cap, scan in scans.items()}
    selectors = {name: _selector(archive_source, archive, name, choices, scans, coverage, value, torch, output) for name in SCHEDULES}
    if "route" in primary:
        live = selectors[CONTROL]
        selected = scans[str(live["selected_cap"])]["successors"][live["selected_index"] - 1]
        saved = primary["methods"][FROZEN]
        if saved["selected_opening_nodes"] != live["selected_cap"]:
            raise ValueError("the selected budget differs from the CLI baseline")
        _check_cli_outcome(source, output, saved, selected, first.expanded_nodes,
                           total_expanded=archive["methods"][CALIBRATION_CONTROL]["branch_expanded_nodes"])
    threshold = None
    if seed == THRESHOLD_SEED:
        bound = archive["threshold"]
        threshold = bound["lowest_winning_limit"]
        _check_branch(bound["outcome"], fused["outcome"])
        if not (bound["move"] == fused["move"] and BUDGETS[0] < threshold <= BUDGETS[1]):
            raise ValueError("the known winning boundary does not match the full scan")
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "budgets": scans,
            "shortlist": shortlist, "fused_index": fused["index"], "coverage": coverage, "selectors": selectors,
            "minimum_fused_win_limit": threshold}


def _summary(rows):
    by_budget = {}
    for cap in map(str, BUDGETS):
        scans = [(row["seed"], row["budgets"][cap], row["coverage"][cap]) for row in rows]
        by_budget[cap] = {"winning_coordinates": sum(len(scan["solving_indices"]) for _, scan, _ in scans),
                          "winning_classes": sum(scan["solving_symmetry_classes"] for _, scan, _ in scans),
                          "recoverable_seeds": [seed for seed, scan, _ in scans if scan["solving_indices"]],
                          "shortlist_coordinate_coverage": [seed for seed, _, pool in scans if pool["shortlisted_winning_indices"]],
                          "shortlist_class_coverage": [seed for seed, _, pool in scans if pool["shortlisted_winning_classes"]]}
    return {"deals": len(rows), "legal_coordinates": sum(len(row["budgets"][str(BUDGETS[0])]["successors"]) for row in rows),
            "by_budget": by_budget, "selector_outcomes": {
                name: {cause: [row["seed"] for row in rows if row["selectors"][name]["outcome"] == cause] for cause in CAUSES}
                for name in SCHEDULES},
            "selected_move_needs_larger_budget": {name: [row["seed"] for row in rows
                if not row["selectors"][name]["solved"] and row["selectors"][name]["selected_winning_caps"]] for name in SCHEDULES}}


def run(verification, output):
    window, cases, refs = _inputs(verification, output / "successors.json")
    value, scorer, torch = load_fusion_routing(window)._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case, archive_source, archive in cases:
        try:
            rows.append(_measure(source, case, archive_source, archive, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, IndexError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"scanned {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the independent short-probe holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"short opening probe scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
