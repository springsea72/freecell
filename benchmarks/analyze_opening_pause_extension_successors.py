"""Find where the two-stage selectors lost wins on the 5901–5950 branch deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import BUDGETS, CAUSES, REDUCED, _cause
from benchmarks.analyze_opening_probe_holdout_successors import _compare_outcome
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pause_value_holdout import _score_nodes, _summary as _holdout_summary
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_opening_pause_extension_holdout import (
    ARMS, CANDIDATE, DEALS, SETTINGS as HOLDOUT_SETTINGS, _load_inputs as _load_holdout_inputs,
)
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from learned_policy import _import_torch
from solver import FoundationStats, solve


SETTINGS = {"holdout": HOLDOUT_SETTINGS, "opening_budgets": list(BUDGETS), "search_every_legal_coordinate": True}


def _inputs(verification, target, torch):
    source, holdout, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = holdout["cases"]
    branches = [case for case in rows if case["primary"]["route"] == "model_branch"]
    if (holdout["settings"] != HOLDOUT_SETTINGS or holdout["primary_candidate"] != CANDIDATE
            or holdout["deals"] != DEALS or [case["seed"] for case in rows] != DEALS
            or holdout["summary"] != _holdout_summary(rows, arms=ARMS)
            or [case["seed"] for case in branches] != holdout["summary"]["triggered_seeds"]
            or proof["counts"]["actual_branches"] != len(branches) or proof["independent_primary_deals"] != len(rows)
            or proof["byte_identical_reproduction"] is not True):
        raise ValueError("the source is not the verified expanded readout holdout")

    fit, _ = read_file_reference(source, holdout["inputs"]["fit"]["verification"])
    value, scorer, heads, historical, model_refs = _load_holdout_inputs(fit, source, torch)
    if model_refs != holdout["inputs"] or historical != holdout["prior_archived_deals_verified"]:
        raise ValueError("the live models or historical deals differ from the holdout")
    return source, branches, value, scorer, heads, refs


def _check_shortlist(source, output, case, shortlist, full):
    if list(case["coverage"]["by_budget"]) != [str(REDUCED)]:
        raise ValueError("the archived shortlist used another branch budget")
    archived = case["coverage"]["by_budget"][str(REDUCED)]
    for identity, saved in zip(shortlist, archived, strict=True):
        scanned = full[identity["index"] - 1]
        if (identity != {key: saved[key] for key in identity}
                or any(scanned[key] != identity[key] for key in ("index", "move", "symmetry_class"))):
            raise ValueError("the live and archived shortlists differ from the full scan")
        _compare_outcome(source, saved["outcome"], output, scanned["outcome"])


def _selector(source, output, case, name, choices, value, heads, torch, low, high):
    def score(stage, nodes):
        return _score_nodes(ARMS[name][stage], stage, nodes, value, heads, torch)

    trial, result, _ = _search_two_stage(choices, value, torch, score_nodes=score)
    old = case["methods"][name]
    if (trial["phase"] != "continuation" or trial["selected_limit"] != REDUCED
            or trial["total_node_limit"] != FALLBACK_NODES or old["coverage_limit"] != REDUCED
            or trial["branch_expanded_nodes"] + case["first_stage"]["expanded_nodes"] != old["total_expanded_nodes"]
            or any(old[key] != value for key, value in trial.items())):
        raise ValueError(f"the live {name} branch differs from the holdout")

    chosen = low["successors"][trial["selected_index"] - 1]["outcome"]
    _check_result(result, chosen)
    _compare_outcome(source, old["outcome"], output, chosen)
    ordered = sorted((attempt for attempt in trial["first_attempts"] if attempt["pending"] is not None),
                     key=lambda attempt: -attempt["pending"]["value"])
    positions = {attempt["index"]: rank for rank, attempt in enumerate(ordered, 1)}
    shortlisted = [identity["index"] for identity, _, _ in choices if identity["index"] in low["solving_indices"]]
    advanced = [attempt["index"] for attempt in trial["second_attempts"]]
    advanced_wins = [index for index in shortlisted if index in advanced]
    if (advanced != list(positions)[:SETTINGS["holdout"]["two_stage"]["advance"]]
            or shortlisted != old["winning_indices"] or advanced_wins != old["advanced_winning_indices"]):
        raise ValueError(f"the {name} first-probe order or winning coordinates differ from the holdout")
    return {"selected_index": trial["selected_index"], "solved": trial["solved"], "first_probe_order": list(positions),
            "winning_first_probe_ranks": [{"index": index, "rank": positions.get(index)} for index in shortlisted],
            "advanced_indices": advanced, "advanced_wins": advanced_wins,
            "outcome": _cause(trial["solved"], high["solving_indices"], low["solving_indices"], shortlisted, advanced_wins)}


def _measure(source, case, value, scorer, heads, torch, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    _check_result(first, case["first_stage"])
    peak = stats.peak_cards, stats.first_peak_expansion
    if (peak != (case["peak_foundation_cards"], case["first_peak_expansion"]) or first.reason != "max_nodes_exceeded"
            or tail_peak_improved(*peak, first.expanded_nodes, tail_expansions=CANDIDATE_WINDOW)):
        raise ValueError("the initial search no longer takes the archived branch")

    legal = board.generate_legal_moves()
    budgets = {str(cap): _measure_successors(seed, board, legal, output, budget=cap, trace_suffix=f"_nodes_{cap}")
               for cap in BUDGETS}
    low, high = (budgets[str(cap)] for cap in BUDGETS)
    for earlier, later in zip(low["successors"], high["successors"], strict=True):
        if any(earlier[key] != later[key] for key in ("index", "move", "symmetry_class", "heuristic_rank")):
            raise ValueError("the two budgets did not use the same coordinate ordering")
        if earlier["outcome"]["solved"]:
            _check_branch(earlier["outcome"], later["outcome"])

    choices = _shortlist(board, value, scorer, torch)
    shortlist = [identity for identity, _, _ in choices]
    _check_shortlist(source, output, case, shortlist, low["successors"])
    fused = high["successors"][shortlist[0]["index"] - 1]
    baseline = case["primary"]
    total = first.expanded_nodes + fused["outcome"]["expanded_nodes"]
    if (fused["move"] != baseline["opening"] or baseline["limit"] != FALLBACK_NODES
            or total != baseline["total_expanded_nodes"]
            or case["methods"]["fusion_first"] != {"solved": fused["outcome"]["solved"], "total_expanded_nodes": total}):
        raise ValueError("the frozen fusion opening differs from the holdout")
    _compare_outcome(source, baseline["outcome"], output, fused["outcome"])

    indices = {identity["index"] for identity in shortlist}
    classes = {identity["symmetry_class"] for identity in shortlist}
    coverage = {}
    for cap, scan in budgets.items():
        wins = scan["solving_indices"]
        winning_classes = {scan["successors"][index - 1]["symmetry_class"] for index in wins}
        coverage[cap] = {"shortlisted_winning_indices": sorted(indices.intersection(wins)),
                         "shortlisted_winning_classes": sorted(classes & winning_classes)}
    selectors = {name: _selector(source, output, case, name, choices, value, heads, torch, low, high) for name in ARMS}
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "budgets": budgets,
            "shortlist": shortlist, "fused_index": fused["index"], "coverage": coverage, "selectors": selectors}


def _summary(rows):
    by_budget = {}
    for cap in map(str, BUDGETS):
        scans = [(row["seed"], row["budgets"][cap], row["coverage"][cap]) for row in rows]
        by_budget[cap] = {
            "winning_coordinates": sum(len(scan["solving_indices"]) for _, scan, _ in scans),
            "winning_classes": sum(scan["solving_symmetry_classes"] for _, scan, _ in scans),
            "recoverable_seeds": [seed for seed, scan, _ in scans if scan["solving_indices"]],
            "shortlist_coordinate_coverage": [seed for seed, _, coverage in scans if coverage["shortlisted_winning_indices"]],
            "shortlist_class_coverage": [seed for seed, _, coverage in scans if coverage["shortlisted_winning_classes"]],
        }
    return {"deals": len(rows), "legal_coordinates": sum(len(row["budgets"][str(REDUCED)]["successors"]) for row in rows),
            "by_budget": by_budget,
            "selector_outcomes": {name: {cause: [row["seed"] for row in rows if row["selectors"][name]["outcome"] == cause]
                                         for cause in CAUSES} for name in ARMS}}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, cases, value, scorer, heads, refs = _inputs(verification, output / "successors.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(source, case, value, scorer, heads, torch, output))
        except (KeyError, TypeError, ValueError, IndexError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"scanned {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": {"holdout": refs}, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 5901–5950 holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"expanded first-probe analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
