"""Scan all legal openings on the 23 branch deals in the verified 200-deal sample."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_probe_holdout_successors import _compare_outcome
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import (
    BASELINE, CANDIDATE, DEALS as CLI_DEALS, SETTINGS as CLI_SETTINGS, _archived_case, _confirmation_batches,
    _summary as _cli_summary,
)
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from replay import SEARCH_COUNT_FIELDS
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve


REDUCED = 1080
BUDGETS = (REDUCED, FALLBACK_NODES)
SETTINGS = {
    "opening_budgets": list(BUDGETS), "branch_depth": INITIAL_DEPTH - 1,
    "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
    "search_every_legal_coordinate": True, "source_route": "model_branch", "opening": CLI_SETTINGS["opening"],
}
CAUSES = (
    "solved", "no_win_at_1250", "needs_more_than_1080", "outside_shortlist_at_1080",
    "not_advanced_at_1080", "advanced_not_selected_at_1080",
)


def _inputs(verification, target):
    path, cli, cli_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    _, _, confirmation_refs = _linked_archive(path, cli["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    confirmation_proof, _ = read_file_reference(target, confirmation_refs["verification"])
    earlier, _ = _confirmation_batches(confirmation_proof, target)
    cli_cases = cli["cases"]
    pooled = [_archived_case(row) for _, batch in earlier for row in batch["cases"]] + cli_cases
    proof = json.loads(verification.read_bytes())
    if (cli["settings"] != CLI_SETTINGS or cli["deals"] != CLI_DEALS or [r["seed"] for r in cli_cases] != CLI_DEALS
            or cli["pooled_deals"] != list(range(5601, 5801)) or [r["seed"] for r in pooled] != cli["pooled_deals"]
            or cli["summary"] != _cli_summary(cli_cases) or cli["pooled_summary"] != _cli_summary(pooled)
            or proof["confirmed_cli_runs"] != 100 or proof["pooled_deals"] != len(pooled)
            or proof["pooled_summary_independently_recounted"] is not True):
        raise ValueError("the source does not match the verified 200-deal comparison")

    window, _ = read_file_reference(path, cli["inputs"]["window_verification"])
    routing = load_fusion_routing(window)
    manifest, data = read_file_reference(path, cli["inputs"]["frozen_manifest"])
    if manifest.resolve() != routing.input_paths[4].resolve():
        raise ValueError("the CLI and opening scans use different frozen models")
    cases = []
    for source, batch in earlier:
        frozen, raw = read_file_reference(source, batch["inputs"]["frozen_manifest"])
        if frozen.resolve() != manifest.resolve() or raw != data:
            raise ValueError("the archived cohorts use different frozen models")
        cases.extend((source, row) for row in batch["cases"] if row["primary"]["route"] == "model_branch")
    cases.extend((path, row) for row in cli_cases if row["route"] == "model_branch")
    if len(cases) != 23 or [row["seed"] for _, row in cases] != cli["pooled_summary"]["triggered_seeds"]:
        raise ValueError("the archive does not contain the 23 actual branch deals")
    return routing, cases, {"cli_holdout": cli_refs, "confirmation": confirmation_refs,
                            "frozen_manifest": _reference(manifest, data, target)}


def _check_cli_outcome(source, output, expected, branch, first_expanded, *, total_expanded):
    outcome = branch["outcome"]
    keys = (*SEARCH_COUNT_FIELDS, "reason", "solved", "expanded_nodes")
    actual = {
        **{k: outcome[k] for k in keys}, "path_length": len(outcome["moves"]) + 1 if outcome["solved"] else 0,
        "total_expanded_nodes": first_expanded + total_expanded, "opening": branch["move"], "search_start_step": 1,
    }
    if any(expected[key] != value for key, value in actual.items()):
        raise ValueError("the legal opening does not match the CLI outcome")
    if outcome["solved"]:
        _, raw = read_file_reference(source, expected["trace"])
        if (output / outcome["trace"]["path"]).read_bytes() != raw:
            raise ValueError("the winning path differs from the recorded CLI trace")


def _check_archive(source, case, output, first, peak, fused, chosen, trial, low):
    baseline, candidate = (case["methods"][key] for key in (BASELINE, CANDIDATE))
    if "primary" in case:
        _check_result(first, case["first_stage"])
        primary = case["primary"]
        if (peak != (case["peak_foundation_cards"], case["first_peak_expansion"])
                or fused["move"] != primary["opening"] or primary["limit"] != FALLBACK_NODES
                or baseline["total_expanded_nodes"] != first.expanded_nodes + fused["outcome"]["expanded_nodes"]
                or candidate["total_expanded_nodes"] != first.expanded_nodes + trial["branch_expanded_nodes"]
                or any(candidate[key] != value for key, value in trial.items())):
            raise ValueError("the archived shortlist, selected queue or node counts changed")
        _compare_outcome(source, primary["outcome"], output, fused["outcome"])
        _compare_outcome(source, candidate["outcome"], output, chosen["outcome"])
        if candidate["coverage_limit"] != REDUCED:
            raise ValueError("the archived shortlist used another continuation budget")
        for old in case["coverage"]["by_budget"][str(REDUCED)]:
            actual = low["successors"][old["index"] - 1]
            if any(old[k] != actual[k] for k in ("index", "symmetry_class", "move")):
                raise ValueError("an archived coverage coordinate changed")
            _compare_outcome(source, old["outcome"], output, actual["outcome"])
        return

    if (case["first_stage"] != {"first_stage_reason": first.reason, "peak_foundation_cards": str(peak[0]),
                                "first_peak_expansion": str(peak[1])}
            or baseline["node_limit"] != FALLBACK_NODES or candidate["node_limit"] != trial["selected_limit"]
            or candidate["selected_opening_nodes"] != trial["selected_limit"]
            or candidate["opening_nodes_allocated"] != trial["total_node_limit"]
            or candidate["opening_probe_phase"] != trial["phase"]):
        raise ValueError("the archived CLI routing or budget changed")
    _check_cli_outcome(source, output, baseline, fused, first.expanded_nodes, total_expanded=fused["outcome"]["expanded_nodes"])
    _check_cli_outcome(source, output, candidate, chosen, first.expanded_nodes, total_expanded=trial["branch_expanded_nodes"])


def _cause(solved, budget_winners, reduced_winners, shortlisted, advanced):
    if solved:
        return "solved"
    if not budget_winners:
        return "no_win_at_1250"
    if not reduced_winners:
        return "needs_more_than_1080"
    if not shortlisted:
        return "outside_shortlist_at_1080"
    return "advanced_not_selected_at_1080" if advanced else "not_advanced_at_1080"


def _measure(source, case, value, scorer, torch, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    peak = stats.peak_cards, stats.first_peak_expansion
    if first.reason != "max_nodes_exceeded" or tail_peak_improved(*peak, first.expanded_nodes, tail_expansions=FUSION_TAIL_EXPANSIONS):
        raise ValueError("the first-stage search no longer takes the model branch")

    legal = board.generate_legal_moves()
    budgets = {str(cap): _measure_successors(seed, board, legal, output, budget=cap, trace_suffix=f"_nodes_{cap}")
               for cap in BUDGETS}
    low, high = (budgets[str(cap)] for cap in BUDGETS)
    for earlier, later in zip(low["successors"], high["successors"], strict=True):
        if any(earlier[k] != later[k] for k in ("index", "move", "symmetry_class", "heuristic_rank")):
            raise ValueError("the two budgets did not search the same coordinate")
        if earlier["outcome"]["solved"]:
            _check_branch(earlier["outcome"], later["outcome"])

    choices = _shortlist(board, value, scorer, torch)
    trial, result, _ = _search_two_stage(choices, value, torch)
    if (len(choices) != SETTINGS["opening"]["candidate_limit"] or trial["phase"] != "continuation"
            or trial["selected_limit"] != REDUCED or trial["total_node_limit"] != FALLBACK_NODES):
        raise ValueError("the two-stage search did not use the archived full allocation")
    shortlist = [identity for identity, _, _ in choices]
    fused = high["successors"][shortlist[0]["index"] - 1]
    chosen = low["successors"][trial["selected_index"] - 1]
    _check_result(result, chosen["outcome"])
    _check_archive(source, case, output, first, peak, fused, chosen, trial, low)

    low_wins, high_wins = map(set, (low["solving_indices"], high["solving_indices"]))
    short_indices = {identity["index"] for identity in shortlist}
    short_wins = sorted(low_wins & short_indices)
    advanced_wins = sorted(low_wins & {attempt["index"] for attempt in trial["second_attempts"]})
    if "primary" in case:
        original = case["methods"][CANDIDATE]
        if sorted(original["winning_indices"]) != short_wins or sorted(original["advanced_winning_indices"]) != advanced_wins:
            raise ValueError("the full coordinate scans disagree with the archived shortlist coverage")
    shortlist_classes = {identity["symmetry_class"] for identity in shortlist}
    winning_classes = {row["symmetry_class"] for row in low["successors"] if row["index"] in low_wins}
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "budgets": budgets,
            "shortlist": shortlist, "fused_index": fused["index"], "two_stage": trial,
            "shortlisted_wins_at_1080": short_wins, "advanced_wins_at_1080": advanced_wins,
            "shortlisted_wins_at_1250": sorted(high_wins & short_indices),
            "winning_classes_in_shortlist_at_1080": sorted(shortlist_classes & winning_classes),
            "two_stage_outcome": _cause(trial["solved"], high_wins, low_wins, short_wins, advanced_wins)}


def _summary(rows):
    by_budget = {}
    for cap in BUDGETS:
        scans = [(row["seed"], row["budgets"][str(cap)]) for row in rows]
        by_budget[str(cap)] = {"winning_coordinates": sum(len(scan["solving_indices"]) for _, scan in scans),
                              "winning_classes": sum(scan["solving_symmetry_classes"] for _, scan in scans),
                              "recoverable_seeds": [seed for seed, scan in scans if scan["solving_indices"]]}
    return {
        "deals": len(rows), "legal_coordinates": sum(len(row["budgets"][str(REDUCED)]["successors"]) for row in rows),
        "by_budget": by_budget,
        "two_stage_outcomes": {cause: [row["seed"] for row in rows if row["two_stage_outcome"] == cause] for cause in CAUSES},
        "shortlisted_winning_class_only": [row["seed"] for row in rows if row["winning_classes_in_shortlist_at_1080"]
                                           and not row["shortlisted_wins_at_1080"]],
        "fused_wins_at_1250": [row["seed"] for row in rows
                               if row["fused_index"] in row["budgets"][str(FALLBACK_NODES)]["solving_indices"]],
    }


def run(verification, output):
    routing, cases, refs = _inputs(verification, output / "successors.json")
    value, scorer, torch = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case in cases:
        try:
            rows.append(_measure(source, case, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"scanned {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5751–5800 CLI holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"two-stage opening analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
