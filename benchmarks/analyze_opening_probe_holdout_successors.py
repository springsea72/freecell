"""Search every legal coordinate on both shortlist holdouts' branch deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pending_value_holdout import (
    DEALS as LATER_DEALS, PROBE_METHODS, SETTINGS as LATER_SETTINGS, _live, _load_inputs as _load_models,
    _summary as _later_summary,
)
from benchmarks.compare_opening_shortlist_probe_holdout import (
    DEALS as EARLIER_DEALS, SETTINGS as EARLIER_SETTINGS, _shortlist, _summary as _earlier_summary,
)
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from learned_policy import _import_torch
from solver import FoundationStats, solve


REDUCED = 900
FULL = FALLBACK_NODES
BUDGETS = (REDUCED, FULL)
SETTINGS = {
    "opening_budgets": list(BUDGETS), "branch_depth": INITIAL_DEPTH - 1, "search_priority": "default",
    "collapse_symmetries": True, "search_every_legal_coordinate": True, "source_route": "model_branch",
    "shortlist_order": EARLIER_SETTINGS["shortlist_order"], "probe_methods": list(PROBE_METHODS),
    "probe_nodes": EARLIER_SETTINGS["probe_nodes"], "candidate_limit": EARLIER_SETTINGS["candidate_limit"],
}
CAUSES = ("no_winning_opening_at_1250", "outside_shortlist_at_1250", "shortlist_budget_limited", "solvable_in_shortlist_at_900")


def _inputs(verification, target, torch):
    later_path, later, later_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    later_proof = json.loads(verification.read_bytes())
    earlier_path, earlier, earlier_refs = _linked_archive(later_path, later["inputs"]["shortlist_holdout"],
                                                          target, summary_key=SUMMARY_KEY)
    _, earlier_raw = read_file_reference(target, earlier_refs["verification"])
    earlier_proof = json.loads(earlier_raw)
    batches = {}
    for name, path, report, proof, deals, settings, summarize, expected, count_key in (
        ("5301_5350", earlier_path, earlier, earlier_proof, EARLIER_DEALS, EARLIER_SETTINGS, _earlier_summary, 9,
         "independent_triggered_deals"),
        ("5351_5400", later_path, later, later_proof, LATER_DEALS, LATER_SETTINGS, _later_summary, 3,
         "independent_branch_deals"),
    ):
        cases = report["cases"]
        selected = [row for row in cases if row["primary"]["route"] == "model_branch"]
        if (report["settings"] != settings or report["deals"] != deals or [row["seed"] for row in cases] != deals
                or report["summary"] != summarize(cases) or len(deals) != proof["independent_primary_deals"]
                or len(selected) != expected or len(selected) != proof[count_key]
                or [row["seed"] for row in selected] != report["summary"]["triggered_seeds"]):
            raise ValueError("the archive does not match the verified holdout branch cases")
        batches[name] = (path, selected)
    calibration, _ = read_file_reference(later_path, later["inputs"]["calibration"]["verification"])
    value, scorer, count, refs = _load_models(calibration, target, torch)
    if (count != later["prior_archived_deals_verified"] or count != later_proof["prior_archived_deals_verified"]
            or refs["shortlist_holdout"] != earlier_refs):
        raise ValueError("the holdouts do not share the verified calibration and model inputs")
    for name, ref in later["inputs"].items():
        rebased = (_reference(*read_file_reference(later_path, ref), target) if name == "frozen_manifest" else
                   {key: _reference(*read_file_reference(later_path, link), target) for key, link in ref.items()})
        if rebased != refs[name]:
            raise ValueError("the holdout uses different frozen inputs")
    return value, scorer, batches, {"earlier_holdout": earlier_refs, "later_holdout": later_refs,
                                    "frozen_manifest": refs["frozen_manifest"]}


def _compare_outcome(source, old, output, new):
    _check_branch(old, new)
    if new["solved"]:
        _, raw = read_file_reference(source, old["trace"])
        if (output / new["trace"]["path"]).read_bytes() != raw:
            raise ValueError("a winning trace differs from the verified holdout")


def _check_probe_trial(source, output, archived, measured, *, old_schema=False):
    for key in ("phase", "selected_index", "selected_limit", "branch_expanded_nodes", "total_node_limit", "solved"):
        if archived[key] != measured[key]:
            raise ValueError(f"the probe did not match the archived {key}")
    for old, current in zip(archived["attempts"], measured["attempts"], strict=True):
        if old_schema:
            expected = {key: value for key, value in current.items() if key not in ("probe", "pending")}
            expected["outcome"] = current["probe"]
        else:
            expected = current
        if old != expected:
            raise ValueError("the probe positions or counts changed")
    if measured["outcome"] is not None:
        _compare_outcome(source, archived["outcome"], output, measured["outcome"])
    elif archived["outcome"] is not None:
        raise ValueError("the replayed probe omitted the archived outcome")


def _measure(source, case, value, scorer, torch, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    _check_result(first, case["first_stage"])
    peak = (stats.peak_cards, stats.first_peak_expansion)
    if (peak != (case["peak_foundation_cards"], case["first_peak_expansion"]) or first.reason != "max_nodes_exceeded"
            or tail_peak_improved(*peak, first.expanded_nodes, tail_expansions=CANDIDATE_WINDOW)):
        raise ValueError("the first search no longer takes the archived model branch")

    legal = board.generate_legal_moves()
    grids = {str(cap): _measure_successors(seed, board, legal, output, budget=cap, trace_suffix=f"_nodes_{cap}")
             for cap in BUDGETS}
    low, high = (grids[str(cap)] for cap in BUDGETS)
    for a, b in zip(low["successors"], high["successors"], strict=True):
        if any(a[key] != b[key] for key in ("index", "move", "symmetry_class", "heuristic_rank")):
            raise ValueError("the two budgets searched different opening coordinates")
        if a["outcome"]["solved"]:
            _check_branch(a["outcome"], b["outcome"])

    choices = _shortlist(board, value, scorer, torch)
    shortlist = [info for info, _, _ in choices]
    if FULL - (len(shortlist) - 1) * SETTINGS["probe_nodes"] != REDUCED:
        raise ValueError("the shortlist does not have the frozen eight-candidate budget")
    fused = high["successors"][shortlist[0]["index"] - 1]
    primary = case["primary"]
    if (fused["move"] != primary["opening"] or primary["limit"] != FULL
            or primary["total_expanded_nodes"] != first.expanded_nodes + fused["outcome"]["expanded_nodes"]):
        raise ValueError("the archived fusion-opening selection changed")
    _compare_outcome(source, primary["outcome"], output, fused["outcome"])
    trials = {name: _live(seed, name, choices, value, torch, output) for name in PROBE_METHODS}
    for trial in trials.values():
        if trial["selected_index"] is not None:
            _check_branch(low["successors"][trial["selected_index"] - 1]["outcome"], trial["outcome"])
    if "candidate" in case:
        if shortlist != case["candidate"]["candidates"]:
            raise ValueError("the earlier shortlist changed")
        _check_probe_trial(source, output, case["candidate"], trials["foundation_peak"], old_schema=True)
    else:
        if case["coverage"]["limit"] != REDUCED:
            raise ValueError("unexpected archived coverage budget")
        for identity, archived in zip(shortlist, case["coverage"]["candidates"], strict=True):
            if any(archived[key] != value for key, value in identity.items()):
                raise ValueError("the later shortlist changed")
            _compare_outcome(source, archived["outcome"], output, low["successors"][identity["index"] - 1]["outcome"])
        for name in PROBE_METHODS:
            _check_probe_trial(source, output, case["methods"][name], trials[name])

    low_wins, high_wins = set(low["solving_indices"]), set(high["solving_indices"])
    indices = {item["index"] for item in shortlist}
    low_covered, high_covered = sorted(low_wins & indices), sorted(high_wins & indices)
    cause = ("no_winning_opening_at_1250" if not high_wins else
             "outside_shortlist_at_1250" if not high_covered else
             "shortlist_budget_limited" if not low_covered else "solvable_in_shortlist_at_900")
    return {"seed": seed, "budgets": grids, "fused_index": fused["index"], "shortlist": shortlist, "probe_trials": trials,
            "shortlisted_wins_at_900": low_covered, "shortlisted_wins_at_1250": high_covered, "coverage_category": cause}


def _summary(rows):
    by_budget = {}
    for cap in BUDGETS:
        scans = [(row["seed"], row["budgets"][str(cap)]) for row in rows]
        by_budget[str(cap)] = {"winning_coordinates": sum(len(scan["solving_indices"]) for _, scan in scans),
                              "winning_classes": sum(scan["solving_symmetry_classes"] for _, scan in scans),
                              "recoverable_seeds": [seed for seed, scan in scans if scan["solving_indices"]]}
    return {"deals": len(rows), "legal_coordinates": sum(len(row["budgets"][str(FULL)]["successors"]) for row in rows),
            "by_budget": by_budget, "by_category": {name: [row["seed"] for row in rows if row["coverage_category"] == name]
                                                   for name in CAUSES},
            "fused_wins_at_1250": [row["seed"] for row in rows if row["fused_index"] in row["budgets"][str(FULL)]["solving_indices"]],
            "probe_wins": {name: [row["seed"] for row in rows if row["probe_trials"][name]["solved"]] for name in PROBE_METHODS},
            "covered_misses": {name: [row["seed"] for row in rows if row["shortlisted_wins_at_900"]
                                       and not row["probe_trials"][name]["solved"]] for name in PROBE_METHODS}}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, batches, refs = _inputs(verification, output / "successors.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows, summaries = [], {}
    for name, (source, cases) in batches.items():
        batch = []
        for case in cases:
            try:
                batch.append(_measure(source, case, value, scorer, torch, output))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
            print(f"scanned {len(rows) + len(batch)}/12 branch deals", file=sys.stderr, flush=True)
        rows.extend(batch)
        summaries[name] = _summary(batch)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows], "cases": rows,
            "summary": _summary(rows), "batches": summaries}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5351–5400 pending-value holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening probe successor analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
