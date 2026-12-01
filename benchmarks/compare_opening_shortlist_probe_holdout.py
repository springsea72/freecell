"""Compare one opening against eight short probes on reserved deals 5301–5350."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_alternate_extension_successors import (
    SETTINGS as SCAN_SETTINGS, _load_inputs as _load_scan_inputs, _summarize as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_alternate_extension_holdout import DEALS as LAST_DEALS
from benchmarks.compare_fusion_opening_retry_holdout import _record_primary
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW, _routed
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from opening_fusion import first_fused_opening, fuse_classes, opening_class_ranks
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


DEALS = list(range(5301, 5351))
DIAGNOSTIC_DEALS = (5265, 5268)
PROBE_NODES = 50
MAX_CANDIDATES = 8
DEPTH = INITIAL_DEPTH - 1
SETTINGS = {
    "tail_expansions": CANDIDATE_WINDOW, "trigger_route": "model_branch", "branch_nodes": FALLBACK_NODES,
    "probe_nodes": PROBE_NODES, "candidate_limit": MAX_CANDIDATES, "branch_depth": DEPTH,
    "search_priority": "default", "collapse_symmetries": True,
    "shortlist_order": ["fusion_action_representative", "successor_value_representatives_by_class_rank"],
    "resume_order": ["peak_foundation_descending", "first_peak_expansion_ascending", "probe_order"],
    "diagnostic_seeds_excluded_from_comparison": list(DIAGNOSTIC_DEALS),
}


def _load_inputs(verification, target, torch):
    path, scan, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = scan["cases"]
    if (scan["settings"] != SCAN_SETTINGS or scan["summary"] != _scan_summary(rows)
            or scan["deals"] != [row["seed"] for row in rows] or scan["summary"]["recoverable_seeds"] != list(DIAGNOSTIC_DEALS)
            or proof["independent_coordinate_searches"] != scan["summary"]["legal_openings"]
            or proof["independent_ranked_deals"] != len(rows)):
        raise ValueError("the opening diagnosis does not match the verified shortlist evidence")
    holdout_verification, _ = read_file_reference(path, scan["inputs"]["holdout"]["verification"])
    holdout_path, raw = read_file_reference(path, scan["inputs"]["holdout"]["report"])
    holdout = json.loads(raw)
    earlier = holdout["prior_archived_deals_verified"]
    historical = set(range(3751, 3751 + earlier)) | set(LAST_DEALS)
    evaluation = set(DEALS)
    if (holdout["deals"] != LAST_DEALS or historical != set(range(3751, 5301))
            or len(DEALS) != 50 or len(evaluation) != 50 or evaluation & historical):
        raise ValueError("new deals overlap historical evaluations or the archive is incomplete")
    frozen, frozen_raw = read_file_reference(path, scan["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, frozen_raw, evaluation)
    budget_value, _ = read_file_reference(holdout_path, holdout["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(budget_value, target, evaluation, _reference(frozen, frozen_raw, target))
    if DEALS != list(range(5301, 5351)):
        raise ValueError("expected the reserved 5301–5350 deals in increasing order")

    misses, value, scorer, checked = _load_scan_inputs(holdout_verification, target, torch)
    if [row["seed"] for row in misses] != scan["deals"]:
        raise ValueError("the opening diagnosis did not cover the final holdout misses")

    def rebase(link):
        return _reference(*read_file_reference(path, link), target)

    for name, ref in scan["inputs"].items():
        if (rebase(ref) if name == "frozen_manifest" else {key: rebase(link) for key, link in ref.items()}) != checked[name]:
            raise ValueError("the diagnosis used different source evidence")
    known = {row["seed"]: row for row in rows if row["seed"] in DIAGNOSTIC_DEALS}
    return value, scorer, known, len(historical), {**checked, "opening_diagnosis": refs}


def _shortlist(board, value, scorer, torch):
    legal = board.generate_legal_moves()
    children, groups, _, action, values = opening_class_ranks(board, legal, value, scorer, torch)
    first = fuse_classes(action, values)[0]
    first_index = first["action_representative_index"]
    indices = [first_index]
    indices.extend(rep for group, (_, rep) in values.items() if group != groups[first_index - 1])
    return [({"index": i, "move": move_to_dict(legal[i - 1]), "symmetry_class": groups[i - 1],
              "value_rank": values[groups[i - 1]][0]}, legal[i - 1], children[i - 1])
            for i in indices[:MAX_CANDIDATES]]


def _probe(seed, shortlist, output):
    attempts, resumable = [], []
    selected, result, limit, phase = None, None, None, "exhausted"
    for candidate, move, child in shortlist:
        stats = FoundationStats()
        result, queue = solve_with_continuation(
            child, PROBE_NODES, DEPTH, collapse_symmetries=True, foundation_stats=stats,
        )
        attempts.append({**candidate, "peak": stats.peak_cards, "first_peak_expansion": stats.first_peak_expansion,
                         "outcome": _result_fields(result)})
        if result.solved:
            selected, limit, phase = (candidate, move, child), PROBE_NODES, "probe_win"
            break
        if queue is not None:
            rank = (-(stats.peak_cards or 0), stats.first_peak_expansion or sys.maxsize, len(attempts))
            resumable.append((rank, (candidate, move, child), result, queue))

    total_expanded = sum(item["outcome"]["expanded_nodes"] for item in attempts)
    if phase != "probe_win" and resumable:
        _, selected, before, queue = min(resumable, key=lambda item: item[0])
        limit = FALLBACK_NODES - PROBE_NODES * (len(attempts) - 1)
        result = queue.resume(limit)
        if result != solve(selected[2], limit, DEPTH, collapse_symmetries=True):
            raise ValueError("the chosen queue differs from a fresh search at its adjusted limit")
        total_expanded += result.expanded_nodes - before.expanded_nodes
        phase = "continuation"

    chosen, outcome = None, None
    total_limit = len(attempts) * PROBE_NODES
    if selected is not None:
        chosen, move, _ = selected
        total_limit += limit - PROBE_NODES
        storage = output / "traces" / f"seed_{seed:06d}" / "shortlist.json"
        outcome = _result(result, storage, output, seed, limit, DEPTH, prefix=(move,))
    if total_limit > FALLBACK_NODES:
        raise ValueError("the probes exceeded the total branch budget")
    return {"phase": phase, "candidates": [item for item, _, _ in shortlist], "attempts": attempts,
            "selected_index": None if chosen is None else chosen["index"], "selected_limit": limit,
            "total_node_limit": total_limit, "branch_expanded_nodes": total_expanded,
            "solved": outcome is not None and outcome["solved"], "outcome": outcome}


def _measure(seed, value, scorer, torch, output):
    board = FreeCellGame(seed=seed)

    def select(game):
        return first_fused_opening(game, value, scorer, torch)

    baseline, calls = _routed(board, select, CANDIDATE_WINDOW)
    row = _record_primary(seed, baseline, calls, output)
    if baseline.route == "model_branch":
        shortlist = _shortlist(board, value, scorer, torch)
        if shortlist[0][1] != baseline.opening_move:
            raise ValueError("the first probe does not use the current fusion representative")
        candidate = _probe(seed, shortlist, output)
        candidate["total_expanded_nodes"] = baseline.first.expanded_nodes + candidate["branch_expanded_nodes"]
    else:
        candidate = {"phase": "shared", "solved": baseline.result.solved,
                     "total_expanded_nodes": row["primary"]["total_expanded_nodes"]}
    return {**row, "candidate": candidate}


def _summary(rows):
    baseline = {row["seed"] for row in rows if row["primary"]["outcome"]["solved"]}
    candidate = {row["seed"] for row in rows if row["candidate"]["solved"]}
    triggered = [row for row in rows if row["primary"]["route"] == "model_branch"]
    return {
        "baseline_winning_seeds": sorted(baseline), "candidate_winning_seeds": sorted(candidate),
        "baseline_only": sorted(baseline - candidate), "candidate_only": sorted(candidate - baseline),
        "baseline_expanded_nodes": sum(row["primary"]["total_expanded_nodes"] for row in rows),
        "candidate_expanded_nodes": sum(row["candidate"]["total_expanded_nodes"] for row in rows),
        "triggered_seeds": [row["seed"] for row in triggered],
        "baseline_branch_expanded_nodes": sum(row["primary"]["outcome"]["expanded_nodes"] for row in triggered),
        "candidate_branch_expanded_nodes": sum(row["candidate"]["branch_expanded_nodes"] for row in triggered),
    }


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, known, earlier, inputs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        rows.append(_measure(seed, value, scorer, torch, output))
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    diagnostics = []
    for seed in DIAGNOSTIC_DEALS:
        shortlist = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
        trial = _probe(seed, shortlist, output)
        winners = known[seed]["solving_indices"]
        diagnostics.append({"seed": seed, "known_winning_indices": winners,
                            "probed_winning_indices": [item["index"] for item in trial["attempts"] if item["index"] in winners],
                            **trial})
    return {"inputs": inputs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": earlier,
            "summary": _summary(rows), "cases": rows, "diagnostics": diagnostics}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 5251–5300 opening diagnosis")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening shortlist holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
