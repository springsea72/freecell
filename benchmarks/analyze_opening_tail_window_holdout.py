"""Search every legal opening and measure winning limits on the 4951–5000 misses."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.analyze_opening_fusion_tie_rules_holdout import _check_archived_branches
from benchmarks.calibrate_opening_queue_routes import _pause_signals
from benchmarks.compare_opening_tail_window_holdout import (
    BASELINE, CANDIDATE, CANDIDATE_WINDOW, SETTINGS, _summarize_windows,
)
from benchmarks.measure_initial_opening_node_limits import _measure_path, _run_at
from benchmarks.replicate_opening_tail_window_holdout import DEALS
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TAIL_EXPANSIONS, tail_peak_improved
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve_with_continuation


TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES


def _load_inputs(verification, target):
    source, report, inputs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    cases = report["cases"]
    summary = _summarize_windows(cases)
    misses = [case for case in cases if not case["first_stage"]["solved"]]
    if (report["deals"] != DEALS or [case["seed"] for case in cases] != DEALS or report["settings"] != SETTINGS
            or report["summary"] != summary or not proof["summary_independently_recounted"]
            or proof["deals"] != len(DEALS) or proof["single_route_executions_verified"] != 2 * len(DEALS)
            or proof["opening_selections_verified"] != len(misses) or len(misses) != 11
            or report["selected_window"] != CANDIDATE_WINDOW or proof["selected_window"] != CANDIDATE_WINDOW):
        raise ValueError("source does not match the verified window comparison and search settings")
    return source, misses, inputs


def _measure(source, case, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    stats, pauses = FoundationStats(), []
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats, on_pause=pauses.append)
    _check_result(first, case["first_stage"])
    if (queue is None or len(pauses) != 1 or pauses[0].expanded_nodes != first.expanded_nodes
            or (stats.peak_cards, stats.first_peak_expansion) != (case["first_stage_peak"], case["first_peak_expansion"])):
        raise ValueError("the first-stage pause differs from the archived comparison")
    pause = _pause_signals(pauses.pop(), stats)
    direct = queue.resume(TOTAL_NODES)
    _check_result(direct, case["direct"])
    if direct != _run_at(board, TOTAL_NODES, INITIAL_DEPTH):
        raise ValueError("resuming the paused queue disagrees with an independent root search")

    scan = _measure_successors(seed, board, board.generate_legal_moves(), output)
    index = _check_archived_branches(source, case, scan["successors"], output, methods=("fusion_first",))["fusion_first"]
    selected = scan["successors"][index - 1]
    outcome = selected["outcome"]
    routes = {}
    for name, window in ((BASELINE, TAIL_EXPANSIONS), (CANDIDATE, CANDIDATE_WINDOW)):
        keep_queue = tail_peak_improved(pause["first_stage_peak"], pause["first_peak_expansion"], first.expanded_nodes,
                                        tail_expansions=window)
        if keep_queue:
            decision = {"route": "continuation", "fallback_index": None, "solved": direct.solved,
                        "expanded_nodes": direct.expanded_nodes}
        else:
            decision = {"route": "model_branch", "fallback_index": index, "solved": outcome["solved"],
                        "expanded_nodes": first.expanded_nodes + outcome["expanded_nodes"]}
        if decision != case["methods"][name]:
            raise ValueError(f"reconstructed decision differs from {name}")
        routes[name] = decision

    winners = {}
    for coordinate in scan["solving_indices"]:
        group = scan["successors"][coordinate - 1]["symmetry_class"]
        winners.setdefault(group, []).append(coordinate)
    return {"seed": seed, **scan, "first_stage_expanded_nodes": first.expanded_nodes,
            "pause": pause, "winning_classes": winners, "routes": routes,
            "archived_branches_matched": len(case["branches"]),
            "fusion_first": {"index": index, "symmetry_class": selected["symmetry_class"], "solved": outcome["solved"]},
            "continuation_limit": _measure_path(source, case, output) if direct.solved else None,
            "fusion_first_limit": _measure_path(source, case, output, case["branches"][0], trace_suffix="_minimum")
            if outcome["solved"] else None}


def _summary(rows):
    changed = [row for row in rows if row["routes"][BASELINE]["route"] != row["routes"][CANDIDATE]["route"]]
    opening_limits = {row["seed"]: row["fusion_first_limit"]["minimum_winning_limit"]
                      for row in rows if row["fusion_first_limit"] is not None}
    queue_limits = {row["seed"]: row["continuation_limit"]["additional_node_limit"]
                    for row in rows if row["continuation_limit"] is not None}
    return {"legal_openings": sum(len(row["successors"]) for row in rows),
            "winning_openings": sum(len(row["solving_indices"]) for row in rows),
            "winning_classes": sum(len(row["winning_classes"]) for row in rows),
            "mixed_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
            "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
            "recoverable_by_opening": [row["seed"] for row in rows if row["solving_indices"]],
            "rerouted_seeds": [row["seed"] for row in changed],
            "rerouted_with_winning_opening": [row["seed"] for row in changed if row["solving_indices"]],
            "rerouted_with_alternative_winning_opening": [row["seed"] for row in changed
                                                        if any(index != row["fusion_first"]["index"] for index in row["solving_indices"])],
            "fixed_fusion_opening_limits": opening_limits, "additional_continuation_limits": queue_limits,
            "minimum_uniform_split_budget_for_measured_wins": max(queue_limits.values()) + max(opening_limits.values())}


def run(verification, output):
    source, misses, inputs = _load_inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in misses:
        try:
            rows.append(_measure(source, case, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"checked {len(rows)}/{len(misses)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "deals": [row["seed"] for row in rows], "summary": _summary(rows), "cases": rows,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL_NODES, "direct_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "tail_windows": [TAIL_EXPANSIONS, CANDIDATE_WINDOW], "collapse_symmetries": True,
                         "search_priority": DEFAULT_SEARCH_PRIORITY}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening tail window analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
