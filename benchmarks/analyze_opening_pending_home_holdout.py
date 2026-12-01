"""Search every legal opening and measure queue limits on the verified 4851–4900 misses."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.analyze_opening_fusion_tie_rules_holdout import _check_archived_branches
from benchmarks.calibrate_opening_queue_routes import (
    METHODS as ROUTES, _continue_rules, _pause_signals, _summary as _routing_summary,
)
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_pending_home_holdout import CANDIDATE, DEALS, METHODS, PAIRS, SETTINGS
from benchmarks.measure_initial_opening_node_limits import _measure_path
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TOP_PENDING
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve_with_continuation


def _load_inputs(verification, target):
    source, report, refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    cases = report["cases"]
    misses = [row for row in cases if not row["first_stage"]["solved"]]
    changed = [row["seed"] for row in misses if row["methods"][CANDIDATE]["route"] != row["methods"]["tail_fusion"]["route"]]
    summary = _summarize(cases, methods=METHODS, pairs=PAIRS)
    if (report["deals"] != DEALS or [row["seed"] for row in cases] != DEALS or report["settings"] != SETTINGS
            or not proof["summary_independently_recounted"] or proof["deals"] != len(DEALS)
            or len(misses) != 16 or proof["pause_snapshots_verified"] != len(misses)
            or proof["pending_positions_checked"] != len(misses) * TOP_PENDING
            or proof["candidate_search_calls_verified"] != len(DEALS)
            or sum(len(row["branches"]) for row in misses) != 16 or proof["independent_opening_searches"] != 16
            or changed != [4851, 4876, 4898, 4899] or changed != proof["additional_queue_seeds"]
            or changed != report["summary"]["additional_queue_seeds"]
            or [row["seed"] for row in misses if row["direct"]["solved"]] != [4855, 4880, 4883, 4886]
            or any(report["summary"][key] != value for key, value in summary.items())):
        raise ValueError("the verified holdout does not match the reserved deals, settings or route checks")
    return source, cases, refs


def _measure(source, case, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    pauses = []
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats, on_pause=pauses.append)
    _check_result(first, case["first_stage"])
    if (queue is None or len(pauses) != 1 or pauses[0].expanded_nodes != first.expanded_nodes
            or _pause_signals(pauses[0], stats) != case["pause"]):
        raise ValueError("the replayed first-stage pause differs from the archived search")
    direct = queue.resume(FIRST_STAGE_NODES + FALLBACK_NODES)
    _check_result(direct, case["direct"])
    scan = _measure_successors(seed, board, board.generate_legal_moves(), output)
    choices = _check_archived_branches(source, case, scan["successors"], output, methods=("fusion_first",))
    index = choices["fusion_first"]
    selected = scan["successors"][index - 1]
    outcome = selected["outcome"]
    winners = {}
    for coordinate in scan["solving_indices"]:
        group = scan["successors"][coordinate - 1]["symmetry_class"]
        winners.setdefault(group, []).append(coordinate)
    routes = {}
    for name, keep_queue in _continue_rules(case["pause"]["signals"]).items():
        routes[name] = {"route": "continue", "solved": direct.solved, "expanded_nodes": direct.expanded_nodes} if keep_queue else {
            "route": "fusion_first", "solved": outcome["solved"], "expanded_nodes": first.expanded_nodes + outcome["expanded_nodes"]}
    return {"seed": seed, **scan, "pause": case["pause"], "winning_classes": winners,
            "selected": {"index": index, "symmetry_class": selected["symmetry_class"], "solved": outcome["solved"],
                         "class_winning_indices": winners.get(selected["symmetry_class"], [])},
            "archived_branches_matched": len(case["branches"]),
            "direct_continuation_limit": _measure_path(source, case, output) if direct.solved else None,
            "continuation": {"solved": direct.solved, "expanded_nodes": direct.expanded_nodes},
            "opening": {"outcome": {"solved": outcome["solved"]}}, "routes": routes}


def run(verification, output):
    source, cases, inputs = _load_inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows, routing_rows = [], []
    for case in cases:
        if case["first_stage"]["solved"]:
            decision = {"route": "first_stage", "solved": True, "expanded_nodes": case["first_stage"]["expanded_nodes"]}
            routing_rows.append({"seed": case["seed"], "pause": None, "routes": dict.fromkeys(ROUTES, decision)})
            continue
        try:
            row = _measure(source, case, output)
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        rows.append(row)
        routing_rows.append(row)
        print(f"checked all openings and the paused queue for {len(rows)}/16 deals", file=sys.stderr, flush=True)
    recoverable = [row["seed"] for row in rows if row["solving_indices"]]
    summary = {"legal_openings": sum(len(row["successors"]) for row in rows),
               "winning_openings": sum(len(row["solving_indices"]) for row in rows),
               "winning_classes": sum(len(row["winning_classes"]) for row in rows),
               "mixed_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
               "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
               "recoverable_seeds": recoverable,
               "maximum_staged_wins_with_one_branch_per_deal": len(cases) - len(rows) + len(recoverable),
               "routing": _routing_summary(routing_rows)}
    return {"inputs": inputs, "deals": [row["seed"] for row in rows], "summary": summary, "cases": rows,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "pending_head_limit": TOP_PENDING, "collapse_symmetries": True,
                         "search_priority": DEFAULT_SEARCH_PRIORITY}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4851–4900 pending-home holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening pending-home analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
