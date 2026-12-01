"""Measure winning node limits on the verified opening searches for deals 4301–4400."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_foundation_routing_holdout import _record
from benchmarks.measure_winning_node_limits import _check_source_trace, _first_winning_limit, _run_at
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY
from trace_io import move_from_dict, move_to_dict


COHORTS = ((4301, 4350, "comparison_verification", 15, 527, 50),
           (4351, 4400, "verification", 12, 403, 14))
TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
BRANCH_BUDGETS = (625, 750, 1000, FALLBACK_NODES)
CONTINUATION_BUDGETS = (0, 250, 500, 625, FALLBACK_NODES)


def _load_cohort(verification, cohort, target):
    first_seed, last_seed, proof_key, failures, openings, wins = cohort
    deals = list(range(first_seed, last_seed + 1))
    source, scan, scan_refs = _verified_report(verification, target)
    source_proof, _ = read_file_reference(source, scan["inputs"][proof_key])
    comparison_path, comparison, comparison_refs = _verified_report(source_proof, target)
    expected_path, raw = read_file_reference(source, scan["inputs"]["comparison"])
    if comparison_path.resolve() != expected_path.resolve() or json.loads(raw) != comparison:
        raise ValueError("opening scan and its verification refer to different comparisons")
    shared = {"first_stage_nodes": FIRST_STAGE_NODES, "search_priority": DEFAULT_SEARCH_PRIORITY,
              "collapse_symmetries": True}
    scan_settings = {**shared, "first_stage_depth": INITIAL_DEPTH, "nodes_per_successor": FALLBACK_NODES,
                     "successor_depth": INITIAL_DEPTH - 1}
    comparison_settings = {**shared, "direct_nodes": TOTAL_NODES, "direct_depth": INITIAL_DEPTH,
                           "nodes_per_fallback": FALLBACK_NODES, "fallback_depth": INITIAL_DEPTH - 1}
    proof = json.loads(verification.read_bytes())
    misses = [row for row in comparison["cases"] if not row["first_stage"]["solved"]]
    if (comparison["deals"] != deals or [row["seed"] for row in comparison["cases"]] != deals
            or len(misses) != failures or scan["deals"] != [row["seed"] for row in misses]
            or [row["seed"] for row in scan["cases"]] != scan["deals"]
            or any(scan["settings"].get(key) != value for key, value in scan_settings.items())
            or any(comparison["settings"].get(key) != value for key, value in comparison_settings.items())
            or not proof["independently_recounted_summary"] or proof["deals"] != failures
            or proof["independent_opening_searches"] != openings or proof["winning_traces_verified"] != wins
            or sum(len(row["successors"]) for row in scan["cases"]) != openings
            or sum(len(row["solving_indices"]) for row in scan["cases"]) != wins):
        raise ValueError(f"verified source cases and search limits do not match cohort {first_seed}–{last_seed}")
    return (source, comparison_path, list(zip(scan["cases"], misses, strict=True))), {
        "opening_scan": scan_refs, "comparison": comparison_refs,
    }


def _measure_path(source, case, output, branch=None, *, trace_suffix=""):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    first = case["first_stage"]
    if branch is None:
        name, route = "continuation", "continuation"
        start, upper, depth = FIRST_STAGE_NODES, TOTAL_NODES, INITIAL_DEPTH
        opening, coordinates, outcome = None, None, case["direct"]
        _check_result(_run_at(board, start, depth), first)
    else:
        name, route = f"move_{branch['index']:03d}", "opening"
        start, upper, depth = 1, FALLBACK_NODES, INITIAL_DEPTH - 1
        opening, coordinates, outcome = move_from_dict(branch["move"]), branch["move"], branch["outcome"]
        legal = board.generate_legal_moves()
        if not 1 <= branch["index"] <= len(legal) or legal[branch["index"] - 1] != opening:
            raise ValueError("archived opening index and coordinates differ from the legal move")
        if not board.apply_move(opening):
            raise ValueError("archived opening is illegal")

    before = first["expanded_nodes"] if opening is None else None
    limit, below, winner = _first_winning_limit(board, depth, start, upper, before)
    if (winner.generated_nodes + 1 != limit or below.solved
            or _run_at(board, limit - 1, depth) != below
            or _run_at(board, limit, depth) != winner or _run_at(board, limit + 1, depth) != winner):
        raise ValueError("independent bounded searches did not confirm the first winning limit")
    archived = _check_source_trace(source, output / "limits.json", seed, {"outcome": outcome}, board, depth, coordinates, winner)
    if archived["limit"] != upper:
        raise ValueError("source trace uses a different node budget")
    earlier_expanded = first["expanded_nodes"]
    result = _record(seed, name + trace_suffix, route, winner, output, limit, opening=opening,
                     earlier_expanded=earlier_expanded if opening is not None else 0)
    return {
        **result, "depth": depth, "scan_start": start, "unsolved_limits_scanned": limit - start,
        "minimum_winning_limit": limit, "additional_node_limit": limit - FIRST_STAGE_NODES if opening is None else limit,
        "additional_expanded_nodes": winner.expanded_nodes - earlier_expanded if opening is None else winner.expanded_nodes,
        "below_limit_result": {**asdict(below), "moves": list(map(move_to_dict, below.moves))},
        "archived_trace": archived,
    }


def _measure_case(source, comparison, row, case, output):
    winners = [branch for branch in row["successors"] if branch["outcome"]["solved"]]
    if [branch["index"] for branch in winners] != row["solving_indices"] or row["direct_solved"] != case["direct"]["solved"]:
        raise ValueError("winning openings or direct outcome differ from the archived case")
    openings = [{"index": branch["index"], "symmetry_class": branch["symmetry_class"],
                 **_measure_path(source, case, output, branch)} for branch in winners]
    continuation = _measure_path(comparison, case, output) if case["direct"]["solved"] else None
    return {"seed": case["seed"], "first_stage_expanded_nodes": case["first_stage"]["expanded_nodes"],
            "openings": openings, "continuation": continuation}


def _summarize(rows):
    continuations = {row["seed"]: row["continuation"] for row in rows if row["continuation"] is not None}
    opening_paths = [path for row in rows for path in row["openings"]]
    budgets = {}
    for limit in BRANCH_BUDGETS:
        eligible = {row["seed"]: [path for path in row["openings"] if path["minimum_winning_limit"] <= limit] for row in rows}
        budgets[str(limit)] = {
            "winning_openings": sum(len(paths) for paths in eligible.values()),
            "recoverable_seeds": [seed for seed, paths in eligible.items() if paths],
            "seeds_with_two_winning_symmetry_classes": [
                seed for seed, paths in eligible.items() if len({path["symmetry_class"] for path in paths}) >= 2],
        }
    schedules = []
    for limit in CONTINUATION_BUDGETS:
        branch_budget = FALLBACK_NODES - limit
        queue_wins = [seed for seed, path in continuations.items() if path["additional_node_limit"] <= limit]
        opening_wins = budgets[str(branch_budget)]["recoverable_seeds"] if branch_budget else []
        schedules.append({"continuation_nodes": limit, "branch_nodes": branch_budget, "continuation_wins": queue_wins,
                          "possible_opening_wins": opening_wins, "possible_recoveries": sorted(set(queue_wins) | set(opening_wins))})
    return {"first_stage_failures": len(rows), "winning_openings": len(opening_paths), "winning_continuations": len(continuations),
            "unsolved_limits_scanned": sum(path["unsolved_limits_scanned"] for path in [*opening_paths, *continuations.values()]),
            "branch_budgets": budgets, "continuation_then_one_opening_budget_splits": schedules}


def run(verifications, output):
    target = output / "limits.json"
    cohorts = [_load_cohort(verification, cohort, target) for verification, cohort in zip(verifications, COHORTS, strict=True)]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for (source, comparison, cases), _ in cohorts:
        for row, case in cases:
            try:
                rows.append(_measure_case(source, comparison, row, case, output))
            except (IndexError, KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"measured archived winning limits through seed {cases[-1][1]['seed']}", file=sys.stderr, flush=True)
    return {"inputs": [refs for _, refs in cohorts], "deals": [row["seed"] for row in rows],
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL_NODES, "opening_nodes": FALLBACK_NODES,
                         "direct_depth": INITIAL_DEPTH, "opening_depth": INITIAL_DEPTH - 1,
                         "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True},
            "summary": _summarize(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, nargs=2, required=True, metavar=("FIRST", "SECOND"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "limits.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"initial opening node limit analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
