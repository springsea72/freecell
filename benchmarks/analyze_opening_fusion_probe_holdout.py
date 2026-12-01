"""Search every legal opening at both budgets on the 5001–5050 holdout misses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_fusion_tie_rules_holdout import _check_archived_branches
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_fusion_probe_holdout import (
    BRANCH_LIMIT, CANDIDATE, DEALS, METHODS, PAIRS, PROBE_LIMIT, SETTINGS, TOTAL_NODES, WINDOW,
)
from benchmarks.measure_initial_opening_node_limits import _measure_path, _run_at
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve_with_continuation


BUDGETS = (BRANCH_LIMIT, FALLBACK_NODES)
SCAN_SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL_NODES, "probe_limit": PROBE_LIMIT,
                 "opening_budgets": list(BUDGETS), "opening_depth": INITIAL_DEPTH - 1, "root_depth": INITIAL_DEPTH,
                 "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}


def _load_cases(verification, target):
    source, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    cases = report["cases"]
    misses = [row for row in cases if not row["first_stage"]["solved"]]
    if (report["deals"] != DEALS or [row["seed"] for row in cases] != DEALS or report["settings"] != SETTINGS
            or report["summary"] != _summarize(cases, methods=METHODS, pairs=PAIRS)
            or proof["deals"] != len(DEALS) or proof["candidate_calls_and_budgets_verified"] != len(DEALS)
            or proof["baseline_calls_verified"] != len(DEALS) or proof["independent_opening_selections"] != len(misses)
            or len(misses) != 12 or proof["independent_reduced_openings"] != 10):
        raise ValueError("the verified holdout does not match the two budgets and expected opening coverage")
    return source, misses, refs


def _scan(board, seed, output):
    legal = board.generate_legal_moves()
    full = _measure_successors(seed, board, legal, output)
    reduced = _measure_successors(seed, board, legal, output, budget=BRANCH_LIMIT, trace_suffix=f"_nodes_{BRANCH_LIMIT}")
    for low, high in zip(reduced["successors"], full["successors"], strict=True):
        if any(low[key] != high[key] for key in ("index", "move", "symmetry_class", "heuristic_rank")):
            raise ValueError("two budgets produced different legal coordinates or classes")
        if low["outcome"]["solved"]:
            _check_branch(high["outcome"], low["outcome"])
    return full, reduced


def _measure(source, case, output):
    seed = case["seed"]
    evidence = case["candidate_evidence"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats)
    _check_result(first, case["first_stage"])
    if (queue is None or (stats.peak_cards, stats.first_peak_expansion)
            != (evidence["first_stage_peak"], evidence["first_peak_expansion"])):
        raise ValueError("the replayed first-stage pause and foundation peak differ from the archive")
    probe = evidence["probe"]
    if probe is not None:
        measured = queue.resume(PROBE_LIMIT)
        _check_result(measured, {key: value for key, value in probe.items() if key not in ("peak", "peak_expansion")})
        if (stats.peak_cards, stats.first_peak_expansion) != (probe["peak"], probe["peak_expansion"]):
            raise ValueError("the resumed probe peak differs from the archive")
    direct = queue.resume(TOTAL_NODES)
    _check_result(direct, case["direct"])
    if direct != _run_at(board, TOTAL_NODES, INITIAL_DEPTH):
        raise ValueError("the replayed root queue differs from the independent root search")

    full, reduced = _scan(board, seed, output)
    index = _check_archived_branches(source, case, full["successors"], output, methods=("fusion_first",))["fusion_first"]
    selected = full["successors"][index - 1]
    shorter = reduced["successors"][index - 1]["outcome"]
    baseline, candidate = case["methods"][WINDOW], case["methods"][CANDIDATE]
    rerouted = baseline["route"] == "continuation" and candidate["route"] == "probe_opening"
    checked_reduced = candidate["route"] == "probe_opening"
    if checked_reduced:
        archived = evidence["outcome"]
        _check_branch(archived, shorter)
        if shorter["solved"]:
            _, data = read_file_reference(source, archived["trace"])
            if (output / shorter["trace"]["path"]).read_bytes() != data:
                raise ValueError("the reduced-budget branch has different winning trace bytes")

    return {"seed": seed, "full": full, "reduced": reduced, "rerouted_to_opening": rerouted,
            "archived_full_opening_matched": True, "archived_reduced_opening_matched": checked_reduced,
            "routes": {WINDOW: baseline, CANDIDATE: candidate},
            "fusion": {"index": index, "symmetry_class": selected["symmetry_class"], "full_solved": selected["outcome"]["solved"],
                       "reduced_solved": shorter["solved"]},
            "continuation_limit": _measure_path(source, case, output) if direct.solved else None,
            "fusion_first_limit": _measure_path(source, case, output, case["branches"][0], trace_suffix="_minimum")
            if selected["outcome"]["solved"] else None}


def _summary(rows):
    by_budget = {}
    changed = [row for row in rows if row["rerouted_to_opening"]]
    for name, limit in (("reduced", BRANCH_LIMIT), ("full", FALLBACK_NODES)):
        by_budget[str(limit)] = {"winning_openings": sum(len(row[name]["solving_indices"]) for row in rows),
                            "winning_classes": sum(row[name]["solving_symmetry_classes"] for row in rows),
                            "recoverable_seeds": [row["seed"] for row in rows if row[name]["solving_indices"]],
                            "rerouted_recoverable_seeds": [row["seed"] for row in changed if row[name]["solving_indices"]],
                            "rerouted_with_alternative_winner": [row["seed"] for row in changed if
                                set(row[name]["solving_indices"]) - {row["fusion"]["index"]}]}
    return {"legal_openings": sum(len(row["full"]["successors"]) for row in rows),
            "by_budget": by_budget, "rerouted_seeds": [row["seed"] for row in changed],
            "archived_full_openings_matched": sum(row["archived_full_opening_matched"] for row in rows),
            "archived_reduced_openings_matched": sum(row["archived_reduced_opening_matched"] for row in rows),
            "original_queue_winning_limits": {str(row["seed"]): row["continuation_limit"]["minimum_winning_limit"]
                                               for row in rows if row["continuation_limit"] is not None},
            "fixed_fusion_winning_limits": {str(row["seed"]): row["fusion_first_limit"]["minimum_winning_limit"]
                                            for row in rows if row["fusion_first_limit"] is not None}}


def _measure_cases(source, cases, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(source, case, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"checked {len(rows)}/{len(cases)} deals", file=sys.stderr, flush=True)
    return rows


def run(verification, output):
    source, cases, refs = _load_cases(verification, output / "successors.json")
    rows = _measure_cases(source, cases, output)
    return {"inputs": refs, "deals": [row["seed"] for row in rows], "summary": _summary(rows), "cases": rows,
            "settings": SCAN_SETTINGS}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_json(args.output_dir / "successors.json", run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening fusion probe analysis failed: {exc}", file=sys.stderr)
        return 1
    print(args.output_dir / "successors.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
