"""Evaluate the frozen late-foundation routing rule on two independent deal cohorts."""

import argparse
from itertools import combinations
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_first_stage_progress import DEALS as EARLIER_DEALS
from benchmarks.compare_continuation_branch_budgets import BASE_SETTINGS, TOTAL_NODES
from benchmarks.compare_foundation_routing_holdout import _record
from benchmarks.compare_foundation_routing_pooled import _rebase_traces, _same_references
from benchmarks.compare_foundation_routing_ranks import _linked_report
from benchmarks.compare_heuristic_stage_budgets import _isolation
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TAIL_EXPANSIONS,
    heuristic_successors, second_successor, tail_peak_improved,
)
from solver import FoundationStats, solve, solve_with_continuation


DEALS = list(range(4051, 4101))
REPLICATION_DEALS = list(range(4101, 4151))
ROUTED = "tail_progress_routed"
METHODS = ("direct", "heuristic_staged", ROUTED)


def _load_design(verification, target, *, deals, earlier_holdout=()):
    source, diagnostic, diagnostic_refs = _verified_report(verification, target)
    archived_path, archive, archive_refs = _linked_report(source, diagnostic["source"], target)
    latest_path, latest, _ = _linked_report(archived_path, archive["inputs"]["latest_50"], target)
    prior = [row["seed"] for row in archive["cases"] if not row["first_stage_solved"]]
    if (archive["deals"] != EARLIER_DEALS or len(prior) != 56
            or diagnostic["deals"] != prior or [row["seed"] for row in diagnostic["cases"]] != prior
            or diagnostic["settings"]["tail_expansions"] != TAIL_EXPANSIONS
            or any(diagnostic["settings"][key] != value for key, value in BASE_SETTINGS.items())):
        raise ValueError("the diagnostic and verified prior cohort do not match the frozen rule")
    limits, _ = read_file_reference(latest_path, latest["isolation"]["previous_node_limits"]["verification"])
    prior_deals = [*archive["deals"], *earlier_holdout]
    isolation = _isolation(limits, target, deals=deals, extra_previous_deals=prior_deals)
    return {"diagnostic": diagnostic_refs, "previous_comparison": archive_refs, **isolation}


def _measure(seed, output):
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats)
    peak, first_peak = stats.peak_cards, stats.first_peak_expansion
    after_peak = None if first_peak is None else first.expanded_nodes - first_peak
    improved = tail_peak_improved(peak, first_peak, first.expanded_nodes)
    direct = solve(board, TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    direct_record = _record(seed, "direct", "direct", direct, output, TOTAL_NODES)

    if first.solved:
        heuristic = _record(seed, "heuristic_staged", "first_stage", first, output, FIRST_STAGE_NODES)
        selected = heuristic
    else:
        if queue is None or after_peak is None:
            raise ValueError("the first-stage miss did not retain a queue and a measured peak")
        continued = queue.resume(TOTAL_NODES)
        if continued != direct:
            raise ValueError("the original queue and direct search produced different results")
        choice = second_successor(heuristic_successors(board))
        if choice is None:
            raise ValueError("the new deal lacks a second distinct heuristic successor")
        move, child = choice
        branch = solve(child, FALLBACK_NODES, INITIAL_DEPTH - 1, collapse_symmetries=True)
        heuristic = _record(seed, "heuristic_staged", "heuristic_branch", branch, output, FALLBACK_NODES,
                            opening=move, earlier_expanded=first.expanded_nodes)
        selected = {**direct_record, "route": "continuation"} if improved else heuristic

    return {"seed": seed, "first_stage_solved": first.solved, "first_stage_expanded_nodes": first.expanded_nodes,
            "peak_foundation_cards": peak, "first_peak_expansion": first_peak, "expansions_after_first_peak": after_peak,
            "tail_peak_improved": improved,
            "methods": {"direct": direct_record, "heuristic_staged": heuristic, ROUTED: selected}}


def _summarize(rows):
    methods = {name: {"solved_seeds": [row["seed"] for row in rows if row["methods"][name]["outcome"]["solved"]],
                      "expanded_nodes": sum(row["methods"][name]["total_expanded_nodes"] for row in rows)}
               for name in METHODS}
    paired = []
    for baseline, candidate in combinations(METHODS, 2):
        before, after = methods[baseline], methods[candidate]
        left, right = set(before["solved_seeds"]), set(after["solved_seeds"])
        paired.append({"baseline": baseline, "candidate": candidate, "baseline_only_seeds": sorted(left - right),
                       "candidate_only_seeds": sorted(right - left), "solved_delta": len(right) - len(left),
                       "expanded_nodes_delta": after["expanded_nodes"] - before["expanded_nodes"]})
    return {"deals": len(rows), "methods": methods, "paired": paired,
            "routing": {route: [row["seed"] for row in rows if row["methods"][ROUTED]["route"] == route]
                        for route in ("first_stage", "continuation", "heuristic_branch")}}


def _settings():
    return {**BASE_SETTINGS, "tail_expansions": TAIL_EXPANSIONS, "branch_rank": 2,
            "continue_on": "strict_new_foundation_peak_in_tail"}


def _first_holdout(verification, target, design):
    path, report, references = _verified_report(verification, target)
    source_keys = ("diagnostic", "previous_comparison")
    if (report["deals"] != DEALS or [row["seed"] for row in report["cases"]] != DEALS
            or report["settings"] != _settings() or report["summary"] != _summarize(report["cases"])
            or any(not _same_references(report["isolation"][key], design[key]) for key in source_keys)):
        raise ValueError("the first holdout does not match the two-cohort evaluation design")
    _rebase_traces(report["cases"], path, target, method_names=METHODS)
    return report, references


def run(verification, output, *, first_holdout_verification=None):
    target = output / "comparison.json"
    replicating = first_holdout_verification is not None
    deals = REPLICATION_DEALS if replicating else DEALS
    design = _load_design(verification, target, deals=deals, earlier_holdout=DEALS if replicating else ())
    if replicating:
        first, references = _first_holdout(first_holdout_verification, target, design)
        design["first_holdout"] = references
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_measure(seed, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    if not replicating:
        return {"deals": deals, "isolation": design, "cases": rows, "summary": _summarize(rows), "settings": _settings()}
    batches = [{"deals": DEALS, "summary": first["summary"]}, {"deals": deals, "summary": _summarize(rows)}]
    combined = first["cases"] + rows
    return {"deals": DEALS + deals, "isolation": design, "cases": combined, "summary": _summarize(combined),
            "settings": _settings(), "batches": batches}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--first-holdout-verification", type=Path,
                        help="Use the verified first cohort and evaluate the second set of 50 deals.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir,
                               first_holdout_verification=args.first_holdout_verification))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"tail progress routing comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
