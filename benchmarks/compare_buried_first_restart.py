"""Compare an equal-budget change of search priority on 200 archived deals."""

import argparse
from itertools import combinations
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks.compare_continuation_branch_budgets import BASE_SETTINGS
from benchmarks.compare_foundation_routing_pooled import _same_references
from benchmarks.compare_foundation_routing_ranks import _linked_report
from benchmarks.compare_heuristic_stage_budgets import STANDARD
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import BURIED_FIRST_SEARCH_PRIORITY, solve


RESTART = "buried_first_restart"
METHODS = ("direct", "heuristic_staged", RESTART)
COHORTS = tuple(list(range(start, start + 50)) for start in (3851, 3901, 3951, 4001))


def _archived_arm(arm, source, target):
    outcome = dict(arm["outcome"])
    if outcome["solved"] != ("trace" in outcome):
        raise ValueError("archive trace presence differs from its search outcome")
    if outcome["solved"]:
        reference = outcome["trace"]
        path, _ = read_file_reference(source, reference)
        outcome["trace"] = {**reference, "path": manifest_file_reference(path, target)}
    return {key: arm[key] for key in ("route", "opening_move", "total_expanded_nodes")} | {"outcome": outcome}


def _load_cases(previous_verification, latest_verification, target):
    previous_path, previous, previous_ref = _verified_report(previous_verification, target)
    latest_path, latest, latest_ref = _verified_report(latest_verification, target)
    limits_path, limits, _ = _linked_report(latest_path, latest["isolation"]["previous_node_limits"], target)
    _, _, linked_ref = _linked_report(limits_path, limits["source"], target)
    expected_previous = COHORTS[0] + COHORTS[1] + COHORTS[2]
    latest_settings = latest["settings"]
    if (not _same_references(linked_ref, previous_ref)
            or previous["deals"] != expected_previous or latest["deals"] != COHORTS[3]
            or [row["seed"] for row in previous["cases"]] != expected_previous
            or [row["seed"] for row in latest["cases"]] != COHORTS[3]
            or any(previous["settings"][key] != value for key, value in BASE_SETTINGS.items())
            or any(latest_settings[key] != BASE_SETTINGS[key] for key in ("total_nodes", "collapse_symmetries", "search_priority"))
            or latest_settings["depth"] != INITIAL_DEPTH or latest_settings["branch_depth"] != INITIAL_DEPTH - 1
            or latest_settings["branch_rank"] != 2 or previous["settings"]["branch_rank"] != 2
            or latest_settings["splits"][STANDARD] != {"first_stage_nodes": FIRST_STAGE_NODES, "branch_nodes": FALLBACK_NODES}):
        raise ValueError("the comparison sources do not share the verified cohort and search settings")

    cases = []
    for source, rows, standard in ((previous_path, previous["cases"], "heuristic_staged"),
                                  (latest_path, latest["cases"], STANDARD)):
        for row in rows:
            heuristic = row["methods"][standard]
            first = heuristic.get("first_stage")
            solved = row["first_stage_solved"] if first is None else first["solved"]
            expanded = row["first_stage_expanded_nodes"] if first is None else first["expanded_nodes"]
            if (heuristic["route"] == "first_stage") != solved:
                raise ValueError("archived first-stage outcome differs from its search route")
            cases.append(({"seed": row["seed"], "first_stage_solved": solved, "first_stage_expanded_nodes": expanded,
                           "methods": {"direct": _archived_arm(row["methods"]["direct"], source, target),
                                       "heuristic_staged": _archived_arm(heuristic, source, target)}}, first))
    if sum(not row["first_stage_solved"] for row, _ in cases) != 56:
        raise ValueError("expected 56 first-stage misses in the verified cohort")
    return cases, {"previous_150": previous_ref, "latest_50": latest_ref}


def _restart(row, archived_first, output):
    if row["first_stage_solved"]:
        return row["methods"]["heuristic_staged"]
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    if first.solved or first.expanded_nodes != row["first_stage_expanded_nodes"]:
        raise ValueError("the default first-stage result changed")
    if archived_first is not None:
        _check_result(first, archived_first)
    alternate = solve(board, FALLBACK_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                      search_priority=BURIED_FIRST_SEARCH_PRIORITY)
    storage = output / "traces" / f"seed_{seed:06d}" / f"{RESTART}.json"
    outcome = _result(alternate, storage, output, seed, FALLBACK_NODES, priority=BURIED_FIRST_SEARCH_PRIORITY)
    return {"route": "restart", "opening_move": None, "total_expanded_nodes": first.expanded_nodes + alternate.expanded_nodes,
            "outcome": outcome}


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
    misses = [row for row in rows if not row["first_stage_solved"]]
    return {"deals": len(rows), "first_stage_solved": len(rows) - len(misses), "restart_attempts": len(misses),
            "restart_winning_seeds": [row["seed"] for row in misses if row["methods"][RESTART]["outcome"]["solved"]],
            "restart_only_seeds": [row["seed"] for row in misses if row["methods"][RESTART]["outcome"]["solved"]
                                   and not any(row["methods"][name]["outcome"]["solved"] for name in METHODS[:-1])],
            "methods": methods, "paired": paired}


def run(previous_verification, latest_verification, output):
    cases, inputs = _load_cases(previous_verification, latest_verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row, archived_first in cases:
        try:
            row["methods"][RESTART] = _restart(row, archived_first, output)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        rows.append(row)
    return {"deals": [row["seed"] for row in rows], "inputs": inputs, "cases": rows, "summary": _summarize(rows),
            "settings": {**BASE_SETTINGS, "restart_priority": BURIED_FIRST_SEARCH_PRIORITY, "restart_depth": INITIAL_DEPTH},
            "batches": [{"deals": cohort, "summary": _summarize(rows[index:index + len(cohort)])}
                        for index, cohort in zip(range(0, len(rows), 50), COHORTS, strict=True)]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-verification", type=Path, required=True)
    parser.add_argument("--latest-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.previous_verification, args.latest_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"priority restart comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
