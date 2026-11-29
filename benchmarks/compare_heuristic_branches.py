"""Compare heuristic branch selection with policy-selected branches under the same search budget."""

import argparse
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
from pathlib import Path

from artifact_integrity import manifest_file_reference
from benchmarks.policy_divergence_search import (
    MAX_DEPTH, STAGED_TOTAL_BUDGET, _decision_pair, _fixed_total_baseline, _load_group_cases,
    _save_and_reproduce, _split_outcome,
)
from benchmarks.summarize_divergence_search import _tally
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import symmetric_state_key
from learned_policy_eval import _ranked_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


BRANCH_BUDGET = STAGED_TOTAL_BUDGET // 2
BRANCH_DEPTH = MAX_DEPTH - 1


def _distinct_heuristic_successors(board):
    return _distinct_successors(board, _ranked_moves(board, None, None, "heuristic"))


def _distinct_successors(board, ranked):
    seen = set()
    for move in ranked:
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError("ranking returned an illegal move")
        key = symmetric_state_key(child.state_key())
        if key not in seen:
            seen.add(key)
            yield move, child


def _measure_case(case, training_seed, baseline, output_dir):
    pair, board, symmetric, _ = _decision_pair(case)
    branches = {}
    moves = {}
    for rank, (move, child) in enumerate(islice(_distinct_heuristic_successors(board), 2), 1):
        name = f"rank_{rank}"
        result = solve(child, max_nodes=BRANCH_BUDGET, max_depth=BRANCH_DEPTH, collapse_symmetries=True)
        outcome = {**asdict(result), "moves": list(map(move_to_dict, result.moves))}
        if result.solved:
            target = output_dir / "traces" / f"train_{training_seed}" / f"seed_{pair.seed:06d}" / f"{name}.json"
            outcome["trace"] = _save_and_reproduce(
                outcome, (*pair.prefix, move), pair.seed, BRANCH_BUDGET, target, output_dir, max_depth=BRANCH_DEPTH,
            )
        branches[name] = outcome
        moves[name] = move_to_dict(move)
    return {
        "training_seed": training_seed, "seed": pair.seed, "search_start_step": len(pair.prefix) + 1,
        "common_prefix": list(map(move_to_dict, pair.prefix)), "model_choices": case["choices"],
        "model_branches_symmetric": symmetric, "heuristic_choices": moves, **baseline,
        "heuristic": _split_outcome(branches, BRANCH_BUDGET),
    }


def _summarize(rows):
    methods = _tally(rows, methods=("direct", "split", "heuristic"))
    failures = [row for row in rows if not row["direct"]["solved"]]

    def cases(where):
        return [[row["training_seed"], row["seed"]] for row in failures if where(row)]

    return {
        "cases": len(rows), "methods": methods,
        "heuristic_vs_policy_split": {
            "both": sum(row["heuristic"]["solved"] and row["split"]["solved"] for row in rows),
            "heuristic_only": sum(row["heuristic"]["solved"] and not row["split"]["solved"] for row in rows),
            "policy_only": sum(row["split"]["solved"] and not row["heuristic"]["solved"] for row in rows),
            "neither": sum(not row["split"]["solved"] and not row["heuristic"]["solved"] for row in rows),
        },
        "one_heuristic_branch_cases": sum(len(row["heuristic_choices"]) == 1 for row in rows),
        "direct_failures": {
            "cases": len(failures),
            "both_split_methods": cases(lambda row: row["heuristic"]["solved"] and row["split"]["solved"]),
            "heuristic_only": cases(lambda row: row["heuristic"]["solved"] and not row["split"]["solved"]),
            "policy_only": cases(lambda row: row["split"]["solved"] and not row["heuristic"]["solved"]),
        },
    }


def _load_groups(summary_path, fixed_reports, target):
    summary_payload = summary_path.read_bytes()
    summary = json.loads(summary_payload)
    groups = {}
    for path in fixed_reports:
        payload = path.read_bytes()
        report = json.loads(payload)
        selection = report["selection"]
        key = selection["training_seed"], selection["first_deal"]
        if key in groups:
            raise ValueError(f"duplicate training seed and first deal: {key}")
        cases, sources, expected = _load_group_cases(summary_path, summary, key)
        if selection != expected or [(path.parent / ref).resolve() for ref in report["sources"]] != [
            source.resolve() for source in sources
        ]:
            raise ValueError(f"fixed-total report does not identify the archived selection: {path}")
        baseline = _fixed_total_baseline(report, summary_payload, cases)
        groups[key] = selection, cases, baseline, {
            "path": manifest_file_reference(path, target), "size_bytes": len(payload), "sha256": sha256(payload).hexdigest(),
        }
    return groups, {
        "path": manifest_file_reference(summary_path, target), "size_bytes": len(summary_payload),
        "sha256": sha256(summary_payload).hexdigest(),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Cross-checkpoint divergence summary")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the comparison and traces")
    parser.add_argument("fixed_reports", type=Path, nargs="+", help="Group reports from --compare-total-budgets")
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        inputs, source = _load_groups(args.summary, args.fixed_reports, target)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        groups = []
        rows = []
        for key in sorted(inputs):
            selection, cases, baseline, report = inputs[key]
            results = [_measure_case(cases[k], k[0], baseline[k], args.output_dir) for k in sorted(cases)]
            groups.append({"selection": selection, "baseline_report": report, "cases": results, "summary": _summarize(results)})
            rows.extend(results)
        distinct_model_pairs = [row for row in rows if not row["model_branches_symmetric"]]
        write_json(target, {
            "source_summary": source,
            "settings": {"total_nodes": STAGED_TOTAL_BUDGET, "nodes_per_branch": BRANCH_BUDGET,
                         "branch_depth": BRANCH_DEPTH, "search_priority": DEFAULT_SEARCH_PRIORITY,
                         "collapse_symmetries": True, "branch_selection": "heuristic"},
            "groups": groups, "summary": _summarize(rows),
            "summary_with_distinct_policy_branches": _summarize(distinct_model_pairs),
        })
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"heuristic branch comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
