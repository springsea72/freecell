"""Search every legal successor of archived positions that direct search failed to solve."""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from artifact_integrity import manifest_file_reference
from benchmarks.compare_heuristic_branches import BRANCH_BUDGET, BRANCH_DEPTH, _summarize as summarize_branches
from benchmarks.policy_divergence_search import (
    STAGED_TOTAL_BUDGET, _decision_pair, _fixed_total_baseline, _load_group_cases, _save_and_reproduce,
)
from compare_policy import ARMS
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import symmetric_state_key
from learned_policy_eval import _ranked_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_from_dict, move_to_dict


def _read_reference(container, reference):
    path = container.parent / reference["path"]
    payload = path.read_bytes()
    if len(payload) != reference["size_bytes"] or sha256(payload).hexdigest() != reference["sha256"]:
        raise ValueError(f"archive fingerprint does not match: {path}")
    return path, payload


def _load_failures(path):
    payload = path.read_bytes()
    report = json.loads(payload)
    expected = {
        "total_nodes": STAGED_TOTAL_BUDGET, "nodes_per_branch": BRANCH_BUDGET, "branch_depth": BRANCH_DEPTH,
        "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True, "branch_selection": "heuristic",
    }
    if report["settings"] != expected:
        raise ValueError("incompatible heuristic branch experiment settings")
    summary_path, summary_payload = _read_reference(path, report["source_summary"])
    archive = json.loads(summary_payload)
    failures = {}
    all_rows = []
    seen_cases = set()
    seen_groups = set()
    for group in report["groups"]:
        selection = group["selection"]
        key = selection["training_seed"], selection["first_deal"]
        if key in seen_groups:
            raise ValueError(f"duplicate group in heuristic branch report: {key}")
        seen_groups.add(key)
        _, fixed_payload = _read_reference(path, group["baseline_report"])
        fixed = json.loads(fixed_payload)
        cases, _, expected_selection = _load_group_cases(summary_path, archive, key)
        if selection != expected_selection or fixed["selection"] != selection:
            raise ValueError(f"heuristic branch report does not match archived group: {key}")
        baseline = _fixed_total_baseline(fixed, summary_payload, cases)
        model_splits = {row["seed"]: row["outcomes"][str(STAGED_TOTAL_BUDGET)]["split"] for row in fixed["cases"]}
        rows = {(row["training_seed"], row["seed"]): row for row in group["cases"]}
        if len(rows) != len(group["cases"]) or rows.keys() != cases.keys() or seen_cases & rows.keys():
            raise ValueError(f"heuristic branch report has missing or repeated cases: {key}")
        seen_cases.update(rows)
        for case_key, row in rows.items():
            archived = cases[case_key]
            prefix = archived["original"]["control"]["moves"][:archived["common_prefix_steps"]]
            if (row["common_prefix"] != prefix or row["model_choices"] != archived["choices"]
                    or any(row[method] != result for method, result in baseline[case_key].items())):
                raise ValueError(f"heuristic branch report disagrees with the archive for {case_key}")
            if not baseline[case_key]["direct"]["solved"]:
                failures[case_key] = archived, row, model_splits[case_key[1]]
        all_rows.extend(group["cases"])
    if summarize_branches(all_rows) != report["summary"]:
        raise ValueError("heuristic branch summary does not match its cases")
    return failures, {"size_bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def _check_branch(recorded, measured):
    original = {key: value for key, value in recorded.items() if key not in ("observed", "trace")}
    actual = {key: value for key, value in measured.items() if key != "trace"}
    if actual != original:
        raise ValueError("legal successor search did not reproduce the archived branch")


def _measure_successors(case, training_seed, previous, model_split, output_dir):
    pair, board, _, _ = _decision_pair(case)
    ranks = {move: rank for rank, move in enumerate(_ranked_moves(board, None, None, "heuristic"), 1)}
    model = {move_from_dict(previous["model_choices"][arm]): arm for arm in ARMS}
    heuristic = {move_from_dict(move): label for label, move in previous["heuristic_choices"].items()}
    classes = {}
    by_class = defaultdict(set)
    successors = []
    for index, move in enumerate(board.generate_legal_moves(), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError(f"seed {pair.seed}: illegal generated move at successor {index}")
        # Coordinates can change search tie-breaking, so only group the reported outcomes.
        class_id = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        result = solve(child, max_nodes=BRANCH_BUDGET, max_depth=BRANCH_DEPTH, collapse_symmetries=True)
        outcome = {**asdict(result), "moves": list(map(move_to_dict, result.moves))}
        model_arm, heuristic_branch = model.get(move), heuristic.get(move)
        if model_arm is not None:
            _check_branch(model_split["branches"][model_arm], outcome)
        if heuristic_branch is not None:
            _check_branch(previous["heuristic"]["branches"][heuristic_branch], outcome)
        if result.solved:
            target = output_dir / "traces" / f"train_{training_seed}" / f"seed_{pair.seed:06d}" / f"move_{index:03d}.json"
            outcome["trace"] = _save_and_reproduce(
                outcome, (*pair.prefix, move), pair.seed, BRANCH_BUDGET, target, output_dir, max_depth=BRANCH_DEPTH,
            )
        by_class[class_id].add(result.solved)
        successors.append({
            "move": move_to_dict(move), "symmetry_class": class_id, "heuristic_rank": ranks[move],
            "model_arm": model_arm, "heuristic_branch": heuristic_branch, "outcome": outcome,
        })
    solved = [row for row in successors if row["outcome"]["solved"]]
    model_solved = [row["model_arm"] for row in solved if row["model_arm"] is not None]
    heuristic_solved = [row["heuristic_branch"] for row in solved if row["heuristic_branch"] is not None]
    if (sum(row["model_arm"] is not None for row in successors) != len(model)
            or sum(row["heuristic_branch"] is not None for row in successors) != len(heuristic)
            or bool(model_solved) != previous["split"]["solved"]
            or bool(heuristic_solved) != previous["heuristic"]["solved"]):
        raise ValueError(f"seed {pair.seed}: archived branch choices or outcome do not match legal successors")
    return {
        "training_seed": training_seed, "seed": pair.seed, "common_prefix": previous["common_prefix"],
        "search_start_step": len(pair.prefix) + 1, "successors": successors,
        "solving_successors": len(solved), "symmetry_classes": len(classes),
        "solving_symmetry_classes": sum(True in outcomes for outcomes in by_class.values()),
        "mixed_symmetry_classes": sum(len(outcomes) == 2 for outcomes in by_class.values()),
        "model_solved": model_solved, "heuristic_solved": heuristic_solved,
    }


def _summarize(rows):
    model_only = []
    for row in rows:
        if row["model_solved"] and not row["heuristic_solved"]:
            model_only.append({"training_seed": row["training_seed"], "seed": row["seed"], "branches": [
                branch for branch in row["successors"] if branch["model_arm"] in row["model_solved"]
            ]})
    return {
        "positions": len(rows), "legal_successors": sum(len(row["successors"]) for row in rows),
        "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
        "solving_successors": sum(row["solving_successors"] for row in rows),
        "solving_symmetry_classes": sum(row["solving_symmetry_classes"] for row in rows),
        "mixed_symmetry_classes": sum(row["mixed_symmetry_classes"] for row in rows),
        "positions_with_a_win": sum(row["solving_successors"] > 0 for row in rows),
        "model_solved_positions": sum(bool(row["model_solved"]) for row in rows),
        "heuristic_solved_positions": sum(bool(row["heuristic_solved"]) for row in rows),
        "model_only": model_only,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True, help="Report from compare_heuristic_branches")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for successor outcomes and traces")
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        failures, fingerprint = _load_failures(args.comparison)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        rows = [_measure_successors(case, key[0], previous, split, args.output_dir)
                for key, (case, previous, split) in sorted(failures.items())]
        write_json(target, {
            "source_comparison": {"path": manifest_file_reference(args.comparison, target), **fingerprint},
            "settings": {"nodes_per_successor": BRANCH_BUDGET, "successor_depth": BRANCH_DEPTH,
                         "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY},
            "cases": rows, "summary": _summarize(rows),
        })
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"all-successor search failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
