"""Compare direct search and fixed-model branch rankings on new starting deals."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from artifact_integrity import manifest_file_reference
from benchmarks.compare_heuristic_branches import BRANCH_BUDGET, BRANCH_DEPTH
from benchmarks.policy_divergence_search import MAX_DEPTH, STAGED_TOTAL_BUDGET, _save_and_reproduce
from benchmarks.rank_divergent_successors import (
    SCORING, _checkpoint_specs, _fingerprint, _load_scorers, _model_scores, _paired, _pick_moves,
    _selection_outcome, _summarize,
)
from compare_policy import ARMS
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from learned_policy import _import_torch
from learned_policy_eval import _rerank_adjustment
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


def _search(seed, board, budget, depth, target, output_dir, prefix=(), *, priority=DEFAULT_SEARCH_PRIORITY):
    result = solve(board, max_nodes=budget, max_depth=depth, collapse_symmetries=True, search_priority=priority)
    outcome = {**asdict(result), "moves": list(map(move_to_dict, result.moves))}
    if result.solved:
        outcome["trace"] = _save_and_reproduce(outcome, prefix, seed, budget, target, output_dir, max_depth=depth, search_priority=priority)
    return outcome


def _measure_deal(seed, training_seeds, scorers, output_dir):
    board = FreeCellGame(seed=seed)
    storage = output_dir / "traces" / f"seed_{seed:06d}"
    direct = _search(seed, board, STAGED_TOTAL_BUDGET, MAX_DEPTH, storage / "direct.json", output_dir)
    return {"seed": seed, "direct": direct, **_measure_branches(seed, board, training_seeds, scorers, output_dir)}


def _measure_branches(seed, board, training_seeds, scorers, output_dir, *, budget=BRANCH_BUDGET, scoring=SCORING):
    legal = board.generate_legal_moves()
    children = {}
    classes = {}
    for index, move in enumerate(legal, 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError(f"seed {seed}: generated illegal successor")
        class_id = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        children[move] = {"index": index, "symmetry_class": class_id, "board": child}

    storage = output_dir / "traces" / f"seed_{seed:06d}"
    measured = {}

    def select(scores):
        chosen = _pick_moves(children, scores)
        for move in chosen:
            if move in measured:
                continue
            info = children[move]
            outcome = _search(seed, info["board"], budget, BRANCH_DEPTH,
                              storage / f"move_{info['index']:03d}.json", output_dir, prefix=(move,))
            measured[move] = {"index": info["index"], "move": move_to_dict(move),
                              "symmetry_class": info["symmetry_class"], "outcome": outcome}
        return _selection_outcome([{"index": measured[move]["index"], **measured[move]["outcome"]} for move in chosen])

    heuristic = select({move: _rerank_adjustment(board, move) for move in legal})
    comparisons = {}
    for training in training_seeds:
        scores = {arm: _model_scores(board, legal, scorers[training, arm]) for arm in ARMS}
        comparisons[training] = {mode: {arm: select(scores[arm][mode]) for arm in ARMS} for mode in scoring}
    return {"heuristic": heuristic, "choices_by_training_seed": comparisons,
            "legal_moves": len(legal), "successors": sorted(measured.values(), key=lambda row: row["index"])}


def _summarize_deals(cases, training_seeds):
    def direct(row):
        return row["direct"]

    def heuristic(row):
        return row["heuristic"]

    groups = {}
    for training in training_seeds:
        rows = [{**row, "choices": row["choices_by_training_seed"][training]} for row in cases]
        summary = _summarize(rows)
        for mode in SCORING:
            for arm in ARMS:
                summary["modes"][mode][f"direct_vs_{arm}"] = _paired(rows, direct, lambda row: row["choices"][mode][arm])
        groups[training] = summary
    return {
        "deals": len(cases),
        "direct": {"solved": sum(row["direct"]["solved"] for row in cases),
                   "expanded_nodes": sum(row["direct"]["expanded_nodes"] for row in cases)},
        "heuristic": {"solved": sum(row["heuristic"]["solved"] for row in cases),
                      "expanded_nodes": sum(row["heuristic"]["expanded_nodes"] for row in cases)},
        "direct_vs_heuristic": _paired(cases, direct, heuristic),
        "by_training_seed": groups,
    }


def run(archive_path, seeds, output_dir):
    payload = archive_path.read_bytes()
    archive = json.loads(payload)
    specs, prior_evaluations, _ = _checkpoint_specs(archive_path, archive, archive["groups"])
    current = set(seeds)
    archive_overlap = sorted(current.intersection(set().union(*prior_evaluations.values())))
    evaluations = {training: previous | current for training, previous in prior_evaluations.items()}
    torch = _import_torch()
    torch.set_num_threads(1)
    target = output_dir / "comparison.json"
    scorers, checkpoints = _load_scorers(specs, evaluations, target)
    output_dir.mkdir(parents=True, exist_ok=False)
    training_seeds = sorted(checkpoints)
    cases = [_measure_deal(seed, training_seeds, scorers, output_dir) for seed in seeds]
    return {
        "source_archive": {"path": manifest_file_reference(archive_path, target), **_fingerprint(payload)},
        "settings": {"direct_nodes": STAGED_TOTAL_BUDGET, "direct_depth": MAX_DEPTH, "nodes_per_branch": BRANCH_BUDGET,
                     "branch_depth": BRANCH_DEPTH, "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
                     "device": "cpu", "pytorch_version": str(torch.__version__), "pytorch_threads": torch.get_num_threads()},
        "checkpoints": checkpoints, "deals": seeds, "previous_archive_overlap": archive_overlap, "cases": cases,
        "summary": _summarize_deals(cases, training_seeds),
        "direct_failures": _summarize_deals([row for row in cases if not row["direct"]["solved"]], training_seeds),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Archived divergence summary identifying the checkpoints")
    parser.add_argument("--seed-start", required=True, type=int, help="First deal seed")
    parser.add_argument("--seed-count", required=True, type=int, help="Number of consecutive deals")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the comparison and traces")
    args = parser.parse_args(argv)
    if args.seed_count < 1:
        parser.error("--seed-count must be positive")
    target = args.output_dir / "comparison.json"
    try:
        seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
        write_json(target, run(args.archive, seeds, args.output_dir))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"initial branch comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
