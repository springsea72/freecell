"""Compare continuations, alternate ordering, and archived opening choices."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from benchmarks.policy_divergence_search import _save_and_reproduce
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, solve, solve_with_continuation
from trace_io import move_from_dict, move_to_dict


TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
BRANCHES = ("heuristic", "original_no_value", "original_value")
METHODS = ("continuation", "buried_first", *BRANCHES)


def _load_batch(verification, start, methods, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, source_data = _read_reference(verification, proof["report"])
    report = json.loads(source_data)
    seeds = list(range(start, start + 50))
    settings = {"direct_nodes": TOTAL_NODES, "first_stage_nodes": FIRST_STAGE_NODES, "nodes_per_fallback": FALLBACK_NODES,
                "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
                "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True, "model_scoring": "combined"}
    if (report["deals"] != seeds or [row["seed"] for row in report["cases"]] != seeds or proof["deals"] != len(seeds)
            or not proof["byte_identical_reproduction"] or any(report["settings"].get(key) != value for key, value in settings.items())):
        raise ValueError("archived report does not match the verified 50-deal design")
    if start == 3751:
        if report["settings"]["fallback_rank"] != 2:
            raise ValueError("first archive does not use rank two")
    elif any(report["settings"]["selectors"][method]["rank"] != 2 for method in methods):
        raise ValueError("second archive does not use rank two for the selected methods")
    failures = [(source, row, methods) for row in report["cases"] if not row["first_stage"]["solved"]]
    if len(seeds) - len(failures) != report["summary"]["first_stage_solved"]:
        raise ValueError("first-stage failures do not match the archived summary")
    checkpoints = {name: report["checkpoints"][name]["sha256"] for name in BRANCHES[1:]}
    return failures, checkpoints, {"report": _reference(source, source_data, target),
                                   "verification": _reference(verification, proof_data, target)}


def _observed(board, budget, depth=INITIAL_DEPTH, priority=DEFAULT_SEARCH_PRIORITY):
    positions = []

    def record(_node, key, _depth, _moves):
        positions.append(key)

    result = solve(board, budget, depth, observer={"on_expand": record}, collapse_symmetries=True, search_priority=priority)
    if len(positions) != result.expanded_nodes:
        raise ValueError("observed expansions differ from the solver count")
    return result, positions


def _result(result, storage, output, seed, budget, depth=INITIAL_DEPTH, *, priority=DEFAULT_SEARCH_PRIORITY, prefix=()):
    outcome = {**asdict(result), "moves": [move_to_dict(move) for move in result.moves]}
    if result.solved:
        outcome["trace"] = _save_and_reproduce(outcome, prefix, seed, budget, storage, output, max_depth=depth, search_priority=priority)
    return outcome


def _exact_trace(source, archived, output_dir, measured):
    if measured["solved"]:
        _, data = _read_reference(source, archived["trace"])
        if (output_dir / measured["trace"]["path"]).read_bytes() != data:
            raise ValueError("reproduced trace differs from the archived trace")


def _measure_case(source, case, source_methods, output_dir):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    storage = output_dir / "traces" / f"seed_{seed:06d}"
    first, continuation = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    _check_result(first, case["first_stage"])
    if continuation is None:
        raise ValueError("first-stage limit did not preserve a continuation")
    resumed = continuation.resume(TOTAL_NODES)
    _check_result(resumed, case["direct"])

    first_observed, first_positions = _observed(board, FIRST_STAGE_NODES)
    full_observed, full_positions = _observed(board, TOTAL_NODES)
    if first_observed != first or full_observed != resumed or full_positions[:len(first_positions)] != first_positions:
        raise ValueError("first-stage observations are not a prefix of the exact full search")
    exact = set(first_positions)
    symmetric = {symmetric_state_key(key) for key in first_positions}

    def measure(outcome, positions):
        return {"outcome": outcome, "extra_expanded_nodes": len(positions),
                "repeated_exact_expansions": sum(key in exact for key in positions),
                "repeated_symmetric_expansions": sum(symmetric_state_key(key) in symmetric for key in positions)}

    resumed_outcome = _result(resumed, storage / "continuation.json", output_dir, seed, TOTAL_NODES)
    _exact_trace(source, case["direct"], output_dir, resumed_outcome)
    outcomes = {"continuation": measure(resumed_outcome, full_positions[len(first_positions):])}

    alternate, positions = _observed(board, FALLBACK_NODES, priority=BURIED_FIRST_SEARCH_PRIORITY)
    direct_alternate = solve(board, FALLBACK_NODES, INITIAL_DEPTH, collapse_symmetries=True, search_priority=BURIED_FIRST_SEARCH_PRIORITY)
    if alternate != direct_alternate:
        raise ValueError("observer changed the alternate-order search result")
    outcome = _result(alternate, storage / "buried_first.json", output_dir, seed, FALLBACK_NODES, priority=BURIED_FIRST_SEARCH_PRIORITY)
    outcomes["buried_first"] = measure(outcome, positions)

    archived = {branch["index"]: branch for branch in case["branches"]}
    branches = {}
    for method, source_method in zip(BRANCHES, source_methods, strict=True):
        index = case["methods"][source_method]["fallback_index"]
        if index not in branches:
            reference = archived[index]
            move = move_from_dict(reference["move"])
            child = board.clone()
            if not child.apply_move(move):
                raise ValueError("archived fallback move is illegal")
            result, after = _observed(child, FALLBACK_NODES, INITIAL_DEPTH - 1)
            _check_result(result, reference["outcome"])
            outcome = _result(result, storage / f"move_{index:03d}.json", output_dir, seed, FALLBACK_NODES, INITIAL_DEPTH - 1, prefix=(move,))
            _exact_trace(source, reference["outcome"], output_dir, outcome)
            branches[index] = {"index": index, "move": reference["move"], **measure(outcome, after)}
        outcomes[method] = {"branch_index": index, **{k: v for k, v in branches[index].items() if k not in ("index", "move")}}
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "methods": outcomes}


def _summarize(rows):
    metrics = {}
    totals = ("extra_expanded_nodes", "repeated_exact_expansions", "repeated_symmetric_expansions")
    for method in METHODS:
        wins = [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]]
        metrics[method] = {"solved_seeds": wins, **{key: sum(row["methods"][method][key] for row in rows) for key in totals}}
    baseline = set(metrics["continuation"]["solved_seeds"])
    for data in metrics.values():
        wins = set(data["solved_seeds"])
        data["continuation_only_seeds"] = sorted(baseline - wins)
        data["additional_to_continuation_seeds"] = sorted(wins - baseline)
    return {"first_stage_failures": len(rows), "first_stage_expanded_nodes": sum(row["first_stage_expanded_nodes"] for row in rows),
            "methods": metrics}


def run(holdout, rank, output_dir):
    target = output_dir / "comparison.json"
    old, old_models, old_ref = _load_batch(holdout, 3751, BRANCHES, target)
    new, new_models, new_ref = _load_batch(rank, 3801, ("heuristic", "no_value_rank_2", "value_rank_2"), target)
    if old_models != new_models:
        raise ValueError("archives used different frozen checkpoints")
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case, names in (*old, *new):
        try:
            rows.append(_measure_case(source, case, names, output_dir))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    return {"sources": [old_ref, new_ref], "checkpoint_sha256": old_models,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "additional_nodes": FALLBACK_NODES,
                         "depth": INITIAL_DEPTH, "branch_depth": INITIAL_DEPTH - 1, "collapse_symmetries": True,
                         "repeat_scope": "expansion_events_matching_first_stage", "continuation_observation": "full_search_tail"},
            "summary": _summarize(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-verification", type=Path, required=True)
    parser.add_argument("--rank-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.holdout_verification, args.rank_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"initial fallback budget comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
