import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from random import Random
import sys

from autoplay import verify_solution
from benchmark import run_benchmark, trace_filename
from game_model import FreeCellGame, Move, symmetric_state_key
from solver import solve
from trace_io import load_trace, move_to_dict, moves_from_trace


@dataclass(frozen=True)
class DecisionPair:
    seed: int
    prefix: tuple[Move, ...]
    trace_move: Move
    alternative: Move
    home_cards_after_move: int | None


def _home_count(game):
    return sum(len(pile) for pile in game.home_cells.values())


def _eligible_pairs(seed, path, rng):
    game = FreeCellGame(seed=seed)
    parents_seen = set()
    candidates = []
    for step, move in enumerate(path):
        trace_child = game.clone()
        if not trace_child.apply_move(move):
            raise ValueError(f"illegal trace move for seed {seed} at step {step}")
        parent_key = symmetric_state_key(game.state_key())
        if parent_key not in parents_seen:
            home_count = _home_count(trace_child)
            children_seen = {symmetric_state_key(trace_child.state_key())}
            alternatives = []
            for alternate in game.generate_legal_moves():
                if alternate == move:
                    continue
                child = game.clone()
                if not child.apply_move(alternate):
                    raise ValueError(f"illegal generated move for seed {seed} at step {step}")
                identity = symmetric_state_key(child.state_key())
                if _home_count(child) == home_count and identity not in children_seen:
                    children_seen.add(identity)
                    alternatives.append(alternate)
            if alternatives:
                candidates.append(DecisionPair(seed, tuple(path[:step]), move, rng.choice(alternatives), home_count))
                parents_seen.add(parent_key)
        game = trace_child
    rng.shuffle(candidates)
    return candidates


def _sample_pairs(eligible, max_pairs):
    rounds = max(map(len, eligible.values()), default=0)
    round_robin = (
        candidates[index]
        for index in range(rounds)
        for candidates in eligible.values()
        if index < len(candidates)
    )
    return list(islice(round_robin, max_pairs))


def _probe_pair(pair, budgets, max_depth):
    start = FreeCellGame(seed=pair.seed)
    parent = start.clone()
    for move in pair.prefix:
        if not parent.apply_move(move):
            raise ValueError(f"illegal prefix for seed {pair.seed} at step {len(pair.prefix)}")

    children = {}
    for name, move in (("trace_move", pair.trace_move), ("alternative", pair.alternative)):
        child = parent.clone()
        if not child.apply_move(move) or (
            pair.home_cards_after_move is not None and _home_count(child) != pair.home_cards_after_move
        ):
            raise ValueError(f"invalid {name} for seed {pair.seed} at step {len(pair.prefix)}")
        children[name] = (child, move)

    outcomes = {}
    for budget in budgets:
        branch_results = {}
        for name, (child, move) in children.items():
            result = solve(child, max_nodes=budget, max_depth=max_depth, collapse_symmetries=True)
            if result.solved and not verify_solution(start, (*pair.prefix, move, *result.moves)):
                raise ValueError(f"invalid {name} solution for seed {pair.seed} at step {len(pair.prefix)}")
            branch_results[name] = {
                **asdict(result),
                "moves": [move_to_dict(move) for move in result.moves],
                "observed": "solved" if result.solved else "unknown",
            }
        outcomes[str(budget)] = branch_results

    return {
        "seed": pair.seed,
        "step_index": len(pair.prefix),
        "prefix": [move_to_dict(move) for move in pair.prefix],
        "home_cards_after_move": pair.home_cards_after_move,
        "trace_move": move_to_dict(pair.trace_move),
        "alternative": move_to_dict(pair.alternative),
        "outcomes": outcomes,
    }


def _solver_source(seeds, output_dir, source_max_nodes, max_depth, rng):
    source_dir = output_dir / "source_traces"
    source_settings = {"max_nodes": source_max_nodes, "max_depth": max_depth, "collapse_symmetries": True}
    source_records = run_benchmark(seeds, save_solved_traces=source_dir, **source_settings)
    eligible, trace_hashes = {}, {}
    for record in source_records:
        if record.solved:
            trace_path = source_dir / trace_filename(record.seed)
            trace_hashes[record.seed] = sha256(trace_path.read_bytes()).hexdigest()
            path = moves_from_trace(load_trace(trace_path))
            candidates = _eligible_pairs(record.seed, path, rng)
            if candidates:
                eligible[record.seed] = candidates
    return eligible, {
        "source_type": "solver",
        "source_budget": source_settings,
        "source_solved": len(trace_hashes),
        "source_trace_sha256": trace_hashes,
        "source_records": [asdict(record) for record in source_records],
    }


def _policy_source(seeds, model_path, max_steps, rng):
    from learned_policy import load_model
    from learned_policy_eval import _play_game_with_moves

    checksum = sha256(Path(model_path).read_bytes()).hexdigest()
    model = load_model(model_path, device="cpu")
    settings = {
        "max_steps": max_steps, "max_backtracks": 0, "scoring": "combined",
        "collapse_symmetries": False, "device": "cpu",
    }
    records, eligible = [], {}
    for seed in seeds:
        result, moves = _play_game_with_moves(seed, model, **settings)
        records.append({**asdict(result), "moves": [move_to_dict(move) for move in moves]})
        if not result.won:
            candidates = _eligible_pairs(seed, moves, rng)
            if candidates:
                eligible[seed] = sorted(candidates, key=lambda pair: len(pair.prefix), reverse=True)
    return eligible, {
        "source_type": "policy",
        "source_play": settings,
        "source_model": str(model_path),
        "source_model_sha256": checksum,
        "source_won": sum(record["won"] for record in records),
        "source_records": records,
    }


def compare_successors(
    seeds, output_dir, source_max_nodes, probe_max_nodes, max_depth, max_pairs, selection_seed, *,
    model_path=None, max_steps=500,
):
    seeds = list(seeds)
    probe_max_nodes = tuple(probe_max_nodes)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rng = Random(selection_seed)
    if model_path is None:
        eligible, source = _solver_source(seeds, output_dir, source_max_nodes, max_depth, rng)
    else:
        eligible, source = _policy_source(seeds, model_path, max_steps, rng)

    pairs = [
        _probe_pair(pair, probe_max_nodes, max_depth)
        for pair in _sample_pairs(eligible, max_pairs)
    ]
    budgets = {}
    for budget in probe_max_nodes:
        outcomes = [pair["outcomes"][str(budget)] for pair in pairs]
        budgets[str(budget)] = {
            "coverage": dict(Counter(
                (row["trace_move"]["observed"] + "_" + row["alternative"]["observed"]) for row in outcomes
            )),
            "reasons": {
                key: dict(Counter(row[key]["reason"] for row in outcomes))
                for key in ("trace_move", "alternative")
            },
        }
    report = {
        "version": 1,
        "source_seeds": seeds,
        **source,
        "probe_max_depth": max_depth,
        "probe_collapse_symmetries": True,
        "selection_seed": selection_seed,
        "max_pairs": max_pairs,
        "eligible_by_deal": {seed: len(candidates) for seed, candidates in eligible.items()},
        "budgets": budgets,
        "pairs": pairs,
    }
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare search coverage of equally advanced legal successors.")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-max-nodes", type=int, default=5000)
    parser.add_argument("--model", type=Path, help="Use failed plays from this checkpoint as the decision source.")
    parser.add_argument("--source-max-steps", type=int, default=500, help="Maximum moves per source policy play.")
    parser.add_argument("--probe-max-nodes", type=int, nargs="+", default=[2000])
    parser.add_argument("--max-depth", type=int, default=200)
    parser.add_argument("--max-pairs", type=int, default=50)
    parser.add_argument("--selection-seed", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.seed_count, args.source_max_nodes, args.max_pairs, *args.probe_max_nodes) < 1:
        parser.error("seed count, node limits and pair limit must be positive")
    if args.max_depth < 0:
        parser.error("--max-depth must be non-negative")
    if args.source_max_steps < 0:
        parser.error("--source-max-steps must be non-negative")
    if len(set(args.probe_max_nodes)) != len(args.probe_max_nodes):
        parser.error("--probe-max-nodes must contain distinct budgets")

    try:
        report = compare_successors(
            range(args.seed_start, args.seed_start + args.seed_count), args.output_dir,
            args.source_max_nodes, args.probe_max_nodes, args.max_depth, args.max_pairs, args.selection_seed,
            model_path=args.model, max_steps=args.source_max_steps,
        )
    except (ModuleNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"successor comparison failed: {exc}", file=sys.stderr)
        return 1
    print(f"pairs: {len(report['pairs'])}")
    for budget, summary in report["budgets"].items():
        print(f"{budget} nodes: {json.dumps(summary['coverage'], sort_keys=True)}")
    print(f"report: {args.output_dir / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
