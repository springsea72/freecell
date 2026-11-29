import argparse
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from os import linesep
from pathlib import Path
from time import perf_counter

from artifact_integrity import file_fingerprint, write_text_atomically
from autoplay import verify_solution
from benchmark import trace_filename
from compare_solver import load_seeds
from game_model import FreeCellGame
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, SolveResult, solve, solve_with_continuation
from trace_io import move_from_dict, move_to_dict, save_trace


def _search(start, max_nodes, max_depth, *, search_priority="default", prefix=()):
    position = start.clone() if prefix else start
    for move in prefix:
        if not position.apply_move(move):
            raise ValueError("search start has an illegal prefix")
    started = perf_counter()
    result = solve(
        position, max_nodes=max_nodes, max_depth=max_depth,
        collapse_symmetries=True, search_priority=search_priority,
    )
    return _record_search_result(start, result, perf_counter() - started, prefix)


def _record_search_result(start, result, elapsed_seconds, prefix=()):
    if result.solved and not verify_solution(start, (*prefix, *result.moves)):
        raise ValueError("solver returned a path that does not replay to a win")
    return {
        **asdict(result),
        "moves": [move_to_dict(move) for move in result.moves],
        "prefix_length": len(prefix),
        "elapsed_seconds": elapsed_seconds,
    }


def _shared_priority_retries(start, budgets, max_depth):
    limits = iter(sorted(budgets))
    first_limit = next(limits)
    started = perf_counter()
    result, continuation = solve_with_continuation(
        start, first_limit, max_depth=max_depth, collapse_symmetries=True,
        search_priority=BURIED_FIRST_SEARCH_PRIORITY,
    )
    elapsed_seconds = perf_counter() - started
    yield first_limit, _record_search_result(start, result, elapsed_seconds)
    for limit in limits:
        if result.reason == "max_nodes_exceeded":
            started = perf_counter()
            result = continuation.resume(limit)
            elapsed_seconds += perf_counter() - started
        yield limit, _record_search_result(start, result, elapsed_seconds)


def _single_deal(
    seed, total_nodes, first_nodes, max_depth, policy_play, rewind_moves, priority_retry_budgets=(),
    *, reuse_priority_search=False,
):
    deal = FreeCellGame(seed=seed)
    retry_nodes = total_nodes - first_nodes
    if seed % 2:
        single = _search(deal, total_nodes, max_depth)
        first = _search(deal, first_nodes, max_depth)
    else:
        first = _search(deal, first_nodes, max_depth)
        single = _search(deal, total_nodes, max_depth)
    row = {"seed": seed, "single": single, "first": first, "priority_retry": None, "policy": None, "rewind_retry": None}
    priority_stages = {retry_nodes: "priority_retry"}
    priority_stages.update({budget: f"priority_retry_{budget}" for budget in priority_retry_budgets})
    row.update(dict.fromkeys(priority_stages.values()))
    if first["solved"]:
        return row

    if reuse_priority_search:
        for budget, result in _shared_priority_retries(deal, priority_stages, max_depth):
            row[priority_stages[budget]] = result
    else:
        for budget, stage in priority_stages.items():
            row[stage] = _search(deal, budget, max_depth, search_priority=BURIED_FIRST_SEARCH_PRIORITY)
    if policy_play is not None:
        started = perf_counter()
        result, moves = policy_play(seed)
        elapsed_seconds = perf_counter() - started
        row["policy"] = {**asdict(result), "moves": [move_to_dict(move) for move in moves], "elapsed_seconds": elapsed_seconds}
        if result.won:
            if not verify_solution(deal, moves):
                raise ValueError("policy returned a path that does not replay to a win")
        else:
            prefix = moves[:max(len(moves) - rewind_moves, 0)]
            row["rewind_retry"] = _search(deal, retry_nodes, max_depth, prefix=prefix)
    return row


def _summarize(games, include_model, priority_retry_budgets=()):
    progress = {"single": ("single",), "priority": ("first", "priority_retry")}
    if include_model:
        progress["model"] = ("first", "policy", "rewind_retry")
    for budget in priority_retry_budgets:
        progress[f"priority_{budget}"] = ("first", f"priority_retry_{budget}")
    summary = {}
    for solution, stages in progress.items():
        wins, stage_wins = [], dict.fromkeys(stages, 0)
        nodes = 0
        expanded_nodes = 0
        elapsed_seconds = 0.0
        policy_seconds = 0.0
        for game in games:
            for stage in stages:
                result = game[stage]
                if result is None:
                    continue
                elapsed_seconds += result["elapsed_seconds"]
                if stage == "policy":
                    policy_seconds += result["elapsed_seconds"]
                else:
                    nodes += result["generated_nodes"]
                    if expanded_nodes is not None:
                        count = result.get("expanded_nodes")
                        expanded_nodes = None if count is None else expanded_nodes + count
                if result.get("solved", result.get("won", False)):
                    wins.append(game["seed"])
                    stage_wins[stage] += 1
        summary[solution] = {
            "games": len(games), "won": len(wins), "winning_seeds": wins, "stage_wins": stage_wins,
            "generated_nodes": nodes, "expanded_nodes": expanded_nodes,
            "elapsed_seconds": elapsed_seconds, "policy_seconds": policy_seconds,
        }
    return summary


def _trace_stage_settings(report):
    stages = {
        "single": (report["total_nodes"], DEFAULT_SEARCH_PRIORITY),
        "first": (report["first_nodes"], DEFAULT_SEARCH_PRIORITY),
        "priority_retry": (report["retry_nodes"], report["retry_priority"]),
        "rewind_retry": (report["retry_nodes"], DEFAULT_SEARCH_PRIORITY),
    }
    for budget in report.get("additional_priority_retry_budgets", ()):
        stages[f"priority_retry_{budget}"] = (budget, report["retry_priority"])
    return stages


def _search_prefix(game, stage):
    prefix_length = stage["prefix_length"]
    if type(prefix_length) is not int or prefix_length < 0:
        raise ValueError("invalid solver prefix length")
    if not prefix_length:
        return []
    moves = game["policy"]["moves"]
    if not isinstance(moves, list) or prefix_length > len(moves):
        raise ValueError("solver prefix exceeds the recorded policy moves")
    return [move_from_dict(move) for move in moves[:prefix_length]]


def _trace_moves(game, stage):
    return _search_prefix(game, stage) + [move_from_dict(move) for move in stage["moves"]]


def _save_winning_traces(output_dir, report):
    stages = _trace_stage_settings(report)
    for game in report["games"]:
        seed = game["seed"]
        for name, (budget, priority) in stages.items():
            stage = game[name]
            if stage is None or not stage["solved"]:
                continue
            result = SolveResult(
                solved=True, moves=_trace_moves(game, stage), explored_nodes=stage["explored_nodes"],
                generated_nodes=stage["generated_nodes"], max_frontier=stage["max_frontier"],
                reason=stage["reason"], expanded_nodes=stage["expanded_nodes"],
            )
            path = output_dir / "traces" / name / trace_filename(seed)
            save_trace(
                path, seed, budget, report["max_depth"], result, collapse_symmetries=report["collapse_symmetries"],
                search_priority=priority, search_start_step=stage["prefix_length"] or None,
            )
            size, digest = file_fingerprint(path)
            stage["trace"] = {"path": path.relative_to(output_dir).as_posix(), "size_bytes": size, "sha256": digest}


def compare_retries(
    seeds, output_dir, *, total_nodes=10000, first_nodes=5000, max_depth=200,
    model_path=None, max_steps=500, rewind_moves=4, priority_retry_budgets=(), save_traces=False,
    reuse_priority_search=False, on_game_finished=None,
):
    if not 0 < first_nodes < total_nodes:
        raise ValueError("first node budget must be positive and smaller than the total")
    if min(max_depth, max_steps, rewind_moves) < 0:
        raise ValueError("depth, policy step and rewind limits must be non-negative")
    priority_retry_budgets = tuple(priority_retry_budgets)
    if any(type(budget) is not int or budget < 1 for budget in priority_retry_budgets):
        raise ValueError("priority retry budgets must be positive integers")
    retry_nodes = total_nodes - first_nodes
    priority_retry_budgets = sorted(set(priority_retry_budgets) - {retry_nodes})
    reuse_priority_search = bool(reuse_priority_search and priority_retry_budgets)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    model_info, policy_play = None, None
    if model_path is not None:
        from learned_policy import load_model
        from learned_policy_eval import _play_game_with_moves

        checksum = sha256(Path(model_path).read_bytes()).hexdigest()
        started = perf_counter()
        model = load_model(model_path, device="cpu")
        model_info = {
            "path": str(model_path), "sha256": checksum, "load_seconds": perf_counter() - started,
            "max_steps": max_steps, "rewind_moves": rewind_moves, "device": "cpu",
            "scoring": "combined", "visited_identity": "exact", "max_backtracks": 0,
        }

        def policy_play(seed):
            return _play_game_with_moves(
                seed, model, max_steps=max_steps, device="cpu", collapse_symmetries=False,
                max_backtracks=0, scoring="combined",
            )

    games = []
    for index, seed in enumerate(seeds, start=1):
        game = _single_deal(
            seed, total_nodes, first_nodes, max_depth, policy_play, rewind_moves, priority_retry_budgets,
            reuse_priority_search=reuse_priority_search,
        )
        games.append(game)
        if on_game_finished is not None:
            on_game_finished(index, seed)
    report = {
        "version": 1, "total_nodes": total_nodes, "first_nodes": first_nodes,
        "retry_nodes": retry_nodes, "max_depth": max_depth,
        "collapse_symmetries": True, "retry_priority": BURIED_FIRST_SEARCH_PRIORITY, "model": model_info,
        "summary": _summarize(games, model_path is not None, priority_retry_budgets), "games": games,
    }
    if priority_retry_budgets:
        report["additional_priority_retry_budgets"] = priority_retry_budgets
    if reuse_priority_search:
        report["priority_retry_reuses_search"] = True
    if save_traces:
        _save_winning_traces(output_dir, report)
        report["saved_traces"] = True
    write_text_atomically(output_dir / "comparison.json", json.dumps(report, indent=2) + "\n", newline=linesep)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare single and staged FreeCell search under the same node budget.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed-start", type=int)
    source.add_argument("--seed-file", type=Path, help="Read fixed seeds in file order, one per line.")
    parser.add_argument("--seed-count", type=int, help="Number of consecutive seeds for --seed-start.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-nodes", type=int, default=10000)
    parser.add_argument("--first-nodes", type=int, default=5000)
    parser.add_argument("--max-depth", type=int, default=200)
    parser.add_argument(
        "--priority-retry-budgets", type=int, nargs="+", default=(),
        help="Also compare these low-card-first retry budgets after the shared first search.",
    )
    parser.add_argument("--save-traces", action="store_true", help="Save replayable winning solver stages.")
    parser.add_argument("--progress", action="store_true", help="Show completed search counts on standard error.")
    parser.add_argument(
        "--reuse-priority-search", action="store_true",
        help="Reuse one search for multiple alternate-priority budgets and report cumulative time per stage.",
    )
    parser.add_argument("--model", type=Path, help="Also compare a retry from a rewound CPU policy play.")
    parser.add_argument("--model-max-steps", type=int, default=500)
    parser.add_argument("--rewind-moves", type=int, default=4)
    args = parser.parse_args(argv)
    if args.seed_file is not None and args.seed_count is not None:
        parser.error("--seed-count requires --seed-start")
    if args.seed_start is not None and (args.seed_count is None or args.seed_count < 1):
        parser.error("--seed-count must be positive with --seed-start")

    try:
        seeds = load_seeds(args.seed_file) if args.seed_file is not None else range(args.seed_start, args.seed_start + args.seed_count)

        def show_progress(index, seed):
            print(f"searched {index}/{len(seeds)} seed {seed}", file=sys.stderr, flush=True)

        report = compare_retries(
            seeds, args.output_dir, total_nodes=args.total_nodes,
            first_nodes=args.first_nodes, max_depth=args.max_depth, model_path=args.model,
            max_steps=args.model_max_steps, rewind_moves=args.rewind_moves,
            priority_retry_budgets=args.priority_retry_budgets, save_traces=args.save_traces,
            reuse_priority_search=args.reuse_priority_search,
            on_game_finished=show_progress if args.progress else None,
        )
    except (OSError, ModuleNotFoundError, RuntimeError, ValueError) as exc:
        print(f"retry comparison failed: {exc}", file=sys.stderr)
        return 1
    for name, stats in report["summary"].items():
        print(f"{name}: {stats['won']}/{stats['games']} solved, {stats['expanded_nodes']} nodes expanded")
    print(f"report: {args.output_dir / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
