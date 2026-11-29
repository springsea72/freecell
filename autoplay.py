import argparse
import sys
from dataclasses import replace
from pathlib import Path

from artifact_integrity import same_file_path
from console_io import configure_console_encoding
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, solve_staged_initial
from session_io import load_session, session_moves
from solver import DEFAULT_SEARCH_PRIORITY, SEARCH_PRIORITIES, solve
from trace_io import save_trace


def verify_solution(game, moves):
    verification = game.clone()
    for move in moves:
        if not verification.apply_move(move):
            return False
    return verification.is_won()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Run an offline FreeCell search.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=None)
    source.add_argument("--resume", type=Path, help="Search from a saved FreeCell session.")
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--max-depth", type=int, default=200)
    parser.add_argument("--save-trace", default=None)
    parser.add_argument("--search-priority", choices=SEARCH_PRIORITIES, default=DEFAULT_SEARCH_PRIORITY)
    parser.add_argument(
        "--staged-initial", action="store_true",
        help="Search an initial deal with 3,750 nodes, then 1,250 on the second distinct heuristic successor.",
    )
    parser.add_argument(
        "--collapse-symmetries",
        action="store_true",
        help="Treat column permutations and free-cell permutations as equivalent during search.",
    )
    args = parser.parse_args(argv)

    if args.save_trace is not None and args.seed is None and args.resume is None:
        print("--save-trace requires --seed or --resume", file=sys.stderr)
        return 1

    if args.staged_initial and (
        args.resume is not None or args.max_nodes not in (None, FIRST_STAGE_NODES + FALLBACK_NODES)
        or args.max_depth != INITIAL_DEPTH or args.search_priority != DEFAULT_SEARCH_PRIORITY
    ):
        print("--staged-initial requires an initial deal, a 5,000-node total, depth 200 and default priority", file=sys.stderr)
        return 1

    if args.resume is None:
        seed = args.seed
        game = FreeCellGame(seed=seed)
        prefix = []
    else:
        try:
            if args.save_trace is not None and same_file_path(args.save_trace, args.resume):
                raise ValueError("--save-trace must use a different path from --resume")
            seed, game, history = load_session(args.resume)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"failed to load session: {exc}", file=sys.stderr)
            return 1
        prefix = session_moves(history)
        print(f"seed: {seed}")
        print(f"search_start_step: {len(prefix)}")

    max_nodes = args.max_nodes if args.max_nodes is not None else 10000
    max_depth = args.max_depth
    collapse_symmetries = args.collapse_symmetries
    if args.staged_initial:
        first, move, fallback = solve_staged_initial(game)
        max_nodes = FIRST_STAGE_NODES
        collapse_symmetries = True
        result = first
        expanded = first.expanded_nodes
        print("search_strategy: staged_initial")
        print(f"first_stage_nodes: {FIRST_STAGE_NODES}")
        print(f"first_stage_reason: {first.reason}")
        print(f"fallback_attempted: {fallback is not None}")
        if fallback is not None:
            result = fallback
            expanded += fallback.expanded_nodes
            prefix = [move]
            max_nodes = FALLBACK_NODES
            max_depth = INITIAL_DEPTH - 1
            print(f"fallback_nodes: {max_nodes}")
            print(f"fallback_move: {move}")
        print(f"search_start_step: {len(prefix)}")
        print(f"total_expanded_nodes: {expanded}")
    else:
        result = solve(
            game, max_nodes=max_nodes, max_depth=max_depth, collapse_symmetries=collapse_symmetries,
            search_priority=args.search_priority,
        )

    moves = prefix + result.moves if args.staged_initial and result.solved else result.moves

    print(f"solved: {result.solved}")
    print(f"explored_nodes: {result.explored_nodes}")
    if result.expanded_nodes is not None:
        print(f"expanded_nodes: {result.expanded_nodes}")
    print(f"generated_nodes: {result.generated_nodes}")
    print(f"max_frontier: {result.max_frontier}")
    print(f"path_length: {len(moves)}")
    print(f"reason: {result.reason}")

    if result.solved:
        for index, move in enumerate(moves, start=1):
            print(f"{index}: {move}")
        verified_won = verify_solution(game, moves)
        print(f"verified_won: {verified_won}")
        if not verified_won:
            return 1
        if args.save_trace is not None:
            try:
                trace_result = replace(result, moves=prefix + result.moves) if prefix else result
                save_trace(
                    args.save_trace, seed, max_nodes, max_depth, trace_result,
                    collapse_symmetries=collapse_symmetries,
                    search_priority=args.search_priority,
                    search_start_step=len(prefix) if args.staged_initial or prefix else None,
                )
            except (OSError, ValueError) as exc:
                print(f"failed to save trace: {exc}", file=sys.stderr)
                return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
