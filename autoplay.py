import argparse
import sys
from dataclasses import replace
from pathlib import Path

from artifact_integrity import same_file_path
from console_io import configure_console_encoding
from game_model import FreeCellGame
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
    parser.add_argument("--max-nodes", type=int, default=10000)
    parser.add_argument("--max-depth", type=int, default=200)
    parser.add_argument("--save-trace", default=None)
    parser.add_argument("--search-priority", choices=SEARCH_PRIORITIES, default=DEFAULT_SEARCH_PRIORITY)
    parser.add_argument(
        "--collapse-symmetries",
        action="store_true",
        help="Treat column permutations and free-cell permutations as equivalent during search.",
    )
    args = parser.parse_args(argv)

    if args.save_trace is not None and args.seed is None and args.resume is None:
        print("--save-trace requires --seed or --resume", file=sys.stderr)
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

    result = solve(
        game,
        max_nodes=args.max_nodes,
        max_depth=args.max_depth,
        collapse_symmetries=args.collapse_symmetries,
        search_priority=args.search_priority,
    )

    print(f"solved: {result.solved}")
    print(f"explored_nodes: {result.explored_nodes}")
    if result.expanded_nodes is not None:
        print(f"expanded_nodes: {result.expanded_nodes}")
    print(f"generated_nodes: {result.generated_nodes}")
    print(f"max_frontier: {result.max_frontier}")
    print(f"path_length: {len(result.moves)}")
    print(f"reason: {result.reason}")

    if result.solved:
        for index, move in enumerate(result.moves, start=1):
            print(f"{index}: {move}")
        verified_won = verify_solution(game, result.moves)
        print(f"verified_won: {verified_won}")
        if not verified_won:
            return 1
        if args.save_trace is not None:
            try:
                trace_result = replace(result, moves=prefix + result.moves) if prefix else result
                save_trace(
                    args.save_trace, seed, args.max_nodes, args.max_depth, trace_result,
                    collapse_symmetries=args.collapse_symmetries,
                    search_priority=args.search_priority,
                    search_start_step=len(prefix) or None,
                )
            except (OSError, ValueError) as exc:
                print(f"failed to save trace: {exc}", file=sys.stderr)
                return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
