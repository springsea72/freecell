import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from game_model import FreeCellGame
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import load_trace, moves_from_trace, trace_search_start_step, verify_trace


def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def reproduce_search(trace):
    if "policy_play" in trace:
        raise ValueError("trace records learned policy play")
    collapse_symmetries = trace.get("collapse_symmetries")
    if type(collapse_symmetries) is not bool:
        raise ValueError("trace does not record the search mode")
    max_nodes = trace.get("max_nodes")
    max_depth = trace.get("max_depth")
    if type(max_nodes) is not int or max_nodes < 1 or type(max_depth) is not int or max_depth < 0:
        raise ValueError("trace does not record valid search limits")
    game = FreeCellGame(seed=trace["seed"])
    moves = moves_from_trace(trace)
    prefix = moves[:trace_search_start_step(trace, len(moves))]
    for move in prefix:
        if not game.apply_move(move):
            raise ValueError("trace search prefix contains an illegal move")
    result = solve(
        game,
        max_nodes=max_nodes,
        max_depth=max_depth,
        collapse_symmetries=collapse_symmetries,
        search_priority=trace.get("search_priority", DEFAULT_SEARCH_PRIORITY),
    )
    if prefix and result.solved:
        return replace(result, moves=[*prefix, *result.moves])
    return result


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Replay and verify a saved FreeCell trace.")
    parser.add_argument("trace_path")
    parser.add_argument(
        "--reproduce-search", action="store_true",
        help="Run the recorded search and compare the resulting move sequence with the trace.",
    )
    args = parser.parse_args(argv)

    trace_path = Path(args.trace_path)
    if not trace_path.exists():
        print(f"trace not found: {trace_path}", file=sys.stderr)
        return 1

    try:
        trace = load_trace(trace_path)
    except (OSError, ValueError) as exc:
        print(f"failed to load trace: {exc}", file=sys.stderr)
        return 1

    verified = verify_trace(trace)
    path_length = len(trace.get("moves", []))
    stats = trace.get("stats", {})
    if "path_length" in stats:
        path_length = stats["path_length"]

    print(f"seed: {trace.get('seed')}")
    collapse_symmetries = trace.get("collapse_symmetries")
    if type(collapse_symmetries) is bool:
        print(f"search_mode: {'symmetry' if collapse_symmetries else 'original'}")
    if "search_priority" in trace:
        print(f"search_priority: {trace['search_priority']}")
    if "search_start_step" in trace:
        print(f"search_start_step: {trace['search_start_step']}")
    if "policy_play" in trace:
        print(f"policy_play: {json.dumps(trace['policy_play'], sort_keys=True)}")
    print(f"path_length: {path_length}")
    print(f"verified: {verified}")
    if not verified:
        return 1
    if not args.reproduce_search:
        return 0

    try:
        result = reproduce_search(trace)
    except ValueError as exc:
        print(f"cannot reproduce search: {exc}", file=sys.stderr)
        return 1

    same_path = result.solved and result.moves == moves_from_trace(trace)
    print(f"search_solved: {result.solved}")
    print(f"search_reason: {result.reason}")
    print(f"same_path: {same_path}")
    return 0 if same_path else 1


if __name__ == "__main__":
    sys.exit(main())
