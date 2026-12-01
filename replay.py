import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

from artifact_integrity import same_file_path
from console_io import configure_console_encoding
from game_model import FreeCellGame
from learned_policy import load_checkpoint, load_model
from learned_policy_eval import (
    BacktrackExtension, PolicyIntervention, SCORING_MODES, _backtrack_settings, _play_game_with_moves,
)
from session_io import SESSION_FORMAT, save_session_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import (
    TRACE_STEP_METAVAR, load_trace, moves_from_trace, parse_trace_step, resolve_trace_step,
    trace_policy_intervention, trace_search_start_step, verify_trace,
)


SEARCH_COUNT_FIELDS = ("explored_nodes", "generated_nodes", "max_frontier")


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


def _recorded_search_counts(trace):
    stats = trace.get("stats")
    if not isinstance(stats, dict):
        raise ValueError("trace does not record search counts in stats")
    missing = [field for field in SEARCH_COUNT_FIELDS if field not in stats]
    if missing:
        raise ValueError(f"trace is missing search counts: {', '.join(missing)}")
    invalid = [field for field in SEARCH_COUNT_FIELDS if type(stats[field]) is not int or stats[field] < 0]
    if invalid:
        raise ValueError(f"trace has invalid search counts: {', '.join(invalid)}")
    return {field: stats[field] for field in SEARCH_COUNT_FIELDS}


def _report_search_reproduction(trace, *, check_counts=False):
    try:
        counts = _recorded_search_counts(trace) if check_counts else None
        result = reproduce_search(trace)
    except ValueError as exc:
        print(f"cannot reproduce search: {exc}", file=sys.stderr)
        return False

    same_path = result.solved and result.moves == moves_from_trace(trace)
    print(f"search_solved: {result.solved}")
    print(f"search_reason: {result.reason}")
    print(f"same_path: {same_path}")
    if counts is None:
        return same_path

    actual_counts = {field: getattr(result, field) for field in counts}
    for field, recorded in counts.items():
        print(f"search_count {field}: recorded={recorded}, reproduced={actual_counts[field]}")
    same_counts = counts == actual_counts
    print(f"same_search_counts: {same_counts}")
    return same_path and same_counts


def reproduce_policy(trace, model_path=None, *, device="cpu"):
    play = trace.get("policy_play")
    if not isinstance(play, dict):
        raise ValueError("trace does not record policy play settings")
    max_steps, max_backtracks = play.get("max_steps"), play.get("max_backtracks")
    played_steps, backtracks = play.get("played_steps"), play.get("backtracks")
    if any(type(value) is not int or value < 0 for value in (max_steps, max_backtracks, played_steps, backtracks)):
        raise ValueError("trace does not record valid policy budgets and counts")
    if played_steps > max_steps or backtracks > max_backtracks or played_steps - backtracks != len(trace.get("moves", [])):
        raise ValueError("trace policy counts do not match its budgets and path length")
    identity = play.get("visited_identity")
    if identity not in ("exact", "symmetric"):
        raise ValueError("trace does not record a valid visited-state identity")
    scoring = play.get("scoring", "combined")
    if scoring not in SCORING_MODES:
        raise ValueError(f"invalid recorded scoring mode: {scoring}")

    initial_backtracks = max_backtracks
    extension = None
    if "backtrack_extension" in play:
        rules = play["backtrack_extension"]
        if not isinstance(rules, dict):
            raise ValueError("trace does not record valid backtrack extension settings")
        initial_backtracks = rules.get("initial_max_backtracks")
        extension = BacktrackExtension(max_backtracks, rules.get("min_home_cards"))
        _backtrack_settings(initial_backtracks, extension)

    checkpoint_sha256 = play.get("checkpoint_sha256")
    if "checkpoint_sha256" in play and (
        not isinstance(checkpoint_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None
    ):
        raise ValueError("trace does not record a valid checkpoint SHA-256")

    intervention_options = {}
    if "intervention" in play:
        if max_backtracks != 0 or scoring == "heuristic" or checkpoint_sha256 is None:
            raise ValueError("policy intervention requires a checkpoint SHA-256 and zero backtracks")
        intervention_options["intervention"] = PolicyIntervention(*trace_policy_intervention(trace))

    if scoring == "heuristic":
        if model_path is not None:
            raise ValueError("heuristic policy play does not use a checkpoint")
        if checkpoint_sha256 is not None:
            raise ValueError("heuristic trace cannot record a checkpoint SHA-256")
        model_bundle = None
    else:
        if model_path is None:
            raise ValueError("--model is required to reproduce play with a learned policy")
        if checkpoint_sha256 is None:
            model_bundle = load_model(model_path, device=device)
        else:
            model_bundle, _ = load_checkpoint(model_path, device=device, expected_sha256=checkpoint_sha256)

    return _play_game_with_moves(
        trace["seed"], model_bundle, max_steps=max_steps, max_backtracks=initial_backtracks,
        collapse_symmetries=identity == "symmetric", scoring=scoring, backtrack_extension=extension,
        **intervention_options,
    )


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Replay and verify a saved FreeCell trace.")
    parser.add_argument("trace_path")
    reproduce = parser.add_mutually_exclusive_group()
    reproduce.add_argument(
        "--reproduce-search", action="store_true",
        help="Run the recorded search and compare the resulting move sequence with the trace.",
    )
    reproduce.add_argument(
        "--reproduce-policy", action="store_true",
        help="Run the recorded policy settings and compare the move sequence and counts.",
    )
    parser.add_argument("--check-search-counts", action="store_true",
                        help="With --reproduce-search, also require matching explored, generated, and maximum frontier counts.")
    parser.add_argument("--model", type=Path, help="Checkpoint for --reproduce-policy with learned scoring.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Device for policy reproduction, default CPU.")
    parser.add_argument("--save-session", type=Path, help="Save a playable session at a step of the verified trace.")
    parser.add_argument("--at-step", type=parse_trace_step, metavar=TRACE_STEP_METAVAR,
                        help="Save at a numeric step, the search start, or before a recorded intervention. Default: full path.")
    args = parser.parse_args(argv)
    if not args.reproduce_policy and (args.model is not None or args.device is not None):
        parser.error("--model and --device are only valid with --reproduce-policy")
    if args.check_search_counts and not args.reproduce_search:
        parser.error("--check-search-counts requires --reproduce-search")
    if args.at_step is not None and args.save_session is None:
        parser.error("--at-step requires --save-session")

    trace_path = Path(args.trace_path)
    if not trace_path.exists():
        print(f"trace not found: {trace_path}", file=sys.stderr)
        return 1

    try:
        trace = load_trace(trace_path)
        if trace.get("format") == SESSION_FORMAT:
            raise ValueError("input is a saved session. Open it with main.py --resume or gui.py --resume.")
    except (OSError, ValueError) as exc:
        print(f"failed to load trace: {exc}", file=sys.stderr)
        return 1

    verified = verify_trace(trace)
    raw_moves = trace.get("moves")
    path_length = len(raw_moves) if isinstance(raw_moves, list) else 0
    stats = trace.get("stats")
    if isinstance(stats, dict) and type(stats.get("path_length")) is int:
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
    if args.check_search_counts and not _report_search_reproduction(trace, check_counts=True):
        return 1
    if args.save_session is not None:
        try:
            if same_file_path(args.save_session, trace_path):
                raise ValueError("--save-session must use a different path from the trace")
            if args.model is not None and same_file_path(args.save_session, args.model):
                raise ValueError("--save-session must use a different path from the model checkpoint")
            moves = moves_from_trace(trace)
            step = len(moves)
            if args.at_step is not None:
                intervention = trace_policy_intervention(trace) if args.at_step == "before-intervention" else None
                step = resolve_trace_step(
                    args.at_step, len(moves), search_start_step=trace_search_start_step(trace, len(moves)),
                    intervention_step=intervention[0] if intervention is not None else None,
                )
            save_session_moves(args.save_session, trace["seed"], ((move,) for move in moves[:step]))
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"failed to save session: {exc}", file=sys.stderr)
            return 1
        print(f"session_saved_at_step: {step}")
    if args.reproduce_policy:
        try:
            result, moves = reproduce_policy(trace, args.model, device=args.device or "cpu")
        except (OSError, ValueError, RuntimeError, ModuleNotFoundError) as exc:
            print(f"cannot reproduce policy: {exc}", file=sys.stderr)
            return 1
        backtracks = result.steps - len(moves)
        same_path = result.won and moves == moves_from_trace(trace)
        policy_play = trace["policy_play"]
        same_counts = result.steps == policy_play["played_steps"] and backtracks == policy_play["backtracks"]
        print(f"policy_won: {result.won}")
        print(f"policy_reason: {result.reason}")
        print(f"policy_played_steps: {result.steps}")
        print(f"policy_backtracks: {backtracks}")
        print(f"same_path: {same_path}")
        print(f"same_policy_counts: {same_counts}")
        return 0 if same_path and same_counts else 1
    if not args.reproduce_search or args.check_search_counts:
        return 0
    return 0 if _report_search_reproduction(trace) else 1


if __name__ == "__main__":
    sys.exit(main())
