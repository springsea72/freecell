import argparse
import json
import sys
from collections import Counter, deque
from dataclasses import dataclass
from os.path import relpath
from pathlib import Path

import learned_policy
import learned_policy_eval
from dataset_jsonl import write_json, write_jsonl
from dataset_builder import home_card_count, state_to_dict
from failure_manifest import FAILURE_DATASET_VERSION, FAILURE_MANIFEST_VERSION
from game_model import FreeCellGame, Move, MoveType, Suit
from trace_io import move_to_dict


POLICY_NAME = "learned"
DEFAULT_MAX_STEPS = 500
DEFAULT_WINDOW_SIZE = 10


@dataclass(frozen=True)
class _WindowStep:
    game: FreeCellGame
    scored_moves: list[tuple[Move, float]]
    chosen_index: int
    step_index: int
    visited_states: int
    loop_rejected_action_indices: list[int]
    successor: FreeCellGame | None = None


def seeds_from_args(args) -> list[int]:
    if args.seeds is not None:
        return list(args.seeds)
    return list(range(args.seed_start, args.seed_start + args.seed_count))


def build_failure_dataset(
    model_path,
    seeds,
    output_path,
    max_steps=DEFAULT_MAX_STEPS,
    device="auto",
    window_size=DEFAULT_WINDOW_SIZE,
    *,
    manifest_path=None,
    expected_checkpoint_sha256=None,
) -> dict:
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if max_steps < 0:
        raise ValueError("max_steps must be >= 0")

    seeds = list(seeds)
    if manifest_path is not None:
        model_path = Path(model_path).resolve()
        output_path = Path(output_path).resolve()
        manifest_path = Path(manifest_path).resolve()
        if len({model_path, output_path, manifest_path}) != 3:
            raise ValueError("model, output, and manifest must be distinct files")
    if manifest_path is not None or expected_checkpoint_sha256 is not None:
        model_bundle, checkpoint_checksum = learned_policy.load_checkpoint(
            model_path, device=device, expected_sha256=expected_checkpoint_sha256,
        )
        run_device = None
    else:
        model_bundle = learned_policy.load_model(model_path, device=device)
        run_device = device
    reasons = Counter()
    wins = 0
    failures = 0
    samples_written = 0

    def failure_rows():
        nonlocal wins, failures, samples_written
        for seed in seeds:
            result = collect_failure_window(
                seed, model_bundle, max_steps=max_steps, device=run_device, window_size=window_size,
            )
            if result["won"]:
                wins += 1
                continue

            failures += 1
            reasons[result["terminal_reason"]] += 1
            samples_written += len(result["samples"])
            yield from result["samples"]

    dataset_checksum = write_jsonl(output_path, failure_rows(), checksum=manifest_path is not None)
    summary = {
        "games": len(seeds),
        "wins": wins,
        "failures": failures,
        "samples_written": samples_written,
        "reasons": dict(sorted(reasons.items())),
    }
    if manifest_path is not None:
        write_json(manifest_path, {
            "version": FAILURE_MANIFEST_VERSION,
            "dataset_version": FAILURE_DATASET_VERSION,
            "checkpoint": {
                "path": _manifest_reference(model_path, manifest_path),
                "sha256": checkpoint_checksum,
            },
            "dataset": {
                "path": _manifest_reference(output_path, manifest_path),
                "sha256": dataset_checksum,
            },
            "config": {
                "seeds": seeds,
                "max_steps": max_steps,
                "window_size": window_size,
                "device_requested": str(device) if device is not None else "auto",
                "device_resolved": str(model_bundle.device),
                "scoring": "combined",
                "visit_key": "exact",
            },
            "summary": summary,
        })
    return summary


def _manifest_reference(path: Path, manifest_path: Path) -> str:
    try:
        return Path(relpath(path, manifest_path.parent)).as_posix()
    except ValueError:  # Windows paths on different drives cannot be relative.
        return path.as_posix()


def collect_failure_window(seed, model_bundle, max_steps=DEFAULT_MAX_STEPS, device=None, window_size=DEFAULT_WINDOW_SIZE):
    game = FreeCellGame(seed=seed)
    game_key = game.state_key()
    visited = {game_key}
    records = deque(maxlen=window_size)
    steps = 0
    score_moves = None

    if game.is_won():
        return _run_result(seed, True, "won", steps, records)

    while steps < max_steps:
        if score_moves is None:
            score_moves = learned_policy.prepare_legal_move_scorer(model_bundle, device)
        scored_moves = score_moves(game, state_key=game_key)
        if not scored_moves:
            won = game.is_won()
            return _run_result(seed, won, "won" if won else "no_legal_moves", steps, records)

        selected, loop_rejected = _select_non_looping_move(game, scored_moves, visited)
        if selected is None:
            chosen_index = _top_reranked_index(game, scored_moves)
            records.append(_WindowStep(game, scored_moves, chosen_index, steps, len(visited), loop_rejected))
            return _run_result(seed, False, "loop_detected", steps, records)

        chosen_index, successor, successor_key = selected
        records.append(_WindowStep(game, scored_moves, chosen_index, steps, len(visited), loop_rejected, successor))
        steps += 1
        game = successor
        game_key = successor_key
        visited.add(game_key)

        if game.is_won():
            return _run_result(seed, True, "won", steps, records)

    return _run_result(seed, game.is_won(), "max_steps", steps, records)


def _select_non_looping_move(game, scored_moves, visited):
    ranked = sorted(
        enumerate(scored_moves),
        key=lambda item: learned_policy_eval._reranked_score(game, item[1][0], item[1][1]),
        reverse=True,
    )
    loop_rejected = []
    for index, (move, _) in ranked:
        probe = game._clone_search_layout()
        if not probe.apply_move(move):
            continue
        key = probe.state_key()
        if key not in visited:
            return (index, probe, key), loop_rejected
        loop_rejected.append(index)
    return None, loop_rejected


def _top_reranked_index(game, scored_moves) -> int:
    return max(
        range(len(scored_moves)),
        key=lambda index: learned_policy_eval._reranked_score(game, scored_moves[index][0], scored_moves[index][1]),
    )


def _record_from_scored_moves(seed, step: _WindowStep) -> dict:
    game = step.game
    legal_moves = [move for move, _ in step.scored_moves]
    model_scores = [float(score) for _, score in step.scored_moves]
    chosen_action = legal_moves[step.chosen_index]
    row = {
        "version": FAILURE_DATASET_VERSION,
        "seed": seed,
        "policy": POLICY_NAME,
        "step_index": step.step_index,
        "state": state_to_dict(game),
        "legal_moves": [move_to_dict(move) for move in legal_moves],
        "chosen_action": move_to_dict(chosen_action),
        "chosen_action_index": step.chosen_index,
        "model_scores": model_scores,
        "home_cards": home_card_count(game),
        "visited_states": step.visited_states,
        "would_loop": step.successor is None,
        "loop_rejected_action_indices": step.loop_rejected_action_indices,
    }
    row.update(_diagnostics_from_game(game, chosen_action, successor=step.successor))
    return row


def _diagnostics_from_game(game, chosen_action, *, successor=None) -> dict:
    empty_free_cells = sum(1 for card in game.free_cells if card is None)
    empty_columns = sum(1 for column in game.columns if not column)
    buffer_slots = empty_free_cells + empty_columns
    if successor is None:
        probe = game._clone_search_layout()
        if probe.apply_move(chosen_action):
            successor = probe
    return {
        "empty_free_cells": empty_free_cells,
        "empty_columns": empty_columns,
        "buffer_slots": buffer_slots,
        "buried_low_cards": _buried_low_cards(game),
        "movable_suffix_total": sum(_movable_suffix_length(column) for column in game.columns),
        "top_cards_to_home": _top_cards_to_home(game),
        "chosen_reduces_buffer": successor is not None and _buffer_slots(successor) < buffer_slots,
        "chosen_releases_low_card": _move_releases_low_card(game, chosen_action),
        "chosen_is_home_move": chosen_action.move_type in (MoveType.FREE_TO_HOME, MoveType.COL_TO_HOME),
    }


def _buried_low_cards(game) -> int:
    return sum(1 for column in game.columns for card in column[:-1] if 1 <= card.value <= 3)


def _movable_suffix_length(column) -> int:
    if not column:
        return 0
    length = 1
    for index in range(len(column) - 2, -1, -1):
        lower_card = column[index]
        upper_card = column[index + 1]
        if _card_color(lower_card) == _card_color(upper_card):
            break
        if lower_card.value != upper_card.value + 1:
            break
        length += 1
    return length


def _top_cards_to_home(game) -> int:
    count = 0
    for column in game.columns:
        if column and _can_move_card_home(game, column[-1]):
            count += 1
    for card in game.free_cells:
        if card is not None and _can_move_card_home(game, card):
            count += 1
    return count


def _can_move_card_home(game, card) -> bool:
    return card.value == len(game.home_cells[card.suit]) + 1


def _buffer_slots(game) -> int:
    return sum(1 for card in game.free_cells if card is None) + sum(1 for column in game.columns if not column)


def _move_releases_low_card(game, move) -> bool:
    if move.move_type not in (MoveType.COL_TO_HOME, MoveType.COL_TO_FREE, MoveType.COL_TO_COL):
        return False
    if not isinstance(move.from_idx, int) or move.from_idx < 0 or move.from_idx >= len(game.columns):
        return False
    column = game.columns[move.from_idx]
    remaining = len(column) - move.count
    if remaining <= 0:
        return False
    return 1 <= column[remaining - 1].value <= 3


def _card_color(card) -> str:
    return "black" if card.suit in (Suit.SPADES, Suit.CLUBS) else "red"


def _run_result(seed, won, terminal_reason, terminal_step, records) -> dict:
    samples = [] if won else [_record_from_scored_moves(seed, step) for step in records]
    for window_index, sample in enumerate(samples):
        sample["terminal_reason"] = terminal_reason
        sample["terminal_step"] = terminal_step
        sample["window_index"] = window_index
        sample["is_terminal_step"] = window_index == len(samples) - 1
    return {
        "won": won,
        "terminal_reason": terminal_reason,
        "terminal_step": terminal_step,
        "samples": samples,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Collect failed learned-policy direct-play terminal windows.")
    parser.add_argument("--model", required=True)
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seeds", type=int, nargs="+")
    seed_group.add_argument("--seed-start", type=int)
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", help="Write a JSON manifest with input settings and output SHA-256.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    args = parser.parse_args(argv)

    if args.seed_start is not None and args.seed_count is None:
        parser.error("--seed-count is required with --seed-start")
    if args.seed_count is not None and args.seed_start is None:
        parser.error("--seed-count can only be used with --seed-start")
    if args.seed_count is not None and args.seed_count <= 0:
        parser.error("--seed-count must be positive")
    if args.max_steps < 0:
        parser.error("--max-steps must be non-negative")
    if args.window_size <= 0:
        parser.error("--window-size must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"model does not exist: {model_path}", file=sys.stderr)
        return 1

    try:
        summary = build_failure_dataset(
            model_path,
            seeds_from_args(args),
            args.output,
            max_steps=args.max_steps,
            device=args.device,
            window_size=args.window_size,
            manifest_path=args.manifest,
        )
    except (ModuleNotFoundError, OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"failed to build failure dataset: {exc}", file=sys.stderr)
        return 1

    for key in ("games", "wins", "failures", "samples_written"):
        print(f"{key}: {summary[key]}")
    print(f"reasons: {json.dumps(summary['reasons'], sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
