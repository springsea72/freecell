import argparse
import json
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import learned_policy
from game_model import FreeCellGame, MoveType, symmetric_state_key
from policy_baseline import load_jsonl
from policy_features import features_from_sample
from trace_io import save_trace


RERANK_ADJUSTMENT_LIMIT = 0.12
HOME_MOVE_BONUS = 0.051
LOW_CARD_RELEASE_BONUS = 0.02
SOURCE_EMPTIED_BONUS = 0.015
FREE_CELL_RELEASE_BONUS = 0.015
NEAR_HOME_COLUMN_BONUS = 0.01
ORDINARY_COL_TO_FREE_PENALTY = -0.051
BUFFER_REDUCTION_PENALTY = -0.01
SCORING_MODES = ("combined", "model", "heuristic")


@dataclass
class PlayResult:
    seed: int
    policy: str
    won: bool
    steps: int
    reason: str
    home_cards: int
    visited_states: int


@dataclass(frozen=True)
class BacktrackExtension:
    max_backtracks: int
    min_home_cards: int


def _backtrack_settings(max_backtracks, extension):
    if type(max_backtracks) is not int or max_backtracks < 0:
        raise ValueError("max_backtracks must be a non-negative integer")
    if extension is None:
        return {"max_backtracks": max_backtracks}
    if type(extension.max_backtracks) is not int or extension.max_backtracks <= max_backtracks:
        raise ValueError("the extended backtrack limit must be greater than the initial limit")
    if type(extension.min_home_cards) is not int or not 0 <= extension.min_home_cards <= 52:
        raise ValueError("the extension home-card threshold must be an integer from 0 to 52")
    return {
        "max_backtracks": extension.max_backtracks,
        "backtrack_extension": {
            "initial_max_backtracks": max_backtracks,
            "min_home_cards": extension.min_home_cards,
        },
    }


def evaluate_samples(samples, model_bundle, device=None) -> dict:
    correct = 0
    for sample in samples:
        features_from_sample(sample)
        scores = score_sample_moves(sample, model_bundle, device=device)
        predicted_index = max(range(len(scores)), key=lambda idx: scores[idx])
        correct += int(predicted_index == sample["action_index"])

    total = len(samples)
    return {
        "mode": "dataset",
        "samples": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "device": str(_bundle_device(model_bundle, device)),
    }


def evaluate_file(dataset_path, model_path, device="auto") -> dict:
    model_bundle = learned_policy.load_model(model_path, device=device)
    summary = evaluate_samples(load_jsonl(dataset_path), model_bundle, device=device)
    summary["model_path"] = str(model_path)
    return summary


def score_sample_moves(sample, model_bundle, device=None) -> list[float]:
    torch = learned_policy._import_torch()
    resolved_device = _bundle_device(model_bundle, device)
    state_features, move_features, _ = features_from_sample(sample)
    if not move_features:
        return []

    state_tensor = torch.tensor(state_features, dtype=torch.float32, device=resolved_device)
    move_tensor = torch.tensor(move_features, dtype=torch.float32, device=resolved_device)
    state_batch = state_tensor.unsqueeze(0).repeat(len(move_features), 1)
    model_input = torch.cat([state_batch, move_tensor], dim=1)

    model = model_bundle.model.to(resolved_device)
    model.eval()
    with torch.no_grad():
        outputs = model(model_input)
        scores = learned_policy.action_scores_from_output(outputs).view(-1).detach().cpu().tolist()
        return [float(score) for score in scores]


def play_game(
    seed, model_bundle, max_steps=500, device=None, *, collapse_symmetries=False, max_backtracks=0, scoring="combined",
    backtrack_extension: BacktrackExtension | None = None,
) -> PlayResult:
    result, _ = _play_game_with_moves(
        seed, model_bundle, max_steps=max_steps, device=device,
        collapse_symmetries=collapse_symmetries, max_backtracks=max_backtracks, scoring=scoring,
        backtrack_extension=backtrack_extension,
    )
    return result


def _play_game_with_moves(
    seed, model_bundle, max_steps=500, device=None, *, collapse_symmetries=False, max_backtracks=0, scoring="combined",
    backtrack_extension: BacktrackExtension | None = None,
) -> tuple[PlayResult, list]:
    backtrack_settings = _backtrack_settings(max_backtracks, backtrack_extension)
    if scoring not in SCORING_MODES:
        raise ValueError(f"unknown scoring mode: {scoring}")
    policy = "heuristic" if scoring == "heuristic" else "learned"
    game = FreeCellGame(seed=seed)
    visited = {_state_identity(game, collapse_symmetries)}
    moves = []
    steps = 0
    history = deque(maxlen=backtrack_settings["max_backtracks"])
    remaining_backtracks = max_backtracks
    candidates = None

    if game.is_won():
        return _result(seed, policy, True, steps, "won", game, visited), moves

    while steps < max_steps:
        if candidates is None:
            legal_moves = game.generate_legal_moves()
            if legal_moves:
                candidates = _ranked_moves(game, model_bundle, device, scoring, legal_moves=legal_moves)
        if candidates is not None:
            selected_move = _choose_non_looping_move(
                game, model_bundle, visited, device=device, collapse_symmetries=collapse_symmetries,
                candidates=candidates, scoring=scoring,
            )
            reason = "loop_detected"
        else:
            selected_move = None
            reason = "won" if game.is_won() else "no_legal_moves"
        if selected_move is None:
            if history and reason != "won":
                if (
                    not remaining_backtracks and backtrack_extension is not None
                    and _home_card_count(game) >= backtrack_extension.min_home_cards
                ):
                    remaining_backtracks = backtrack_extension.max_backtracks - max_backtracks
                    backtrack_extension = None
                if remaining_backtracks:
                    # Keep the abandoned positions in visited so the next branch must differ.
                    game, candidates = history.pop()
                    moves.pop()
                    remaining_backtracks -= 1
                    continue
            return _result(seed, policy, reason == "won", steps, reason, game, visited), moves

        if remaining_backtracks or backtrack_extension is not None:
            # Visited only grows, so candidates already passed cannot become available again.
            history.append((game._clone_search_layout(), candidates))
        if not game.apply_move(selected_move):
            return _result(seed, policy, False, steps, "invalid_action", game, visited), moves

        moves.append(selected_move)
        steps += 1
        visited.add(_state_identity(game, collapse_symmetries))
        candidates = None

        if game.is_won():
            return _result(seed, policy, True, steps, "won", game, visited), moves

    return _result(seed, policy, game.is_won(), steps, "max_steps", game, visited), moves


def evaluate_seeds(
    seeds, model_path, max_steps=500, device="auto", save_won_traces=None, *,
    collapse_symmetries=False, max_backtracks=0, scoring="combined",
    backtrack_extension: BacktrackExtension | None = None,
) -> dict:
    backtrack_settings = _backtrack_settings(max_backtracks, backtrack_extension)
    trace_dir = Path(save_won_traces) if save_won_traces is not None else None
    checkpoint_sha256 = None
    if scoring not in SCORING_MODES:
        raise ValueError(f"unknown scoring mode: {scoring}")
    if scoring == "heuristic":
        if model_path is not None:
            raise ValueError("heuristic scoring does not use a model")
        model_bundle = None
    else:
        if model_path is None:
            raise ValueError("model scoring requires a model")
        if trace_dir is None:
            model_bundle = learned_policy.load_model(model_path, device=device)
        else:
            model_bundle, checkpoint_sha256 = learned_policy.load_checkpoint(model_path, device=device)
    results = []
    won_traces_saved = 0
    total_backtracks = 0
    visited_identity = "symmetric" if collapse_symmetries else "exact"

    for seed in seeds:
        result, moves = _play_game_with_moves(
            seed, model_bundle, max_steps=max_steps, device=device,
            collapse_symmetries=collapse_symmetries, max_backtracks=max_backtracks, scoring=scoring,
            backtrack_extension=backtrack_extension,
        )
        results.append(result)
        backtracks = result.steps - len(moves)
        total_backtracks += backtracks
        if trace_dir is not None and result.won:
            _save_won_play_trace(
                trace_dir, result, moves, max_steps=max_steps, max_backtracks=max_backtracks,
                visited_identity=visited_identity, scoring=scoring, backtrack_extension=backtrack_extension,
                checkpoint_sha256=checkpoint_sha256,
            )
            won_traces_saved += 1

    games = len(results)
    won = sum(1 for result in results if result.won)
    summary = {
        "mode": "play",
        "scoring": scoring,
        "visited_identity": visited_identity,
        "max_steps": max_steps,
        **backtrack_settings,
        "total_backtracks": total_backtracks,
        "games": games,
        "won": won,
        "win_rate": won / games if games else 0.0,
        "average_steps": sum(result.steps for result in results) / games if games else 0.0,
        "average_home_cards": sum(result.home_cards for result in results) / games if games else 0.0,
        "device": str(model_bundle.device) if model_bundle is not None else None,
        "model_path": str(model_path) if model_path is not None else None,
        "results": results,
    }
    if trace_dir is not None:
        summary["won_traces_saved"] = won_traces_saved
        summary["won_trace_dir"] = str(trace_dir)
    return summary


def _save_won_play_trace(
    trace_dir: Path, result: PlayResult, moves: list, *, max_steps: int, max_backtracks: int,
    visited_identity: str, scoring: str, backtrack_extension: BacktrackExtension | None = None,
    checkpoint_sha256: str | None = None,
) -> Path:
    policy_play = {
        "max_steps": max_steps,
        **_backtrack_settings(max_backtracks, backtrack_extension),
        "visited_identity": visited_identity,
        "played_steps": result.steps,
        "backtracks": result.steps - len(moves),
    }
    if scoring != "combined":
        policy_play["scoring"] = scoring
    if checkpoint_sha256 is not None:
        policy_play["checkpoint_sha256"] = checkpoint_sha256
    return _save_won_trace(trace_dir, result.seed, moves, policy_play=policy_play)


def _save_won_trace(trace_dir: Path, seed: int, moves: list, policy_play: dict) -> Path:
    if not _moves_replay_to_win(seed, moves):
        raise RuntimeError(f"won path failed replay verification for seed {seed}")

    trace_dir.mkdir(parents=True, exist_ok=True)
    result = SimpleNamespace(
        solved=True,
        moves=moves,
        explored_nodes=0,
        generated_nodes=len(moves),
        max_frontier=0,
        reason="won",
    )
    path = trace_dir / f"seed_{seed:06d}.json"
    save_trace(
        path,
        seed=seed,
        max_nodes=0,
        max_depth=policy_play["max_steps"],
        result=result,
        policy_play=policy_play,
    )
    return path


def _moves_replay_to_win(seed: int, moves: list) -> bool:
    game = FreeCellGame(seed=seed)
    for move in moves:
        if not game.apply_move(move):
            return False
    return game.is_won()


def _state_identity(game, collapse_symmetries):
    key = game.state_key()
    return symmetric_state_key(key) if collapse_symmetries else key


def _ranked_moves(game, model_bundle, device, scoring, *, legal_moves=None):
    if scoring == "heuristic":
        if legal_moves is None:
            legal_moves = game.generate_legal_moves()
        scored_moves = ((move, 0.0) for move in legal_moves)
    else:
        scored_moves = learned_policy.score_legal_moves(game, model_bundle, device=device, legal_moves=legal_moves)

    def rank(item):
        move, score = item
        return score if scoring == "model" else _reranked_score(game, move, score)

    ranked_moves = sorted(scored_moves, key=rank, reverse=True)
    return (move for move, _ in ranked_moves)


def _choose_non_looping_move(
    game, model_bundle, visited, device=None, *, collapse_symmetries=False, candidates=None, scoring="combined",
):
    if candidates is None:
        candidates = _ranked_moves(game, model_bundle, device, scoring)
    for move in candidates:
        probe = game._clone_search_layout()
        if not probe.apply_move(move):
            continue
        if _state_identity(probe, collapse_symmetries) not in visited:
            return move
    return None


def _reranked_score(game, move, model_score: float) -> float:
    return float(model_score) + _rerank_adjustment(game, move)


def _rerank_adjustment(game, move) -> float:
    adjustment = 0.0

    if move.move_type in (MoveType.FREE_TO_HOME, MoveType.COL_TO_HOME):
        adjustment += HOME_MOVE_BONUS
    if _move_releases_low_card(game, move):
        adjustment += LOW_CARD_RELEASE_BONUS
    if _move_empties_source_column(game, move):
        adjustment += SOURCE_EMPTIED_BONUS
    if _move_releases_free_cell(game, move):
        adjustment += FREE_CELL_RELEASE_BONUS
    if move.move_type == MoveType.COL_TO_FREE and not (
        _move_releases_low_card(game, move) or _move_empties_source_column(game, move)
    ):
        adjustment += ORDINARY_COL_TO_FREE_PENALTY
    if _move_reduces_buffer_space(game, move):
        adjustment += BUFFER_REDUCTION_PENALTY
    if _move_targets_near_home_card(game, move):
        adjustment += NEAR_HOME_COLUMN_BONUS

    return max(-RERANK_ADJUSTMENT_LIMIT, min(RERANK_ADJUSTMENT_LIMIT, adjustment))


def _move_empties_source_column(game, move) -> bool:
    if move.move_type not in (MoveType.COL_TO_HOME, MoveType.COL_TO_FREE, MoveType.COL_TO_COL):
        return False
    column = _safe_column(game, move.from_idx)
    return bool(column) and len(column) == move.count


def _move_releases_low_card(game, move) -> bool:
    if move.move_type not in (MoveType.COL_TO_HOME, MoveType.COL_TO_FREE, MoveType.COL_TO_COL):
        return False
    column = _safe_column(game, move.from_idx)
    remaining = len(column) - move.count
    if remaining <= 0:
        return False
    return 1 <= column[remaining - 1].value <= 3


def _move_releases_free_cell(game, move) -> bool:
    if move.move_type not in (MoveType.FREE_TO_HOME, MoveType.FREE_TO_COL):
        return False
    return 0 <= move.from_idx < len(game.free_cells) and game.free_cells[move.from_idx] is not None


def _move_reduces_buffer_space(game, move) -> bool:
    before = _available_buffer_count(game)
    after = before

    if move.move_type == MoveType.COL_TO_FREE:
        after -= 1
        if _move_empties_source_column(game, move):
            after += 1
    elif move.move_type == MoveType.FREE_TO_COL:
        after += 1
        if _target_column_is_empty(game, move):
            after -= 1
    elif move.move_type == MoveType.COL_TO_COL:
        if _target_column_is_empty(game, move):
            after -= 1
        if _move_empties_source_column(game, move):
            after += 1
    elif move.move_type == MoveType.COL_TO_HOME:
        if _move_empties_source_column(game, move):
            after += 1
    elif move.move_type == MoveType.FREE_TO_HOME:
        after += 1

    return after < before


def _move_targets_near_home_card(game, move) -> bool:
    if move.move_type != MoveType.COL_TO_COL:
        return False
    moving_card = _moving_card(game, move)
    if moving_card is None:
        return False
    next_home_value = len(game.home_cells[moving_card.suit]) + 1
    return moving_card.value <= next_home_value + 2


def _moving_card(game, move):
    if move.move_type in (MoveType.COL_TO_HOME, MoveType.COL_TO_FREE, MoveType.COL_TO_COL):
        column = _safe_column(game, move.from_idx)
        if not column or len(column) < move.count:
            return None
        return column[-move.count]
    if move.move_type in (MoveType.FREE_TO_HOME, MoveType.FREE_TO_COL):
        if 0 <= move.from_idx < len(game.free_cells):
            return game.free_cells[move.from_idx]
    return None


def _target_column_is_empty(game, move) -> bool:
    if move.to_idx is None:
        return False
    column = _safe_column(game, move.to_idx)
    return column == []


def _available_buffer_count(game) -> int:
    return sum(1 for card in game.free_cells if card is None) + sum(1 for column in game.columns if not column)


def _safe_column(game, index):
    if not isinstance(index, int) or index < 0 or index >= len(game.columns):
        return []
    return game.columns[index]


def _home_card_count(game):
    return sum(len(stack) for stack in game.home_cells.values())


def _result(seed, policy, won, steps, reason, game, visited):
    return PlayResult(
        seed=seed,
        policy=policy,
        won=won,
        steps=steps,
        reason=reason,
        home_cards=_home_card_count(game),
        visited_states=len(visited),
    )


def _bundle_device(model_bundle, device=None):
    if device is None:
        return model_bundle.device
    return learned_policy.resolve_device(device)


def add_backtrack_extension_argument(parser, *, option="--extend-backtracks"):
    parser.add_argument(
        option, nargs=2, type=int, metavar=("LIMIT", "MIN_HOME_CARDS"),
        help="Raise the backtrack limit at a dead end after the initial budget is used and enough cards are home.",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate FreeCell policy play or learned scores on a dataset.")
    parser.add_argument("--model")
    parser.add_argument(
        "--scoring", choices=SCORING_MODES, default="combined",
        help="Use model scores with heuristic adjustments, model scores alone, or heuristic adjustments alone during play.",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--dataset")
    mode_group.add_argument("--seed", type=int)
    mode_group.add_argument("--seeds", type=int, nargs="+")
    mode_group.add_argument("--seed-start", type=int)
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--max-backtracks", type=int, default=0,
        help="Maximum number of moves to roll back per game when no unvisited successor remains.",
    )
    add_backtrack_extension_argument(parser)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--save-won-traces")
    parser.add_argument(
        "--collapse-symmetries", action="store_true",
        help="Treat permuted columns and free cells as the same visited position during play.",
    )
    args = parser.parse_args(argv)

    if args.dataset is not None and args.scoring != "combined":
        parser.error("--scoring is only valid in play mode")
    if args.scoring == "heuristic" and args.model is not None:
        parser.error("--model cannot be used with --scoring heuristic")
    if args.scoring != "heuristic" and args.model is None:
        parser.error("--model is required for model scoring or dataset evaluation")
    if args.dataset is not None and args.save_won_traces is not None:
        parser.error("--save-won-traces is only valid in play mode")
    if args.dataset is not None and args.collapse_symmetries:
        parser.error("--collapse-symmetries is only valid in play mode")
    if args.dataset is not None and args.max_backtracks:
        parser.error("--max-backtracks is only valid in play mode")
    if args.dataset is not None and args.extend_backtracks is not None:
        parser.error("--extend-backtracks is only valid in play mode")
    if args.max_backtracks < 0:
        parser.error("--max-backtracks must be non-negative")
    if args.seed_start is not None and args.seed_count is None:
        parser.error("--seed-count is required with --seed-start")
    if args.seed_count is not None and args.seed_count <= 0:
        parser.error("--seed-count must be positive")
    if args.seed_count is not None and args.seed_start is None:
        parser.error("--seed-count can only be used with --seed-start")
    if args.max_steps < 0:
        parser.error("--max-steps must be non-negative")
    return args


def seeds_from_args(args):
    if args.seed is not None:
        return [args.seed]
    if args.seeds is not None:
        return list(args.seeds)
    return list(range(args.seed_start, args.seed_start + args.seed_count))


def main(argv=None):
    args = parse_args(argv)
    if args.model is not None and not Path(args.model).exists():
        print(f"model does not exist: {args.model}", file=sys.stderr)
        return 1
    if args.dataset is not None and not Path(args.dataset).exists():
        print(f"dataset does not exist: {args.dataset}", file=sys.stderr)
        return 1

    try:
        if args.dataset is not None:
            summary = evaluate_file(args.dataset, args.model, device=args.device)
        else:
            summary = evaluate_seeds(
                seeds_from_args(args),
                args.model,
                max_steps=args.max_steps,
                device=args.device,
                save_won_traces=args.save_won_traces,
                collapse_symmetries=args.collapse_symmetries,
                max_backtracks=args.max_backtracks,
                scoring=args.scoring,
                backtrack_extension=BacktrackExtension(*args.extend_backtracks) if args.extend_backtracks else None,
            )
        if args.format == "json":
            if "results" in summary:
                summary = {**summary, "results": [asdict(result) for result in summary["results"]]}
            print(json.dumps(summary, indent=2))
        elif args.dataset is not None:
            print_dataset_summary(summary)
        else:
            print_play_summary(summary)
    except (ModuleNotFoundError, OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"failed to evaluate learned policy: {exc}", file=sys.stderr)
        return 1
    return 0


def print_dataset_summary(summary):
    print(f"mode: {summary['mode']}")
    print(f"samples: {summary['samples']}")
    print(f"correct: {summary['correct']}")
    print(f"accuracy: {summary['accuracy']:.6f}")
    print(f"device: {summary['device']}")
    print(f"model_path: {summary['model_path']}")


def print_play_summary(summary):
    print("seed policy won reason steps home_cards visited_states")
    for result in summary["results"]:
        print(
            f"{result.seed} {result.policy} {result.won} {result.reason} "
            f"{result.steps} {result.home_cards} {result.visited_states}"
        )
    print()
    print(f"mode: {summary['mode']}")
    print(f"scoring: {summary['scoring']}")
    print(f"visited_identity: {summary['visited_identity']}")
    print(f"max_steps: {summary['max_steps']}")
    print(f"max_backtracks: {summary['max_backtracks']}")
    if "backtrack_extension" in summary:
        print(f"backtrack_extension: {json.dumps(summary['backtrack_extension'])}")
    print(f"total_backtracks: {summary['total_backtracks']}")
    print(f"games: {summary['games']}")
    print(f"won: {summary['won']}")
    print(f"win_rate: {summary['win_rate']:.6f}")
    print(f"average_steps: {summary['average_steps']:.2f}")
    print(f"average_home_cards: {summary['average_home_cards']:.2f}")
    if summary["model_path"] is not None:
        print(f"device: {summary['device']}")
        print(f"model_path: {summary['model_path']}")
    if "won_traces_saved" in summary:
        print(f"won_traces_saved: {summary['won_traces_saved']}")
        print(f"won_trace_dir: {summary['won_trace_dir']}")


if __name__ == "__main__":
    sys.exit(main())
