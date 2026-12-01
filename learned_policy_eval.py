import argparse
import json
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import game_model
import learned_policy
from dataset_builder import winning_action_indices
from dataset_jsonl import iter_jsonl
from game_model import FreeCellGame, Move, MoveType, symmetric_state_key
from policy_features import features_from_sample
from seed_io import seeds_from_args
from trace_io import move_to_dict, save_trace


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


@dataclass(frozen=True)
class PolicyIntervention:
    step: int
    move: Move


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
    total = 0
    score_candidates = None
    for sample in samples:
        total += 1
        state_features, move_features, _ = features_from_sample(sample)
        if score_candidates is None:
            score_candidates = learned_policy.prepare_candidate_scorer(model_bundle, device)
        scores = score_candidates(state_features, move_features)
        predicted_index = max(range(len(scores)), key=lambda idx: scores[idx])
        correct += int(predicted_index in winning_action_indices(sample))

    return {
        "mode": "dataset",
        "samples": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "device": str(_bundle_device(model_bundle, device)),
    }


def evaluate_file(dataset_path, model_path, device="auto") -> dict:
    model_bundle = learned_policy.load_model(model_path, device=device)
    summary = evaluate_samples(iter_jsonl(dataset_path), model_bundle, device=device)
    summary["model_path"] = str(model_path)
    return summary


def score_sample_moves(sample, model_bundle, device=None) -> list[float]:
    score_candidates = learned_policy.prepare_candidate_scorer(model_bundle, device)
    state_features, move_features, _ = features_from_sample(sample)
    return score_candidates(state_features, move_features)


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
    intervention: PolicyIntervention | None = None,
) -> tuple[PlayResult, list]:
    return next(_play_game_at_backtrack_budgets(
        seed, model_bundle, (max_backtracks,), max_steps, device,
        collapse_symmetries=collapse_symmetries, scoring=scoring, backtrack_extension=backtrack_extension,
        intervention=intervention,
    ))


def play_game_backtrack_sweep(
    seed, model_bundle, budgets, max_steps=500, device=None, *, collapse_symmetries=False, scoring="combined",
) -> dict[int, tuple[PlayResult, list]]:
    """Return independent fixed-budget results from one shared rollout."""
    budgets = _fixed_backtrack_budgets(budgets)
    results = _play_game_at_backtrack_budgets(
        seed, model_bundle, budgets, max_steps, device, collapse_symmetries=collapse_symmetries, scoring=scoring,
    )
    return dict(zip(budgets, results))


def _fixed_backtrack_budgets(budgets):
    budgets = tuple(budgets)
    if not budgets or any(type(budget) is not int or budget < 0 for budget in budgets):
        raise ValueError("backtrack budgets must be non-negative integers")
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("backtrack budgets must be strictly increasing")
    return budgets


def _play_game_at_backtrack_budgets(
    seed, model_bundle, budgets, max_steps, device, *, collapse_symmetries, scoring, backtrack_extension=None,
    intervention=None,
):
    backtrack_settings = _backtrack_settings(budgets[-1], backtrack_extension)
    if scoring not in SCORING_MODES:
        raise ValueError(f"unknown scoring mode: {scoring}")
    if intervention is not None:
        if backtrack_settings["max_backtracks"] != 0:
            raise ValueError("policy intervention requires zero backtracks")
        if type(intervention.step) is not int or not 1 <= intervention.step <= max_steps:
            raise ValueError("policy intervention step must be within the step budget")
    policy = "heuristic" if scoring == "heuristic" else "learned"
    game = FreeCellGame(seed=seed)
    game_key = game.state_key()
    visited = {_state_identity(game_key, collapse_symmetries)}
    moves = []
    steps = 0
    history = deque(maxlen=backtrack_settings["max_backtracks"])
    budget_index = 0
    last_budget_index = len(budgets) - 1
    remaining_backtracks = budgets[0]
    candidates = None
    score_moves = None

    won = game.is_won()
    while not won and steps < max_steps:
        forced = intervention is not None and steps + 1 == intervention.step
        if candidates is None:
            legal_moves = game.generate_legal_moves()
            if forced:
                if intervention.move not in legal_moves:
                    raise ValueError(f"policy intervention move is illegal at step {intervention.step}")
                candidates = (intervention.move,)
            elif legal_moves:
                if score_moves is None and scoring != "heuristic":
                    score_moves = learned_policy.prepare_legal_move_scorer(model_bundle, device)
                candidates = _ranked_moves(
                    game, model_bundle, device, scoring, legal_moves=legal_moves, score_moves=score_moves, game_key=game_key,
                )
        if candidates is not None:
            successor = _choose_non_looping_successor(
                game, model_bundle, visited, device=device, collapse_symmetries=collapse_symmetries,
                candidates=candidates, scoring=scoring, game_key=game_key,
            )
            reason = "loop_detected"
        else:
            successor = None
            reason = "won" if game.is_won() else "no_legal_moves"
        if successor is None:
            if forced:
                raise ValueError(f"policy intervention revisits a position at step {intervention.step}")
            if history and reason != "won":
                if (
                    not remaining_backtracks and backtrack_extension is not None
                    and _home_card_count(game) >= backtrack_extension.min_home_cards
                ):
                    remaining_backtracks = backtrack_extension.max_backtracks - budgets[0]
                    backtrack_extension = None
                if not remaining_backtracks and budget_index < last_budget_index:
                    yield _result(seed, policy, False, steps, reason, game, visited), moves.copy()
                    remaining_backtracks = budgets[budget_index + 1] - budgets[budget_index]
                    budget_index += 1
                if remaining_backtracks:
                    # Keep the abandoned positions in visited so the next branch must differ.
                    game, game_key, candidates = history.pop()
                    moves.pop()
                    remaining_backtracks -= 1
                    continue
            won = reason == "won"
            break

        if remaining_backtracks or backtrack_extension is not None or budget_index < last_budget_index:
            # Moves are applied to successors, so the parent can be kept for backtracking.
            history.append((game, game_key, candidates))

        selected_move, game, game_key, state_identity = successor
        moves.append(selected_move)
        steps += 1
        visited.add(state_identity)
        candidates = None

        won = game.is_won()
    else:
        reason = "won" if won else "max_steps"

    if intervention is not None and steps < intervention.step:
        raise ValueError(f"policy play ended before intervention step {intervention.step}")
    for index in range(budget_index, len(budgets)):
        yield _result(seed, policy, won, steps, reason, game, visited), moves if index == last_budget_index else moves.copy()


def evaluate_seeds(
    seeds, model_path, max_steps=500, device="auto", save_won_traces=None, *,
    collapse_symmetries=False, max_backtracks=0, scoring="combined",
    backtrack_extension: BacktrackExtension | None = None,
    on_game_finished=None,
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

    for index, seed in enumerate(seeds, start=1):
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
        if on_game_finished is not None:
            on_game_finished(index, seed)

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
    intervention: PolicyIntervention | None = None,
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
    if intervention is not None:
        policy_play["intervention"] = {"step": intervention.step, "move": move_to_dict(intervention.move)}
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


def _state_identity(key, collapse_symmetries):
    return symmetric_state_key(key) if collapse_symmetries else key


def _ranked_moves(game, model_bundle, device, scoring, *, legal_moves=None, score_moves=None, game_key=None):
    if scoring == "heuristic":
        if legal_moves is None:
            legal_moves = game.generate_legal_moves()
        scored_moves = ((move, 0.0) for move in legal_moves)
    elif score_moves is not None:
        scored_moves = score_moves(game, legal_moves, state_key=game_key)
    else:
        scored_moves = learned_policy.score_legal_moves(game, model_bundle, device=device, legal_moves=legal_moves)

    def rank(item):
        move, score = item
        return score if scoring == "model" else _reranked_score(game, move, score)

    ranked_moves = sorted(scored_moves, key=rank, reverse=True)
    return (move for move, _ in ranked_moves)


def _choose_non_looping_successor(
    game, model_bundle, visited, device=None, *, collapse_symmetries=False, candidates=None, scoring="combined",
    game_key=None,
):
    if game_key is None:
        game_key = game.state_key()
    if candidates is None:
        candidates = _ranked_moves(game, model_bundle, device, scoring)
    for move in candidates:
        probe = game._clone_search_layout()
        if not probe.apply_move(move):
            continue
        if type(probe) is game_model.FreeCellGame:
            key = probe._state_key_after_search_move(game_key, move)
        else:
            key = probe._state_key_after_search_move(game_key)
        identity = _state_identity(key, collapse_symmetries)
        if identity not in visited:
            return move, probe, key, identity
    return None


def _reranked_score(game, move, model_score: float) -> float:
    return float(model_score) + _rerank_adjustment(game, move)


def _rerank_adjustment(game, move) -> float:
    adjustment = 0.0
    move_type = move.move_type
    releases_low_card = _move_releases_low_card(game, move)
    empties_source_column = _move_empties_source_column(game, move)

    if move_type in (MoveType.FREE_TO_HOME, MoveType.COL_TO_HOME):
        adjustment += HOME_MOVE_BONUS
    if releases_low_card:
        adjustment += LOW_CARD_RELEASE_BONUS
    if empties_source_column:
        adjustment += SOURCE_EMPTIED_BONUS
    if _move_releases_free_cell(game, move):
        adjustment += FREE_CELL_RELEASE_BONUS
    if move_type == MoveType.COL_TO_FREE and not (releases_low_card or empties_source_column):
        adjustment += ORDINARY_COL_TO_FREE_PENALTY
    uses_buffer = move_type == MoveType.COL_TO_FREE or (
        move_type == MoveType.COL_TO_COL and _target_column_is_empty(game, move)
    )
    if uses_buffer and not empties_source_column:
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
    mode_group.add_argument("--seed-file", type=Path, help="Read fixed seeds in file order, one per line in play mode.")
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--max-backtracks", type=int, default=0,
        help="Maximum number of moves to roll back per game when no unvisited successor remains.",
    )
    add_backtrack_extension_argument(parser)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--progress", action="store_true", help="Show completed games on standard error in play mode.")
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
    if args.dataset is not None and args.progress:
        parser.error("--progress is only valid in play mode")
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
            seeds = seeds_from_args(args)

            def announce_game(index, seed):
                print(f"learned_policy {index}/{len(seeds)} seed {seed}", file=sys.stderr, flush=True)

            summary = evaluate_seeds(
                seeds,
                args.model,
                max_steps=args.max_steps,
                device=args.device,
                save_won_traces=args.save_won_traces,
                collapse_symmetries=args.collapse_symmetries,
                max_backtracks=args.max_backtracks,
                scoring=args.scoring,
                backtrack_extension=BacktrackExtension(*args.extend_backtracks) if args.extend_backtracks else None,
                on_game_finished=announce_game if args.progress else None,
            )
        if args.format == "json":
            if "results" in summary:
                summary = {**summary, "results": [asdict(result) for result in summary["results"]]}
            print(json.dumps(summary, indent=2))
        elif args.dataset is not None:
            print_dataset_summary(summary)
        else:
            print_play_summary(summary)
    except (ModuleNotFoundError, OSError, ValueError, RuntimeError) as exc:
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
