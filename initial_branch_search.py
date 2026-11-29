"""Fixed-budget two-stage searches for an initial deal."""

from dataclasses import dataclass

from game_model import Move, symmetric_state_key
from solver import FoundationStats, SolveResult, solve, solve_with_continuation


FIRST_STAGE_NODES = 3750
FALLBACK_NODES = 1250
INITIAL_DEPTH = 200
FOUNDATION_CONTINUATION_THRESHOLD = 30


@dataclass(frozen=True)
class FoundationRoutedResult:
    first: SolveResult
    peak_foundation_cards: int | None
    route: str
    result: SolveResult
    opening_move: Move | None = None


def distinct_successors(board, ranked):
    seen = set()
    for move in ranked:
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError("ranking returned an illegal move")
        identity = symmetric_state_key(child.state_key())
        if identity not in seen:
            seen.add(identity)
            yield move, child


def ranked_successors(board, scorer=None):
    from learned_policy_eval import _ranked_moves

    if scorer is None:
        ranked = _ranked_moves(board, None, None, "heuristic")
    else:
        ranked = _ranked_moves(
            board, None, None, "combined", legal_moves=board.generate_legal_moves(),
            score_moves=scorer, game_key=board.state_key(),
        )
    return distinct_successors(board, ranked)


def heuristic_successors(board):
    return ranked_successors(board)


def second_successor(choices):
    next(choices, None)
    return next(choices, None)


def solve_staged_initial(board, *, cancel_requested=None):
    first = solve(
        board, max_nodes=FIRST_STAGE_NODES, max_depth=INITIAL_DEPTH, collapse_symmetries=True,
        cancel_requested=cancel_requested,
    )
    if first.solved or (cancel_requested is not None and cancel_requested()):
        return first, None, None

    choice = second_successor(heuristic_successors(board))
    if choice is None or (cancel_requested is not None and cancel_requested()):
        return first, None, None
    move, child = choice
    fallback = solve(
        child, max_nodes=FALLBACK_NODES, max_depth=INITIAL_DEPTH - 1, collapse_symmetries=True,
        cancel_requested=cancel_requested,
    )
    return first, move, fallback


def solve_foundation_routed_initial(board, scorer, *, cancel_requested=None):
    """Apply the frozen rule, preserving the original deal for model ranking.

    A model result's moves begin after opening_move. A continuation result's
    moves and node counts cover the entire search from the initial deal.
    """
    if not callable(scorer):
        raise TypeError("a model move scorer is required")
    stats = FoundationStats()
    first, queue = solve_with_continuation(
        board, max_nodes=FIRST_STAGE_NODES, max_depth=INITIAL_DEPTH, collapse_symmetries=True,
        cancel_requested=cancel_requested, foundation_stats=stats,
    )
    peak = stats.peak_cards
    if first.solved or queue is None or (cancel_requested is not None and cancel_requested()):
        return FoundationRoutedResult(first, peak, "first_stage", first)
    if peak is not None and peak >= FOUNDATION_CONTINUATION_THRESHOLD:
        result = queue.resume(FIRST_STAGE_NODES + FALLBACK_NODES, cancel_requested=cancel_requested)
        return FoundationRoutedResult(first, peak, "continuation", result)

    del queue
    choice = second_successor(ranked_successors(board, scorer))
    if choice is None or (cancel_requested is not None and cancel_requested()):
        return FoundationRoutedResult(first, peak, "first_stage", first)
    move, child = choice
    result = solve(
        child, max_nodes=FALLBACK_NODES, max_depth=INITIAL_DEPTH - 1, collapse_symmetries=True,
        cancel_requested=cancel_requested,
    )
    return FoundationRoutedResult(first, peak, "model_branch", result, move)
