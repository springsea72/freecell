"""Solve an initial deal with the verified heuristic single-branch strategy."""

from game_model import symmetric_state_key
from solver import solve


FIRST_STAGE_NODES = 3750
FALLBACK_NODES = 1250
INITIAL_DEPTH = 200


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


def heuristic_successors(board):
    from learned_policy_eval import _ranked_moves

    return distinct_successors(board, _ranked_moves(board, None, None, "heuristic"))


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
