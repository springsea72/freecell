"""Fixed-budget two-stage searches for an initial deal."""

from dataclasses import dataclass, field
from functools import partial

from game_model import Move, Suit, symmetric_state_key
from solver import FoundationStats, SearchContinuation, SolveResult, solve, solve_with_continuation


FIRST_STAGE_NODES = 3750
FALLBACK_NODES = 1250
INITIAL_DEPTH = 200
FOUNDATION_CONTINUATION_THRESHOLD = 30
TAIL_EXPANSIONS = 250
TOP_PENDING = 20


@dataclass(frozen=True)
class OpeningBranchResult:
    result: SolveResult
    opening_move: Move | None
    phase: str
    node_limit: int
    selected_limit: int | None
    expanded_nodes: int
    continuation: SearchContinuation | None = field(default=None, repr=False, compare=False)
    promoted_indices: tuple[int, ...] = field(default=(), compare=False)
    selected_index: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class FoundationRoutedResult:
    first: SolveResult
    peak_foundation_cards: int | None
    route: str
    result: SolveResult
    opening_move: Move | None = None
    first_peak_expansion: int | None = None
    continuation: SearchContinuation | None = field(default=None, repr=False, compare=False)
    opening_branch: OpeningBranchResult | None = None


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


def tail_peak_improved(peak, first_peak_expansion, expanded_nodes, *, tail_expansions=TAIL_EXPANSIONS):
    return bool(peak) and first_peak_expansion is not None and expanded_nodes - first_peak_expansion < tail_expansions


def pending_head(pause):
    """Return the first positions still waiting to be expanded."""
    if pause.during_expansion:
        return pause.frontier[:TOP_PENDING]
    return (pause.active, *pause.frontier[:TOP_PENDING - 1])


def foundation_cards(state):
    return sum(map(len, state[2]))


def can_move_home(state):
    columns, free_cells, foundations = state
    next_rank = {suit.name: len(pile) + 1 for suit, pile in zip(Suit, foundations, strict=True)}
    exposed = [column[-1] for column in columns if column] + [card for card in free_cells if card is not None]
    return any(rank == next_rank[suit] for suit, rank in exposed)


def pending_near_peak_home(pause, peak):
    return peak is not None and any(
        foundation_cards(node.state_key) >= peak - 1 and can_move_home(node.state_key) for node in pending_head(pause)
    )


def _solve_routed_initial(board, should_continue, *, scorer=None, opening_selector=None, opening_search=None,
                          use_pending_home=False, cancel_requested=None, retain_continuation=False,
                          on_original_queue_pause=None, original_queue_pause_frontier_limit=None,
                          first_stage_nodes=FIRST_STAGE_NODES, fallback_nodes=FALLBACK_NODES):
    stats = FoundationStats()
    pending_home = False

    def check_pending(pause):
        nonlocal pending_home
        pending_home = pending_near_peak_home(pause, stats.peak_cards)

    first, queue = solve_with_continuation(
        board, max_nodes=first_stage_nodes, max_depth=INITIAL_DEPTH, collapse_symmetries=True,
        cancel_requested=cancel_requested, foundation_stats=stats, on_pause=check_pending if use_pending_home else None,
    )
    peak, first_peak = stats.peak_cards, stats.first_peak_expansion
    if first.solved or queue is None or (cancel_requested is not None and cancel_requested()):
        return FoundationRoutedResult(first, peak, "first_stage", first, first_peak_expansion=first_peak)
    if should_continue(peak, first_peak, first.expanded_nodes) or pending_home:
        continuation_options = {"cancel_requested": cancel_requested}
        if on_original_queue_pause is not None:
            continuation_options["on_pause"] = lambda pause: on_original_queue_pause(pause, stats)
            continuation_options["pause_frontier_limit"] = original_queue_pause_frontier_limit
        result = queue.resume(first_stage_nodes + fallback_nodes, **continuation_options)
        saved = queue if retain_continuation and result.reason == "max_nodes_exceeded" else None
        return FoundationRoutedResult(first, peak, "continuation", result, first_peak_expansion=first_peak, continuation=saved)

    del queue
    if opening_search is not None:
        branch = opening_search(board, cancel_requested=cancel_requested)
        if branch is None:
            return FoundationRoutedResult(first, peak, "first_stage", first, first_peak_expansion=first_peak)
        return FoundationRoutedResult(first, peak, "model_branch", branch.result, branch.opening_move, first_peak,
                                      opening_branch=branch)
    choice = (second_successor(ranked_successors(board, scorer)) if opening_selector is None
              else opening_selector(board))
    if choice is None or (cancel_requested is not None and cancel_requested()):
        return FoundationRoutedResult(first, peak, "first_stage", first, first_peak_expansion=first_peak)
    move, child = choice
    result = solve(
        child, max_nodes=fallback_nodes, max_depth=INITIAL_DEPTH - 1, collapse_symmetries=True,
        cancel_requested=cancel_requested,
    )
    route = "heuristic_branch" if scorer is None and opening_selector is None else "model_branch"
    return FoundationRoutedResult(first, peak, route, result, move, first_peak)


def solve_foundation_routed_initial(board, scorer, *, cancel_requested=None):
    """Apply the frozen peak threshold and rank the original deal with the model.

    A branch's moves begin after opening_move. A continuation's moves and node
    counts cover the entire search from the initial deal.
    """
    if not callable(scorer):
        raise TypeError("a model move scorer is required")
    return _solve_routed_initial(
        board, lambda peak, _first_peak, _expanded: peak is not None and peak >= FOUNDATION_CONTINUATION_THRESHOLD,
        scorer=scorer, cancel_requested=cancel_requested,
    )


def solve_tail_progress_initial(board, *, opening_selector=None, opening_search=None, use_pending_home=False,
                                tail_expansions=TAIL_EXPANSIONS, cancel_requested=None, retain_continuation=False,
                                on_original_queue_pause=None, original_queue_pause_frontier_limit=None,
                                first_stage_nodes=FIRST_STAGE_NODES, fallback_nodes=FALLBACK_NODES):
    """Continue after a late foundation peak, or search the selected opening.

    An opening selector receives the initial board and returns a (move, child)
    pair or None. The default selector takes the second heuristic successor.
    When supplying an opening search, bind the same fallback budget to it.
    The optional queue signal also continues when a pending position can move
    a card home and its foundation count is within one card of the peak.
    Tail expansions count back from the first-stage pause. With
    retain_continuation, a budget-limited original queue remains resumable.
    on_original_queue_pause receives the second pause and live foundation
    statistics when the original queue exhausts the full two-stage budget.
    Its frontier is complete unless original_queue_pause_frontier_limit is set.
    """
    if type(tail_expansions) is not int or tail_expansions < 1:
        raise ValueError("tail_expansions must be a positive integer")
    if any(type(limit) is not int or limit < 1 for limit in (first_stage_nodes, fallback_nodes)):
        raise ValueError("first and fallback node budgets must be positive integers")
    if opening_selector is not None and opening_search is not None:
        raise ValueError("provide either an opening selector or an opening search")
    should_continue = partial(tail_peak_improved, tail_expansions=tail_expansions)
    return _solve_routed_initial(board, should_continue, opening_selector=opening_selector, opening_search=opening_search,
                                 use_pending_home=use_pending_home,
                                 cancel_requested=cancel_requested, retain_continuation=retain_continuation,
                                 on_original_queue_pause=on_original_queue_pause,
                                 original_queue_pause_frontier_limit=original_queue_pause_frontier_limit,
                                 first_stage_nodes=first_stage_nodes, fallback_nodes=fallback_nodes)
