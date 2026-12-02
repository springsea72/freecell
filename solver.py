import heapq
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import count
from typing import List, Optional

from game_model import FreeCellGame, Move, MoveType, symmetric_state_key


DEFAULT_SEARCH_PRIORITY = "default"
BURIED_FIRST_SEARCH_PRIORITY = "buried-first"
SEARCH_PRIORITIES = (DEFAULT_SEARCH_PRIORITY, BURIED_FIRST_SEARCH_PRIORITY)
INTERACTIVE_SOLVE_MAX_NODES = 5000
INTERACTIVE_RETRY_MAX_NODES = 10000
INTERACTIVE_EXTENDED_MAX_NODES = 12500
INTERACTIVE_SOLVE_MAX_DEPTH = 200
COLUMN_SCORE_CACHE_SIZE = 4096
_KEEP_PAUSE_OBSERVER = object()


@dataclass
class SolveResult:
    solved: bool
    moves: List[Move]
    explored_nodes: int
    generated_nodes: int
    max_frontier: int
    reason: str
    expanded_nodes: int | None = None


@dataclass
class FoundationStats:
    """Peak among expanded positions and its one-based first occurrence.

    Both fields are None before any expansion. Use one instance per active
    search. A fresh search resets it and its continuation updates it.
    """

    peak_cards: int | None = None
    first_peak_expansion: int | None = None


@dataclass(frozen=True)
class PendingSearchNode:
    node_id: int
    state_key: tuple
    depth: int
    priority: tuple[int, ...]


@dataclass(frozen=True)
class SearchPause:
    """The active position and an optionally bounded prefix of live heap entries in pop order."""

    expanded_nodes: int
    active: PendingSearchNode
    during_expansion: bool
    frontier: tuple[PendingSearchNode, ...]


@dataclass
class _SearchNode:
    game: FreeCellGame
    state_key: tuple
    parent_idx: Optional[int]
    move: Optional[Move]
    depth: int
    superseded: bool = False


def solve(
    game: FreeCellGame, max_nodes=50000, max_depth=200, observer=None, *,
    collapse_symmetries=False, cancel_requested=None, search_priority=DEFAULT_SEARCH_PRIORITY,
    foundation_stats: FoundationStats | None = None,
) -> SolveResult:
    search = _search_steps(
        game, max_nodes, max_depth, observer, collapse_symmetries=collapse_symmetries,
        cancel_requested=cancel_requested, search_priority=search_priority, resumable=False, foundation_stats=foundation_stats,
    )
    result, _ = _advance_search(search, None)
    return result


def solve_with_continuation(
    game: FreeCellGame, max_nodes, max_depth=200, *,
    collapse_symmetries=False, cancel_requested=None, search_priority=DEFAULT_SEARCH_PRIORITY,
    foundation_stats: FoundationStats | None = None,
    on_pause: Callable[[SearchPause], None] | None = None,
    pause_frontier_limit: int | None = None,
) -> tuple[SolveResult, Optional["SearchContinuation"]]:
    """Keep pending work and optionally report a full or bounded snapshot at each pause."""
    _check_pause_frontier_limit(on_pause, pause_frontier_limit)
    search = _search_steps(
        game, max_nodes, max_depth, None, collapse_symmetries=collapse_symmetries,
        cancel_requested=cancel_requested, search_priority=search_priority, resumable=True,
        foundation_stats=foundation_stats, on_pause=on_pause, pause_frontier_limit=pause_frontier_limit,
    )
    result, paused = _advance_search(search, None)
    return result, SearchContinuation(search, max_nodes) if paused else None


class SearchContinuation:
    def __init__(self, search, max_nodes):
        self._search = search
        self._max_nodes = max_nodes

    def resume(self, max_nodes, *, cancel_requested=None, on_pause=_KEEP_PAUSE_OBSERVER,
               pause_frontier_limit: int | None = None) -> SolveResult:
        """Continue to a cumulative limit, optionally replacing or clearing the pause observer.

        A replacement observer receives the full frontier unless a nonnegative
        frontier limit is supplied. Keeping the observer also keeps its limit.
        """
        if self._search is None:
            raise ValueError("search has already finished")
        if max_nodes <= self._max_nodes:
            raise ValueError("the continuation requires a greater node limit")
        _check_pause_frontier_limit(on_pause, pause_frontier_limit)
        search = self._search
        self._search = None
        result, paused = _advance_search(search, (max_nodes, cancel_requested, on_pause, pause_frontier_limit))
        if paused:
            self._max_nodes = max_nodes
            self._search = search
        return result


def _check_pause_frontier_limit(on_pause, limit):
    if limit is not None and (type(limit) is not int or limit < 0 or not callable(on_pause)):
        raise ValueError("a pause frontier limit requires an observer and a nonnegative integer")


def _advance_search(search, request):
    try:
        return search.send(request), True
    except StopIteration as finished:
        return finished.value, False


def _search_steps(
    game, max_nodes, max_depth, observer, *, collapse_symmetries, cancel_requested, search_priority, resumable,
    foundation_stats=None, on_pause=None, pause_frontier_limit=None,
):
    if search_priority not in SEARCH_PRIORITIES:
        raise ValueError(f"unsupported search priority: {search_priority}")
    priorities = _state_score if search_priority == DEFAULT_SEARCH_PRIORITY else _buried_first_state_score
    # A search and its continuation reuse immutable columns across many different positions.
    score_column = lru_cache(maxsize=COLUMN_SCORE_CACHE_SIZE)(_column_score)
    score_state = partial(priorities, score_column=score_column)
    peak_cards = -1
    if foundation_stats is not None:
        foundation_stats.peak_cards = None
        foundation_stats.first_peak_expansion = None
    start = game.clone()
    start_key = start.state_key()
    _notify(observer, "on_start", start_key, max_nodes, max_depth)

    if cancel_requested is not None and cancel_requested():
        return _finish(SolveResult(False, [], 0, 0, 0, "cancelled", expanded_nodes=0), observer)
    if start.is_won():
        return _finish(SolveResult(True, [], 0, 0, 0, "won", expanded_nodes=0), observer)

    if max_nodes <= 0:
        return _finish(SolveResult(False, [], 0, 0, 0, "max_nodes_exceeded", expanded_nodes=0), observer)

    frontier = []
    sequence = count()
    start_identity = symmetric_state_key(start_key) if collapse_symmetries else start_key
    seen = {start_identity: 0}
    nodes = [_SearchNode(start, start_key, None, None, 0)]
    heapq.heappush(frontier, (score_state(start_key, 0), 0, next(sequence), 0))

    explored_nodes = 0
    expanded_nodes = 0
    generated_nodes = 0
    max_frontier = 1
    reached_node_limit = False
    reached_depth_limit = False
    share_untouched_piles = observer is None and type(start) is FreeCellGame
    # Observers can edit the candidate list, and custom games can override validation.
    use_validated_moves = (
        share_untouched_piles
        and len(start.columns) == 8
        and len(start.free_cells) == 4
        and vars(start).keys() <= {"columns", "free_cells", "home_cells"}
    )

    while frontier:
        if cancel_requested is not None and cancel_requested():
            return _finish(SolveResult(
                False, [], explored_nodes, generated_nodes, max_frontier, "cancelled",
                expanded_nodes=expanded_nodes,
            ), observer)
        active_entry = heapq.heappop(frontier)
        node_idx = active_entry[3]
        node = nodes[node_idx]
        if node.superseded:
            continue
        current = node.game
        explored_nodes += 1

        if current.is_won():
            return _finish(SolveResult(
                True,
                _rebuild_path(nodes, node_idx),
                explored_nodes,
                generated_nodes,
                max_frontier,
                "won",
                expanded_nodes=expanded_nodes,
            ), observer)

        if node.depth >= max_depth:
            reached_depth_limit = True
            continue

        if len(nodes) >= max_nodes:
            if not resumable:
                reached_node_limit = True
                continue
            max_nodes, cancel_requested, next_observer, next_pause_limit = yield _node_limit_result(
                nodes, frontier, explored_nodes, generated_nodes, max_frontier, expanded_nodes,
                on_pause=on_pause, active_entry=active_entry, during_expansion=False,
                pause_frontier_limit=pause_frontier_limit,
            )
            if next_observer is not _KEEP_PAUSE_OBSERVER:
                on_pause = next_observer
                pause_frontier_limit = next_pause_limit
            if cancel_requested is not None and cancel_requested():
                return SolveResult(False, [], explored_nodes, generated_nodes, max_frontier, "cancelled", expanded_nodes)

        legal_moves = _ordered_moves(current.generate_legal_moves(), node.state_key, node.move)
        expanded_nodes += 1
        if foundation_stats is not None:
            spades, hearts, clubs, diamonds = node.state_key[2]
            cards = len(spades) + len(hearts) + len(clubs) + len(diamonds)
            if cards > peak_cards:
                peak_cards = cards
                foundation_stats.peak_cards = cards
                foundation_stats.first_peak_expansion = expanded_nodes
        _notify_expand(observer, node_idx, current, node.state_key, node.depth, legal_moves)
        # Observers still receive every probed move and its position-specific child key.
        equivalent_moves = set() if collapse_symmetries and share_untouched_piles else None

        for move in legal_moves:
            if len(nodes) >= max_nodes:
                if not resumable:
                    reached_node_limit = True
                    break
                max_nodes, cancel_requested, next_observer, next_pause_limit = yield _node_limit_result(
                    nodes, frontier, explored_nodes, generated_nodes, max_frontier, expanded_nodes,
                    on_pause=on_pause, active_entry=active_entry, during_expansion=True,
                    pause_frontier_limit=pause_frontier_limit,
                )
                if next_observer is not _KEEP_PAUSE_OBSERVER:
                    on_pause = next_observer
                    pause_frontier_limit = next_pause_limit
                if cancel_requested is not None and cancel_requested():
                    return SolveResult(False, [], explored_nodes, generated_nodes, max_frontier, "cancelled", expanded_nodes)

            if equivalent_moves is not None and _is_redundant_destination(move, node.state_key[0], equivalent_moves):
                continue
            child = current._clone_search_layout(move) if share_untouched_piles else current._clone_search_layout()
            child_depth = node.depth + 1
            applied = child._apply_legal_move(move) if use_validated_moves else child.apply_move(move)
            if not applied:
                _notify(observer, "on_child", node_idx, move, None, child_depth, False, False)
                continue

            if type(child) is FreeCellGame:
                key = child._state_key_after_search_move(node.state_key, move)
            else:
                key = child._state_key_after_search_move(node.state_key)
            identity = symmetric_state_key(key) if collapse_symmetries else key
            previous_idx = seen.get(identity)
            if previous_idx is not None:
                previous = nodes[previous_idx]
                if not collapse_symmetries or previous.depth <= child_depth:
                    _notify(observer, "on_child", node_idx, move, key, child_depth, True, True)
                    continue
                # Mark the older queue entry when a shorter route leaves more depth budget.
                previous.superseded = True

            _notify(observer, "on_child", node_idx, move, key, child_depth, False, True)
            generated_nodes += 1
            child_idx = len(nodes)
            seen[identity] = child_idx
            nodes.append(_SearchNode(child, key, node_idx, move, child_depth))

            if child.is_won():
                return _finish(SolveResult(
                    True,
                    _rebuild_path(nodes, child_idx),
                    explored_nodes,
                    generated_nodes,
                    max_frontier,
                    "won",
                    expanded_nodes=expanded_nodes,
                ), observer)

            heapq.heappush(
                frontier,
                (score_state(key, child_depth), child_depth, next(sequence), child_idx),
            )
            max_frontier = max(max_frontier, len(frontier))

    if reached_node_limit:
        reason = "max_nodes_exceeded"
    elif reached_depth_limit:
        reason = "max_depth_exceeded"
    else:
        reason = "frontier_exhausted"
    return _finish(SolveResult(False, [], explored_nodes, generated_nodes, max_frontier, reason, expanded_nodes), observer)


def _node_limit_result(
    nodes, frontier, explored_nodes, generated_nodes, max_frontier, expanded_nodes, *,
    on_pause, active_entry, during_expansion, pause_frontier_limit=None,
):
    # A bounded solve drains these entries without expanding them. Keep them for the continuation.
    pending_nodes = sum(not nodes[node_idx].superseded for _, _, _, node_idx in frontier)
    if on_pause is not None:
        live_entries = (entry for entry in frontier if not nodes[entry[3]].superseded)
        ordered = sorted(live_entries) if pause_frontier_limit is None else heapq.nsmallest(pause_frontier_limit, live_entries)
        snapshot = tuple(_pending_search_node(nodes, entry) for entry in ordered)
        on_pause(SearchPause(expanded_nodes, _pending_search_node(nodes, active_entry), during_expansion, snapshot))
    return SolveResult(False, [], explored_nodes + pending_nodes, generated_nodes, max_frontier, "max_nodes_exceeded", expanded_nodes)


def _pending_search_node(nodes, entry):
    priority, depth, _, node_id = entry
    return PendingSearchNode(node_id, nodes[node_id].state_key, depth, priority)


def _is_redundant_destination(move: Move, columns: tuple, representatives: set) -> bool:
    if move.move_type in (MoveType.COL_TO_COL, MoveType.FREE_TO_COL):
        if columns[move.to_idx]:
            return False
        if move.move_type == MoveType.COL_TO_COL and move.count == len(columns[move.from_idx]):
            # Relocating an entire column to an empty slot leaves the same canonical state.
            return True
    elif move.move_type != MoveType.COL_TO_FREE:
        return False

    # For the same source and count, retain the first empty destination in search order.
    key = (move.move_type, move.from_idx, move.count)
    if key in representatives:
        return True
    representatives.add(key)
    return False


def _notify(observer, method_name: str, *args) -> None:
    if observer is None:
        return
    callback = _observer_callback(observer, method_name)
    if callback is None:
        return
    callback(*args)


def _notify_expand(observer, node_id: int, game: FreeCellGame, state_key: tuple, depth: int, legal_moves: List[Move]) -> None:
    callback = _observer_callback(observer, "on_expand_state")
    if callback is not None:
        callback(node_id, game.clone(), depth, list(legal_moves))
        return
    _notify(observer, "on_expand", node_id, state_key, depth, legal_moves)


def _observer_callback(observer, method_name: str):
    if observer is None:
        return None
    callback = getattr(observer, method_name, None)
    if callback is None and isinstance(observer, dict):
        callback = observer.get(method_name)
    return callback


def _finish(result: SolveResult, observer=None) -> SolveResult:
    if result.solved:
        _notify(observer, "on_solution", list(result.moves))
    _notify(observer, "on_finish", result)
    return result


def _rebuild_path(nodes: List[_SearchNode], node_idx: int) -> List[Move]:
    moves = []
    while node_idx is not None:
        node = nodes[node_idx]
        if node.move is not None:
            moves.append(node.move)
        node_idx = node.parent_idx
    moves.reverse()
    return moves


def _ordered_moves(moves: List[Move], state_key=None, previous_move: Optional[Move] = None) -> List[Move]:
    return sorted(moves, key=lambda move: _move_priority(move, state_key, previous_move))


def _move_priority(move: Move, state_key=None, previous_move: Optional[Move] = None):
    if move.move_type == MoveType.FREE_TO_HOME:
        group = 0
    elif move.move_type == MoveType.COL_TO_HOME:
        group = 1
    elif move.move_type == MoveType.FREE_TO_COL:
        group = 2
    elif move.move_type == MoveType.COL_TO_COL:
        group = 3
    else:
        group = 4

    source_emptied = 0
    target_empty = 0
    reveal_score = 0
    free_release = 0
    reverse_penalty = _reverse_move_penalty(move, previous_move)

    if state_key is not None:
        columns_key, free_cells_key, _ = state_key
        if move.move_type == MoveType.COL_TO_COL:
            source = columns_key[move.from_idx]
            target = columns_key[move.to_idx]
            source_emptied = int(len(source) == move.count)
            target_empty = int(len(target) == 0)
            reveal_score = _revealed_card_score(source, move.count)
        elif move.move_type == MoveType.COL_TO_FREE:
            source = columns_key[move.from_idx]
            source_emptied = int(len(source) == 1)
            reveal_score = _revealed_card_score(source, 1)
        elif move.move_type == MoveType.FREE_TO_COL:
            target = columns_key[move.to_idx]
            target_empty = int(len(target) == 0)
            free_release = int(free_cells_key[move.from_idx] is not None)

    target_empty_penalty = target_empty if move.move_type in (MoveType.COL_TO_COL, MoveType.FREE_TO_COL) else 0
    return (
        group,
        reverse_penalty,
        target_empty_penalty,
        -free_release,
        -source_emptied,
        -move.count,
        -reveal_score,
        move.from_idx,
        -1 if move.to_idx is None else move.to_idx,
    )


def _column_score(column) -> tuple[int, int]:
    last = len(column) - 1
    buried = 0
    for idx, card in enumerate(column[:-1]):
        buried += (15 - card[1]) * (last - idx)
    return _movable_suffix_length(column), buried


def _state_score(state_key, depth: int, *, score_column=_column_score):
    columns_key, free_cells_key, home_cells_key = state_key
    home_cards = sum(len(stack) for stack in home_cells_key)
    free_used = sum(1 for cell in free_cells_key if cell is not None)
    empty_columns = sequence_score = max_sequence = buried_low_penalty = 0
    for column in columns_key:
        if not column:
            empty_columns += 1
            continue
        length, buried = score_column(column)
        sequence_score += length * length
        max_sequence = max(max_sequence, length)
        buried_low_penalty += buried
    next_home_blockers = _next_home_blocker_penalty(columns_key, free_cells_key, home_cells_key)
    return (
        52 - home_cards,
        next_home_blockers,
        buried_low_penalty,
        free_used,
        -empty_columns,
        -sequence_score,
        -max_sequence,
        depth,
    )


def _buried_first_state_score(state_key, depth: int, *, score_column=_column_score):
    home_remaining, next_home_blockers, buried_low_penalty, *other = _state_score(state_key, depth, score_column=score_column)
    return home_remaining, buried_low_penalty, next_home_blockers, *other


def _reverse_move_penalty(move: Move, previous_move: Optional[Move]) -> int:
    if previous_move is None:
        return 0
    if (
        previous_move.move_type == MoveType.COL_TO_FREE
        and move.move_type == MoveType.FREE_TO_COL
        and previous_move.from_idx == move.to_idx
        and previous_move.to_idx == move.from_idx
    ):
        return 1
    if (
        previous_move.move_type == MoveType.FREE_TO_COL
        and move.move_type == MoveType.COL_TO_FREE
        and previous_move.to_idx == move.from_idx
        and previous_move.from_idx == move.to_idx
    ):
        return 1
    if (
        previous_move.move_type == MoveType.COL_TO_COL
        and move.move_type == MoveType.COL_TO_COL
        and previous_move.from_idx == move.to_idx
        and previous_move.to_idx == move.from_idx
        and previous_move.count == move.count
    ):
        return 1
    return 0


def _revealed_card_score(source_column, count: int) -> int:
    if len(source_column) <= count:
        return 20
    card = source_column[-count - 1]
    return 15 - card[1]


def _movable_suffix_length(column) -> int:
    if not column:
        return 0
    length = 1
    for idx in range(len(column) - 2, -1, -1):
        if not _is_valid_sequence_pair(column[idx], column[idx + 1]):
            break
        length += 1
    return length


def _next_home_blocker_penalty(columns_key, free_cells_key, home_cells_key) -> int:
    penalty = 0
    next_home_cards = {
        suit_name: len(home_stack) + 1
        for suit_name, home_stack in zip(("SPADES", "HEARTS", "CLUBS", "DIAMONDS"), home_cells_key)
        if len(home_stack) < 13
    }
    free_cards = {card for card in free_cells_key if card is not None}

    for suit_name, value in next_home_cards.items():
        needed = (suit_name, value)
        if needed in free_cards:
            continue
        for column in columns_key:
            if needed in column:
                idx = column.index(needed)
                penalty += len(column) - idx - 1
                break
    return penalty


def _is_valid_sequence_pair(upper, lower) -> bool:
    return upper[1] == lower[1] + 1 and _card_color(upper) != _card_color(lower)


def _card_color(card) -> str:
    return "red" if card[0] in ("HEARTS", "DIAMONDS") else "black"
