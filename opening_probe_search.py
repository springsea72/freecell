"""Probe opening successors, then continue one of the paused searches."""

from dataclasses import dataclass, field
from itertools import islice

from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from solver import FoundationStats, PendingSearchNode, SearchContinuation, SolveResult, solve_with_continuation


FIRST_PROBE_NODES = 20
SECOND_PROBE_NODES = 50
ADVANCE = 2
OPENING_CANDIDATE_LIMIT = 8
PROBE_DEPTH = INITIAL_DEPTH - 1


@dataclass
class OpeningProbe:
    position: int
    result: SolveResult
    pending: PendingSearchNode | None
    source: str | None
    foundation_peak: tuple[int | None, int | None] | None = None
    value: float | None = None


@dataclass(frozen=True)
class OpeningProbeSearch:
    first: list[OpeningProbe]
    second: list[OpeningProbe]
    phase: str
    chosen: int | None
    limit: int | None
    result: SolveResult | None
    spent: int
    expanded: int
    continuation: SearchContinuation | None = field(default=None, repr=False, compare=False)
    unpromoted_continuations: dict[int, SearchContinuation] = field(default_factory=dict, repr=False, compare=False)


def paused_opening_node(result, pauses):
    if (result.reason == "max_nodes_exceeded") != bool(pauses) or len(pauses) > 1:
        raise ValueError("probe result disagrees with its pause snapshot")
    if not pauses:
        return None, None
    pause = pauses[0]
    if pause.expanded_nodes != result.expanded_nodes:
        raise ValueError("pause does not match the measured probe")
    if pause.during_expansion:
        return (pause.frontier[0], "heap_head") if pause.frontier else (pause.active, "active_remainder")
    return pause.active, "active"


def _pending_scores(pending, budget, score_nodes, searches, pause_scorers):
    pause_scorer = pause_scorers.get(budget)
    if pause_scorer is None:
        return score_nodes(budget, [attempt.pending for attempt in pending])
    return pause_scorer([searches[attempt.position][1][0] for attempt in pending])


def _rank_pending(attempts, budget, score_nodes, searches, pause_scorers, *, probe_scorer=None):
    pending = [attempt for attempt in attempts if attempt.pending is not None]
    scores = (_pending_scores(pending, budget, score_nodes, searches, pause_scorers) if probe_scorer is None
              else probe_scorer(pending))
    for attempt, value in zip(pending, scores, strict=True):
        attempt.value = value
    return sorted(pending, key=lambda attempt: (-attempt.value, attempt.position))


def score_opening_promotion(ranked, advance, score, *, preserve_frozen_leader):
    """Score pending first probes in shortlist order and choose the finalists."""
    if type(advance) is not int or not 1 <= advance <= OPENING_CANDIDATE_LIMIT:
        raise ValueError("the number of finalists must fit the opening shortlist")
    ordered = sorted(ranked, key=lambda probe: probe.position)
    values = {probe.position: value for probe, value in zip(ordered, score([probe.pending for probe in ordered]), strict=True)}

    def by_score(probe):
        return -values[probe.position], probe.position

    if preserve_frozen_leader:
        if len(ranked) < ADVANCE:
            return ranked, values
        partners = sorted(ranked[1:], key=by_score)[:advance - 1]
        return (ranked[0], *partners), values
    return sorted(ranked, key=by_score)[:advance], values


def score_joint_opening_finalists(positions, earlier, later):
    """Rank by the worse of the two ranks, then the earlier rank and shortlist order."""
    def ranks(scores):
        ordered = sorted(zip(positions, scores, strict=True), key=lambda pair: (-pair[1], pair[0]))
        return {position: rank for rank, (position, _) in enumerate(ordered, 1)}

    first, second = ranks(earlier), ranks(later)
    ordered = sorted(positions, key=lambda position: (max(first[position], second[position]), first[position], position))
    values = {position: -rank for rank, position in enumerate(ordered, 1)}
    return [values[position] for position in positions]


def search_opening_probes(boards, score_nodes, *, pause_scorers=None, first_probe_nodes=FIRST_PROBE_NODES,
                          second_probe_nodes=SECOND_PROBE_NODES, advance=ADVANCE, cancel_requested=None,
                          retain_continuation=False, retain_unpromoted=False, preferred_finalist=None, finalist_scorer=None,
                          fallback_nodes=FALLBACK_NODES, promote_finalists=None, finalist_score_at=None,
                          combine_finalist_scores=None):
    """Probe and resume one finalist.

    A finalist scorer receives only pending second probes, with their original
    shortlist positions, and returns scores in that order. With finalist_score_at,
    it receives the earlier observations of those same queues. The queues still
    run to the second limit before a finalist can be selected.
    A combiner receives positions and both sets of scores in the same order.
    A promotion callback selects the same number of queues from the ranked
    pending first probes as the default selection would promote.
    """
    if type(advance) is not int or not 1 <= advance <= OPENING_CANDIDATE_LIMIT:
        raise ValueError("the number of finalists must fit the opening shortlist")
    if type(first_probe_nodes) is not int or first_probe_nodes < 1:
        raise ValueError("the first probe needs a positive integer node limit")
    if type(fallback_nodes) is not int or fallback_nodes < 1:
        raise ValueError("the fallback budget must be a positive integer")
    if (type(second_probe_nodes) is not int or second_probe_nodes <= first_probe_nodes
            or (OPENING_CANDIDATE_LIMIT - advance) * first_probe_nodes + advance * second_probe_nodes >= fallback_nodes):
        raise ValueError("the second probe must leave room for the final continuation")
    if finalist_score_at is not None and (finalist_scorer is None or type(finalist_score_at) is not int
                                          or not first_probe_nodes < finalist_score_at < second_probe_nodes):
        raise ValueError("an earlier finalist scoring limit requires a scorer and must lie between the probes")
    if combine_finalist_scores is not None and finalist_score_at is None:
        raise ValueError("combining finalist scores requires an earlier scoring limit")
    first, second, searches = [], [], []
    earlier_finalists = {}
    spent = expanded = 0
    pause_scorers = {} if pause_scorers is None else pause_scorers
    first_frontier_limit = 1 if pause_scorers.get(first_probe_nodes) is None else None
    second_frontier_limit = 1 if pause_scorers.get(second_probe_nodes) is None else None

    for position, board in enumerate(islice(boards, OPENING_CANDIDATE_LIMIT)):
        pauses = []
        stats = FoundationStats()
        result, queue = solve_with_continuation(
            board, first_probe_nodes, PROBE_DEPTH, collapse_symmetries=True,
            foundation_stats=stats, on_pause=pauses.append, cancel_requested=cancel_requested,
            pause_frontier_limit=first_frontier_limit,
        )
        if bool(pauses) != (queue is not None):
            raise ValueError("probe result disagrees with its resumable queue")
        node, source = paused_opening_node(result, pauses)
        first.append(OpeningProbe(position, result, node, source, (stats.peak_cards, stats.first_peak_expansion)))
        searches.append((queue, pauses))
        spent += first_probe_nodes
        expanded += result.expanded_nodes
        if result.solved or result.reason == "cancelled":
            phase = "first_probe_win" if result.solved else "cancelled"
            return OpeningProbeSearch(first, second, phase, position, first_probe_nodes, result, spent, expanded)

    ranked = _rank_pending(first, first_probe_nodes, score_nodes, searches, pause_scorers)
    promoted = ranked[:advance]
    if promote_finalists is not None:
        promoted = list(promote_finalists(tuple(ranked), advance))
        selected = {id(attempt) for attempt in promoted}
        if len(promoted) != min(len(ranked), advance) or len(selected) != len(promoted) or selected - {id(attempt) for attempt in ranked}:
            raise ValueError("promotion must select the original number of distinct pending queues")

    for attempt in promoted:
        position = attempt.position
        queue, pauses = searches[position]
        result = attempt.result
        if finalist_score_at is not None:
            pauses.clear()
            result = queue.resume(finalist_score_at, cancel_requested=cancel_requested, on_pause=pauses.append, pause_frontier_limit=1)
            earlier_node, earlier_source = paused_opening_node(result, pauses)
            if earlier_node is not None:
                earlier_finalists[position] = OpeningProbe(position, result, earlier_node, earlier_source)
        if result.reason == "max_nodes_exceeded":
            pauses.clear()
            result = queue.resume(second_probe_nodes, cancel_requested=cancel_requested, on_pause=pauses.append,
                                  pause_frontier_limit=second_frontier_limit)
        node, source = paused_opening_node(result, pauses)
        second.append(OpeningProbe(position, result, node, source))
        spent += second_probe_nodes - first_probe_nodes
        expanded += result.expanded_nodes - attempt.result.expanded_nodes
        if result.solved or result.reason == "cancelled":
            phase = "second_probe_win" if result.solved else "cancelled"
            return OpeningProbeSearch(first, second, phase, position, second_probe_nodes, result, spent, expanded)

    if not any(attempt.pending is not None for attempt in second):
        return OpeningProbeSearch(first, second, "exhausted", None, None, None, spent, expanded)
    score_finalists = finalist_scorer
    if finalist_score_at is not None:
        def score_finalists(pending):
            earlier = finalist_scorer([earlier_finalists[attempt.position] for attempt in pending])
            if combine_finalist_scores is None:
                return earlier
            later = _pending_scores(pending, second_probe_nodes, score_nodes, searches, pause_scorers)
            return combine_finalist_scores([attempt.position for attempt in pending], earlier, later)

    finalists = _rank_pending(second, second_probe_nodes, score_nodes, searches, pause_scorers, probe_scorer=score_finalists)
    preferred = preferred_finalist(first) if preferred_finalist is not None else None
    best = next((attempt for attempt in finalists if attempt.position == preferred), finalists[0])
    queue, pauses = searches[best.position]
    limit = second_probe_nodes + fallback_nodes - spent
    result = queue.resume(limit, cancel_requested=cancel_requested, on_pause=None)
    expanded += result.expanded_nodes - best.result.expanded_nodes
    phase = "cancelled" if result.reason == "cancelled" else "continuation"
    continuation = queue if retain_continuation and result.reason == "max_nodes_exceeded" else None
    pauses.clear()
    unpromoted = {}
    if retain_unpromoted and result.reason == "max_nodes_exceeded":
        promoted = {attempt.position for attempt in second}
        for position, (paused_queue, snapshots) in enumerate(searches):
            if paused_queue is not None and position not in promoted:
                snapshots.clear()
                unpromoted[position] = paused_queue
    return OpeningProbeSearch(first, second, phase, best.position, limit, result, fallback_nodes, expanded,
                              continuation=continuation, unpromoted_continuations=unpromoted)
