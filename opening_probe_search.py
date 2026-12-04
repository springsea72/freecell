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
    intermediate: list[OpeningProbe] = field(default_factory=list)
    finalist_continuations: dict[int, SearchContinuation] = field(default_factory=dict, repr=False, compare=False)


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


def _sample_finalist(position, searches, limit, cancel_requested):
    queue, pauses = searches[position]
    pauses.clear()
    result = queue.resume(limit, cancel_requested=cancel_requested, on_pause=pauses.append, pause_frontier_limit=1)
    node, source = paused_opening_node(result, pauses)
    return OpeningProbe(position, result, node, source)


def search_opening_probes(boards, score_nodes, *, pause_scorers=None, first_probe_nodes=FIRST_PROBE_NODES,
                          second_probe_nodes=SECOND_PROBE_NODES, advance=ADVANCE, cancel_requested=None,
                          retain_continuation=False, retain_unpromoted=False, preferred_finalist=None, finalist_scorer=None,
                          fallback_nodes=FALLBACK_NODES, promote_finalists=None, finalist_score_at=None,
                          combine_finalist_scores=None, intermediate_advance=None, intermediate_scorer=None,
                          pause_at_finalists=False, continue_after_first_probe=None, continue_after_finalist_probe=None,
                          preview_nodes=(), continue_after_preview=None, select_after_first_probe=None):
    """Probe and resume one finalist.

    A finalist scorer receives only pending second probes, with their original
    shortlist positions, and returns scores in that order. With finalist_score_at,
    it receives the earlier observations of those same queues. The queues still
    run to the second limit before a finalist can be selected.
    A combiner receives positions and both sets of scores in the same order.
    A promotion callback selects the requested number of pending first probes.
    With intermediate_advance it selects that many for finalist_score_at. Keep
    its first surviving nomination and promote the highest-scored partners to
    the second probe. All intermediate work counts against the fallback budget.
    An explicit intermediate_scorer ranks all surviving nominations together
    and need not be used for the later finalist decision.
    With pause_at_finalists, return the ranked winner and all live finalist
    queues before spending any of the remaining continuation budget. Include
    the earlier scoring samples even when each finalist was probed in order.
    After every first probe has completed without a win or cancellation,
    continue_after_first_probe receives the scored probes in shortlist order,
    allocated nodes and expanded nodes. Returning false stops before promotion.
    Returning true continues with the same live queues.
    select_after_first_probe receives those same observations and can name a
    pending shortlist position to resume with the remaining budget. Returning
    None keeps the ordinary promotion and finalist probes.
    With preview_nodes, bring every opening to each smaller limit before the
    ordinary first probe. At each preview, continue_after_preview receives the
    limit, scored probes in shortlist order, allocated nodes and expanded nodes.
    Returning false stops there; continuing spends only the additional budget.
    With a finalist scoring limit, continue_after_finalist_probe receives both
    the first and earlier finalist probes, allocated nodes and expanded nodes.
    Returning false stops before the later finalist probes. Continuing uses
    the same queues and runs the usual finalist scoring.
    """
    if type(advance) is not int or not 1 <= advance <= OPENING_CANDIDATE_LIMIT:
        raise ValueError("the number of finalists must fit the opening shortlist")
    if type(first_probe_nodes) is not int or first_probe_nodes < 1:
        raise ValueError("the first probe needs a positive integer node limit")
    preview_nodes = tuple(preview_nodes)
    if (any(type(limit) is not int or not 0 < limit < first_probe_nodes for limit in preview_nodes)
            or any(left >= right for left, right in zip(preview_nodes, preview_nodes[1:]))):
        raise ValueError("preview limits must increase strictly below the first probe")
    if continue_after_preview is not None and not preview_nodes:
        raise ValueError("a preview decision requires a preview limit")
    if type(fallback_nodes) is not int or fallback_nodes < 1:
        raise ValueError("the fallback budget must be a positive integer")
    if (type(second_probe_nodes) is not int or second_probe_nodes <= first_probe_nodes
            or (OPENING_CANDIDATE_LIMIT - advance) * first_probe_nodes + advance * second_probe_nodes >= fallback_nodes):
        raise ValueError("the second probe must leave room for the final continuation")
    if finalist_score_at is not None and ((finalist_scorer is None and intermediate_scorer is None)
                                          or type(finalist_score_at) is not int
                                          or not first_probe_nodes < finalist_score_at < second_probe_nodes):
        raise ValueError("an earlier finalist scoring limit requires a scorer and must lie between the probes")
    if combine_finalist_scores is not None and (finalist_score_at is None or finalist_scorer is None):
        raise ValueError("combining finalist scores requires an earlier scoring limit")
    if continue_after_finalist_probe is not None and finalist_score_at is None:
        raise ValueError("a finalist probe decision requires an earlier scoring limit")
    if intermediate_scorer is not None and intermediate_advance is None:
        raise ValueError("an intermediate scorer requires an intermediate width")
    if intermediate_advance is not None and (
        type(intermediate_advance) is not int or not advance <= intermediate_advance <= OPENING_CANDIDATE_LIMIT
        or finalist_score_at is None
    ):
        raise ValueError("the intermediate width must cover the finalists and have an earlier scoring limit")
    width = advance if intermediate_advance is None else intermediate_advance
    if intermediate_advance is not None:
        allocation = (OPENING_CANDIDATE_LIMIT * first_probe_nodes + width * (finalist_score_at - first_probe_nodes)
                      + advance * (second_probe_nodes - finalist_score_at))
        if allocation >= fallback_nodes:
            raise ValueError("the intermediate probes must leave room for the final continuation")
    first, intermediate, second, searches = [], [], [], []
    earlier_finalists = {}
    spent = expanded = 0
    pause_scorers = {} if pause_scorers is None else pause_scorers
    initial_limit = preview_nodes[0] if preview_nodes else first_probe_nodes
    first_frontier_limit = 1 if pause_scorers.get(initial_limit) is None else None
    second_frontier_limit = 1 if pause_scorers.get(second_probe_nodes) is None else None
    opening_stats = []

    for position, board in enumerate(islice(boards, OPENING_CANDIDATE_LIMIT)):
        pauses = []
        stats = FoundationStats()
        result, queue = solve_with_continuation(
            board, initial_limit, PROBE_DEPTH, collapse_symmetries=True,
            foundation_stats=stats, on_pause=pauses.append, cancel_requested=cancel_requested,
            pause_frontier_limit=first_frontier_limit,
        )
        if bool(pauses) != (queue is not None):
            raise ValueError("probe result disagrees with its resumable queue")
        node, source = paused_opening_node(result, pauses)
        first.append(OpeningProbe(position, result, node, source, (stats.peak_cards, stats.first_peak_expansion)))
        searches.append((queue, pauses))
        if preview_nodes:
            opening_stats.append(stats)
        spent += initial_limit
        expanded += result.expanded_nodes
        if result.solved or result.reason == "cancelled":
            phase = "first_probe_win" if result.solved else "cancelled"
            return OpeningProbeSearch(first, second, phase, position, initial_limit, result, spent, expanded)

    for current_limit, next_limit in zip(preview_nodes, (*preview_nodes[1:], first_probe_nodes)):
        if continue_after_preview is not None:
            _rank_pending(first, current_limit, score_nodes, searches, pause_scorers)
            if not continue_after_preview(current_limit, tuple(first), spent, expanded):
                return OpeningProbeSearch(first, second, "preview_probe_stop", None, current_limit, None, spent, expanded)
        advanced = []
        frontier_limit = 1 if pause_scorers.get(next_limit) is None else None
        for prior, stats in zip(first, opening_stats, strict=True):
            position = prior.position
            queue, pauses = searches[position]
            result = prior.result
            if queue is not None:
                pauses.clear()
                result = queue.resume(next_limit, cancel_requested=cancel_requested, on_pause=pauses.append,
                                      pause_frontier_limit=frontier_limit)
                if result.reason != "max_nodes_exceeded":
                    searches[position] = None, pauses
            node, source = paused_opening_node(result, pauses)
            advanced.append(OpeningProbe(position, result, node, source, (stats.peak_cards, stats.first_peak_expansion)))
            spent += next_limit - current_limit
            expanded += result.expanded_nodes - prior.result.expanded_nodes
            if result.solved or result.reason == "cancelled":
                phase = "first_probe_win" if result.solved else "cancelled"
                return OpeningProbeSearch(advanced, second, phase, position, next_limit, result, spent, expanded)
        first = advanced

    ranked = _rank_pending(first, first_probe_nodes, score_nodes, searches, pause_scorers)
    if continue_after_first_probe is not None and not continue_after_first_probe(tuple(first), spent, expanded):
        return OpeningProbeSearch(first, second, "first_probe_stop", None, first_probe_nodes, None, spent, expanded)
    if select_after_first_probe is not None:
        position = select_after_first_probe(tuple(first), spent, expanded)
        if position is not None:
            if type(position) is not int or not any(probe.position == position for probe in ranked):
                raise ValueError("the first-probe selection must identify a pending shortlist position")
            queue, _ = searches[position]
            limit = first_probe_nodes + fallback_nodes - spent
            result = queue.resume(limit, cancel_requested=cancel_requested, on_pause=None)
            expanded += result.expanded_nodes - first[position].result.expanded_nodes
            phase = "cancelled" if result.reason == "cancelled" else "first_probe_continuation"
            continuation = queue if retain_continuation and result.reason == "max_nodes_exceeded" else None
            unpromoted = {}
            if retain_unpromoted and result.reason == "max_nodes_exceeded":
                unpromoted = {probe.position: searches[probe.position][0] for probe in ranked if probe.position != position}
            return OpeningProbeSearch(first, second, phase, position, limit, result, fallback_nodes, expanded,
                                      continuation=continuation, unpromoted_continuations=unpromoted)
    promoted = ranked[:width]
    if promote_finalists is not None:
        promoted = list(promote_finalists(tuple(ranked), width))
        selected = {id(attempt) for attempt in promoted}
        if len(promoted) != min(len(ranked), width) or len(selected) != len(promoted) or selected - {id(attempt) for attempt in ranked}:
            raise ValueError("promotion must select the original number of distinct pending queues")

    completed_probe_limit = first_probe_nodes
    sampled = {}
    if intermediate_advance is not None or continue_after_finalist_probe is not None:
        completed_probe_limit = finalist_score_at
        for attempt in promoted:
            sample = _sample_finalist(attempt.position, searches, finalist_score_at, cancel_requested)
            intermediate.append(sample)
            spent += finalist_score_at - first_probe_nodes
            expanded += sample.result.expanded_nodes - attempt.result.expanded_nodes
            if sample.result.solved or sample.result.reason == "cancelled":
                phase = "intermediate_probe_win" if sample.result.solved else "cancelled"
                return OpeningProbeSearch(first, second, phase, sample.position, finalist_score_at, sample.result, spent, expanded,
                                          intermediate=intermediate)
        sampled = {attempt.position: attempt for attempt in intermediate}
        if continue_after_finalist_probe is not None and not continue_after_finalist_probe(
            tuple(first), tuple(intermediate), spent, expanded,
        ):
            return OpeningProbeSearch(first, second, "finalist_probe_stop", None, finalist_score_at, None, spent, expanded,
                                      intermediate=intermediate)
        surviving = [attempt for attempt in intermediate if attempt.pending is not None]
        earlier_finalists = {attempt.position: attempt for attempt in surviving}

    if intermediate_advance is not None:
        if surviving:
            score_intermediate = intermediate_scorer if intermediate_scorer is not None else finalist_scorer
            for attempt, score in zip(surviving, score_intermediate(surviving), strict=True):
                attempt.value = score
            if intermediate_scorer is None:
                leader, *partners = surviving
                partners.sort(key=lambda attempt: (-attempt.value, attempt.position))
                promoted = [leader, *partners[:advance - 1]]
            else:
                promoted = sorted(surviving, key=lambda attempt: (-attempt.value, attempt.position))[:advance]
        else:
            promoted = []

    for attempt in promoted:
        position = attempt.position
        queue, pauses = searches[position]
        start = sampled.get(position, attempt).result
        result = start
        if finalist_score_at is not None and completed_probe_limit == first_probe_nodes:
            sample = _sample_finalist(position, searches, finalist_score_at, cancel_requested)
            result = sample.result
            if sample.pending is not None:
                earlier_finalists[position] = sample
        if result.reason == "max_nodes_exceeded":
            pauses.clear()
            result = queue.resume(second_probe_nodes, cancel_requested=cancel_requested, on_pause=pauses.append,
                                  pause_frontier_limit=second_frontier_limit)
        node, source = paused_opening_node(result, pauses)
        second.append(OpeningProbe(position, result, node, source))
        spent += second_probe_nodes - completed_probe_limit
        expanded += result.expanded_nodes - start.expanded_nodes
        if result.solved or result.reason == "cancelled":
            phase = "second_probe_win" if result.solved else "cancelled"
            return OpeningProbeSearch(first, second, phase, position, second_probe_nodes, result, spent, expanded,
                                      intermediate=intermediate)

    if not any(attempt.pending is not None for attempt in second):
        return OpeningProbeSearch(first, second, "exhausted", None, None, None, spent, expanded, intermediate=intermediate)
    score_finalists = finalist_scorer
    if finalist_score_at is not None and finalist_scorer is not None:
        def score_finalists(pending):
            earlier = finalist_scorer([earlier_finalists[attempt.position] for attempt in pending])
            if combine_finalist_scores is None:
                return earlier
            later = _pending_scores(pending, second_probe_nodes, score_nodes, searches, pause_scorers)
            return combine_finalist_scores([attempt.position for attempt in pending], earlier, later)

    finalists = _rank_pending(second, second_probe_nodes, score_nodes, searches, pause_scorers, probe_scorer=score_finalists)
    preferred = preferred_finalist(first) if preferred_finalist is not None else None
    best = next((attempt for attempt in finalists if attempt.position == preferred), finalists[0])
    if pause_at_finalists:
        return OpeningProbeSearch(first, second, "finalist_pause", best.position, second_probe_nodes, best.result,
                                  spent, expanded, intermediate=intermediate or list(earlier_finalists.values()),
                                  finalist_continuations={attempt.position: searches[attempt.position][0] for attempt in finalists})
    queue, pauses = searches[best.position]
    limit = second_probe_nodes + fallback_nodes - spent
    result = queue.resume(limit, cancel_requested=cancel_requested, on_pause=None)
    expanded += result.expanded_nodes - best.result.expanded_nodes
    phase = "cancelled" if result.reason == "cancelled" else "continuation"
    continuation = queue if retain_continuation and result.reason == "max_nodes_exceeded" else None
    pauses.clear()
    unpromoted = {}
    if retain_unpromoted and result.reason == "max_nodes_exceeded":
        promoted = {attempt.position for attempt in (*intermediate, *second)}
        for position, (paused_queue, snapshots) in enumerate(searches):
            if paused_queue is not None and position not in promoted:
                snapshots.clear()
                unpromoted[position] = paused_queue
    return OpeningProbeSearch(first, second, phase, best.position, limit, result, fallback_nodes, expanded,
                              continuation=continuation, unpromoted_continuations=unpromoted, intermediate=intermediate)
