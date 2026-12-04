from dataclasses import replace
import unittest
from unittest.mock import patch

from game_model import Card, FreeCellGame, Suit
from opening_probe_search import (
    FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES, paused_opening_node, score_joint_opening_finalists, search_opening_probes,
)
from solver import _node_limit_result, solve, solve_with_continuation


class OpeningProbeContinuationTests(unittest.TestCase):
    def setUp(self):
        deal = FreeCellGame(seed=6074)
        moves = deal.generate_legal_moves()
        self.children = []
        for move in [moves[30], *moves[:7]]:
            child = deal.clone()
            self.assertTrue(child.apply_move(move))
            self.children.append(child)

    @staticmethod
    def _score(_stage, nodes):
        return [0.0] * len(nodes)

    def test_retains_the_selected_paused_queue_only_when_requested(self):
        ordinary = search_opening_probes(self.children, self._score)
        saved = search_opening_probes(self.children, self._score, retain_continuation=True)
        self.assertEqual(ordinary, saved)
        self.assertEqual((0, 1080, "max_nodes_exceeded"), (saved.chosen, saved.limit, saved.result.reason))
        self.assertIsNone(ordinary.continuation)
        self.assertIsNotNone(saved.continuation)
        continued = saved.continuation.resume(1145)
        self.assertTrue(continued.solved)
        self.assertEqual(solve(self.children[0], 1145, PROBE_DEPTH, collapse_symmetries=True), continued)

    def test_solved_or_cancelled_branch_does_not_retain_a_queue(self):
        won = search_opening_probes(self.children[:1], self._score, retain_continuation=True, retain_unpromoted=True)
        self.assertTrue(won.result.solved)
        self.assertIsNone(won.continuation)
        self.assertEqual({}, won.unpromoted_continuations)
        cancelled = search_opening_probes(self.children, self._score, cancel_requested=lambda: True,
                                         retain_continuation=True, retain_unpromoted=True)
        self.assertEqual("cancelled", cancelled.phase)
        self.assertIsNone(cancelled.continuation)
        self.assertEqual({}, cancelled.unpromoted_continuations)

    def test_retains_only_untouched_first_probe_queues_when_requested(self):
        ordinary = search_opening_probes(self.children, self._score)
        saved = search_opening_probes(self.children, self._score, retain_unpromoted=True)
        self.assertEqual(ordinary, saved)
        self.assertEqual({}, ordinary.unpromoted_continuations)
        self.assertIsNone(saved.continuation)
        promoted = {attempt.position for attempt in saved.second}
        expected = {attempt.position for attempt in saved.first if attempt.pending is not None} - promoted
        self.assertTrue(expected)
        self.assertEqual(expected, set(saved.unpromoted_continuations))
        for position, queue in saved.unpromoted_continuations.items():
            self.assertEqual(solve(self.children[position], 1270, PROBE_DEPTH, collapse_symmetries=True), queue.resume(1270))

    def test_can_pause_after_ranking_with_each_finalist_queue_at_the_probe_limit(self):
        ordinary = search_opening_probes(self.children, self._score)
        paused = search_opening_probes(self.children, self._score, pause_at_finalists=True)
        self.assertEqual((ordinary.first, ordinary.second, ordinary.chosen), (paused.first, paused.second, paused.chosen))
        self.assertEqual(("finalist_pause", SECOND_PROBE_NODES, 220), (paused.phase, paused.limit, paused.spent))
        self.assertEqual({attempt.position for attempt in paused.second}, set(paused.finalist_continuations))
        self.assertFalse(ordinary.finalist_continuations)
        for position, cap in zip(paused.finalist_continuations, (450, 680), strict=True):
            resumed = paused.finalist_continuations[position].resume(cap, on_pause=None)
            self.assertEqual(solve(self.children[position], cap, PROBE_DEPTH, collapse_symmetries=True), resumed)

    def test_finalist_pause_exposes_earlier_scores_from_the_ordinary_probe_order(self):
        options = {
            "advance": 3, "second_probe_nodes": 120, "finalist_score_at": 40,
            "finalist_scorer": lambda probes: [float(probe.position) for probe in probes],
            "combine_finalist_scores": score_joint_opening_finalists,
        }
        ordinary = search_opening_probes(self.children, self._score, **options)
        paused = search_opening_probes(self.children, self._score, pause_at_finalists=True, **options)
        self.assertEqual("finalist_pause", paused.phase)
        self.assertEqual([probe.position for probe in paused.second], [probe.position for probe in paused.intermediate])
        self.assertEqual((ordinary.first, ordinary.second, ordinary.chosen), (paused.first, paused.second, paused.chosen))
        for probe in paused.intermediate:
            self.assertEqual(solve(self.children[probe.position], 40, PROBE_DEPTH, collapse_symmetries=True), probe.result)
        self.assertEqual(ordinary.result, paused.finalist_continuations[paused.chosen].resume(ordinary.limit))

    def test_prefers_only_a_live_finalist_without_changing_probes_or_budget(self):
        ordinary = search_opening_probes(self.children, self._score)
        fallback = search_opening_probes(self.children, self._score, preferred_finalist=lambda _first: 2)
        preferred = search_opening_probes(self.children, self._score, preferred_finalist=lambda _first: 1)
        self.assertEqual(ordinary, fallback)
        self.assertEqual((ordinary.first, ordinary.second, ordinary.limit, ordinary.spent),
                         (preferred.first, preferred.second, preferred.limit, preferred.spent))
        self.assertEqual(1, preferred.chosen)
        self.assertEqual(solve(self.children[1], ordinary.limit, PROBE_DEPTH, collapse_symmetries=True), preferred.result)

    def test_preference_is_not_consulted_when_a_first_probe_wins(self):
        child = FreeCellGame(deal=[[Card(Suit.SPADES, 13)], [], [], [], [], [], [], []])
        child.home_cells = {suit: [Card(suit, rank) for rank in range(1, 13 if suit is Suit.SPADES else 14)]
                            for suit in Suit}

        def unexpected(*_args):
            self.fail("an early win should not require a finalist")

        result = search_opening_probes((child,), self._score, preferred_finalist=unexpected,
                                       continue_after_first_probe=unexpected)
        self.assertEqual(("first_probe_win", 0, FIRST_PROBE_NODES), (result.phase, result.chosen, result.limit))

    def test_first_probe_decision_can_stop_before_promotion(self):
        seen = []

        def decide(first, spent, expanded):
            seen.append((first, spent, expanded))
            return False

        def unexpected(_ranked, _advance):
            self.fail("stopping after the first probes should skip promotion")

        result = search_opening_probes(self.children, self._score, continue_after_first_probe=decide,
                                       promote_finalists=unexpected)
        self.assertEqual("first_probe_stop", result.phase)
        self.assertEqual((None, FIRST_PROBE_NODES, None, []), (result.chosen, result.limit, result.result, result.second))
        self.assertEqual([(tuple(result.first), 8 * FIRST_PROBE_NODES, result.expanded)], seen)
        self.assertEqual([0.0] * 8, [probe.value for probe in result.first])

    def test_first_probe_decision_reuses_the_original_queues_when_continuing(self):
        ordinary = search_opening_probes(self.children, self._score)
        with patch("opening_probe_search.solve_with_continuation", wraps=solve_with_continuation) as start:
            continued = search_opening_probes(self.children, self._score, continue_after_first_probe=lambda *_args: True)
        self.assertEqual(ordinary, continued)
        self.assertEqual(len(self.children), start.call_count)

    def test_first_probe_selection_resumes_one_original_queue_with_the_balance(self):
        with patch("opening_probe_search.solve_with_continuation", wraps=solve_with_continuation) as start:
            result = search_opening_probes(self.children, self._score, select_after_first_probe=lambda *_args: 0,
                                           retain_continuation=True, retain_unpromoted=True)
        self.assertEqual(8, start.call_count)
        self.assertEqual(("first_probe_continuation", 0, 1110, 1250, []),
                         (result.phase, result.chosen, result.limit, result.spent, result.second))
        self.assertEqual(solve(self.children[0], 1110, PROBE_DEPTH, collapse_symmetries=True), result.result)
        self.assertEqual(result.result.expanded_nodes + sum(probe.result.expanded_nodes for probe in result.first[1:]),
                         result.expanded)
        self.assertIsNotNone(result.continuation)
        self.assertEqual(set(range(1, 8)), result.unpromoted_continuations.keys())

    def test_first_probe_selection_can_keep_promotion_or_reject_an_invalid_position(self):
        ordinary = search_opening_probes(self.children, self._score)
        self.assertEqual(ordinary, search_opening_probes(self.children, self._score,
                                                        select_after_first_probe=lambda *_args: None))
        for position in (True, -1, 8):
            with self.subTest(position=position), self.assertRaisesRegex(ValueError, "pending shortlist position"):
                search_opening_probes(self.children, self._score, select_after_first_probe=lambda *_args: position)

    def test_two_previews_resume_the_same_first_probe_queues(self):
        snapshots = []

        def decide(limit, probes, allocated, expanded):
            snapshots.append((limit, probes, allocated, expanded))
            return True

        ordinary = search_opening_probes(self.children, self._score)
        with patch("opening_probe_search.solve_with_continuation", wraps=solve_with_continuation) as start:
            staged = search_opening_probes(self.children, self._score, preview_nodes=(5, 10), continue_after_preview=decide)
        self.assertEqual(ordinary, staged)
        self.assertEqual(len(self.children), start.call_count)
        self.assertEqual([(5, 40), (10, 80)], [(limit, allocated) for limit, _, allocated, _ in snapshots])
        for limit, probes, _, expanded in snapshots:
            self.assertEqual(sum(probe.result.expanded_nodes for probe in probes), expanded)
            for probe in probes:
                self.assertEqual(solve(self.children[probe.position], limit, PROBE_DEPTH, collapse_symmetries=True), probe.result)

    def test_declined_preview_charges_only_its_cumulative_budget(self):
        for stop, spent in ((5, 40), (10, 80)):
            with self.subTest(stop=stop):
                reached = []

                def decide(limit, _probes, _allocated, _expanded):
                    reached.append(limit)
                    return limit != stop

                result = search_opening_probes(self.children, self._score, preview_nodes=(5, 10), continue_after_preview=decide)
                self.assertEqual([5] if stop == 5 else [5, 10], reached)
                self.assertEqual(("preview_probe_stop", stop, spent, [], None),
                                 (result.phase, result.limit, result.spent, result.second, result.chosen))

    def test_promotion_is_skipped_when_a_preview_wins(self):
        child = FreeCellGame(deal=[[Card(Suit.SPADES, 13)], [], [], [], [], [], [], []])
        child.home_cells = {suit: [Card(suit, rank) for rank in range(1, 13 if suit is Suit.SPADES else 14)] for suit in Suit}

        def unexpected(*_args):
            self.fail("a won preview should not need another decision")

        result = search_opening_probes((child,), self._score, preview_nodes=(5, 10), continue_after_preview=unexpected,
                                       promote_finalists=unexpected)
        self.assertEqual(("first_probe_win", 0, 5, 5), (result.phase, result.chosen, result.limit, result.spent))

    def test_finalist_probe_decision_can_stop_at_the_shared_checkpoint(self):
        observed = []

        def decide(first, finalists, spent, expanded):
            observed.append((first, finalists, spent, expanded))
            return False

        def late_scores(_attempts):
            self.fail("stopping at the finalist checkpoint should skip terminal scoring")

        result = search_opening_probes(
            self.children, self._score, advance=3, second_probe_nodes=120,
            finalist_score_at=40, finalist_scorer=late_scores, continue_after_finalist_probe=decide,
        )
        self.assertEqual(("finalist_probe_stop", None, 40, None, []),
                         (result.phase, result.chosen, result.limit, result.result, result.second))
        self.assertEqual([0, 1, 2], [probe.position for probe in result.intermediate])
        expansions = {probe.position: probe.result.expanded_nodes for probe in (*result.first, *result.intermediate)}
        self.assertEqual([(tuple(result.first), tuple(result.intermediate), 220, sum(expansions.values()))], observed)
        self.assertEqual((220, sum(expansions.values())), (result.spent, result.expanded))

    def test_finalist_probe_decision_keeps_original_queues_and_scores_on_continue(self):
        options = {
            "advance": 3, "second_probe_nodes": 120, "finalist_score_at": 40,
            "finalist_scorer": lambda probes: [float(probe.position) for probe in probes],
            "combine_finalist_scores": score_joint_opening_finalists,
        }
        ordinary = search_opening_probes(self.children, self._score, **options)
        with patch("opening_probe_search.solve_with_continuation", wraps=solve_with_continuation) as start:
            continued = search_opening_probes(
                self.children, self._score, continue_after_finalist_probe=lambda *_args: True, **options,
            )
        self.assertEqual(ordinary, replace(continued, intermediate=[]))
        self.assertEqual(len(self.children), start.call_count)
        for probe in continued.intermediate:
            self.assertEqual(solve(self.children[probe.position], 40, PROBE_DEPTH, collapse_symmetries=True), probe.result)

    def test_promotion_can_replace_a_queue_without_changing_the_budget(self):
        ordinary = search_opening_probes(self.children, self._score)

        def replace_second(ranked, advance):
            self.assertEqual(2, advance)
            return ranked[0], ranked[2]

        replaced = search_opening_probes(self.children, self._score, promote_finalists=replace_second)
        self.assertEqual([0, 2], [attempt.position for attempt in replaced.second])
        self.assertEqual((ordinary.first, ordinary.limit, ordinary.spent), (replaced.first, replaced.limit, replaced.spent))

    def test_promotion_rejects_duplicate_queues_and_count_changes(self):
        for promote in (lambda ranked, _advance: (ranked[0], ranked[0]), lambda ranked, _advance: ranked[:3]):
            with self.subTest(promote=promote), self.assertRaisesRegex(ValueError, "distinct pending queues"):
                search_opening_probes(self.children, self._score, promote_finalists=promote)

    def test_finalist_scorer_uses_original_positions_for_ties(self):
        def score(stage, nodes):
            self.assertEqual(stage, FIRST_PROBE_NODES)
            return list(range(len(nodes)))

        def score_finalists(attempts):
            self.assertEqual([7, 6], [attempt.position for attempt in attempts])
            self.assertTrue(all(attempt.pending is not None for attempt in attempts))
            return [0.0, 0.0]

        result = search_opening_probes(self.children, score, finalist_scorer=score_finalists)
        self.assertEqual((6, 1080), (result.chosen, result.limit))
        self.assertEqual(solve(self.children[6], result.limit, PROBE_DEPTH, collapse_symmetries=True), result.result)

    def test_earlier_finalist_scores_keep_the_later_probe_and_shared_budget(self):
        def score_finalists(attempts):
            self.assertEqual([0, 1, 2], [attempt.position for attempt in attempts])
            for attempt in attempts:
                pauses = []
                result, _ = solve_with_continuation(self.children[attempt.position], 40, PROBE_DEPTH,
                                                    collapse_symmetries=True, on_pause=pauses.append, pause_frontier_limit=1)
                self.assertEqual(result, attempt.result)
                self.assertEqual(paused_opening_node(result, pauses), (attempt.pending, attempt.source))
            return [0.0] * len(attempts)

        ordinary = search_opening_probes(self.children, self._score, advance=3, second_probe_nodes=60)
        sampled = search_opening_probes(self.children, self._score, advance=3, second_probe_nodes=60,
                                        finalist_scorer=score_finalists, finalist_score_at=40)
        self.assertEqual(1030, sampled.limit)
        self.assertEqual(ordinary, sampled)
        for attempt in sampled.second:
            self.assertEqual(solve(self.children[attempt.position], 60, PROBE_DEPTH, collapse_symmetries=True), attempt.result)

    def test_earlier_finalist_sample_does_not_score_a_second_probe_win(self):
        child = FreeCellGame(deal=[[Card(Suit.SPADES, 13), Card(Suit.SPADES, 12)], [], [], [], [], [], [], []])
        child.home_cells = {suit: [Card(suit, rank) for rank in range(1, 12 if suit is Suit.SPADES else 14)]
                            for suit in Suit}

        def unexpected(_attempts):
            self.fail("a second-probe win should not require finalist scores")

        for sample in (3, 5):
            with self.subTest(sample=sample):
                result = search_opening_probes([child], self._score, first_probe_nodes=1, second_probe_nodes=6,
                                               finalist_scorer=unexpected, finalist_score_at=sample)
                self.assertEqual(("second_probe_win", 0, 6, 6), (result.phase, result.chosen, result.limit, result.spent))
                self.assertEqual(solve(child, 6, PROBE_DEPTH, collapse_symmetries=True), result.result)

    def test_joint_scores_use_the_surviving_finalists_at_both_limits(self):
        def score(stage, nodes):
            if stage == FIRST_PROBE_NODES:
                return self._score(stage, nodes)
            self.assertEqual(60, stage)
            expected = []
            for child in self.children[:3]:
                pauses = []
                result, _ = solve_with_continuation(child, stage, PROBE_DEPTH, collapse_symmetries=True,
                                                    on_pause=pauses.append, pause_frontier_limit=1)
                expected.append(paused_opening_node(result, pauses)[0])
            self.assertEqual(expected, nodes)
            return [1.0, 2.0, 3.0]

        def score_earlier(attempts):
            self.assertEqual([0, 1, 2], [attempt.position for attempt in attempts])
            return [3.0, 2.0, 1.0]

        result = search_opening_probes(self.children, score, advance=3, second_probe_nodes=60, finalist_score_at=40,
                                       finalist_scorer=score_earlier, combine_finalist_scores=score_joint_opening_finalists)
        self.assertEqual([-2, -1, -3], [attempt.value for attempt in result.second])
        self.assertEqual((1, 1030), (result.chosen, result.limit))
        self.assertEqual(solve(self.children[1], result.limit, PROBE_DEPTH, collapse_symmetries=True), result.result)

    def test_wider_intermediate_probe_charges_dropped_queues_and_preserves_the_leader(self):
        def values(attempts):
            return [float(attempt.position) for attempt in attempts]

        for width, cap in ((4, 890), (5, 870)):
            with self.subTest(width=width):
                result = search_opening_probes(
                    self.children, self._score, advance=3, second_probe_nodes=120,
                    finalist_score_at=40, finalist_scorer=values, intermediate_advance=width,
                    retain_unpromoted=True,
                )
                self.assertEqual(list(range(width)), [probe.position for probe in result.intermediate])
                self.assertEqual([0, width - 1, width - 2], [probe.position for probe in result.second])
                self.assertEqual(set(range(width, 8)), result.unpromoted_continuations.keys())
                self.assertEqual((width - 1, cap, 1250), (result.chosen, result.limit, result.spent))
                self.assertEqual(solve(self.children[result.chosen], cap, PROBE_DEPTH, collapse_symmetries=True), result.result)
                expansions = {probe.position: probe.result.expanded_nodes
                              for probe in (*result.first, *result.intermediate, *result.second)}
                expansions[result.chosen] = result.result.expanded_nodes
                self.assertEqual(sum(expansions.values()), result.expanded)

    def test_intermediate_ranking_can_drop_the_frozen_leader_and_use_later_scores(self):
        def distinct_scores(stage, nodes):
            return [0.0] * len(nodes) if stage == FIRST_PROBE_NODES else [0.0, 1.0]

        for later, cap in ((80, 1030), (120, 990)):
            with self.subTest(later=later):
                result = search_opening_probes(
                    self.children, distinct_scores, advance=2, second_probe_nodes=later,
                    finalist_score_at=40, intermediate_advance=3,
                    intermediate_scorer=lambda attempts: [float(x.position) for x in attempts],
                )
                self.assertEqual([0, 1, 2], [probe.position for probe in result.intermediate])
                self.assertEqual([2, 1], [probe.position for probe in result.second])
                self.assertEqual((1, cap, 1250), (result.chosen, result.limit, result.spent))
                self.assertEqual(solve(self.children[1], cap, PROBE_DEPTH, collapse_symmetries=True), result.result)
                expansions = {probe.position: probe.result.expanded_nodes
                              for probe in (*result.first, *result.intermediate, *result.second)}
                expansions[result.chosen] = result.result.expanded_nodes
                self.assertEqual(sum(expansions.values()), result.expanded)

    def test_wider_intermediate_probe_stops_at_an_early_win(self):
        child = FreeCellGame(deal=[[Card(Suit.SPADES, 13), Card(Suit.SPADES, 12)], [], [], [], [], [], [], []])
        child.home_cells = {suit: [Card(suit, rank) for rank in range(1, 12 if suit is Suit.SPADES else 14)]
                            for suit in Suit}

        def unexpected(_attempts):
            self.fail("an intermediate winner must stop before final ranking")

        result = search_opening_probes([child], self._score, advance=1, first_probe_nodes=1, second_probe_nodes=6,
                                       finalist_score_at=5, finalist_scorer=unexpected, intermediate_advance=2)
        self.assertEqual(("intermediate_probe_win", 0, 5, 5), (result.phase, result.chosen, result.limit, result.spent))
        self.assertEqual([], result.second)
        self.assertEqual(solve(child, 5, PROBE_DEPTH, collapse_symmetries=True), result.result)

    def test_finalist_probe_win_bypasses_the_route_decision(self):
        child = FreeCellGame(deal=[[Card(Suit.SPADES, 13), Card(Suit.SPADES, 12)], [], [], [], [], [], [], []])
        child.home_cells = {suit: [Card(suit, rank) for rank in range(1, 12 if suit is Suit.SPADES else 14)]
                            for suit in Suit}

        def unexpected(*_args):
            self.fail("the promoted queue already solved the deal")

        result = search_opening_probes(
            [child], self._score, first_probe_nodes=1, second_probe_nodes=6,
            finalist_score_at=5, finalist_scorer=unexpected, continue_after_finalist_probe=unexpected,
        )
        self.assertEqual(("intermediate_probe_win", 0, 5, 5), (result.phase, result.chosen, result.limit, result.spent))
        self.assertTrue(result.result.solved)

    def test_joint_scores_resolve_equal_values_in_original_shortlist_order(self):
        self.assertEqual([-3, -1, -2], score_joint_opening_finalists([5, 1, 3], [0, 0, 0], [0, 0, 0]))
        self.assertEqual([-2, -1], score_joint_opening_finalists([5, 1], [2, 3], [3, 2]))

    def test_custom_scorer_gets_full_snapshot_at_its_stage_and_final_resume_skips_observation(self):
        reference = search_opening_probes(self.children, self._score)
        for stage in (FIRST_PROBE_NODES, SECOND_PROBE_NODES):
            with self.subTest(stage=stage):
                received = []

                def score_pauses(pauses):
                    received.extend(pauses)
                    return [0.0] * len(pauses)

                with patch("solver._node_limit_result", wraps=_node_limit_result) as observation:
                    measured = search_opening_probes(self.children, self._score, pause_scorers={stage: score_pauses})

                self.assertEqual(reference, measured)
                expected = []
                probes = measured.first if stage == FIRST_PROBE_NODES else measured.second
                for probe in probes:
                    if probe.pending is not None:
                        solve_with_continuation(self.children[probe.position], stage, PROBE_DEPTH,
                                                collapse_symmetries=True, on_pause=expected.append)
                self.assertEqual(expected, received)
                self.assertTrue(any(len(pause.frontier) > 1 for pause in received))
                for call in observation.call_args_list:
                    limit = call.args[3] + 1
                    if limit == measured.limit:
                        self.assertIsNone(call.kwargs["on_pause"])
                    else:
                        self.assertEqual(None if limit == stage else 1, call.kwargs["pause_frontier_limit"])
