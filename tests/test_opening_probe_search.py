import unittest
from unittest.mock import patch

from game_model import FreeCellGame
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes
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
