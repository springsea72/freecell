import unittest

from game_model import FreeCellGame
from opening_probe_search import PROBE_DEPTH, search_opening_probes
from solver import solve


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
        won = search_opening_probes(self.children[:1], self._score, retain_continuation=True)
        self.assertTrue(won.result.solved)
        self.assertIsNone(won.continuation)
        cancelled = search_opening_probes(self.children, self._score, cancel_requested=lambda: True, retain_continuation=True)
        self.assertEqual("cancelled", cancelled.phase)
        self.assertIsNone(cancelled.continuation)
