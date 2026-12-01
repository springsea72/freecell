import unittest

from benchmarks.analyze_initial_fallback_state_value import _pairwise_summary, _scored_ranking


class OpeningStateValueRankingTests(unittest.TestCase):
    def test_tied_scores_keep_coordinate_order_and_count_half_a_pair(self):
        successors = [
            {"index": 1, "symmetry_class": 1, "outcome": {"solved": False}},
            {"index": 2, "symmetry_class": 1, "outcome": {"solved": True}},
            {"index": 3, "symmetry_class": 2, "outcome": {"solved": False}},
            {"index": 4, "symmetry_class": 3, "outcome": {"solved": True}},
        ]
        ranking = _scored_ranking(successors, {1: 0.6, 2: 0.6, 3: 0.9, 4: 0.4}, {2, 4})

        self.assertEqual([3, 1, 2, 4], [row["index"] for row in ranking["ranks"]])
        self.assertEqual([2], ranking["winning_coordinates_discarded_by_symmetry"])
        self.assertEqual({"wins_higher": 0, "ties": 1, "losses_higher": 3}, ranking["pairs_by_coordinate"])
        self.assertEqual({"wins_higher": 0, "ties": 0, "losses_higher": 2}, ranking["pairs_by_representative"])
        empty = {"pairs_by_coordinate": {"wins_higher": 0, "ties": 0, "losses_higher": 0}}
        summary = _pairwise_summary([ranking, empty], "pairs_by_coordinate")
        self.assertEqual(4, summary["pairs"])
        self.assertEqual(1, summary["deals_with_comparable_pairs"])
        self.assertEqual(0.125, summary["pair_weighted_agreement"])
        self.assertEqual(0.125, summary["mean_deal_agreement"])
