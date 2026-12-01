import unittest

from benchmarks.analyze_initial_fallback_value_holdout import _diagnose_ranking


class ValueHoldoutRankingTests(unittest.TestCase):
    def test_losing_representative_can_hide_a_winning_coordinate(self):
        ranks = [
            {"index": 10, "coordinate_rank": 1, "class_rank": 1, "deduplicated_rank": 1},
            {"index": 11, "coordinate_rank": 2, "class_rank": 1, "deduplicated_rank": None},
            {"index": 20, "coordinate_rank": 3, "class_rank": 2, "deduplicated_rank": 2},
            {"index": 30, "coordinate_rank": 4, "class_rank": 3, "deduplicated_rank": 3},
        ]
        result = _diagnose_ranking({"ranks": ranks, "selected_index": 20,
                                    "first_coordinate_win_rank": 2, "first_deduplicated_win_rank": 3}, {11, 30})

        self.assertEqual(11, result["second_coordinate_index"])
        self.assertTrue(result["second_coordinate_solved"])
        self.assertFalse(result["selected_solved"])
        self.assertEqual(1, result["first_winning_class_rank"])
        self.assertEqual(3, result["first_deduplicated_win_rank"])
        self.assertEqual([11], result["winning_coordinates_discarded_by_symmetry"])
        self.assertEqual([1], result["winning_classes_with_losing_representative"])
