import unittest

from analyze_action_overlap import summarize_overlap
from game_model import Move, MoveType
from trace_io import move_to_dict


class AnalyzeActionOverlapTests(unittest.TestCase):
    def test_counts_alternatives_only_within_the_same_seed_and_exact_position(self):
        first_move = move_to_dict(Move(MoveType.COL_TO_HOME, 0))
        second_move = move_to_dict(Move(MoveType.COL_TO_FREE, 0, 0))
        board = {"columns": [["A"], []], "free_cells": [None]}
        swapped = {"columns": [[], ["A"]], "free_cells": [None]}
        first = [
            {"seed": 1, "state": board, "action": first_move},
            {"seed": 2, "state": board, "action": first_move},
        ]
        second = [
            {"seed": 1, "state": board, "action": second_move},
            {"seed": 2, "state": swapped, "action": second_move},
        ]
        pairs = [
            {"seed": 1, "state": board, "rejected_action": second_move},
            {"seed": 2, "state": board, "rejected_action": second_move},
        ]

        summary = summarize_overlap(first, second, pairs)

        self.assertEqual(2, summary["common_seeds"])
        self.assertEqual(3, summary["unique_exact_states"])
        self.assertEqual(1, summary["shared_exact_states"])
        self.assertEqual(1, summary["shared_states_with_different_actions"])
        self.assertEqual(1, summary["rejected_known_winning_actions"])


if __name__ == "__main__":
    unittest.main()
