import unittest
from unittest.mock import patch

import compare_solver_retries
from game_model import FreeCellGame
from learned_policy_eval import PlayResult


class CompareSolverRetriesTests(unittest.TestCase):
    def test_summary_counts_solver_expansions_across_stages(self):
        def stage(generated, expanded, solved=False):
            return {"generated_nodes": generated, "expanded_nodes": expanded, "solved": solved, "elapsed_seconds": 0.1}

        row = {
            "seed": 1, "single": stage(6, 4), "first": stage(3, 2), "priority_retry": stage(4, 3, solved=True),
            "policy": {"won": False, "elapsed_seconds": 0.2}, "rewind_retry": stage(3, 2, solved=True),
        }
        summary = compare_solver_retries._summarize([row], include_model=True)

        self.assertEqual({"single": 4, "priority": 5, "model": 4}, {key: value["expanded_nodes"] for key, value in summary.items()})
        self.assertEqual({"single": 6, "priority": 7, "model": 6}, {key: value["generated_nodes"] for key, value in summary.items()})

    def test_retries_share_a_failed_first_search_and_use_the_remaining_budget(self):
        seed = 1
        game = FreeCellGame(seed=seed)
        moves = []
        for _ in range(3):
            move = game.generate_legal_moves()[0]
            self.assertTrue(game.apply_move(move))
            moves.append(move)
        result = PlayResult(seed, "learned", False, 3, "max_steps", 0, 4)
        with patch("compare_solver_retries._search", return_value={"solved": False}) as search:
            row = compare_solver_retries._single_deal(seed, 10000, 3000, 200, lambda _: (result, moves), 2)

        self.assertEqual([10000, 3000, 7000, 7000], [call.args[1] for call in search.call_args_list])
        self.assertEqual({"search_priority": "buried-first"}, search.call_args_list[2].kwargs)
        self.assertEqual({"prefix": moves[:1]}, search.call_args_list[3].kwargs)
        self.assertFalse(row["policy"]["won"])

    def test_successful_first_search_skips_both_retries_and_policy(self):
        with patch("compare_solver_retries._search", return_value={"solved": True}) as search:
            row = compare_solver_retries._single_deal(2, 10000, 5000, 200, lambda _: self.fail("unexpected policy play"), 4)

        self.assertEqual(2, search.call_count)
        self.assertIsNone(row["priority_retry"])
        self.assertIsNone(row["policy"])
        self.assertIsNone(row["rewind_retry"])
