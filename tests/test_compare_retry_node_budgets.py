from collections import Counter
import unittest
from unittest.mock import patch

from benchmarks import compare_retry_node_budgets as benchmark
from game_model import FreeCellGame, Move, MoveType
from solver import SolveResult, solve


def baseline_solve(game: FreeCellGame, *args, **kwargs):
    return solve(game, *args, **kwargs)


class RetryNodeBudgetTests(unittest.TestCase):
    def test_rotates_each_arm_through_each_position_and_balances_rounds(self):
        for priority in range(len(benchmark.PRIORITIES)):
            orders = [[benchmark._run_order(seed_offset, priority, round_index) for seed_offset in range(50)]
                      for round_index in range(benchmark.ROUNDS)]
            for deal_rounds in zip(*orders, strict=True):
                for position in range(len(benchmark.ARMS)):
                    self.assertCountEqual([order[position] for order in deal_rounds], benchmark.ARMS)
            for round_orders in orders:
                for position in range(len(benchmark.ARMS)):
                    counts = Counter(order[position] for order in round_orders)
                    self.assertEqual([16, 17, 17], sorted(counts.values()))

    def test_different_budget_outcomes_are_recorded_as_added_wins(self):
        def timed(run, seed, priority, max_nodes):
            if max_nodes == benchmark.BASE_NODES:
                result = SolveResult(False, [], 12, 16, 4, "max_nodes_exceeded", 10)
            else:
                result = SolveResult(True, [Move(MoveType.COL_TO_HOME, 1)], 21, 24, 4, "won", 19)
            return {"cpu_ns": 20, "wall_ns": 22}, result

        with (
            patch.object(benchmark, "_load_baseline", return_value=("baseline", baseline_solve)),
            patch.object(benchmark, "_timed", side_effect=timed),
        ):
            report = benchmark.run(4251, 1, "baseline")

        self.assertEqual({"wins_at_10000": 0, "wins_at_12500": 1, "gained_seeds": [4251], "lost_seeds": []},
                         report["summary"]["all"]["winning_deals"])
        self.assertEqual([{"10000", "12500"}] * 2, [set(row["outcomes"]) for row in report["cases"]])
        self.assertEqual(["COL_TO_HOME"] * 2,
                         [row["outcomes"]["12500"]["moves"][0]["move_type"] for row in report["cases"]])

    def test_same_budget_requires_identical_paths(self):
        def timed(run, seed, priority, max_nodes):
            column = int(run is baseline_solve)
            result = SolveResult(True, [Move(MoveType.COL_TO_HOME, column)], 2, 1, 1, "won", 1)
            return {"cpu_ns": 20, "wall_ns": 22}, result

        with patch.object(benchmark, "_load_baseline", return_value=("baseline", baseline_solve)):
            with patch.object(benchmark, "_timed", side_effect=timed):
                with self.assertRaisesRegex(ValueError, "seed 4251, default, current: search path or counts"):
                    benchmark.run(4251, 1, "baseline")
