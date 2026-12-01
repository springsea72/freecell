import unittest
from unittest.mock import patch

from benchmarks import measure_retry_scoring as benchmark
from game_model import Move, MoveType
from solver import SolveResult


class RetryScoringBenchmarkTests(unittest.TestCase):
    def test_fresh_pairs_retain_outcomes_and_reverse_run_order(self):
        baseline = object()
        trials = [(seed, priority, None) for seed in (1, 2) for priority in benchmark.PRIORITIES]
        result = SolveResult(True, [Move(MoveType.COL_TO_HOME, 0)], 2, 1, 1, "won", 1)
        with patch.object(benchmark, "_timed", return_value=({"cpu_ns": 10, "wall_ns": 20}, result)):
            measured, outcomes = benchmark._timings(trials, baseline, 2)

        first_round, second_round = measured["rounds"]
        self.assertEqual([(seed, priority) for seed, priority, _ in trials], list(outcomes))
        self.assertTrue(all(outcome == benchmark._result_fields(result) for outcome in outcomes.values()))
        self.assertEqual(["baseline", "current", "current", "baseline"], [row["first"] for row in first_round])
        self.assertEqual(["current", "baseline", "baseline", "current"], [row["first"] for row in second_round])

    def test_fresh_pairs_reject_a_different_move_path_with_identical_counts(self):
        baseline = object()
        trials = [(seed, priority, None) for seed in (1, 2) for priority in benchmark.PRIORITIES]

        def different_path(run, seed, priority):
            column = int(seed == 2 and run is benchmark.solve)
            result = SolveResult(True, [Move(MoveType.COL_TO_HOME, column)], 2, 1, 1, "won", 1)
            return {"cpu_ns": 10, "wall_ns": 20}, result

        with patch.object(benchmark, "_timed", side_effect=different_path):
            with self.assertRaisesRegex(ValueError, "seed 2, default, baseline: search path"):
                benchmark._timings(trials, baseline, 1)

    def test_archived_pairs_still_check_the_recorded_counts(self):
        result = SolveResult(False, [], 3, 4, 2, "max_nodes_exceeded", 2)
        outcome = {**benchmark._result_fields(result), "expanded_nodes": 1}
        trials = [(1, benchmark.PRIORITIES[0], outcome)]

        with patch.object(benchmark, "_timed", return_value=({"cpu_ns": 10, "wall_ns": 20}, result)):
            with self.assertRaisesRegex(ValueError, "seed 1, default, baseline: search path or counts"):
                benchmark._timings(trials, object(), 1)
