import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import solver_solution_observer_experiment as experiment


class SolverSolutionObserverExperimentTests(unittest.TestCase):
    def test_parse_args_supports_explicit_seeds(self):
        args = experiment.parse_args(
            [
                "--seeds",
                "1",
                "2",
                "--max-nodes",
                "10",
                "--max-depth",
                "2",
                "--output-dir",
                "out",
            ]
        )

        self.assertEqual([1, 2], experiment.seeds_from_args(args))
        self.assertFalse(args.include_state)

    def test_parse_args_supports_include_state(self):
        args = experiment.parse_args(
            [
                "--seeds",
                "1",
                "--max-nodes",
                "10",
                "--max-depth",
                "2",
                "--output-dir",
                "out",
                "--include-state",
            ]
        )

        self.assertTrue(args.include_state)

    def test_parse_args_supports_seed_range(self):
        args = experiment.parse_args(
            [
                "--seed-start",
                "3",
                "--seed-count",
                "2",
                "--max-nodes",
                "10",
                "--max-depth",
                "2",
                "--output-dir",
                "out",
            ]
        )

        self.assertEqual([3, 4], experiment.seeds_from_args(args))

    def test_negative_stop_after_is_rejected(self):
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                experiment.parse_args(
                    [
                        "--seeds",
                        "1",
                        "--max-nodes",
                        "10",
                        "--max-depth",
                        "2",
                        "--output-dir",
                        "out",
                        "--stop-after-solved",
                        "-1",
                    ]
                )

    def test_run_retains_only_solved_events_by_default_and_stops(self):
        with patched_solve({1: False, 2: True, 3: True}):
            with tempfile.TemporaryDirectory() as tmpdir:
                manifest = experiment.run_experiment(
                    seeds=[1, 2, 3],
                    max_nodes=10,
                    max_depth=2,
                    output_dir=tmpdir,
                    stop_after_solved=1,
                )
                loaded = json.loads((Path(tmpdir) / "manifest.json").read_text(encoding="utf-8"))
                first_event_file = Path(tmpdir) / "events" / "seed_000001.jsonl"
                second_event_file = Path(tmpdir) / "events" / "seed_000002.jsonl"

                self.assertFalse(first_event_file.exists())
                self.assertTrue(second_event_file.exists())

        self.assertEqual([1, 2, 3], manifest["seeds_requested"])
        self.assertFalse(manifest["include_state"])
        self.assertFalse(loaded["include_state"])
        self.assertEqual([1, 2], manifest["seeds_run"])
        self.assertEqual(1, manifest["totals"]["solved"])
        self.assertEqual(1, manifest["totals"]["events_retained"])
        self.assertFalse(loaded["results"][0]["retained_events"])
        self.assertIsNone(loaded["results"][0]["event_file"])
        self.assertTrue(loaded["results"][1]["retained_events"])

    def test_keep_unsolved_events_retains_all_event_files(self):
        with patched_solve({1: False}):
            with tempfile.TemporaryDirectory() as tmpdir:
                manifest = experiment.run_experiment(
                    seeds=[1],
                    max_nodes=10,
                    max_depth=2,
                    output_dir=tmpdir,
                    keep_unsolved_events=True,
                )
                event_file = Path(tmpdir) / manifest["results"][0]["event_file"]

                self.assertTrue(event_file.exists())
                self.assertTrue(manifest["results"][0]["retained_events"])

    def test_run_manifest_records_include_state_true(self):
        with patched_solve({1: True}):
            with tempfile.TemporaryDirectory() as tmpdir:
                manifest = experiment.run_experiment(
                    seeds=[1],
                    max_nodes=10,
                    max_depth=2,
                    output_dir=tmpdir,
                    include_state=True,
                )
                loaded = json.loads((Path(tmpdir) / "manifest.json").read_text(encoding="utf-8"))

        self.assertTrue(manifest["include_state"])
        self.assertTrue(loaded["include_state"])


class patched_solve:
    def __init__(self, solved_by_seed):
        self.solved_by_seed = solved_by_seed
        self.original_solve = experiment.solve
        self.original_game = experiment.FreeCellGame

    def __enter__(self):
        solved_by_seed = self.solved_by_seed

        class FakeGame:
            def __init__(self, seed):
                self.seed = seed

        def fake_solve(game, max_nodes, max_depth, observer=None):
            solved = solved_by_seed[game.seed]
            result = SimpleNamespace(
                solved=solved,
                reason="won" if solved else "max_nodes_exceeded",
                moves=[object()] if solved else [],
                explored_nodes=1,
                generated_nodes=1,
                max_frontier=1,
            )
            observer._write({"event": "solution" if solved else "finish"})
            return result

        experiment.FreeCellGame = FakeGame
        experiment.solve = fake_solve

    def __exit__(self, exc_type, exc, tb):
        experiment.solve = self.original_solve
        experiment.FreeCellGame = self.original_game
        return False


if __name__ == "__main__":
    unittest.main()
