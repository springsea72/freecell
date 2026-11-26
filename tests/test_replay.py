import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import replay
from game_model import Move, MoveType
from solver import SolveResult
from trace_io import move_to_dict


class ReplayTests(unittest.TestCase):
    def test_replay_cli_valid_trace_returns_zero(self):
        trace = {"version": 1, "seed": 1, "moves": [], "stats": {"path_length": 0}, "collapse_symmetries": True}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            with patch("replay.verify_trace", return_value=True):
                with redirect_stdout(StringIO()) as output:
                    exit_code = replay.main([str(path)])

        self.assertEqual(0, exit_code)
        self.assertIn("search_mode: symmetry", output.getvalue())

    def test_replay_cli_invalid_trace_returns_nonzero(self):
        trace = {"version": 1, "seed": 1, "moves": [], "stats": {"path_length": 0}}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            with patch("replay.verify_trace", return_value=False):
                with redirect_stdout(StringIO()):
                    exit_code = replay.main([str(path)])

        self.assertEqual(1, exit_code)

    def test_reproduce_search_uses_recorded_limits_and_compares_moves(self):
        moves = [Move(MoveType.COL_TO_HOME, 1)]
        trace = {
            "version": 1, "seed": 56, "max_nodes": 5000, "max_depth": 200,
            "collapse_symmetries": True, "search_priority": "buried-first",
            "moves": [move_to_dict(move) for move in moves],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            for expected, result in (
                (True, SolveResult(True, moves, 2, 1, 1, "won")),
                (False, SolveResult(True, [Move(MoveType.COL_TO_HOME, 2)], 2, 1, 1, "won")),
                (False, SolveResult(False, [], 5000, 4999, 5, "max_nodes_exceeded")),
            ):
                with self.subTest(result=result), patch("replay.verify_trace", return_value=True), patch(
                    "replay.solve", return_value=result,
                ) as solve, redirect_stdout(StringIO()) as output:
                    exit_code = replay.main([str(path), "--reproduce-search"])
                    self.assertEqual(0 if expected else 1, exit_code)
                    self.assertIn("verified: True", output.getvalue())
                    self.assertIn("search_priority: buried-first", output.getvalue())
                    self.assertIn(f"same_path: {expected}", output.getvalue())
                    game, = solve.call_args.args
                    self.assertEqual(replay.FreeCellGame(seed=56), game)
                    self.assertEqual(
                        {"max_nodes": 5000, "max_depth": 200, "collapse_symmetries": True,
                         "search_priority": "buried-first"},
                        solve.call_args.kwargs,
                    )

    def test_reproduce_search_rejects_missing_metadata_without_searching(self):
        trace = {"version": 1, "seed": 1, "moves": []}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            for metadata, message in (
                ({}, "does not record the search mode"),
                ({"collapse_symmetries": False}, "does not record valid search limits"),
                ({"collapse_symmetries": True, "max_nodes": 5, "max_depth": 2, "search_start_step": 1},
                 "search_start_step must be a valid move offset"),
                ({"policy_play": {"max_backtracks": 16}}, "records learned policy play"),
            ):
                path.write_text(json.dumps({**trace, **metadata}), encoding="utf-8")
                with patch("replay.verify_trace", return_value=True), patch("replay.solve") as solve, redirect_stdout(
                    StringIO(),
                ), redirect_stderr(StringIO()) as output:
                    self.assertEqual(1, replay.main([str(path), "--reproduce-search"]))
                    self.assertIn(message, output.getvalue())
                    solve.assert_not_called()

    def test_reproduces_search_from_recorded_prefix_and_compares_full_path(self):
        prefix = Move(MoveType.COL_TO_FREE, 0, 0)
        suffix = Move(MoveType.FREE_TO_COL, 0, 1)
        trace = {
            "version": 1, "seed": 1, "max_nodes": 5000, "max_depth": 200,
            "collapse_symmetries": True, "search_start_step": 1,
            "moves": [move_to_dict(move) for move in (prefix, suffix)],
        }
        initial = replay.FreeCellGame(seed=1)
        self.assertTrue(initial.apply_move(prefix))
        result = SolveResult(True, [suffix], 2, 1, 1, "won")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            with patch("replay.verify_trace", return_value=True), patch(
                "replay.solve", return_value=result,
            ) as solve, redirect_stdout(StringIO()) as output:
                self.assertEqual(0, replay.main([str(path), "--reproduce-search"]))

        self.assertEqual(initial.state_key(), solve.call_args.args[0].state_key())
        self.assertEqual([suffix], result.moves)
        self.assertIn("search_start_step: 1", output.getvalue())
        self.assertIn("same_path: True", output.getvalue())


if __name__ == "__main__":
    unittest.main()
