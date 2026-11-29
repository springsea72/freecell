import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import autoplay
from game_model import Card, FreeCellGame, Move, MoveType, Suit
from replay import reproduce_search
from session_io import Turn, save_session
from solver import SolveResult
from trace_io import load_trace, moves_from_trace, verify_trace


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


def won_game():
    game = FreeCellGame(deal=empty_deal())
    for suit in Suit:
        game.home_cells[suit] = [card(suit, value) for value in range(1, 14)]
    return game


def two_step_home_game():
    game = won_game()
    game.home_cells[Suit.SPADES] = [card(Suit.SPADES, value) for value in range(1, 12)]
    game.columns[0] = [card(Suit.SPADES, 13), card(Suit.SPADES, 12)]
    return game


class AutoplayTests(unittest.TestCase):
    def test_staged_initial_branch_win_saves_the_exact_search_prefix_and_budget(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "staged.json"
            with redirect_stdout(io.StringIO()) as output:
                code = autoplay.main(["--seed", "3618", "--staged-initial", "--save-trace", str(path)])
            trace = load_trace(path)

        self.assertEqual(0, code)
        self.assertIn("fallback_attempted: True", output.getvalue())
        self.assertIn("verified_won: True", output.getvalue())
        self.assertEqual((1250, 199, 1), (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
        self.assertTrue(trace["collapse_symmetries"])
        self.assertTrue(verify_trace(trace))
        self.assertEqual(moves_from_trace(trace), reproduce_search(trace).moves)

    def test_staged_initial_rejects_conflicting_settings_before_search(self):
        configurations = (
            ["--resume", "session.json"], ["--seed", "1", "--max-nodes", "5001"],
            ["--seed", "1", "--max-depth", "199"], ["--seed", "1", "--search-priority", "buried-first"],
        )
        for options in configurations:
            with self.subTest(options=options), patch("autoplay.solve_staged_initial") as search, redirect_stderr(io.StringIO()) as error:
                self.assertEqual(1, autoplay.main(["--staged-initial", *options]))
                self.assertIn("--staged-initial requires an initial deal", error.getvalue())
                search.assert_not_called()

    def test_autoplay_solved_path_verification_success_exits_zero(self):
        game = two_step_home_game()
        moves = [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)]
        result = SolveResult(True, moves, 2, 2, 1, "won")

        with patch("autoplay.FreeCellGame", return_value=game), patch("autoplay.solve", return_value=result):
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = autoplay.main(["--seed", "1"])

        self.assertEqual(0, exit_code)
        self.assertIn("verified_won: True", output.getvalue())

    def test_autoplay_solved_path_verification_failure_exits_nonzero(self):
        game = two_step_home_game()
        result = SolveResult(True, [], 1, 0, 0, "won")

        with patch("autoplay.FreeCellGame", return_value=game), patch("autoplay.solve", return_value=result):
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = autoplay.main(["--seed", "1"])

        self.assertEqual(1, exit_code)
        self.assertIn("verified_won: False", output.getvalue())

    def test_autoplay_save_trace_only_when_solved_and_verified(self):
        game = two_step_home_game()
        moves = [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)]
        result = SolveResult(True, moves, 2, 2, 1, "won")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}\\trace.json"
            with patch("autoplay.FreeCellGame", return_value=game), patch(
                "autoplay.solve", return_value=result
            ), patch("autoplay.save_trace") as save_trace:
                output = io.StringIO()
                with redirect_stdout(output):
                    exit_code = autoplay.main([
                        "--seed", "1", "--save-trace", path, "--collapse-symmetries",
                        "--search-priority", "buried-first",
                    ])

        self.assertEqual(0, exit_code)
        save_trace.assert_called_once_with(
            path, 1, 10000, 200, result, collapse_symmetries=True, search_priority="buried-first", search_start_step=None,
        )

    def test_autoplay_save_trace_skips_unverified_solution(self):
        game = two_step_home_game()
        result = SolveResult(True, [], 1, 0, 0, "won")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}\\trace.json"
            with patch("autoplay.FreeCellGame", return_value=game), patch(
                "autoplay.solve", return_value=result
            ), patch("autoplay.save_trace") as save_trace:
                output = io.StringIO()
                with redirect_stdout(output):
                    exit_code = autoplay.main(["--seed", "1", "--save-trace", path])

        self.assertEqual(1, exit_code)
        save_trace.assert_not_called()

    def test_autoplay_from_session_saves_a_trace_with_all_grouped_moves(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        prefix = game.clone().move_available_home_cards()
        self.assertEqual(2, len(prefix))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "game.json"
            target = root / "trace.json"
            save_session(source, seed, [Turn(game, prefix)])
            original = source.read_bytes()
            with redirect_stdout(io.StringIO()) as output:
                code = autoplay.main(["--resume", str(source), "--save-trace", str(target), "--collapse-symmetries"])
            trace = load_trace(target)
            with patch("autoplay.solve") as solve, redirect_stderr(io.StringIO()):
                self.assertEqual(1, autoplay.main(["--resume", str(source), "--save-trace", str(source)]))
            solve.assert_not_called()
            self.assertEqual(original, source.read_bytes())

        self.assertEqual(0, code)
        self.assertIn("search_start_step: 2", output.getvalue())
        self.assertEqual(2, trace["search_start_step"])
        self.assertEqual(list(prefix), moves_from_trace(trace)[:2])
        self.assertTrue(verify_trace(trace))

    def test_resume_rejects_a_trace_destination_linked_to_the_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source, alias = root / "game.json", root / "linked.json"
            save_session(source, 56, [])
            try:
                alias.hardlink_to(source)
            except OSError as exc:
                self.skipTest(f"hard links unavailable: {exc}")
            original = source.read_bytes()

            with patch("autoplay.solve") as solve, redirect_stderr(io.StringIO()) as error:
                self.assertEqual(1, autoplay.main(["--resume", str(source), "--save-trace", str(alias)]))

            solve.assert_not_called()
            self.assertIn("different path from --resume", error.getvalue())
            self.assertTrue(alias.samefile(source))
            self.assertEqual(original, source.read_bytes())


if __name__ == "__main__":
    unittest.main()
