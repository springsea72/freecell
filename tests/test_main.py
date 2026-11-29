import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main
from game_model import Card, FreeCellGame, MoveType, Suit
from session_io import Turn, load_session, save_session


class CommandLineGameTests(unittest.TestCase):
    def test_final_move_announces_victory(self):
        game = FreeCellGame(deal=[[Card(Suit.SPADES, 13)]] + [[] for _ in range(7)])
        for suit in Suit:
            count = 12 if suit == Suit.SPADES else 13
            game.home_cells[suit] = [Card(suit, rank) for rank in range(1, count + 1)]
        winning_move = next(
            index for index, move in enumerate(game.generate_legal_moves())
            if move.move_type == MoveType.COL_TO_HOME
        )
        output = io.StringIO()
        with patch("main.FreeCellGame", return_value=game), patch(
            "builtins.input", return_value=str(winning_move),
        ) as read, redirect_stdout(output):
            main.main()

        read.assert_called_once()
        self.assertTrue(game.is_won())
        self.assertIn("全部 52 张牌已归堆", output.getvalue())

    def test_closed_input_exits_without_asking_again(self):
        output = io.StringIO()
        with patch("main.FreeCellGame", return_value=FreeCellGame(seed=1)), patch(
            "builtins.input", side_effect=[EOFError, "q"],
        ) as read, redirect_stdout(output):
            main.main()

        read.assert_called_once()
        self.assertIn("退出游戏", output.getvalue())

    def test_batch_home_moves_are_saved_and_undone_as_one_turn(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        start = game.clone()
        moves = game.move_available_home_cards()
        self.assertEqual(2, len(moves))
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            target = Path(tmpdir) / "updated.json"
            with patch("builtins.input", side_effect=["a", "a", "q"]), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=source))
            self.assertIn("已将 2 张牌归堆", output.getvalue())
            self.assertIn("当前没有可归堆的牌", output.getvalue())
            with patch("builtins.input", side_effect=["u", "q"]), redirect_stdout(io.StringIO()):
                self.assertEqual(0, main.main(resume_path=source, save_path=target))
            saved_seed, saved_game, saved_history = load_session(target)
            original_seed, original_game, original_history = load_session(source)

        self.assertEqual(seed, saved_seed)
        self.assertEqual(start.state_key(), saved_game.state_key())
        self.assertEqual([], saved_history)
        self.assertEqual(seed, original_seed)
        self.assertEqual(game.state_key(), original_game.state_key())
        self.assertEqual(1, len(original_history))
        self.assertEqual(moves, original_history[0].moves)

    def test_replay_a_saved_deal_only_after_confirmation(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        start = game.clone()
        moves = game.move_available_home_cards()
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            cancelled = Path(tmpdir) / "cancelled.json"
            replayed = Path(tmpdir) / "replayed.json"
            save_session(source, seed, [Turn(start, moves)])
            original = source.read_bytes()

            for confirmation, target in (("n", cancelled), ("yes", replayed)):
                with patch("builtins.input", side_effect=["r", confirmation, "q"]), redirect_stdout(io.StringIO()):
                    self.assertEqual(0, main.main(resume_path=source, save_path=target))

            cancelled_seed, cancelled_game, cancelled_history = load_session(cancelled)
            replayed_seed, replayed_game, replayed_history = load_session(replayed)
            self.assertEqual(original, source.read_bytes())

        self.assertEqual(seed, cancelled_seed)
        self.assertEqual(game.state_key(), cancelled_game.state_key())
        self.assertEqual([moves], [turn.moves for turn in cancelled_history])
        self.assertEqual(seed, replayed_seed)
        self.assertEqual(start.state_key(), replayed_game.state_key())
        self.assertEqual([], replayed_history)


if __name__ == "__main__":
    unittest.main()
