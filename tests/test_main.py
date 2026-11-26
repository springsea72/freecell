import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import main
from game_model import Card, FreeCellGame, MoveType, Suit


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


if __name__ == "__main__":
    unittest.main()
