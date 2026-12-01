import random
import unittest

from game_model import Card, FreeCellGame, Move, MoveType, Suit


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


class FreeCellGameTests(unittest.TestCase):
    def test_same_seed_reproduces_deal(self):
        first = FreeCellGame(seed=123)
        second = FreeCellGame(seed=123)

        self.assertEqual(first.state_key(), second.state_key())

    def test_initial_deal_has_52_unique_cards(self):
        game = FreeCellGame(seed=1)
        cards = [card for column in game.columns for card in column]

        self.assertEqual(52, len(cards))
        self.assertEqual(52, len(set(cards)))

    def test_generated_moves_are_executable_on_clone(self):
        game = FreeCellGame(seed=1)
        moves = game.generate_legal_moves()

        self.assertGreater(len(moves), 0)
        for move in moves:
            with self.subTest(move=move):
                clone = game.clone()
                self.assertTrue(clone.apply_move(move))

    def test_generated_move_order_matches_individual_validation_along_seeded_plays(self):
        class ValidatingGame(FreeCellGame):
            pass

        rng = random.Random(21)
        for seed in (1, 21, 1017):
            game, reference = FreeCellGame(seed=seed), ValidatingGame(seed=seed)
            for step in range(60):
                moves = game.generate_legal_moves()
                self.assertEqual(reference.generate_legal_moves(), moves, (seed, step))
                if not moves:
                    break
                move = rng.choice(moves)
                self.assertTrue(game.apply_move(move))
                self.assertTrue(reference.apply_move(move))

    def test_illegal_move_does_not_change_state(self):
        game = FreeCellGame(seed=1)
        before = game.state_key()

        self.assertFalse(game.apply_move(Move(MoveType.COL_TO_COL, 0, 0)))
        self.assertEqual(before, game.state_key())

    def test_generated_suffix_stops_at_the_first_bad_pair(self):
        for leading in (card(Suit.SPADES, 9), card(Suit.HEARTS, 10)):
            with self.subTest(leading=leading):
                deal = empty_deal()
                deal[0] = [leading, card(Suit.CLUBS, 8), card(Suit.HEARTS, 7), card(Suit.CLUBS, 6)]
                game = FreeCellGame(deal=deal)
                moves = [move for move in game.generate_legal_moves()
                         if move.move_type == MoveType.COL_TO_COL and move.to_idx == 1]

                self.assertEqual([1, 2, 3], [move.count for move in moves])
                self.assertTrue(all(game.can_apply_move(move) for move in moves))

    def test_generated_suffix_respects_custom_sequence_validation(self):
        def single_card_only(sequence):
            return len(sequence) == 1

        class SingleCardGame(FreeCellGame):
            is_valid_sequence = staticmethod(single_card_only)

        deal = empty_deal()
        deal[0] = [card(Suit.CLUBS, 8), card(Suit.HEARTS, 7)]
        instance_game = FreeCellGame(deal=deal)
        instance_game.is_valid_sequence = single_card_only

        for game in (SingleCardGame(deal=deal), instance_game):
            with self.subTest(game_type=type(game)):
                counts = {move.count for move in game.generate_legal_moves() if move.move_type == MoveType.COL_TO_COL}
                self.assertEqual({1}, counts)

    def test_sequence_move_and_max_movable_length(self):
        game = FreeCellGame(
            deal=[
                [card(Suit.SPADES, 9), card(Suit.HEARTS, 8)],
                [card(Suit.DIAMONDS, 10)],
                [card(Suit.CLUBS, 2)],
                [card(Suit.DIAMONDS, 3)],
                [card(Suit.SPADES, 4)],
                [card(Suit.HEARTS, 5)],
                [card(Suit.CLUBS, 6)],
                [card(Suit.DIAMONDS, 7)],
            ]
        )
        game.free_cells = [
            card(Suit.SPADES, 1),
            card(Suit.HEARTS, 1),
            card(Suit.CLUBS, 1),
            card(Suit.DIAMONDS, 1),
        ]

        blocked_move = Move(MoveType.COL_TO_COL, 0, 1, count=2)
        self.assertEqual(1, game.max_movable_sequence_length())
        self.assertFalse(game.can_apply_move(blocked_move))

        game.free_cells[0] = None
        allowed_move = Move(MoveType.COL_TO_COL, 0, 1, count=2)

        self.assertEqual(2, game.max_movable_sequence_length())
        self.assertIn(allowed_move, game.generate_legal_moves())
        self.assertTrue(game.apply_move(allowed_move))
        self.assertEqual(
            [card(Suit.DIAMONDS, 10), card(Suit.SPADES, 9), card(Suit.HEARTS, 8)],
            game.columns[1],
        )

    def test_sequence_move_to_only_empty_target_column_is_illegal_without_buffer(self):
        game = FreeCellGame(
            deal=[
                [card(Suit.SPADES, 9), card(Suit.HEARTS, 8)],
                [],
                [card(Suit.CLUBS, 2)],
                [card(Suit.DIAMONDS, 3)],
                [card(Suit.SPADES, 4)],
                [card(Suit.HEARTS, 5)],
                [card(Suit.CLUBS, 6)],
                [card(Suit.DIAMONDS, 7)],
            ]
        )
        game.free_cells = [
            card(Suit.SPADES, 1),
            card(Suit.HEARTS, 1),
            card(Suit.CLUBS, 1),
            card(Suit.DIAMONDS, 1),
        ]
        move = Move(MoveType.COL_TO_COL, 0, 1, count=2)
        before = game.state_key()

        self.assertFalse(game.can_apply_move(move))
        self.assertNotIn(move, game.generate_legal_moves())
        self.assertFalse(game.apply_move(move))
        self.assertEqual(before, game.state_key())

    def test_sequence_move_to_empty_column_can_use_other_empty_column_as_buffer(self):
        game = FreeCellGame(
            deal=[
                [card(Suit.SPADES, 9), card(Suit.HEARTS, 8)],
                [],
                [],
                [card(Suit.DIAMONDS, 3)],
                [card(Suit.SPADES, 4)],
                [card(Suit.HEARTS, 5)],
                [card(Suit.CLUBS, 6)],
                [card(Suit.DIAMONDS, 7)],
            ]
        )
        game.free_cells = [
            card(Suit.SPADES, 1),
            card(Suit.HEARTS, 1),
            card(Suit.CLUBS, 1),
            card(Suit.DIAMONDS, 1),
        ]
        move = Move(MoveType.COL_TO_COL, 0, 1, count=2)

        self.assertTrue(game.can_apply_move(move))
        self.assertIn(move, game.generate_legal_moves())
        self.assertTrue(game.apply_move(move))
        self.assertEqual([card(Suit.SPADES, 9), card(Suit.HEARTS, 8)], game.columns[1])

    def test_free_cell_to_home(self):
        game = FreeCellGame(deal=empty_deal())
        game.free_cells[0] = card(Suit.SPADES, 1)

        self.assertTrue(game.apply_move(Move(MoveType.FREE_TO_HOME, 0)))
        self.assertIsNone(game.free_cells[0])
        self.assertEqual([card(Suit.SPADES, 1)], game.home_cells[Suit.SPADES])

    def test_state_key_is_hashable_and_changes_after_move(self):
        game = FreeCellGame(seed=2)
        before = game.state_key()

        hash(before)
        self.assertTrue(game.apply_move(game.generate_legal_moves()[0]))
        self.assertNotEqual(before, game.state_key())

    def test_search_branch_and_key_match_full_copy_after_every_type_of_move(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.SPADES, 9), card(Suit.HEARTS, 8)]
        game.columns[1] = [card(Suit.DIAMONDS, 10)]
        game.columns[2] = [card(Suit.CLUBS, 2)]
        game.free_cells[0] = card(Suit.DIAMONDS, 2)
        game.home_cells[Suit.CLUBS] = [card(Suit.CLUBS, 1)]
        game.home_cells[Suit.DIAMONDS] = [card(Suit.DIAMONDS, 1)]
        game.home_cells = dict(reversed(list(game.home_cells.items())))
        before = game.state_key()
        moves = [*game.generate_legal_moves(), Move(MoveType.COL_TO_FREE, 0)]
        self.assertEqual(set(MoveType), {move.move_type for move in moves})

        for move in moves:
            reference = game.clone()
            child = game._clone_search_layout(move)
            self.assertTrue(reference.apply_move(move))
            self.assertTrue(child._apply_legal_move(move))
            self.assertEqual(before, game.state_key(), move)
            full_key = child.state_key()
            updated_key = child._state_key_after_search_move(before, move)
            self.assertEqual(reference.state_key(), full_key, move)
            self.assertEqual(full_key, updated_key, move)
            self.assertEqual(full_key, child._state_key_after_search_move(before), move)
            for old, new in zip(before, updated_key):
                if old == new:
                    self.assertIs(old, new, move)
                for old_entry, new_entry in zip(old, new):
                    if old_entry == new_entry:
                        self.assertIs(old_entry, new_entry, move)

    def test_won_state(self):
        game = FreeCellGame(deal=empty_deal())
        for suit in Suit:
            game.home_cells[suit] = [card(suit, value) for value in range(1, 14)]

        self.assertTrue(game.is_won())
        self.assertTrue(game.is_terminal())

    def test_is_terminal_when_no_legal_moves_and_not_won(self):
        game = FreeCellGame(
            deal=[
                [card(Suit.SPADES, 10)],
                [card(Suit.CLUBS, 10)],
                [card(Suit.SPADES, 11)],
                [card(Suit.CLUBS, 11)],
                [card(Suit.SPADES, 12)],
                [card(Suit.CLUBS, 12)],
                [card(Suit.SPADES, 13)],
                [card(Suit.CLUBS, 13)],
            ]
        )
        game.free_cells = [
            card(Suit.SPADES, 2),
            card(Suit.CLUBS, 3),
            card(Suit.SPADES, 4),
            card(Suit.CLUBS, 5),
        ]

        self.assertFalse(game.is_won())
        self.assertEqual([], game.generate_legal_moves())
        self.assertTrue(game.is_terminal())

    def test_auto_move_to_home_moves_columns_and_free_cells(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.SPADES, 2), card(Suit.SPADES, 1)]
        game.free_cells[0] = card(Suit.HEARTS, 1)
        game.free_cells[1] = card(Suit.HEARTS, 2)

        self.assertTrue(game.auto_move_to_home())
        self.assertEqual(
            [card(Suit.SPADES, 1), card(Suit.SPADES, 2)],
            game.home_cells[Suit.SPADES],
        )
        self.assertEqual(
            [card(Suit.HEARTS, 1), card(Suit.HEARTS, 2)],
            game.home_cells[Suit.HEARTS],
        )

    def test_safe_batch_home_keeps_cards_that_can_receive_an_unhomed_card(self):
        game = FreeCellGame(deal=empty_deal())
        game.home_cells[Suit.SPADES] = [card(Suit.SPADES, 1)]
        game.home_cells[Suit.CLUBS] = [card(Suit.CLUBS, 1)]
        game.columns[0] = [card(Suit.SPADES, 3), card(Suit.SPADES, 2)]
        game.free_cells = [card(Suit.HEARTS, 1), card(Suit.DIAMONDS, 1), card(Suit.DIAMONDS, 2), None]

        self.assertEqual(
            tuple(Move(MoveType.FREE_TO_HOME, index) for index in range(3)) + (Move(MoveType.COL_TO_HOME, 0),),
            game.move_available_home_cards(safe_only=True),
        )
        self.assertEqual([card(Suit.SPADES, 3)], game.columns[0])
        self.assertTrue(game.can_move_to_home(game.columns[0][-1]))
        self.assertEqual((), game.move_available_home_cards(safe_only=True))

        game.free_cells[3] = card(Suit.HEARTS, 2)
        self.assertEqual(
            (Move(MoveType.FREE_TO_HOME, 3), Move(MoveType.COL_TO_HOME, 0)),
            game.move_available_home_cards(safe_only=True),
        )


if __name__ == "__main__":
    unittest.main()
