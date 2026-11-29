import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from game_model import Card, FreeCellGame, Move, MoveType, Suit
from solver import SolveResult
from trace_io import load_trace, move_from_dict, move_to_dict, save_trace, trace_provenance, verify_trace


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


def two_step_home_game():
    game = FreeCellGame(deal=empty_deal())
    for suit in Suit:
        game.home_cells[suit] = [card(suit, value) for value in range(1, 14)]
    game.home_cells[Suit.SPADES] = [card(Suit.SPADES, value) for value in range(1, 12)]
    game.columns[0] = [card(Suit.SPADES, 13), card(Suit.SPADES, 12)]
    return game


class TraceIoTests(unittest.TestCase):
    def test_move_dict_roundtrip(self):
        move = Move(MoveType.COL_TO_COL, 1, 2, count=3)

        self.assertEqual(move, move_from_dict(move_to_dict(move)))

    def test_solved_trace_save_load_and_verify(self):
        result = SolveResult(
            True,
            [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)],
            2,
            2,
            1,
            "won",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            save_trace(path, seed=123, max_nodes=20, max_depth=5, result=result)
            trace = load_trace(path)

        self.assertEqual(1, trace["version"])
        self.assertEqual(123, trace["seed"])
        self.assertEqual(2, trace["stats"]["path_length"])
        self.assertNotIn("collapse_symmetries", trace)
        with patch("trace_io.FreeCellGame", return_value=two_step_home_game()):
            self.assertTrue(verify_trace(trace))

    def test_preserves_known_search_mode_without_changing_replay(self):
        moves = [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)]
        result = SolveResult(True, moves, 2, 2, 1, "won")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            for symmetry in (False, True):
                with self.subTest(symmetry=symmetry):
                    save_trace(path, 123, 20, 5, result, collapse_symmetries=symmetry)
                    trace = load_trace(path)
                    self.assertIs(symmetry, trace["collapse_symmetries"])
                    with patch("trace_io.FreeCellGame", return_value=two_step_home_game()):
                        self.assertTrue(verify_trace(trace))

    def test_failed_trace_replacement_keeps_existing_file_and_cleans_temp(self):
        moves = [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)]
        result = SolveResult(True, moves, 2, 2, 1, "won")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            save_trace(path, 123, 20, 5, result)
            existing = path.read_bytes()
            with patch.object(Path, "replace", side_effect=PermissionError("destination is in use")):
                with self.assertRaises(PermissionError):
                    save_trace(path, 124, 20, 5, result)

            self.assertEqual(existing, path.read_bytes())
            self.assertEqual([path], list(Path(tmpdir).iterdir()))
            save_trace(path, 124, 20, 5, result)
            self.assertEqual(124, load_trace(path)["seed"])

    def test_tampered_move_fails_verify(self):
        result = SolveResult(
            True,
            [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)],
            2,
            2,
            1,
            "won",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            save_trace(path, seed=123, max_nodes=20, max_depth=5, result=result)
            trace = load_trace(path)

        trace["moves"][0]["from_idx"] = 7
        with patch("trace_io.FreeCellGame", return_value=two_step_home_game()):
            self.assertFalse(verify_trace(trace))

    def test_verify_rejects_malformed_trace_and_move_field_types(self):
        actions = [move_to_dict(Move(MoveType.COL_TO_HOME, 0)) for _ in range(2)]
        valid = {"version": 1, "seed": 123, "solved": True, "moves": actions}
        malformed = (
            [], {**valid, "moves": 5}, {**valid, "seed": []}, {**valid, "version": True},
            {**valid, "moves": [{**actions[0], "count": True}, actions[1]]},
        )
        with patch("trace_io.FreeCellGame", side_effect=lambda seed: two_step_home_game()):
            self.assertTrue(verify_trace(valid))
            for case in malformed:
                with self.subTest(case=case):
                    self.assertFalse(verify_trace(case))

    def test_alternative_priority_is_preserved_in_trace_and_provenance(self):
        moves = [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)]
        result = SolveResult(True, moves, 2, 2, 1, "won")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            save_trace(path, 123, 20, 5, result, search_priority="buried-first")
            trace = load_trace(path)
        provenance = trace_provenance(trace, moves)
        self.assertEqual("buried-first", trace["search_priority"])
        self.assertEqual("buried-first", provenance["search_priority"])
        default = trace_provenance({**trace, "search_priority": "default"}, moves)
        self.assertNotEqual(default["id"], provenance["id"])
        self.assertNotIn("search_priority", default)

    def test_search_start_step_is_validated_and_part_of_provenance(self):
        moves = [Move(MoveType.COL_TO_HOME, 0)] * 2
        result = SolveResult(True, moves, 2, 2, 1, "won")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            save_trace(path, 123, 20, 5, result, collapse_symmetries=True, search_start_step=1)
            trace = load_trace(path)
        with patch("trace_io.FreeCellGame", return_value=two_step_home_game()):
            self.assertTrue(verify_trace(trace))
            self.assertFalse(verify_trace({**trace, "search_start_step": True}))

        prefix = trace_provenance(trace, moves)
        self.assertEqual(1, prefix["search_start_step"])
        from_deal = {key: value for key, value in trace.items() if key != "search_start_step"}
        self.assertNotEqual(trace_provenance(from_deal, moves)["id"], prefix["id"])
        self.assertEqual(trace_provenance(from_deal, moves), trace_provenance({**trace, "search_start_step": 0}, moves))


if __name__ == "__main__":
    unittest.main()
