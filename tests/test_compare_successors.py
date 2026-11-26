import json
from pathlib import Path
import tempfile
import unittest

from autoplay import verify_solution
from compare_successors import compare_successors
from game_model import FreeCellGame, symmetric_state_key
from trace_io import move_from_dict


class CompareSuccessorsTests(unittest.TestCase):
    def test_both_budgets_use_the_same_distinct_legal_successors(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison"
            report = compare_successors([1], output, 5000, (1, 5000), 200, 1, 751800)
            saved = json.loads((output / "comparison.json").read_text(encoding="utf-8"))

        self.assertEqual(1, saved["source_solved"])
        self.assertEqual(report["pairs"], saved["pairs"])
        pair, = saved["pairs"]
        self.assertEqual({"unknown_unknown": 1}, saved["budgets"]["1"]["coverage"])
        deal = FreeCellGame(seed=pair["seed"])
        parent = deal.clone()
        prefix = [move_from_dict(move) for move in pair["prefix"]]
        for move in prefix:
            self.assertTrue(parent.apply_move(move))

        keys = set()
        solutions = 0
        for branch in ("trace_move", "alternative"):
            child = parent.clone()
            move = move_from_dict(pair[branch])
            self.assertTrue(child.apply_move(move))
            self.assertEqual(pair["home_cards_after_move"], sum(map(len, child.home_cells.values())))
            keys.add(symmetric_state_key(child.state_key()))
            outcome = pair["outcomes"]["5000"][branch]
            if outcome["solved"]:
                suffix = [move_from_dict(move) for move in outcome["moves"]]
                self.assertTrue(verify_solution(deal, [*prefix, move, *suffix]))
                solutions += 1

        self.assertEqual(2, len(keys))
        self.assertGreater(solutions, 0)
