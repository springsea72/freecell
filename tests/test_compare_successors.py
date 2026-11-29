import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from autoplay import verify_solution
from benchmarks.policy_divergence_search import _probe_case, _summarize_searches
from compare_successors import compare_successors
from dataset_builder import state_to_dict
from game_model import FreeCellGame, MoveType, symmetric_state_key
from learned_policy_eval import PlayResult
from solver import solve
from trace_io import move_from_dict, move_to_dict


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

    def test_policy_source_selects_failed_play_and_prefers_its_latest_eligible_decision(self):
        first_path = solve(FreeCellGame(seed=1), max_nodes=5000, collapse_symmetries=True).moves[:8]
        won = solve(FreeCellGame(seed=3), max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(won.solved)
        records = [
            (PlayResult(1, "learned", False, len(first_path), "max_steps", 0, len(first_path) + 1), first_path),
            (PlayResult(3, "learned", True, len(won.moves), "won", 52, len(won.moves) + 1), won.moves),
        ]
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "policy.pt"
            model.write_bytes(b"checkpoint")
            output = Path(directory) / "comparison"
            with patch("learned_policy.load_model"), patch("learned_policy_eval._play_game_with_moves", side_effect=records):
                report = compare_successors([1, 3], output, 5000, (1,), 200, 2, 801850, model_path=model)

        self.assertEqual("policy", report["source_type"])
        self.assertEqual(1, report["source_won"])
        self.assertEqual([1, 1], [pair["seed"] for pair in report["pairs"]])
        latest, preceding = report["pairs"]
        self.assertGreater(latest["step_index"], preceding["step_index"])

    def test_divergence_probe_keeps_successors_with_different_home_counts(self):
        game = FreeCellGame(seed=56)
        legal = game.generate_legal_moves()
        home = next(move for move in legal if move.move_type == MoveType.COL_TO_HOME)
        free = next(move for move in legal if move.move_type == MoveType.COL_TO_FREE)
        choices = {"control": move_to_dict(home), "candidate": move_to_dict(free)}
        case = {
            "seed": 56, "first_different_step": 1, "common_prefix_steps": 0, "board": state_to_dict(game),
            "original": {arm: {"moves": [move]} for arm, move in choices.items()}, "choices": choices,
        }

        with tempfile.TemporaryDirectory() as directory:
            measured = _probe_case(case, 123, Path(directory))

        self.assertIsNone(measured["home_cards_after_move"])
        self.assertEqual({"control": 1, "candidate": 0}, measured["home_cards_by_arm"])
        self.assertEqual(1, _summarize_searches([measured])["pairs"])
        for budget in ("500", "2000", "5000"):
            self.assertEqual({"control", "candidate"}, set(measured["outcomes"][budget]))
