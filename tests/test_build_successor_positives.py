import json
import tempfile
import unittest
from pathlib import Path
from random import Random

from audit_dataset import audit_dataset
from build_successor_positives import build_dataset
from compare_successors import _eligible_pairs
from comparison_dataset_builder import load_samples
from game_model import FreeCellGame
from solver import solve
from trace_io import load_trace, move_to_dict


class SuccessorPositivesTests(unittest.TestCase):
    def test_exports_one_positive_from_a_verified_choice_and_filters_existing_actions(self):
        seed = 1
        solved = solve(FreeCellGame(seed=seed), max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(solved.solved)
        case = _eligible_pairs(seed, solved.moves, Random(1))[0]
        step = len(case.prefix)
        prefix = [move_to_dict(move) for move in case.prefix]
        original = move_to_dict(case.alternative)
        positive = move_to_dict(case.trace_move)
        suffix = [move_to_dict(move) for move in solved.moves[step + 1:]]
        pair = {
            "seed": seed, "step_index": step, "prefix": prefix, "trace_move": original, "alternative": positive,
            "outcomes": {"5000": {
                "trace_move": {"observed": "unknown", "solved": False},
                "alternative": {"observed": "solved", "solved": True, "reason": "won", "moves": suffix,
                                "explored_nodes": 100, "generated_nodes": 100, "max_frontier": 5},
            }},
        }
        report = {
            "version": 1, "source_type": "policy", "probe_max_depth": 200, "probe_collapse_symmetries": True,
            "budgets": {"5000": {}}, "pairs": [pair, pair],
            "source_records": [{"seed": seed, "won": False, "moves": [*prefix, original]}],
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "comparison.json"
            source.write_text(json.dumps(report), encoding="utf-8")
            summary = build_dataset([source], root / "out", 5000)
            row, = load_samples(summary["dataset"])
            trace = load_trace(summary["traces"][0]["path"])
            verified = audit_dataset(summary["dataset"], [summary["traces"][0]["path"]])
            repeated = build_dataset([source], root / "known", 5000, known_dataset=summary["dataset"])

        self.assertEqual({"repeated_candidate": 1}, summary["excluded"])
        self.assertEqual({"already_known": 2}, repeated["excluded"])
        self.assertEqual(0, repeated["rows"])
        self.assertEqual(1, verified["verified_rows"])
        self.assertEqual(positive, row["action"])
        self.assertEqual(step, row["step_index"])
        self.assertEqual(step + 1, row["trace_provenance"]["search_start_step"])
        self.assertEqual([*prefix, positive, *suffix], trace["moves"])
