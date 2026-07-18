import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import solver_preference_to_comparison
from solver_preference_to_comparison import convert_preferences, convert_row, main


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverPreferenceToComparisonTests(unittest.TestCase):
    def test_convert_row_outputs_complete_fields(self):
        row = self._valid_row()

        converted = convert_row(row)

        self.assertEqual(1, converted["version"])
        self.assertEqual("solver_preference", converted["source"])
        self.assertEqual("solver_winning_path_preference", converted["reason"])
        self.assertEqual(row["state_key"], converted["state"])
        self.assertEqual(row["state_key"], converted["state_key"])
        self.assertEqual(row["preferred_action"], converted["preferred_action"])
        self.assertEqual(row["rejected_action"], converted["rejected_action"])
        self.assertEqual(0, converted["solution_step"])
        self.assertEqual(5000, converted["max_nodes"])
        self.assertEqual(200, converted["max_depth"])

    def test_convert_row_uses_real_state_dict_when_present(self):
        row = self._valid_row(include_state=True)

        converted = convert_row(row)

        self.assertIsInstance(converted["state"], dict)
        self.assertEqual(row["state"], converted["state"])
        self.assertEqual(row["state_key"], converted["state_key"])

    def test_convert_preferences_writes_only_valid_distinct_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "prefs.jsonl"
            output_path = Path(tmpdir) / "out.jsonl"
            rows = [
                self._valid_row(),
                {**self._valid_row(include_state=True), "solution_step": 1},
                {**self._valid_row(), "preferred_action": move("COL_TO_FREE", 0, 0)},
                {"seed": 1, "preferred_action": move("COL_TO_HOME", 0)},
            ]
            input_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            summary = convert_preferences(input_path, output_path)
            converted = self._read_rows(output_path)

        self.assertEqual(4, summary["preferences_read"])
        self.assertEqual(2, summary["comparisons_written"])
        self.assertEqual(2, summary["skipped_invalid"])
        self.assertEqual(1, summary["state_rows"])
        self.assertEqual(1, summary["fallback_state_rows"])
        self.assertEqual([1], summary["seeds"])
        self.assertEqual(2, summary["solution_steps_covered"])
        self.assertEqual({"solver_winning_path_preference": 2}, summary["reason_counts"])
        self.assertEqual(2, len(converted))

    def test_real_state_output_is_accepted_by_comparison_feature_loader(self):
        from train_policy import comparison_features_from_pair

        pair = convert_row(self._valid_row(include_state=True))

        state_features, preferred_features, rejected_features = comparison_features_from_pair(pair)

        self.assertEqual(272, len(state_features))
        self.assertEqual(46, len(preferred_features))
        self.assertEqual(46, len(rejected_features))

    def test_fallback_state_key_output_is_not_training_feature_compatible(self):
        from train_policy import comparison_features_from_pair

        pair = convert_row(self._valid_row())

        with self.assertRaises((AttributeError, ValueError)):
            comparison_features_from_pair(pair)

    def test_output_directory_is_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "prefs.jsonl"
            output_path = Path(tmpdir) / "nested" / "out.jsonl"
            input_path.write_text(json.dumps(self._valid_row()) + "\n", encoding="utf-8")

            convert_preferences(input_path, output_path)

            self.assertTrue(output_path.exists())

    def test_missing_input_returns_nonzero_and_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "out.jsonl"

            with redirect_stderr(StringIO()):
                code = main(["--preferences", str(Path(tmpdir) / "missing.jsonl"), "--output", str(output_path)])

            self.assertNotEqual(0, code)
            self.assertFalse(output_path.exists())

    def test_module_does_not_import_solver_game_training_or_torch(self):
        source = Path(solver_preference_to_comparison.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _valid_row(self, include_state=False):
        row = {
            "version": 1,
            "source": "solver_observer",
            "seed": 1,
            "solution_step": 0,
            "state_key": [["state"]],
            "preferred_action": move("COL_TO_HOME", 0),
            "preferred_action_index": 0,
            "rejected_action": move("COL_TO_FREE", 0, 0),
            "rejected_action_index": 1,
            "reason": "solver_winning_path_preference",
            "max_nodes": 5000,
            "max_depth": 200,
        }
        if include_state:
            row["state"] = self._valid_state()
        return row

    def _valid_state(self):
        return {
            "columns": [[{"suit": "SPADES", "value": 1}]] + [[] for _ in range(7)],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        }

    def _read_rows(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    unittest.main()
