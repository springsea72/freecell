import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import solver_value_dataset_builder
from solver_value_dataset_builder import build_value_dataset, main, value_row_from_outcome


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverValueDatasetBuilderTests(unittest.TestCase):
    def test_normal_conversion_outputs_value_row(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "outcome.jsonl"
            output_path = Path(tmpdir) / "value.jsonl"
            self._write_rows(input_path, [self._outcome_row()])

            summary = build_value_dataset(input_path, output_path)
            rows = self._read_rows(output_path)

        self.assertEqual(1, summary["rows_read"])
        self.assertEqual(1, summary["rows_written"])
        self.assertEqual(1, len(rows))
        row = rows[0]
        self.assertEqual(1, row["version"])
        self.assertEqual("solver_outcome_value", row["source"])
        self.assertEqual("solution_path", row["child_search_status"])
        self.assertTrue(row["child_eventual_solution"])
        self.assertEqual(3, row["child_distance_to_solution"])
        self.assertEqual(3, row["child_min_remaining_solution_steps"])
        self.assertEqual(0.75, row["state_value"])
        self.assertEqual("solver_value_dataset_v1", row["generator_version"])

    def test_missing_state_is_skipped(self):
        _, reason = value_row_from_outcome(self._outcome_row(state=None))

        self.assertEqual("skipped_missing_state", reason)

    def test_missing_state_value_is_skipped(self):
        row = self._outcome_row(state_value=None)

        value_row, reason = value_row_from_outcome(row)

        self.assertIsNone(value_row)
        self.assertEqual("skipped_missing_value", reason)

    def test_invalid_action_index_is_skipped(self):
        row = self._outcome_row(action_index=5)

        value_row, reason = value_row_from_outcome(row)

        self.assertIsNone(value_row)
        self.assertEqual("skipped_invalid_action_index", reason)

    def test_action_mismatch_is_skipped(self):
        row = self._outcome_row(action=move("COL_TO_FREE", 0, 0), action_index=0)

        value_row, reason = value_row_from_outcome(row)

        self.assertIsNone(value_row)
        self.assertEqual("skipped_action_mismatch", reason)

    def test_summary_counts_all_skip_reasons(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "outcome.jsonl"
            output_path = Path(tmpdir) / "value.jsonl"
            rows = [
                self._outcome_row(),
                self._outcome_row(state=None),
                self._outcome_row(state_value=None),
                self._outcome_row(action_index=9),
                self._outcome_row(action=move("COL_TO_FREE", 0, 0), action_index=0),
            ]
            self._write_rows(input_path, rows)

            summary = build_value_dataset(input_path, output_path)

        self.assertEqual(5, summary["rows_read"])
        self.assertEqual(1, summary["rows_written"])
        self.assertEqual(1, summary["skipped_missing_state"])
        self.assertEqual(1, summary["skipped_missing_value"])
        self.assertEqual(1, summary["skipped_invalid_action_index"])
        self.assertEqual(1, summary["skipped_action_mismatch"])

    def test_missing_input_returns_nonzero_and_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "value.jsonl"

            with redirect_stderr(StringIO()):
                code = main(["--outcome-labels", str(Path(tmpdir) / "missing.jsonl"), "--output", str(output_path)])

        self.assertNotEqual(0, code)
        self.assertFalse(output_path.exists())

    def test_module_does_not_import_search_training_or_torch(self):
        source = Path(solver_value_dataset_builder.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _outcome_row(self, state=True, state_value=0.75, action=None, action_index=0):
        legal_moves = [move("COL_TO_HOME", 0), move("COL_TO_FREE", 0, 0)]
        selected_action = legal_moves[0] if action is None else action
        return {
            "version": 1,
            "source": "solver_search_outcome",
            "seed": 1,
            "state": self._state() if state is True else state,
            "state_key": [["state"]],
            "legal_moves": legal_moves,
            "action": selected_action,
            "action_index": action_index,
            "labels": {
                "child_search_status": "solution_path",
                "child_eventual_solution": True,
                "child_distance_to_solution": 3,
                "child_min_remaining_solution_steps": 3,
                "state_value": state_value,
            },
            "generator_version": "solver_outcome_label_v1",
        }

    def _state(self):
        return {
            "columns": [[{"suit": "SPADES", "value": 1}]] + [[] for _ in range(7)],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        }

    def _write_rows(self, path, rows):
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    def _read_rows(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    unittest.main()
