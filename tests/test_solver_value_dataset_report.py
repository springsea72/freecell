import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import solver_value_dataset_report
from solver_value_dataset_report import main, render_json, render_text, summarize_value_rows


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverValueDatasetReportTests(unittest.TestCase):
    def test_summary_counts_values_statuses_eventual_and_moves(self):
        summary = summarize_value_rows(self._rows())

        self.assertEqual(3, summary["rows"])
        self.assertEqual(2, summary["unique_states"])
        self.assertEqual(0.25, summary["state_value_min"])
        self.assertEqual(0.75, summary["state_value_max"])
        self.assertEqual(0.5, summary["state_value_average"])
        self.assertEqual({"duplicate": 1, "solution_path": 2}, summary["child_search_status_counts"])
        self.assertEqual({"true": 2, "false": 1, "null": 0}, summary["child_eventual_solution_counts"])
        self.assertEqual({"COL_TO_FREE": 1, "COL_TO_HOME": 2}, summary["move_type_counts"])

    def test_invalid_mismatch_and_missing_state_are_reported(self):
        rows = self._rows()
        rows.append({**self._row("bad_index", "solution_path", True, 0.5), "action_index": 8})
        rows.append({**self._row("mismatch", "solution_path", True, 0.5), "action": move("FREE_TO_HOME", 0)})
        rows.append({**self._row("missing_state", "solution_path", True, 0.5), "state": None})

        summary = summarize_value_rows(rows)

        self.assertEqual(1, summary["invalid_action_index_count"])
        self.assertEqual(1, summary["action_mismatch_count"])
        self.assertEqual(1, summary["missing_state_count"])

    def test_text_and_json_output_are_stable_and_parseable(self):
        summary = summarize_value_rows(self._rows())

        text = render_text(summary)
        parsed = json.loads(render_json(summary))

        self.assertIn("rows: 3", text)
        self.assertIn("state_value_average: 0.500000", text)
        self.assertEqual(3, parsed["rows"])
        self.assertEqual(2, parsed["unique_states"])

    def test_missing_input_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with redirect_stderr(StringIO()):
                code = main(["--value-dataset", str(Path(tmpdir) / "missing.jsonl")])

        self.assertNotEqual(0, code)

    def test_empty_jsonl_returns_zero_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.jsonl"
            path.write_text("", encoding="utf-8")

            with redirect_stdout(StringIO()) as stdout:
                code = main(["--value-dataset", str(path), "--format", "json"])
            summary = json.loads(stdout.getvalue())

        self.assertEqual(0, code)
        self.assertEqual(0, summary["rows"])
        self.assertEqual(0, summary["unique_states"])
        self.assertIsNone(summary["state_value_average"])
        self.assertEqual({}, summary["child_search_status_counts"])

    def test_module_does_not_import_search_training_or_torch(self):
        source = Path(solver_value_dataset_report.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _rows(self):
        return [
            self._row("a", "solution_path", True, 0.75),
            self._row("a", "duplicate", False, 0.5, action_index=1),
            self._row("b", "solution_path", True, 0.25),
        ]

    def _row(self, marker, status, eventual_solution, value, action_index=0):
        legal_moves = [move("COL_TO_HOME", 0), move("COL_TO_FREE", 0, 0)]
        return {
            "version": 1,
            "source": "solver_outcome_value",
            "seed": 1,
            "state": self._state(marker),
            "state_key": [["state", marker]],
            "legal_moves": legal_moves,
            "action": legal_moves[action_index],
            "action_index": action_index,
            "child_search_status": status,
            "child_eventual_solution": eventual_solution,
            "child_distance_to_solution": 1 if eventual_solution else None,
            "child_min_remaining_solution_steps": 1 if eventual_solution else None,
            "state_value": value,
            "generator_version": "solver_value_dataset_v1",
        }

    def _state(self, marker):
        return {
            "columns": [[{"suit": "SPADES", "value": 1, "marker": marker}]] + [[] for _ in range(7)],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        }


if __name__ == "__main__":
    unittest.main()
