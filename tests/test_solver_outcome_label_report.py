import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import solver_outcome_label_report
from solver_outcome_label_report import (
    load_outcome_rows,
    main,
    render_json,
    render_text,
    summarize_outcome_rows,
)


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverOutcomeLabelReportTests(unittest.TestCase):
    def test_status_distribution_and_named_row_counts(self):
        summary = summarize_outcome_rows(self._rows())

        self.assertEqual(6, summary["rows"])
        self.assertEqual({"solution_path": 1, "duplicate": 1, "unapplied": 1, "expanded": 1, "generated_unexpanded": 1, "unresolved": 1}, summary["status_counts"])
        self.assertEqual(1, summary["solution_path_rows"])
        self.assertEqual(1, summary["duplicate_rows"])
        self.assertEqual(1, summary["unapplied_rows"])
        self.assertEqual(1, summary["expanded_rows"])
        self.assertEqual(1, summary["generated_unexpanded_rows"])
        self.assertEqual(1, summary["unresolved_rows"])

    def test_eventual_solution_true_false_and_null_are_separate(self):
        summary = summarize_outcome_rows(self._rows())

        self.assertEqual({"true": 1, "false": 2, "null": 3}, summary["eventual_solution_counts"])

    def test_state_value_min_max_average(self):
        summary = summarize_outcome_rows(self._rows())

        self.assertEqual(2, summary["state_value_count"])
        self.assertEqual(0.25, summary["state_value_min"])
        self.assertEqual(0.75, summary["state_value_max"])
        self.assertEqual(0.5, summary["state_value_average"])

    def test_invalid_action_index_and_action_mismatch_are_counted(self):
        rows = self._rows()
        rows.append({**self._row("unresolved", None), "action_index": 4})
        rows.append({**self._row("unresolved", None), "action": move("COL_TO_FREE", 7, 0)})

        summary = summarize_outcome_rows(rows)

        self.assertEqual(1, summary["invalid_action_index_count"])
        self.assertEqual(1, summary["action_mismatch_count"])
        self.assertTrue(summary["training_risk_flags"]["has_action_mismatch"])

    def test_missing_state_and_risk_flags(self):
        rows = self._rows()
        rows.append({**self._row("unresolved", None), "state": None})

        summary = summarize_outcome_rows(rows)

        self.assertEqual(1, summary["missing_state_count"])
        self.assertTrue(summary["training_risk_flags"]["has_unresolved_rows"])
        self.assertTrue(summary["training_risk_flags"]["has_generated_unexpanded_rows"])
        self.assertTrue(summary["training_risk_flags"]["has_null_eventual_solution"])
        self.assertTrue(summary["training_risk_flags"]["has_missing_state"])

    def test_text_and_json_output_are_stable_and_parseable(self):
        summary = summarize_outcome_rows(self._rows())

        text = render_text(summary)
        parsed = json.loads(render_json(summary))

        self.assertIn("rows: 6", text)
        self.assertIn("status_counts:", text)
        self.assertEqual(6, parsed["rows"])
        self.assertEqual(1, parsed["status_counts"]["solution_path"])

    def test_load_outcome_rows_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "outcome.jsonl"
            path.write_text(json.dumps(self._row("solution_path", True)) + "\n\n", encoding="utf-8")

            rows = load_outcome_rows(path)

        self.assertEqual(1, len(rows))

    def test_missing_input_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with redirect_stderr(StringIO()):
                code = main(["--outcome-labels", str(Path(tmpdir) / "missing.jsonl")])

        self.assertNotEqual(0, code)

    def test_empty_jsonl_returns_zero_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.jsonl"
            path.write_text("", encoding="utf-8")

            with redirect_stdout(StringIO()) as stdout:
                code = main(["--outcome-labels", str(path), "--format", "json"])
            summary = json.loads(stdout.getvalue())

        self.assertEqual(0, code)
        self.assertEqual(0, summary["rows"])
        self.assertEqual(0, summary["state_value_count"])

    def test_module_does_not_import_solver_game_training_or_torch(self):
        source = Path(solver_outcome_label_report.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _rows(self):
        return [
            self._row("solution_path", True, state_value=0.75),
            self._row("duplicate", False),
            self._row("unapplied", False),
            self._row("expanded", None, state_value=0.25),
            self._row("generated_unexpanded", None),
            self._row("unresolved", None),
        ]

    def _row(self, status, eventual_solution, state_value=None):
        action = move("COL_TO_HOME", 0)
        row = {
            "version": 1,
            "source": "solver_search_outcome",
            "seed": 1,
            "state": self._state(),
            "state_key": [["state", status]],
            "legal_moves": [action, move("COL_TO_FREE", 0, 0)],
            "action": action,
            "action_index": 0,
            "labels": {
                "child_search_status": status,
                "child_eventual_solution": eventual_solution,
                "state_value": state_value,
            },
            "search_budget": {"max_nodes": 5000, "max_depth": 200},
            "generator_version": "solver_outcome_label_v1",
        }
        return row

    def _state(self):
        return {
            "columns": [[] for _ in range(8)],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        }


if __name__ == "__main__":
    unittest.main()
