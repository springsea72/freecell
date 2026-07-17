import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import solver_preference_report
from solver_preference_report import load_preferences, main, render_json, render_text, summarize_preferences


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverPreferenceReportTests(unittest.TestCase):
    def test_summary_counts_move_types_and_steps(self):
        rows = self._sample_rows()

        summary = summarize_preferences(rows)

        self.assertEqual(4, summary["rows"])
        self.assertEqual([1], summary["seeds"])
        self.assertEqual(3, summary["solution_steps_covered"])
        self.assertEqual(0, summary["min_solution_step"])
        self.assertEqual(3, summary["max_solution_step"])
        self.assertEqual([2], summary["missing_solution_steps"])
        self.assertEqual(1, summary["pairs_per_step_min"])
        self.assertEqual(2, summary["pairs_per_step_max"])
        self.assertEqual(4 / 3, summary["pairs_per_step_average"])
        self.assertEqual({"COL_TO_HOME": 3, "FREE_TO_HOME": 1}, summary["preferred_move_types"])
        self.assertEqual({"COL_TO_FREE": 2, "COL_TO_HOME": 1, "FREE_TO_COL": 1}, summary["rejected_move_types"])

    def test_duplicate_and_same_action_counts_are_reported(self):
        rows = self._sample_rows()

        summary = summarize_preferences(rows)

        self.assertEqual(1, summary["same_preferred_rejected_count"])
        self.assertEqual(1, summary["duplicate_pair_count"])
        self.assertEqual(0.5, summary["preferred_action_index_average"])
        self.assertEqual(1.25, summary["rejected_action_index_average"])

    def test_text_output_is_stable(self):
        text = render_text(summarize_preferences(self._sample_rows()))

        self.assertIn("rows: 4", text)
        self.assertIn("solution_steps_covered: 3", text)
        self.assertIn("preferred_move_types:", text)
        self.assertIn("duplicate_pair_count: 1", text)

    def test_json_output_is_parseable(self):
        summary = summarize_preferences(self._sample_rows())

        parsed = json.loads(render_json(summary))

        self.assertEqual(summary, parsed)

    def test_empty_jsonl_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.jsonl"
            path.write_text("", encoding="utf-8")

            rows = load_preferences(path)
            summary = summarize_preferences(rows)

        self.assertEqual([], rows)
        self.assertEqual(0, summary["rows"])
        self.assertEqual(0, summary["solution_steps_covered"])
        self.assertEqual([], summary["missing_solution_steps"])

    def test_missing_file_returns_nonzero(self):
        with redirect_stderr(StringIO()):
            code = main(["--preferences", "missing.jsonl", "--format", "json"])

        self.assertNotEqual(0, code)

    def test_load_preferences_reads_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "prefs.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in self._sample_rows()) + "\n", encoding="utf-8")

            rows = load_preferences(path)

        self.assertEqual(4, len(rows))
        self.assertEqual("solver_observer", rows[0]["source"])

    def test_module_does_not_import_solver_game_training_or_torch(self):
        source = Path(solver_preference_report.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _sample_rows(self):
        base = {
            "version": 1,
            "source": "solver_observer",
            "seed": 1,
            "state_key": [["state"]],
            "reason": "solver_winning_path_preference",
            "max_nodes": 5000,
            "max_depth": 200,
        }
        rows = [
            {
                **base,
                "solution_step": 0,
                "preferred_action": move("COL_TO_HOME", 0),
                "rejected_action": move("COL_TO_FREE", 0, 0),
                "preferred_action_index": 0,
                "rejected_action_index": 1,
            },
            {
                **base,
                "solution_step": 0,
                "preferred_action": move("COL_TO_HOME", 0),
                "rejected_action": move("COL_TO_FREE", 0, 0),
                "preferred_action_index": 0,
                "rejected_action_index": 1,
            },
            {
                **base,
                "solution_step": 1,
                "preferred_action": move("FREE_TO_HOME", 1),
                "rejected_action": move("FREE_TO_COL", 1, 2),
                "preferred_action_index": 1,
                "rejected_action_index": 2,
            },
            {
                **base,
                "solution_step": 3,
                "preferred_action": move("COL_TO_HOME", 2),
                "rejected_action": move("COL_TO_HOME", 2),
                "preferred_action_index": 1,
                "rejected_action_index": 1,
            },
        ]
        return rows


if __name__ == "__main__":
    unittest.main()
