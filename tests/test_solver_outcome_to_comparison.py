import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import solver_outcome_to_comparison
from solver_outcome_to_comparison import convert_outcome_labels, main


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverOutcomeToComparisonTests(unittest.TestCase):
    def test_solution_path_vs_duplicate_generates_pair_in_same_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "outcome.jsonl"
            output_path = Path(tmpdir) / "comparison.jsonl"
            self._write_rows(
                input_path,
                [
                    self._row("root", "solution_path", 0, move("COL_TO_HOME", 0)),
                    self._row("root", "duplicate", 1, move("COL_TO_FREE", 0, 0)),
                ],
            )

            summary = convert_outcome_labels(input_path, output_path)
            pairs = self._read_rows(output_path)

        self.assertEqual(2, summary["rows_read"])
        self.assertEqual(1, summary["pairs_written"])
        self.assertEqual({"duplicate": 1}, summary["rejected_status_counts"])
        self.assertEqual("solver_outcome", pairs[0]["source"])
        self.assertEqual("solution_path_over_proven_bad_child", pairs[0]["reason"])
        self.assertEqual(move("COL_TO_HOME", 0), pairs[0]["preferred_action"])
        self.assertEqual(move("COL_TO_FREE", 0, 0), pairs[0]["rejected_action"])

    def test_solution_path_vs_unapplied_generates_pair(self):
        pairs, summary = self._convert_rows(
            [
                self._row("root", "solution_path", 0, move("COL_TO_HOME", 0)),
                self._row("root", "unapplied", 1, move("COL_TO_FREE", 0, 0)),
            ]
        )

        self.assertEqual(1, summary["pairs_written"])
        self.assertEqual({"unapplied": 1}, summary["rejected_status_counts"])
        self.assertEqual("unapplied", pairs[0]["labels"]["rejected"]["child_search_status"])

    def test_uncertain_statuses_are_not_used_as_rejected(self):
        _, summary = self._convert_rows(
            [
                self._row("root", "solution_path", 0, move("COL_TO_HOME", 0)),
                self._row("root", "expanded", 1, move("COL_TO_COL", 0, 1)),
                self._row("root", "generated_unexpanded", 2, move("COL_TO_FREE", 0, 0)),
                self._row("root", "unresolved", 3, move("FREE_TO_COL", 0, 1)),
            ]
        )

        self.assertEqual(0, summary["pairs_written"])
        self.assertEqual(1, summary["skipped_no_rejected"])

    def test_missing_preferred_or_rejected_state_is_counted(self):
        _, summary = self._convert_rows(
            [
                self._row("only_rejected", "duplicate", 1, move("COL_TO_FREE", 0, 0)),
                self._row("only_preferred", "solution_path", 0, move("COL_TO_HOME", 0)),
            ]
        )

        self.assertEqual(0, summary["pairs_written"])
        self.assertEqual(1, summary["states_with_preferred"])
        self.assertEqual(1, summary["states_with_rejected"])
        self.assertEqual(1, summary["skipped_no_preferred"])
        self.assertEqual(1, summary["skipped_no_rejected"])

    def test_missing_state_and_invalid_action_are_skipped(self):
        rows = [
            self._row("root", "solution_path", 0, move("COL_TO_HOME", 0), state=None),
            self._row("root", "duplicate", 9, move("COL_TO_FREE", 0, 0)),
            self._row("ok", "solution_path", 0, move("COL_TO_HOME", 0)),
            self._row("ok", "duplicate", 1, move("COL_TO_FREE", 0, 0)),
        ]

        pairs, summary = self._convert_rows(rows)

        self.assertEqual(1, summary["skipped_missing_state"])
        self.assertEqual(1, summary["skipped_invalid_action"])
        self.assertEqual(1, summary["pairs_written"])
        self.assertEqual(1, len(pairs))

    def test_output_is_accepted_by_comparison_feature_loader(self):
        from train_policy import comparison_features_from_pair

        pairs, _ = self._convert_rows(
            [
                self._row("root", "solution_path", 0, move("COL_TO_HOME", 0)),
                self._row("root", "duplicate", 1, move("COL_TO_FREE", 0, 0)),
            ]
        )

        state_features, preferred_features, rejected_features = comparison_features_from_pair(pairs[0])

        self.assertEqual(272, len(state_features))
        self.assertEqual(46, len(preferred_features))
        self.assertEqual(46, len(rejected_features))

    def test_missing_input_returns_nonzero_and_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "out.jsonl"

            with redirect_stderr(StringIO()):
                code = main(["--outcome-labels", str(Path(tmpdir) / "missing.jsonl"), "--output", str(output)])

        self.assertNotEqual(0, code)
        self.assertFalse(output.exists())

    def test_empty_jsonl_writes_empty_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "empty.jsonl"
            output_path = Path(tmpdir) / "out.jsonl"
            input_path.write_text("", encoding="utf-8")

            summary = convert_outcome_labels(input_path, output_path)

            self.assertEqual(0, summary["rows_read"])
            self.assertEqual(0, summary["pairs_written"])
            self.assertTrue(output_path.exists())
            self.assertEqual("", output_path.read_text(encoding="utf-8"))

    def test_output_directory_is_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "outcome.jsonl"
            output_path = Path(tmpdir) / "nested" / "comparison.jsonl"
            self._write_rows(
                input_path,
                [
                    self._row("root", "solution_path", 0, move("COL_TO_HOME", 0)),
                    self._row("root", "duplicate", 1, move("COL_TO_FREE", 0, 0)),
                ],
            )

            convert_outcome_labels(input_path, output_path)

            self.assertTrue(output_path.exists())

    def test_module_does_not_import_solver_game_training_or_torch(self):
        source = Path(solver_outcome_to_comparison.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _convert_rows(self, rows):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "outcome.jsonl"
            output_path = Path(tmpdir) / "comparison.jsonl"
            self._write_rows(input_path, rows)

            summary = convert_outcome_labels(input_path, output_path)
            pairs = self._read_rows(output_path)

        return pairs, summary

    def _row(self, marker, status, action_index, action, state=True):
        legal_moves = [
            move("COL_TO_HOME", 0),
            move("COL_TO_FREE", 0, 0),
            move("COL_TO_COL", 0, 1),
            move("FREE_TO_COL", 0, 1),
        ]
        return {
            "version": 1,
            "source": "solver_search_outcome",
            "seed": 1,
            "state": self._state(marker) if state is True else state,
            "state_key": [["state", marker]],
            "legal_moves": legal_moves,
            "action": action,
            "action_index": action_index,
            "labels": {
                "child_search_status": status,
                "child_eventual_solution": status == "solution_path" or (False if status in {"duplicate", "unapplied"} else None),
            },
            "solver_context": {
                "parent_node_id": 1,
                "child_node_id": 2,
                "parent_depth": 0,
                "child_depth": 1,
                "duplicate": status == "duplicate",
                "applied": status != "unapplied",
                "expanded": False,
            },
            "search_budget": {"max_nodes": 5000, "max_depth": 200},
            "generator_version": "solver_outcome_label_v1",
        }

    def _state(self, marker):
        return {
            "columns": [[{"suit": "SPADES", "value": 1, "marker": marker}]] + [[] for _ in range(7)],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        }

    def _write_rows(self, path, rows):
        path.write_text("\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""), encoding="utf-8")

    def _read_rows(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    unittest.main()
