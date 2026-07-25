import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import solver_outcome_label_builder
from solver_outcome_label_builder import build_outcome_labels, main


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverOutcomeLabelBuilderTests(unittest.TestCase):
    def test_state_fixture_generates_one_row_per_legal_move(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._write_fixture(tmpdir)
            output = Path(tmpdir) / "outcome.jsonl"

            summary = build_outcome_labels(manifest, output)
            rows = self._read_rows(output)

        self.assertEqual([1], summary["seeds"])
        self.assertEqual(3, summary["states_read"])
        self.assertEqual(7, summary["rows_written"])
        self.assertEqual(7, len(rows))
        for row in rows:
            self.assertIsInstance(row["state"], dict)
            self.assertEqual(row["action"], row["legal_moves"][row["action_index"]])

    def test_solution_path_action_has_solution_labels_distance_and_value(self):
        rows = self._rows_from_fixture()
        solution = self._find_status(rows, "solution_path")

        self.assertTrue(solution["labels"]["on_solution_path"])
        self.assertTrue(solution["labels"]["child_eventual_solution"])
        self.assertEqual(1, solution["labels"]["child_distance_to_solution"])
        self.assertEqual(1, solution["labels"]["child_min_remaining_solution_steps"])
        self.assertIsNotNone(solution["labels"]["state_value"])
        self.assertGreaterEqual(solution["labels"]["state_value"], 0)
        self.assertLessEqual(solution["labels"]["state_value"], 1)

    def test_state_value_applies_to_all_rows_from_solution_path_state(self):
        rows = self._rows_from_fixture()

        root_rows = [row for row in rows if row["solver_context"]["parent_node_id"] == 0]
        off_path_rows = [row for row in rows if row["solver_context"]["parent_node_id"] == 1]

        self.assertTrue(root_rows)
        self.assertTrue(all(row["labels"]["state_value"] is not None for row in root_rows))
        self.assertTrue(all(row["labels"]["state_value"] is None for row in off_path_rows))

    def test_duplicate_child_is_marked_false_solution(self):
        rows = self._rows_from_fixture()
        duplicate = self._find_status(rows, "duplicate")

        self.assertFalse(duplicate["labels"]["child_eventual_solution"])
        self.assertEqual("duplicate", duplicate["labels"]["child_duplicate_or_loop_risk"])
        self.assertTrue(duplicate["solver_context"]["duplicate"])

    def test_applied_false_child_is_marked_unapplied(self):
        rows = self._rows_from_fixture()
        unapplied = self._find_status(rows, "unapplied")

        self.assertFalse(unapplied["labels"]["child_eventual_solution"])
        self.assertFalse(unapplied["solver_context"]["applied"])

    def test_generated_but_not_expanded_child_is_marked(self):
        rows = self._rows_from_fixture()
        generated = self._find_status(rows, "generated_unexpanded")

        self.assertIsNone(generated["labels"]["child_eventual_solution"])
        self.assertFalse(generated["solver_context"]["expanded"])
        self.assertIsNone(generated["solver_context"]["child_node_id"])

    def test_expanded_child_is_marked_expanded(self):
        rows = self._rows_from_fixture()
        expanded = self._find_status(rows, "expanded")

        self.assertIsNone(expanded["labels"]["child_eventual_solution"])
        self.assertTrue(expanded["solver_context"]["expanded"])
        self.assertEqual(1, expanded["solver_context"]["child_node_id"])

    def test_missing_child_event_is_marked_unresolved(self):
        rows = self._rows_from_fixture()
        unresolved = self._find_status(rows, "unresolved")

        self.assertIsNone(unresolved["labels"]["child_eventual_solution"])
        self.assertEqual("unknown", unresolved["labels"]["child_duplicate_or_loop_risk"])
        self.assertIsNone(unresolved["solver_context"]["applied"])

    def test_expand_without_state_is_skipped_and_counted(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._write_fixture(tmpdir, include_missing_state=True)
            output = Path(tmpdir) / "outcome.jsonl"

            summary = build_outcome_labels(manifest, output)
            rows = self._read_rows(output)

        self.assertEqual(1, summary["skipped_missing_state"])
        self.assertEqual(7, summary["rows_written"])
        self.assertEqual(7, len(rows))

    def test_main_missing_event_file_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = Path(tmpdir) / "manifest.json"
            output = Path(tmpdir) / "outcome.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "max_nodes": 10,
                        "max_depth": 5,
                        "results": [
                            {
                                "seed": 1,
                                "solved": True,
                                "retained_events": True,
                                "event_file": "events/missing.jsonl",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with redirect_stderr(StringIO()):
                code = main(["--manifest", str(manifest), "--output", str(output)])

        self.assertNotEqual(0, code)
        self.assertFalse(output.exists())

    def test_module_does_not_import_training_model_or_torch(self):
        source = Path(solver_outcome_label_builder.__file__).read_text(encoding="utf-8")

        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _rows_from_fixture(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = self._write_fixture(tmpdir)
            output = Path(tmpdir) / "outcome.jsonl"

            build_outcome_labels(manifest, output)
            return self._read_rows(output)

    def _write_fixture(self, tmpdir, include_missing_state=False):
        root = Path(tmpdir)
        events_dir = root / "events"
        events_dir.mkdir()
        root_solution = move("COL_TO_HOME", 0)
        final_solution = move("FREE_TO_HOME", 0)
        rows = [
            {
                "event": "expand",
                "node_id": 0,
                "depth": 0,
                "state_key": [["root"]],
                "state": self._state("root"),
                "legal_moves": [
                    root_solution,
                    move("COL_TO_FREE", 0, 0),
                    move("COL_TO_FREE", 0, 1),
                    move("COL_TO_COL", 1, 2),
                    move("FREE_TO_COL", 0, 2),
                    move("COL_TO_COL", 2, 3),
                ],
            },
            {
                "event": "child",
                "parent_id": 0,
                "depth": 1,
                "move": root_solution,
                "state_key": [["after_solution"]],
                "duplicate": False,
                "applied": True,
            },
            {
                "event": "child",
                "parent_id": 0,
                "depth": 1,
                "move": move("COL_TO_FREE", 0, 0),
                "state_key": [["duplicate"]],
                "duplicate": True,
                "applied": True,
            },
            {
                "event": "child",
                "parent_id": 0,
                "depth": 1,
                "move": move("COL_TO_FREE", 0, 1),
                "state_key": None,
                "duplicate": False,
                "applied": False,
            },
            {
                "event": "child",
                "parent_id": 0,
                "depth": 1,
                "move": move("COL_TO_COL", 1, 2),
                "state_key": [["generated"]],
                "duplicate": False,
                "applied": True,
            },
            {
                "event": "child",
                "parent_id": 0,
                "depth": 1,
                "move": move("FREE_TO_COL", 0, 2),
                "state_key": [["expanded"]],
                "duplicate": False,
                "applied": True,
            },
            {
                "event": "expand",
                "node_id": 1,
                "depth": 1,
                "state_key": [["expanded"]],
                "state": self._state("expanded"),
                "legal_moves": [],
            },
            {
                "event": "expand",
                "node_id": 2,
                "depth": 1,
                "state_key": [["after_solution"]],
                "state": self._state("after_solution"),
                "legal_moves": [final_solution],
            },
            {
                "event": "child",
                "parent_id": 2,
                "depth": 2,
                "move": final_solution,
                "state_key": [["won"]],
                "duplicate": False,
                "applied": True,
            },
            {"event": "solution", "moves": [root_solution, final_solution]},
            {"event": "finish", "solved": True},
        ]
        if include_missing_state:
            rows.insert(
                0,
                {
                    "event": "expand",
                    "node_id": 99,
                    "depth": 0,
                    "state_key": [["missing_state"]],
                    "legal_moves": [move("COL_TO_HOME", 7)],
                },
            )

        event_path = events_dir / "seed_000001.jsonl"
        event_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        manifest = {
            "max_nodes": 10,
            "max_depth": 5,
            "results": [
                {
                    "seed": 1,
                    "solved": True,
                    "retained_events": True,
                    "event_file": "events/seed_000001.jsonl",
                }
            ],
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path

    def _read_rows(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def _find_status(self, rows, status):
        return next(row for row in rows if row["labels"]["child_search_status"] == status)

    def _state(self, marker):
        return {
            "columns": [[{"suit": "SPADES", "value": 1, "marker": marker}]] + [[] for _ in range(7)],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        }


if __name__ == "__main__":
    unittest.main()
