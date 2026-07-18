import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import solver_preference_builder
from solver_preference_builder import build_preference_candidates, main
from solver_preference_report import summarize_preferences


def move(move_type, from_idx, to_idx=None, count=1):
    return {"move_type": move_type, "from_idx": from_idx, "to_idx": to_idx, "count": count}


class SolverPreferenceBuilderTests(unittest.TestCase):
    def test_fixture_event_jsonl_generates_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)
            output = Path(tmpdir) / "pairs.jsonl"

            summary = build_preference_candidates(manifest_path, output, max_rejected_per_state=2)
            rows = self._read_rows(output)

        self.assertEqual([1], summary["solved_seeds"])
        self.assertEqual(2, summary["solution_steps"])
        self.assertEqual(2, summary["matched_solution_steps"])
        self.assertEqual(3, summary["pairs_written"])
        self.assertEqual(0, summary["skipped_unmatched_solution_steps"])
        self.assertEqual("solver_observer", rows[0]["source"])
        self.assertEqual("solver_winning_path_preference", rows[0]["reason"])

    def test_preferred_and_rejected_come_from_same_legal_moves(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)
            output = Path(tmpdir) / "pairs.jsonl"

            build_preference_candidates(manifest_path, output, max_rejected_per_state=1)
            rows = self._read_rows(output)

        first = rows[0]
        self.assertEqual(move("COL_TO_HOME", 0), first["preferred_action"])
        self.assertEqual(move("COL_TO_FREE", 0, 0), first["rejected_action"])
        self.assertEqual(0, first["preferred_action_index"])
        self.assertEqual(1, first["rejected_action_index"])
        self.assertNotEqual(first["preferred_action"], first["rejected_action"])

    def test_expand_state_is_preserved_in_preference_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir, include_state=True)
            output = Path(tmpdir) / "pairs.jsonl"

            build_preference_candidates(manifest_path, output, max_rejected_per_state=1)
            rows = self._read_rows(output)

        self.assertIn("state", rows[0])
        self.assertEqual(self._state("root"), rows[0]["state"])
        self.assertIn("state_key", rows[0])
        self.assertEqual([["root"]], rows[0]["state_key"])

    def test_old_expand_without_state_still_generates_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)
            output = Path(tmpdir) / "pairs.jsonl"

            summary = build_preference_candidates(manifest_path, output, max_rejected_per_state=1)
            rows = self._read_rows(output)

        self.assertEqual(2, summary["pairs_written"])
        self.assertNotIn("state", rows[0])
        self.assertIn("state_key", rows[0])

    def test_preference_report_accepts_rows_with_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir, include_state=True)
            output = Path(tmpdir) / "pairs.jsonl"

            build_preference_candidates(manifest_path, output, max_rejected_per_state=1)
            summary = summarize_preferences(self._read_rows(output))

        self.assertEqual(2, summary["rows"])
        self.assertEqual(2, summary["solution_steps_covered"])
        self.assertEqual(0, summary["same_preferred_rejected_count"])

    def test_max_rejected_per_state_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)
            output = Path(tmpdir) / "pairs.jsonl"

            summary = build_preference_candidates(manifest_path, output, max_rejected_per_state=1)
            rows = self._read_rows(output)

        self.assertEqual(2, summary["pairs_written"])
        self.assertEqual(2, len(rows))

    def test_unmatched_solution_step_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir, unmatched=True)
            output = Path(tmpdir) / "pairs.jsonl"

            summary = build_preference_candidates(manifest_path, output)
            rows = self._read_rows(output)

        self.assertEqual(1, summary["solution_steps"])
        self.assertEqual(0, summary["matched_solution_steps"])
        self.assertEqual(1, summary["skipped_unmatched_solution_steps"])
        self.assertEqual([], rows)

    def test_no_solution_event_returns_zero_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir, no_solution=True)
            output = Path(tmpdir) / "pairs.jsonl"

            summary = build_preference_candidates(manifest_path, output)
            rows = self._read_rows(output)

        self.assertEqual(0, summary["solution_steps"])
        self.assertEqual(0, summary["pairs_written"])
        self.assertEqual([], rows)

    def test_missing_event_file_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = Path(tmpdir) / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "max_nodes": 10,
                        "max_depth": 2,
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
                code = main(["--manifest", str(manifest_path), "--output", str(Path(tmpdir) / "pairs.jsonl")])

        self.assertNotEqual(0, code)

    def test_module_does_not_import_solver_game_or_training(self):
        source = Path(solver_preference_builder.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)

    def _write_fixture(self, tmpdir, unmatched=False, no_solution=False, include_state=False):
        root = Path(tmpdir)
        events_dir = root / "events"
        events_dir.mkdir()

        first_preferred = move("COL_TO_HOME", 0) if not unmatched else move("FREE_TO_HOME", 0)
        second_preferred = move("FREE_TO_HOME", 0)
        event_rows = [
            {
                "event": "expand",
                "node_id": 0,
                "state_key": [["root"]],
                "legal_moves": [
                    move("COL_TO_HOME", 0),
                    move("COL_TO_FREE", 0, 0),
                    move("COL_TO_FREE", 0, 1),
                ],
            },
            {
                "event": "child",
                "parent_id": 0,
                "move": move("COL_TO_HOME", 0),
                "state_key": [["after_first"]],
                "duplicate": False,
                "applied": True,
            },
            {
                "event": "expand",
                "node_id": 1,
                "state_key": [["after_first"]],
                "legal_moves": [
                    move("FREE_TO_HOME", 0),
                    move("FREE_TO_COL", 0, 1),
                ],
            },
            {
                "event": "child",
                "parent_id": 1,
                "move": second_preferred,
                "state_key": [["won"]],
                "duplicate": False,
                "applied": True,
            },
        ]
        if include_state:
            event_rows[0]["state"] = self._state("root")
            event_rows[2]["state"] = self._state("after_first")
        if not no_solution:
            solution_moves = [first_preferred] if unmatched else [first_preferred, second_preferred]
            event_rows.append({"event": "solution", "moves": solution_moves})
        event_rows.append({"event": "finish", "solved": not no_solution})

        (events_dir / "seed_000001.jsonl").write_text(
            "\n".join(json.dumps(row) for row in event_rows) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "max_nodes": 10,
            "max_depth": 2,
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

    def _state(self, marker):
        return {
            "columns": [[{"suit": "SPADES", "value": 1, "marker": marker}]] + [[] for _ in range(7)],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        }


if __name__ == "__main__":
    unittest.main()
