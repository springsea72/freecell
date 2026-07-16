import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import solver_observer_compact
from solver_observer_compact import build_compact_summary, main, write_summary


class SolverObserverCompactTests(unittest.TestCase):
    def test_fixture_manifest_and_events_are_compacted(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)

            summary = build_compact_summary(manifest_path)

        self.assertEqual(1, summary["version"])
        self.assertEqual([1, 2], summary["seeds"])
        self.assertEqual(9, summary["total_events"])
        self.assertEqual({"child": 4, "expand": 2, "finish": 2, "solution": 1}, summary["event_type_counts"])
        self.assertEqual(2, summary["totals"]["expand_count"])
        self.assertEqual(4, summary["totals"]["child_count"])
        self.assertEqual(1, summary["totals"]["duplicate_child_count"])
        self.assertEqual(1, summary["totals"]["applied_false_count"])
        self.assertEqual([1], summary["preference_feasibility"]["solved_seeds"])
        self.assertEqual([2], summary["preference_feasibility"]["unsolved_seeds"])
        self.assertTrue(summary["preference_feasibility"]["has_solution_events"])

    def test_per_seed_depth_and_unique_expanded_states_are_reported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)

            summary = build_compact_summary(manifest_path)

        first, second = summary["per_seed"]
        self.assertEqual(2, first["max_depth_seen"])
        self.assertEqual(1, first["unique_expanded_states"])
        self.assertEqual(1, second["max_depth_seen"])
        self.assertEqual(1, second["unique_expanded_states"])

    def test_missing_event_file_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = {
                "seeds": [1],
                "max_nodes": 10,
                "max_depth": 2,
                "results": [
                    {
                        "seed": 1,
                        "solved": False,
                        "reason": "max_nodes_exceeded",
                        "path_length": 0,
                        "event_file": "events/missing.jsonl",
                        "event_count": 0,
                    }
                ],
                "totals": {"output_size_bytes": 0},
            }
            manifest_path = Path(tmpdir) / "manifest.json"
            output_path = Path(tmpdir) / "compact.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with redirect_stderr(StringIO()):
                code = main(["--manifest", str(manifest_path), "--output", str(output_path)])

        self.assertNotEqual(0, code)

    def test_write_summary_outputs_parseable_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "compact.json"
            summary = {"version": 1, "seeds": [], "totals": {"seeds": 0, "solved": 0}}

            write_summary(output, summary)

            self.assertEqual(summary, json.loads(output.read_text(encoding="utf-8")))

    def test_module_does_not_import_solver_game_or_training(self):
        source = Path(solver_observer_compact.__file__).read_text(encoding="utf-8")

        self.assertNotIn("import solver", source)
        self.assertNotIn("from solver", source)
        self.assertNotIn("game_model", source)
        self.assertNotIn("train_policy", source)

    def _write_fixture(self, tmpdir):
        root = Path(tmpdir)
        events_dir = root / "events"
        events_dir.mkdir()
        (events_dir / "seed_000001.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"event": "expand", "depth": 0, "state_key": [["root"]]}),
                    json.dumps({"event": "child", "depth": 1, "duplicate": False, "applied": True}),
                    json.dumps({"event": "child", "depth": 1, "duplicate": True, "applied": True}),
                    json.dumps({"event": "solution", "moves": []}),
                    json.dumps({"event": "finish", "depth": 2}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (events_dir / "seed_000002.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"event": "expand", "depth": 0, "state_key": [["other"]]}),
                    json.dumps({"event": "child", "depth": 1, "duplicate": False, "applied": False}),
                    json.dumps({"event": "child", "depth": 1, "duplicate": False, "applied": True}),
                    json.dumps({"event": "finish", "depth": 1}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        manifest = {
            "version": 1,
            "seeds": [1, 2],
            "max_nodes": 10,
            "max_depth": 2,
            "results": [
                {
                    "seed": 1,
                    "solved": True,
                    "reason": "won",
                    "path_length": 2,
                    "event_file": "events/seed_000001.jsonl",
                    "event_count": 5,
                },
                {
                    "seed": 2,
                    "solved": False,
                    "reason": "max_nodes_exceeded",
                    "path_length": 0,
                    "event_file": "events/seed_000002.jsonl",
                    "event_count": 4,
                },
            ],
            "totals": {"solved": 1, "events": 9, "elapsed_seconds": 0.1, "output_size_bytes": 1234},
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path


if __name__ == "__main__":
    unittest.main()
