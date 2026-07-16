import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from solver_solution_observer_report import build_report, main, render_json, render_text


class SolverSolutionObserverReportTests(unittest.TestCase):
    def test_report_reads_retained_events_and_solution_flags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)

            report = build_report(manifest_path)

        self.assertEqual(3, report["seeds_requested"])
        self.assertEqual(2, report["seeds_run"])
        self.assertEqual(1, report["solved"])
        self.assertEqual([2], report["solved_seeds"])
        self.assertEqual({"2": True, "1": False}, report["solution_events_by_seed"])
        self.assertEqual({"finish": 1, "solution": 1, "start": 1}, report["event_type_counts"])
        self.assertEqual({"1": 0, "2": 1}, report["path_lengths"])

    def test_render_text_and_json_are_parseable(self):
        report = {
            "seeds_requested": 1,
            "seeds_run": 1,
            "solved": 1,
            "solved_seeds": [1],
            "solution_events_by_seed": {"1": True},
            "retained_event_count": 2,
            "event_type_counts": {"solution": 1},
            "path_lengths": {"1": 3},
            "reasons": {"won": 1},
            "output_size_bytes": 100,
        }

        self.assertIn("solution_events_by_seed", render_text(report))
        self.assertEqual(report, json.loads(render_json(report)))

    def test_missing_manifest_returns_nonzero(self):
        with redirect_stderr(StringIO()):
            code = main(["--manifest", "missing.json", "--format", "json"])

        self.assertNotEqual(0, code)

    def _write_fixture(self, tmpdir):
        root = Path(tmpdir)
        events_dir = root / "events"
        events_dir.mkdir()
        (events_dir / "seed_000002.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"event": "start"}),
                    json.dumps({"event": "solution"}),
                    json.dumps({"event": "finish"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        manifest = {
            "version": 1,
            "seeds_requested": [1, 2, 3],
            "seeds_run": [1, 2],
            "max_nodes": 10,
            "max_depth": 2,
            "stop_after_solved": 1,
            "results": [
                {
                    "seed": 1,
                    "solved": False,
                    "reason": "max_nodes_exceeded",
                    "path_length": 0,
                    "event_file": None,
                    "event_count": 1,
                    "retained_events": False,
                },
                {
                    "seed": 2,
                    "solved": True,
                    "reason": "won",
                    "path_length": 1,
                    "event_file": "events/seed_000002.jsonl",
                    "event_count": 3,
                    "retained_events": True,
                },
            ],
            "totals": {"solved": 1, "events_retained": 3, "elapsed_seconds": 0.1, "output_size_bytes": 123},
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path


if __name__ == "__main__":
    unittest.main()
