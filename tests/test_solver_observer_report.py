import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from solver_observer_report import build_report, main, render_json, render_text


class SolverObserverReportTests(unittest.TestCase):
    def test_report_counts_events_and_reasons(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = self._write_fixture(tmpdir)

            report = build_report(manifest_path)

        self.assertEqual(2, report["seeds"])
        self.assertEqual(1, report["solved"])
        self.assertEqual(0.5, report["solve_rate"])
        self.assertEqual(6, report["total_events"])
        self.assertEqual({"child": 2, "expand": 1, "finish": 2, "start": 1}, report["event_type_counts"])
        self.assertEqual({"max_nodes_exceeded": 1, "won": 1}, report["reason_counts"])
        self.assertEqual(2.0, report["average_path_length_for_solved"])

    def test_render_text_and_json_are_parseable(self):
        report = {
            "seeds": 1,
            "solved": 0,
            "solve_rate": 0.0,
            "total_events": 2,
            "event_type_counts": {"start": 1, "finish": 1},
            "average_events_per_seed": 2.0,
            "average_path_length_for_solved": 0.0,
            "reason_counts": {"max_nodes_exceeded": 1},
            "output_size_bytes": 100,
        }

        text = render_text(report)
        parsed = json.loads(render_json(report))

        self.assertIn("event_type_counts:", text)
        self.assertEqual(report, parsed)

    def test_missing_manifest_returns_nonzero(self):
        with redirect_stderr(StringIO()):
            code = main(["--manifest", "does-not-exist.json", "--format", "json"])

        self.assertNotEqual(0, code)

    def _write_fixture(self, tmpdir):
        root = Path(tmpdir)
        events_dir = root / "events"
        events_dir.mkdir()
        (events_dir / "seed_000001.jsonl").write_text(
            "\n".join(
                [
                    json.dumps({"event": "start"}),
                    json.dumps({"event": "expand"}),
                    json.dumps({"event": "child"}),
                    json.dumps({"event": "finish"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (events_dir / "seed_000002.jsonl").write_text(
            "\n".join([json.dumps({"event": "child"}), json.dumps({"event": "finish"})]) + "\n",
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
                    "event_count": 4,
                },
                {
                    "seed": 2,
                    "solved": False,
                    "reason": "max_nodes_exceeded",
                    "path_length": 0,
                    "event_file": "events/seed_000002.jsonl",
                    "event_count": 2,
                },
            ],
            "totals": {"solved": 1, "events": 6, "elapsed_seconds": 0.1, "output_size_bytes": 123},
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path


if __name__ == "__main__":
    unittest.main()
