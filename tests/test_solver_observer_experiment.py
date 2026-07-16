import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from solver_observer_experiment import parse_args, run_experiment, seed_event_filename


class SolverObserverExperimentTests(unittest.TestCase):
    def test_seed_event_filename_is_stable(self):
        self.assertEqual("seed_000001.jsonl", seed_event_filename(1))
        self.assertEqual("seed_000123.jsonl", seed_event_filename(123))

    def test_tiny_run_writes_manifest_and_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = run_experiment(
                seed_start=1,
                seed_count=1,
                max_nodes=5,
                max_depth=2,
                output_dir=tmpdir,
            )
            manifest_path = Path(tmpdir) / "manifest.json"
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            event_path = Path(tmpdir) / loaded["results"][0]["event_file"]
            rows = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual([1], manifest["seeds"])
        self.assertEqual([1], loaded["seeds"])
        self.assertTrue(event_path.name.endswith(".jsonl"))
        self.assertGreater(loaded["results"][0]["event_count"], 0)
        self.assertEqual(loaded["results"][0]["event_count"], len(rows))
        self.assertEqual("start", rows[0]["event"])
        self.assertEqual("finish", rows[-1]["event"])
        self.assertGreater(loaded["totals"]["output_size_bytes"], 0)

    def test_parse_args_rejects_invalid_counts(self):
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(
                    [
                        "--seed-start",
                        "1",
                        "--seed-count",
                        "0",
                        "--max-nodes",
                        "10",
                        "--max-depth",
                        "2",
                        "--output-dir",
                        "out",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
