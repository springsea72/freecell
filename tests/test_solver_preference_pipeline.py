import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import solver_preference_pipeline as pipeline


class SolverPreferencePipelineTests(unittest.TestCase):
    def test_parse_args_supports_explicit_seeds(self):
        args = pipeline.parse_args(
            [
                "--seeds",
                "1",
                "2",
                "--max-nodes",
                "100",
                "--max-depth",
                "20",
                "--output-dir",
                "out",
            ]
        )

        self.assertEqual([1, 2], pipeline.seeds_from_args(args))
        self.assertEqual(3, args.max_rejected_per_state)

    def test_parse_args_supports_seed_range(self):
        args = pipeline.parse_args(
            [
                "--seed-start",
                "3",
                "--seed-count",
                "2",
                "--max-nodes",
                "100",
                "--max-depth",
                "20",
                "--output-dir",
                "out",
            ]
        )

        self.assertEqual([3, 4], pipeline.seeds_from_args(args))

    def test_parse_args_rejects_negative_limit(self):
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                pipeline.parse_args(
                    [
                        "--seeds",
                        "1",
                        "--max-nodes",
                        "100",
                        "--max-depth",
                        "20",
                        "--max-rejected-per-state",
                        "-1",
                        "--output-dir",
                        "out",
                    ]
                )

    def test_output_paths_are_inside_output_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = pipeline.pipeline_paths(tmpdir)
            output_root = paths["output_dir"].resolve()

            for key, path in paths.items():
                if key != "output_dir":
                    path.resolve().relative_to(output_root)

    def test_run_pipeline_calls_steps_in_order_and_writes_manifest(self):
        calls = []

        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = Path(tmpdir)

            def fake_observer(**kwargs):
                calls.append("observer")
                self.assertTrue(kwargs["include_state"])
                self.assertFalse(kwargs["keep_unsolved_events"])
                self.assertEqual([1], kwargs["seeds"])
                observer_dir = Path(kwargs["output_dir"])
                observer_dir.mkdir(parents=True, exist_ok=True)
                (observer_dir / "manifest.json").write_text("{}", encoding="utf-8")
                return {
                    "seeds_run": [1],
                    "results": [{"seed": 1, "solved": True}],
                    "totals": {"solved": 1, "events_retained": 10, "output_size_bytes": 100},
                }

            def fake_preferences(manifest_path, output_path, max_rejected_per_state):
                calls.append("preferences")
                self.assertEqual(output_root / "observer" / "manifest.json", Path(manifest_path))
                self.assertEqual(output_root / "preferences.jsonl", Path(output_path))
                self.assertEqual(3, max_rejected_per_state)
                Path(output_path).write_text('{"seed": 1}\n', encoding="utf-8")
                return {
                    "solved_seeds": [1],
                    "solution_steps": 1,
                    "expanded_states_read": 1,
                    "matched_solution_steps": 1,
                    "pairs_written": 1,
                    "skipped_unmatched_solution_steps": 0,
                }

            def fake_load(path):
                calls.append("load")
                self.assertEqual(output_root / "preferences.jsonl", Path(path))
                return [{"seed": 1, "solution_step": 0}]

            def fake_report(rows):
                calls.append("report")
                return {
                    "rows": 1,
                    "solution_steps_covered": 1,
                    "same_preferred_rejected_count": 0,
                    "duplicate_pair_count": 0,
                }

            def fake_convert(input_path, output_path):
                calls.append("comparison")
                self.assertEqual(output_root / "preferences.jsonl", Path(input_path))
                self.assertEqual(output_root / "comparison_dataset.jsonl", Path(output_path))
                Path(output_path).write_text('{"seed": 1}\n', encoding="utf-8")
                return {
                    "preferences_read": 1,
                    "comparisons_written": 1,
                    "skipped_invalid": 0,
                    "state_rows": 1,
                    "fallback_state_rows": 0,
                    "seeds": [1],
                    "solution_steps_covered": 1,
                    "reason_counts": {"solver_winning_path_preference": 1},
                }

            with patch.object(pipeline, "run_observer_experiment", side_effect=fake_observer):
                with patch.object(pipeline, "build_preference_candidates", side_effect=fake_preferences):
                    with patch.object(pipeline, "load_preferences", side_effect=fake_load):
                        with patch.object(pipeline, "summarize_preferences", side_effect=fake_report):
                            with patch.object(pipeline, "convert_preferences", side_effect=fake_convert):
                                manifest = pipeline.run_pipeline(
                                    seeds=[1],
                                    max_nodes=100,
                                    max_depth=20,
                                    max_rejected_per_state=3,
                                    output_dir=tmpdir,
                                )

            manifest_json = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(["observer", "preferences", "load", "report", "comparison"], calls)
        self.assertEqual(1, manifest["version"])
        self.assertEqual(manifest["version"], manifest_json["version"])
        self.assertEqual("observer\\manifest.json", manifest_json["paths"]["observer_manifest"])
        self.assertEqual("preferences.jsonl", manifest_json["paths"]["preferences"])
        self.assertEqual("preference_report.json", manifest_json["paths"]["preference_report"])
        self.assertEqual("comparison_dataset.jsonl", manifest_json["paths"]["comparison_dataset"])
        self.assertEqual(1, manifest_json["solved_count"])
        self.assertGreater(manifest_json["output_size_bytes"], 0)

    def test_main_returns_nonzero_on_pipeline_failure(self):
        with patch.object(pipeline, "run_pipeline", side_effect=RuntimeError("boom")):
            with redirect_stderr(StringIO()):
                code = pipeline.main(
                    [
                        "--seeds",
                        "1",
                        "--max-nodes",
                        "100",
                        "--max-depth",
                        "20",
                        "--output-dir",
                        "out",
                    ]
                )

        self.assertNotEqual(0, code)

    def test_module_does_not_import_training_or_torch(self):
        source = Path(pipeline.__file__).read_text(encoding="utf-8")

        self.assertNotIn("train_policy", source)
        self.assertNotIn("learned_policy", source)
        self.assertNotIn("torch", source)


if __name__ == "__main__":
    unittest.main()
