import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, call, patch

import experiment_manifest
from experiment import parse_args as parse_experiment_args
from game_model import FreeCellGame
from reproduce_experiment import _compare_runtime, _temporary_torch_threads, reproduce_experiment
from solver import solve
from trace_io import load_trace, save_trace


class ExperimentManifestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.bundle = Path(directory.name) / "experiment"
        self.bundle.mkdir()
        self.manifest = self.bundle / "manifest.json"
        contents = {
            "supervision": ("dataset.jsonl", b"data"),
            "checkpoint": ("model.pt", b"model"),
            "reports": ("report.txt", b"report"),
            "solver_traces": ("trace.json", b"trace"),
            "validation_seeds": ("../seeds.txt", b"3\n"),
        }
        self.data = {
            "schema": experiment_manifest.MANIFEST_SCHEMA, "version": experiment_manifest.MANIFEST_VERSION,
            "artifacts": {
                role: [{"path": name, "bytes": len(data), "sha256": sha256(data).hexdigest()}]
                for role, (name, data) in contents.items()
            },
        }
        for name, data in contents.values():
            (self.bundle / name).write_bytes(data)
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")

    def test_verifies_local_artifacts_and_a_relative_input(self):
        result = experiment_manifest.verify_experiment_artifacts(self.manifest)

        self.assertEqual({"verified": True, "files": 5, "verified_files": 5, "issues": []}, result)

    def test_cli_identifies_missing_and_changed_files_of_the_same_size(self):
        (self.bundle / "dataset.jsonl").write_bytes(b"edit")
        (self.bundle / "report.txt").unlink()
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            code = experiment_manifest.main(["--manifest", str(self.manifest)])

        result = json.loads(stdout.getvalue())
        self.assertEqual(1, code)
        self.assertFalse(result["verified"])
        self.assertEqual(3, result["verified_files"])
        self.assertEqual(
            {"dataset.jsonl": "content_mismatch", "report.txt": "missing"},
            {item["path"]: item["reason"] for item in result["issues"]},
        )
        self.assertEqual(4, result["issues"][0]["actual_bytes"])

    def test_old_manifest_has_no_verifiable_fingerprints(self):
        del self.data["artifacts"]
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "no artifact fingerprints"):
            experiment_manifest.verify_experiment_artifacts(self.manifest)

    def test_search_reproduction_checks_each_trace_in_addition_to_its_digest(self):
        trace_path = self.bundle / "trace.json"
        solved = solve(FreeCellGame(seed=1), max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(solved.solved)
        save_trace(trace_path, 1, 5000, 200, solved, collapse_symmetries=True)
        wrong_limits = self.bundle / "changed_limits.json"
        other_trace = {**load_trace(trace_path), "max_nodes": 1}
        wrong_limits.write_text(json.dumps(other_trace), encoding="utf-8")
        records = []
        for path in (trace_path, wrong_limits):
            content = path.read_bytes()
            records.append({"path": path.name, "bytes": len(content), "sha256": sha256(content).hexdigest()})
        self.data["artifacts"]["solver_traces"] = records
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")

        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as progress:
            code = experiment_manifest.main(["--manifest", str(self.manifest), "--reproduce-search", "--progress"])

        self.assertEqual(1, code)
        result = json.loads(output.getvalue())
        self.assertTrue(result["verified"])
        self.assertEqual(1, result["search_reproduction"]["matched"])
        self.assertEqual("search_not_solved", result["search_reproduction"]["results"][1]["reason"])
        self.assertEqual([
            "verifying experiment artifacts", "solver trace 1/2 trace.json", "solver trace 2/2 changed_limits.json",
        ], progress.getvalue().splitlines())

    def test_experiment_arguments_use_portable_inputs_and_skip_generated_comparisons(self):
        output_dir = self.bundle.parent / "reproduced"
        extra = self.bundle.parent / "extra comparison.jsonl"
        value = self.bundle.parent / "value.jsonl"
        generated = self.bundle / "comparison_dataset.jsonl"
        for path in (extra, value, generated):
            path.write_bytes(b"{}\n")

        def artifact(path, name):
            data = path.read_bytes()
            return {"path": name, "bytes": len(data), "sha256": sha256(data).hexdigest()}

        self.data["artifacts"]["comparison"] = [artifact(generated, generated.name), artifact(extra, f"../{extra.name}")]
        self.data["artifacts"]["value"] = [artifact(value, f"../{value.name}")]
        self.data["seed_range"] = {"start": 1, "count": 3, "seeds": [1, 2, 3]}
        args = parse_experiment_args([
            "--seed-start", "1", "--seed-count", "3", "--output-dir", str(output_dir),
            "--collapse-symmetries", "--model-collapse-symmetries", "--comparison-negatives-per-sample", "2",
            "--include-expanded-nodes",
            "--model-max-backtracks", "32", "--model-extend-backtracks", "64", "8", "--comparison-loss-weight", "0.1",
            "--extra-comparison-dataset", str(extra), "--value-dataset", str(value),
            "--validation-seed-file", str(self.bundle.parent / "seeds.txt"),
        ])
        self.data["parameters"] = {
            **vars(args), "extra_comparison_datasets": ["old/extra.jsonl"], "value_datasets": ["old/value.jsonl"],
            "model_backtrack_extension": {"max_backtracks": 64, "min_home_cards": 8},
        }
        self.manifest.write_text(json.dumps(self.data, default=str), encoding="utf-8")

        rebuilt = experiment_manifest.verify_experiment_artifacts(self.manifest, argument_output_dir=output_dir)
        self.assertTrue(rebuilt["verified"])
        self.assertEqual(args, parse_experiment_args(rebuilt["experiment_arguments"]))
        self.assertFalse(output_dir.exists())

        del self.data["seed_range"]
        self.data["seed_selection"] = {"seeds": [2007, 56, 15]}
        self.manifest.write_text(json.dumps(self.data, default=str), encoding="utf-8")
        rebuilt = experiment_manifest.verify_experiment_artifacts(self.manifest, argument_output_dir=output_dir)
        parsed = parse_experiment_args(rebuilt["experiment_arguments"])
        self.assertTrue(rebuilt["verified"])
        self.assertEqual([2007, 56, 15], parsed.seeds)
        self.assertIsNone(parsed.seed_file)
        self.assertFalse(output_dir.exists())

    def test_arguments_reject_invalid_fixed_seed_selections(self):
        bad_seeds = ([], [56, 56], [True], ["56"], "56")
        for seeds in bad_seeds:
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "invalid explicit experiment seed selection"):
                experiment_manifest.experiment_arguments(
                    {"parameters": {}, "seed_selection": {"seeds": seeds}}, self.bundle, "reproduced",
                )

    def test_reproduction_stops_before_training_and_creating_output_if_inputs_changed(self):
        (self.bundle / "dataset.jsonl").write_bytes(b"edit")
        destination = self.bundle.parent / "reproduction"
        with patch("experiment.run_experiment") as run:
            result = reproduce_experiment(self.manifest, destination)

        self.assertFalse(result["matched"])
        self.assertEqual("content_mismatch", result["source_verification"]["issues"][0]["reason"])
        run.assert_not_called()
        self.assertFalse(destination.exists())

    def test_reproduction_cli_progress_stops_at_failed_source_verification(self):
        from reproduce_experiment import main

        (self.bundle / "dataset.jsonl").write_bytes(b"edit")
        destination = self.bundle.parent / "reproduction"
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as progress:
            code = main(["--manifest", str(self.manifest), "--output-dir", str(destination), "--progress"])

        self.assertEqual(1, code)
        self.assertFalse(json.loads(output.getvalue())["matched"])
        self.assertEqual(["verifying source experiment"], progress.getvalue().splitlines())
        self.assertFalse(destination.exists())

    def test_reproduction_runtime_reports_actual_differences_and_unknown_older_environment(self):
        original = {"device": "cpu", "torch_threads": 4}
        current = {"device": "cpu", "torch_threads": 16}
        self.assertEqual(
            {"torch_threads": {"original": 4, "reproduced": 16}},
            _compare_runtime(original, current)["differences"],
        )
        self.assertEqual({}, _compare_runtime(current, current)["differences"])
        self.assertIsNone(_compare_runtime(None, current)["differences"])

    def test_matching_threads_restores_the_caller_setting_after_a_failed_run(self):
        torch = Mock()
        torch.get_num_threads.return_value = 1
        with patch.dict(sys.modules, {"torch": torch}), self.assertRaisesRegex(OSError, "training failed"):
            with _temporary_torch_threads(16):
                torch.set_num_threads.assert_called_once_with(16)
                raise OSError("training failed")

        self.assertEqual([call(16), call(1)], torch.set_num_threads.call_args_list)
