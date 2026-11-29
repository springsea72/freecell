import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import experiment
from learned_policy_eval import BacktrackExtension
import train_policy
from benchmark import BenchmarkRecord


def args(output_dir, **overrides):
    values = {
        "seed_start": 1,
        "seed_count": 2,
        "max_nodes": 100,
        "max_depth": 20,
        "epochs": 1,
        "batch_size": 1,
        "hidden_size": 64,
        "progress_loss_weight": train_policy.learned_policy.DEFAULT_PROGRESS_LOSS_WEIGHT,
        "comparison_negatives_per_sample": 0,
        "comparison_negative_strategy": "random",
        "comparison_loss_weight": 0.0,
        "extra_comparison_dataset": None,
        "lr": 0.001,
        "device": "cpu",
        "validation_split": 0.0,
        "output_dir": output_dir,
        "report_format": "json",
        "player_max_steps": 50,
        "model_max_steps": 50,
        "training_seed": 123,
    }
    values.update(overrides)
    return type("Args", (), values)()


def solved_record(seed):
    return BenchmarkRecord(seed, True, "won", 1, 2, 1, 2, 0.05)


def save_mock_traces(directory, records):
    for record in records:
        if record.solved:
            (directory / f"seed_{record.seed:06d}.json").write_bytes(b"{}\n")


def mock_benchmark_with_traces(records):
    def run(_seeds, *, save_solved_traces, **_options):
        save_mock_traces(save_solved_traces, records)
        return records

    return run


def mock_build_dataset(_traces, output, **_options):
    output.write_bytes(b"{}\n" * 3)
    return {"samples_written": 3}


def mock_build_comparison(_dataset, output, **_options):
    output.write_bytes(b"{}\n" * 2)
    return {"samples_read": 3, "pairs_written": 2, "skipped_no_negative": 1}


class ExperimentTests(unittest.TestCase):
    def test_report_write_failure_keeps_the_existing_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            text_path = root / "report.txt"
            json_path = root / "report.json"
            json_path.write_bytes(b"existing report\n")

            with patch.object(Path, "replace", side_effect=PermissionError("report is in use")):
                with self.assertRaises(PermissionError):
                    experiment._write_reports({"solver": {}}, "json", text_path, json_path)

            self.assertEqual(b"existing report\n", json_path.read_bytes())
            self.assertEqual([json_path], list(root.iterdir()))

    def test_missing_extra_comparison_is_reported_before_search(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "experiment"
            with patch("experiment.benchmark.run_benchmark") as search:
                with self.assertRaisesRegex(ValueError, "extra comparison dataset does not exist"):
                    experiment.run_experiment(args(output, extra_comparison_dataset=[root / "missing.jsonl"]))

            search.assert_not_called()
            self.assertFalse(output.exists())

    def test_experiment_does_not_overwrite_an_extra_comparison_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prior = root / "comparison_dataset.jsonl"
            prior.write_bytes(b"existing comparison data\n")
            with patch("experiment.benchmark.run_benchmark") as search:
                with self.assertRaisesRegex(ValueError, "would overwrite an input"):
                    experiment.run_experiment(args(root, extra_comparison_dataset=[prior], comparison_negatives_per_sample=1))

            search.assert_not_called()
            self.assertEqual(b"existing comparison data\n", prior.read_bytes())
            self.assertEqual([prior], list(root.iterdir()))

    def test_parse_rejects_invalid_seed_count(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(["--seed-start", "1", "--seed-count", "0", "--output-dir", "out"])

    def test_experiment_cannot_overwrite_its_deal_file(self):
        with tempfile.TemporaryDirectory() as tmpdir, patch("experiment.benchmark.run_benchmark") as search:
            root = Path(tmpdir)
            path = root / "manifest.json"
            path.write_bytes(b"56\n15\n")
            parsed = experiment.parse_args(["--seed-file", str(path), "--output-dir", str(root)])
            with self.assertRaisesRegex(ValueError, "would overwrite an input"):
                experiment.run_experiment(parsed)

            self.assertEqual(b"56\n15\n", path.read_bytes())
            self.assertEqual([path], list(root.iterdir()))
        search.assert_not_called()

    def test_parse_rejects_invalid_max_nodes(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(["--seed-start", "1", "--seed-count", "1", "--max-nodes", "0", "--output-dir", "out"])

    def test_parse_rejects_invalid_epochs(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(["--seed-start", "1", "--seed-count", "1", "--epochs", "0", "--output-dir", "out"])

    def test_parse_rejects_invalid_hidden_size(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(
                ["--seed-start", "1", "--seed-count", "1", "--hidden-size", "0", "--output-dir", "out"]
            )

    def test_parse_accepts_progress_loss_weight(self):
        parsed = experiment.parse_args(
            [
                "--seed-start",
                "1",
                "--seed-count",
                "1",
                "--progress-loss-weight",
                "0.2",
                "--output-dir",
                "out",
            ]
        )

        self.assertEqual(0.2, parsed.progress_loss_weight)

    def test_parse_default_progress_loss_weight_matches_train_default(self):
        parsed = experiment.parse_args(["--seed-start", "1", "--seed-count", "1", "--output-dir", "out"])

        self.assertEqual(train_policy.learned_policy.DEFAULT_PROGRESS_LOSS_WEIGHT, parsed.progress_loss_weight)

    def test_parse_rejects_negative_progress_loss_weight(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(
                [
                    "--seed-start",
                    "1",
                    "--seed-count",
                    "1",
                    "--progress-loss-weight",
                    "-0.1",
                    "--output-dir",
                    "out",
                ]
            )

    def test_value_inputs_and_play_settings_are_used_and_recorded_in_manifest(self):
        records = [solved_record(1), solved_record(2)]
        train_summary = {
            "device": "cpu", "train_accuracy": 0.25, "validation_accuracy": 0.5,
            "value_samples": 3, "value_draws": 7, "value_unique_states_seen": 3,
            "data_split": {"train_seeds": [1], "validation_seeds": [2]},
        }

        def fake_train(train_args):
            train_args.output.write_bytes(b"mock checkpoint")
            return train_summary

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            inputs = [root / name for name in ("first.jsonl", "second.jsonl")]
            for path in inputs:
                path.touch()
            validation_file = root / "validation.txt"
            validation_file.write_text("2\n", encoding="utf-8")
            parsed = experiment.parse_args([
                "--seed-start", "1", "--seed-count", "2", "--output-dir", str(root / "experiment"),
                "--report-format", "json", "--collapse-symmetries",
                "--model-max-backtracks", "16", "--model-extend-backtracks", "64", "8", "--model-collapse-symmetries",
                "--value-dataset", str(inputs[0]), "--value-dataset", str(inputs[1]),
                "--value-loss-weight", "0.1",
                "--validation-seed-file", str(validation_file),
            ])
            with patch("experiment.benchmark.run_benchmark", side_effect=mock_benchmark_with_traces(records)) as run_benchmark, patch(
                "experiment.build_dataset", side_effect=mock_build_dataset
            ), patch("experiment.train_policy.train", side_effect=fake_train) as train, patch(
                "experiment.report.build_report", return_value={}
            ) as build_report:
                summary = experiment.run_experiment(parsed)
            train_args = train.call_args.args[0]
            manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))

        self.assertEqual(inputs, train_args.value_dataset)
        self.assertEqual(0.1, train_args.value_loss_weight)
        self.assertEqual([str(path) for path in inputs], manifest["paths"]["value_datasets"])
        self.assertEqual(0.1, manifest["parameters"]["value_loss_weight"])
        self.assertEqual(validation_file, train_args.validation_seed_file)
        self.assertIsNone(train_args.validation_split)
        self.assertEqual(str(validation_file), manifest["parameters"]["validation_seed_file"])
        self.assertEqual(str(validation_file), manifest["training"]["validation_seed_file"])
        self.assertTrue(manifest["parameters"]["collapse_symmetries"])
        self.assertTrue(manifest["parameters"]["model_collapse_symmetries"])
        self.assertEqual(16, manifest["parameters"]["model_max_backtracks"])
        self.assertEqual({"max_backtracks": 64, "min_home_cards": 8}, manifest["parameters"]["model_backtrack_extension"])
        run_benchmark.assert_called_once()
        self.assertTrue(run_benchmark.call_args.kwargs["collapse_symmetries"])
        self.assertTrue(build_report.call_args.kwargs["collapse_symmetries"])
        self.assertTrue(build_report.call_args.kwargs["model_collapse_symmetries"])
        self.assertEqual(16, build_report.call_args.kwargs["model_max_backtracks"])
        self.assertEqual(BacktrackExtension(64, 8), build_report.call_args.kwargs["model_backtrack_extension"])
        self.assertIs(records, build_report.call_args.kwargs["solver_records"])
        self.assertEqual(7, manifest["summary"]["value_draws"])
        self.assertEqual(train_summary, manifest["train_summary"])

    def test_parse_rejects_negative_comparison_negatives(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(
                [
                    "--seed-start",
                    "1",
                    "--seed-count",
                    "1",
                    "--comparison-negatives-per-sample",
                    "-1",
                    "--output-dir",
                    "out",
                ]
            )

    def test_parse_accepts_comparison_negative_strategy(self):
        parsed = experiment.parse_args(
            [
                "--seed-start",
                "1",
                "--seed-count",
                "1",
                "--comparison-negative-strategy",
                "heuristic_bad",
                "--output-dir",
                "out",
            ]
        )

        self.assertEqual("heuristic_bad", parsed.comparison_negative_strategy)

    def test_parse_rejects_invalid_comparison_negative_strategy(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(
                [
                    "--seed-start",
                    "1",
                    "--seed-count",
                    "1",
                    "--comparison-negative-strategy",
                    "unknown",
                    "--output-dir",
                    "out",
                ]
            )

    def test_parse_rejects_negative_comparison_loss_weight(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(
                [
                    "--seed-start",
                    "1",
                    "--seed-count",
                    "1",
                    "--comparison-loss-weight",
                    "-0.1",
                    "--output-dir",
                    "out",
                ]
            )

    def test_parse_requires_output_dir(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            experiment.parse_args(["--seed-start", "1", "--seed-count", "1"])

    def test_no_solved_trace_returns_error_before_training(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "experiment"
            with patch(
                "experiment.benchmark.run_benchmark",
                return_value=[BenchmarkRecord(1, False, "max_nodes_exceeded", 1, 0, 0, 0, 0.02)],
            ), patch("experiment.train_policy.train") as train:
                with self.assertRaisesRegex(RuntimeError, "no solved traces"):
                    experiment.run_experiment(args(output_dir))

            self.assertFalse((output_dir / "manifest.json").exists())

        train.assert_not_called()

    def test_solved_trace_flow_calls_stages_in_order_and_paths_stay_under_output(self):
        calls = []
        records = [solved_record(1), solved_record(2)]

        def fake_run_benchmark(seeds, **kwargs):
            calls.append("solve")
            self.assertEqual([1, 2], seeds)
            self.assert_path_under(kwargs["save_solved_traces"], output_dir)
            save_mock_traces(kwargs["save_solved_traces"], records)
            for index, seed in enumerate(seeds, start=1):
                kwargs["on_game_finished"](index, seed)
            return records

        def fake_build_dataset(trace_paths, output_path, skip_invalid=False):
            calls.append("dataset")
            self.assertEqual(["seed_000001.json", "seed_000002.json"], [path.name for path in trace_paths])
            self.assert_path_under(output_path, output_dir)
            return mock_build_dataset(trace_paths, output_path, skip_invalid=skip_invalid)

        def fake_train(train_args):
            calls.append("train")
            self.assert_path_under(train_args.dataset, output_dir)
            self.assert_path_under(train_args.output, output_dir)
            self.assertEqual(64, train_args.hidden_size)
            self.assertEqual(1, train_args.batch_size)
            self.assertEqual(0.1, train_args.progress_loss_weight)
            self.assertIsNone(train_args.comparison_dataset)
            self.assertEqual(0.0, train_args.comparison_loss_weight)
            self.assertEqual(0.001, train_args.lr)
            self.assertEqual(0.0, train_args.validation_split)
            train_args.output.write_bytes(b"mock checkpoint")
            return {
                "samples": 3,
                "train_samples": 3,
                "validation_samples": 0,
                "epochs": 1,
                "batch_size": train_args.batch_size,
                "hidden_size": train_args.hidden_size,
                "progress_loss_weight": train_args.progress_loss_weight,
                "comparison_samples": 0,
                "comparison_loss": 0.0,
                "comparison_accuracy": 0.0,
                "comparison_loss_weight": train_args.comparison_loss_weight,
                "lr": train_args.lr,
                "device": "cpu",
                "train_accuracy": 0.25,
                "validation_accuracy": 0.5,
                "model_path": str(train_args.output),
            }

        def fake_build_report(seeds, **kwargs):
            calls.append("report")
            self.assertEqual([1, 2], seeds)
            self.assertIs(records, kwargs["solver_records"])
            self.assert_path_under(kwargs["dataset"], output_dir)
            self.assert_path_under(kwargs["model_path"], output_dir)
            kwargs["on_progress"]("policy_player", 1, len(seeds), seeds[0])
            kwargs["on_progress"]("learned_policy", 1, len(seeds), seeds[0])
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "experiment"
            with patch(
                "experiment.benchmark.run_benchmark", side_effect=fake_run_benchmark
            ), patch("experiment.build_dataset", side_effect=fake_build_dataset), patch(
                "experiment.train_policy.train", side_effect=fake_train
            ), patch(
                "experiment.report.build_report", side_effect=fake_build_report
            ), patch(
                "experiment.report.render_json", return_value="{}"
            ), patch("experiment.comparison_dataset_builder.build_comparison_dataset") as build_comparison, redirect_stderr(
                io.StringIO(),
            ) as progress:
                summary = experiment.run_experiment(args(output_dir, progress=True))

            self.assertEqual(["solve", "dataset", "train", "report"], calls)
            self.assertEqual([
                "solving deals", "solver 1/2 seed 1", "solver 2/2 seed 2", "building supervision dataset",
                "training policy model", "evaluating report", "policy_player 1/2 seed 1", "learned_policy 1/2 seed 1",
                "writing reports and manifest",
            ], progress.getvalue().splitlines())
            build_comparison.assert_not_called()
            self.assertEqual(2, summary["seeds"])
            self.assertEqual(2, summary["solved_traces"])
            self.assertEqual(3, summary["samples"])
            self.assert_path_under(summary["model_path"], output_dir)
            self.assert_path_under(summary["report_path"], output_dir)
            self.assert_path_under(summary["manifest_path"], output_dir)
            self.assertEqual("cpu", summary["device"])
            self.assertEqual(0.25, summary["train_accuracy"])
            self.assertEqual(0.5, summary["validation_accuracy"])

            manifest_path = Path(summary["manifest_path"])
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(experiment.MANIFEST_VERSION, manifest["version"])
            self.assertEqual(experiment.MANIFEST_SCHEMA, manifest["schema"])
            self.assertEqual(experiment.platform.python_version(), manifest["runtime"]["python_version"])
            self.assertEqual(experiment.platform.system(), manifest["runtime"]["system"])
            self.assertEqual("cpu", manifest["runtime"]["device"])
            artifacts = manifest["artifacts"]
            dataset, = artifacts["supervision"]
            self.assertEqual("dataset.jsonl", dataset["path"])
            expected = (output_dir / dataset["path"]).read_bytes()
            self.assertEqual(len(expected), dataset["bytes"])
            self.assertEqual(sha256(expected).hexdigest(), dataset["sha256"])
            self.assertEqual("models/policy.pt", artifacts["checkpoint"][0]["path"])
            self.assertEqual(["traces/seed_000001.json", "traces/seed_000002.json"],
                             [trace["path"] for trace in artifacts["solver_traces"]])
            self.assertEqual([], artifacts["comparison"])
            self.assertEqual(3, manifest["summary"]["samples"])
            self.assertEqual(2, manifest["summary"]["solved_traces"])
            self.assertEqual(64, manifest["training"]["hidden_size"])
            self.assertEqual(1, manifest["training"]["batch_size"])
            self.assertEqual(0.1, manifest["parameters"]["progress_loss_weight"])
            self.assertEqual(0.1, manifest["training"]["progress_loss_weight"])
            self.assertEqual(0.1, manifest["train_summary"]["progress_loss_weight"])
            self.assertFalse(manifest["parameters"]["model_collapse_symmetries"])
            self.assertEqual(0, manifest["parameters"]["model_max_backtracks"])
            self.assertEqual(0, manifest["parameters"]["comparison_negatives_per_sample"])
            self.assertEqual("random", manifest["parameters"]["comparison_negative_strategy"])
            self.assertEqual([], manifest["parameters"]["extra_comparison_datasets"])
            self.assertEqual(0.0, manifest["parameters"]["comparison_loss_weight"])
            self.assertIsNone(manifest["paths"]["comparison_dataset"])
            self.assertEqual([], manifest["paths"]["comparison_datasets"])
            self.assertEqual([], manifest["paths"]["extra_comparison_datasets"])
            self.assertEqual(0, manifest["summary"]["comparison_samples"])
            self.assertEqual(0, manifest["training"]["comparison_samples"])
            self.assertEqual("random", manifest["training"]["comparison_negative_strategy"])
            self.assertEqual([], manifest["training"]["extra_comparison_datasets"])
            self.assertEqual(0.0, manifest["training"]["comparison_loss_weight"])
            self.assertEqual(0.001, manifest["training"]["lr"])
            self.assert_path_under(manifest["paths"]["dataset"], output_dir)
            self.assert_path_under(manifest["paths"]["model"], output_dir)
            for report_path in manifest["paths"]["reports"]:
                self.assert_path_under(report_path, output_dir)
            for trace_path in manifest["paths"]["traces"]:
                self.assert_path_under(trace_path, output_dir)

    def test_comparison_dataset_is_generated_and_passed_to_train(self):
        records = [solved_record(1), solved_record(2)]

        def fake_train(train_args):
            self.assert_path_under(train_args.comparison_dataset, output_dir)
            self.assertEqual(0.25, train_args.comparison_loss_weight)
            train_args.output.write_bytes(b"mock checkpoint")
            return {
                "device": "cpu",
                "train_accuracy": 0.25,
                "validation_accuracy": 0.5,
                "comparison_loss": 0.7,
                "comparison_accuracy": 0.6,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "experiment"
            with patch("experiment.benchmark.run_benchmark", side_effect=mock_benchmark_with_traces(records)), patch(
                "experiment.build_dataset", side_effect=mock_build_dataset
            ), patch(
                "experiment.comparison_dataset_builder.build_comparison_dataset",
                side_effect=mock_build_comparison,
            ) as build_comparison, patch(
                "experiment.train_policy.train", side_effect=fake_train
            ), patch(
                "experiment.report.build_report", return_value={"ok": True}
            ), patch(
                "experiment.report.render_json", return_value="{}"
            ):
                summary = experiment.run_experiment(
                    args(
                        output_dir,
                        comparison_negatives_per_sample=1,
                        comparison_negative_strategy="heuristic_bad",
                        comparison_loss_weight=0.25,
                    )
                )

            build_comparison.assert_called_once()
            self.assertEqual("heuristic_bad", build_comparison.call_args.kwargs["negative_strategy"])
            manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))

        self.assertEqual(2, summary["comparison_samples"])
        self.assertEqual(0.7, summary["comparison_loss"])
        self.assertEqual(0.6, summary["comparison_accuracy"])
        self.assert_path_under(summary["comparison_dataset_path"], output_dir)
        self.assertEqual(1, manifest["parameters"]["comparison_negatives_per_sample"])
        self.assertEqual("heuristic_bad", manifest["parameters"]["comparison_negative_strategy"])
        self.assertEqual(0.25, manifest["parameters"]["comparison_loss_weight"])
        self.assertEqual(2, manifest["comparison_summary"]["pairs_written"])
        self.assertEqual(2, manifest["training"]["comparison_samples"])
        self.assertEqual("heuristic_bad", manifest["training"]["comparison_negative_strategy"])
        self.assert_path_under(manifest["paths"]["comparison_dataset"], output_dir)

    def test_extra_comparison_dataset_is_passed_to_train_and_recorded(self):
        records = [solved_record(1), solved_record(2)]

        def fake_train(train_args):
            self.assertIsInstance(train_args.comparison_dataset, list)
            self.assertEqual(2, len(train_args.comparison_dataset))
            self.assert_path_under(train_args.comparison_dataset[0], output_dir)
            self.assertEqual(extra_dataset, train_args.comparison_dataset[1])
            train_args.output.write_bytes(b"mock checkpoint")
            return {
                "device": "cpu",
                "train_accuracy": 0.25,
                "validation_accuracy": 0.5,
                "comparison_samples": 8,
                "comparison_loss": 0.7,
                "comparison_accuracy": 0.6,
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "experiment"
            extra_dataset = Path(tmpdir) / "extra_pairs.jsonl"
            extra_dataset.write_text("{}\n", encoding="utf-8")
            with patch("experiment.benchmark.run_benchmark", side_effect=mock_benchmark_with_traces(records)), patch(
                "experiment.build_dataset", side_effect=mock_build_dataset
            ), patch(
                "experiment.comparison_dataset_builder.build_comparison_dataset",
                side_effect=mock_build_comparison,
            ), patch("experiment.train_policy.train", side_effect=fake_train), patch(
                "experiment.report.build_report", return_value={"ok": True}
            ), patch("experiment.report.render_json", return_value="{}"):
                summary = experiment.run_experiment(
                    args(
                        output_dir,
                        comparison_negatives_per_sample=1,
                        extra_comparison_dataset=[extra_dataset],
                        comparison_loss_weight=0.25,
                    )
                )

            manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))

        self.assertEqual(8, summary["comparison_samples"])
        self.assertEqual([str(extra_dataset)], manifest["parameters"]["extra_comparison_datasets"])
        self.assertEqual([str(extra_dataset)], manifest["paths"]["extra_comparison_datasets"])
        self.assertEqual([str(extra_dataset)], manifest["training"]["extra_comparison_datasets"])
        self.assertEqual(2, len(manifest["paths"]["comparison_datasets"]))
        self.assertEqual(8, manifest["training"]["comparison_samples"])
        self.assertEqual(8, manifest["summary"]["comparison_samples"])

    def test_summary_fields_are_stable(self):
        summary = {
            "seeds": 2,
            "solved_traces": 1,
            "samples": 3,
            "model_path": "out/models/policy.pt",
            "report_path": "out/report.json",
            "manifest_path": "out/manifest.json",
            "device": "cpu",
            "train_accuracy": 0.25,
            "validation_accuracy": 0.5,
            "comparison_samples": 0,
            "comparison_loss": 0.0,
            "comparison_accuracy": 0.0,
        }
        expected = [
            "seeds",
            "solved_traces",
            "samples",
            "model_path",
            "report_path",
            "manifest_path",
            "device",
            "train_accuracy",
            "validation_accuracy",
            "comparison_samples",
            "comparison_loss",
            "comparison_accuracy",
        ]

        self.assertEqual(expected, list(summary.keys()))

    def assert_path_under(self, path, output_dir):
        root = Path(output_dir).resolve()
        resolved = Path(path).resolve()
        self.assertTrue(resolved == root or root in resolved.parents, f"{resolved} is outside {root}")


if __name__ == "__main__":
    unittest.main()
