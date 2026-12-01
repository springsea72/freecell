import io
import copy
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from dataset_builder import sample_from_state, write_jsonl
from game_model import Card, FreeCellGame, Move, MoveType, Suit
import learned_policy
import train_policy
from solver_value_dataset_builder import BOUNDED_OPENING_VALUE_SOURCE


try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


def tiny_sample():
    game = FreeCellGame(deal=empty_deal())
    game.columns[0] = [card(Suit.SPADES, 1)]
    return sample_from_state(
        game,
        Move(MoveType.COL_TO_HOME, 0),
        seed=1,
        source_trace="trace.json",
        step_index=0,
        remaining_moves=1,
    )


def tiny_sample_without_progress():
    sample = copy.deepcopy(tiny_sample())
    sample.pop("progress", None)
    return sample


def comparison_pair():
    sample = tiny_sample()
    rejected_index = next(index for index in range(len(sample["legal_moves"])) if index != sample["action_index"])
    return {
        "version": 1,
        "source_sample": "trace.json:0",
        "seed": sample["seed"],
        "step_index": sample["step_index"],
        "state": sample["state"],
        "preferred_action": sample["action"],
        "rejected_action": sample["legal_moves"][rejected_index],
        "preferred_action_index": sample["action_index"],
        "rejected_action_index": rejected_index,
        "reason": "trace_action_vs_non_trace",
        "progress": sample["progress"],
    }


def value_sample(state_value=0.75):
    sample = tiny_sample()
    return {
        "version": 1,
        "source": "solver_outcome_value",
        "seed": 1,
        "state": sample["state"],
        "state_key": ["tiny"],
        "legal_moves": sample["legal_moves"],
        "action": sample["action"],
        "action_index": sample["action_index"],
        "child_search_status": "solution_path",
        "child_eventual_solution": True,
        "child_distance_to_solution": 0,
        "child_min_remaining_solution_steps": 0,
        "state_value": state_value,
        "generator_version": "solver_value_dataset_v1",
    }


def write_jsonl_file(path, rows):
    path.write_text("".join(json_line(row) for row in rows), encoding="utf-8")


def json_line(row):
    import json

    return json.dumps(row, sort_keys=True) + "\n"


class TrainPolicyTests(unittest.TestCase):
    def test_explicit_validation_uses_the_same_deals_with_extra_training_samples(self):
        control = [{**tiny_sample(), "seed": seed} for seed in (1, 2, 3)]
        candidate = [*control, {**tiny_sample(), "seed": 4}]
        left, left_validation = train_policy.split_samples(control, None, 71, validation_deals=[2])
        right, right_validation = train_policy.split_samples(candidate, None, 211, validation_deals=[2])

        self.assertEqual([2], [sample["seed"] for sample in left_validation])
        self.assertEqual(left_validation, right_validation)
        self.assertEqual([1, 3], [sample["seed"] for sample in left])
        self.assertEqual([1, 3, 4], [sample["seed"] for sample in right])
        for deals, message in (
            ([4], "absent from supervision"), ([1, 2, 3], "leaves no training"), ([2, 2], "must be distinct"),
        ):
            with self.subTest(deals=deals), self.assertRaisesRegex(ValueError, message):
                train_policy.split_samples(control, None, 71, validation_deals=deals)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_validation_seed_file_excludes_the_same_deal_from_auxiliary_training(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset, comparison, values = (root / name for name in ("samples.jsonl", "comp.jsonl", "values.jsonl"))
            split_file, output = root / "validation.txt", root / "model.pt"
            for path, row in ((dataset, tiny_sample()), (comparison, comparison_pair()), (values, value_sample())):
                write_jsonl(path, [{**row, "seed": seed} for seed in (1, 2)])
            split_file.write_text("# Common validation deal\n2\n", encoding="utf-8")
            args = train_policy.parse_args([
                "--dataset", str(dataset), "--comparison-dataset", str(comparison), "--value-dataset", str(values),
                "--validation-seed-file", str(split_file), "--output", str(output), "--epochs", "1", "--device", "cpu",
            ])

            summary = train_policy.train(args)
            metadata = learned_policy.load_model(output, device="cpu").metadata

        splits = summary["data_split"]
        self.assertEqual([2], splits["validation_seeds"])
        self.assertEqual([1], splits["train_seeds"])
        self.assertEqual([1], splits["comparison_train_seeds"])
        self.assertEqual([1], splits["value_train_seeds"])
        self.assertEqual(1, splits["comparison_validation_rows_excluded"])
        self.assertEqual(1, splits["value_validation_rows_excluded"])
        self.assertEqual(str(split_file), metadata["training_args"]["validation_seed_file"])
        self.assertIsNone(metadata["training_args"]["validation_split"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_matched_manifest_trains_and_rejects_changed_comparison_before_model_creation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            supervision = root / "combined.jsonl"
            comparison = root / "common_comparison.jsonl"
            manifest = root / "manifest.json"
            output = root / "policy.pt"
            write_jsonl(supervision, [tiny_sample()])
            write_jsonl(comparison, [comparison_pair()])
            checksums = {path.name: sha256(path.read_bytes()).hexdigest() for path in (supervision, comparison)}
            manifest.write_text(json_line({"rows": 1, "common_comparison_rows": 1, "sha256": checksums}), encoding="utf-8")
            options = [
                "--matched-manifest", str(manifest), "--matched-arm", "candidate", "--output", str(output),
                "--epochs", "1", "--device", "cpu", "--validation-split", "0", "--comparison-loss-weight", "0.1",
            ]

            summary = train_policy.train(train_policy.parse_args(options))
            bundle = learned_policy.load_model(output, device="cpu")
            provenance = summary["matched_training_inputs"]
            self.assertEqual(provenance, bundle.metadata["matched_training_inputs"])
            self.assertEqual("candidate", provenance["arm"])
            self.assertEqual(checksums[comparison.name], provenance["comparison_sha256"])
            self.assertEqual(1, summary["train_samples"])
            self.assertEqual(1, summary["comparison_samples"])

            previous = output.read_bytes()
            comparison.write_bytes(comparison.read_bytes() + b"\n")
            stderr = io.StringIO()
            with patch.object(learned_policy, "create_model") as create, redirect_stderr(stderr):
                result = train_policy.main(options)
            self.assertEqual(1, result)
            self.assertIn("dataset SHA-256 mismatch", stderr.getvalue())
            create.assert_not_called()
            self.assertEqual(previous, output.read_bytes())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_supervises_probability_mass_on_all_verified_actions(self):
        sample = tiny_sample()
        primary = sample["action_index"]
        alternate = next(index for index in range(len(sample["legal_moves"])) if index != primary)
        annotated = {**sample, "winning_alternatives": [
            {"action_index": alternate, "step_index": 0, "trace_provenance": {"id": "alternative"}},
        ]}

        class FixedScores(torch.nn.Module):
            def __init__(self):
                super().__init__()
                scores = torch.zeros(len(sample["legal_moves"]))
                scores[alternate] = 3.0
                self.scores = torch.nn.Parameter(scores)

            def forward(self, _):
                return self.scores

        device = torch.device("cpu")
        model = FixedScores()
        single, _, _, _ = train_policy._sample_loss(model, sample, device, torch)
        multiple, predicted, targets, _ = train_policy._sample_loss(model, annotated, device, torch)
        reference, _, _, _ = train_policy._sample_loss(model, annotated, device, torch, winning_set_loss_weight=0.0)
        mixed, _, _, _ = train_policy._sample_loss(model, annotated, device, torch, winning_set_loss_weight=0.5)
        expected_mass = torch.softmax(model.scores, dim=0)[list(targets)].sum().item()
        self.assertAlmostEqual(-torch.log(torch.tensor(expected_mass)).item(), multiple.item(), places=6)
        self.assertTrue(torch.equal(single, reference))
        self.assertTrue(torch.equal((single + multiple) * 0.5, mixed))
        self.assertLess(multiple.item(), single.item())
        self.assertEqual(alternate, predicted)
        self.assertEqual((primary, alternate), targets)
        self.assertEqual(0.0, train_policy._evaluate(model, [sample], device, torch))
        self.assertEqual(1.0, train_policy._evaluate(model, [annotated], device, torch))
        multiple.backward()
        self.assertLess(model.scores.grad[primary].item(), 0)
        self.assertLess(model.scores.grad[alternate].item(), 0)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_prepared_supervision_preserves_progress_and_winning_targets(self):
        sample = tiny_sample()
        alternate = next(index for index in range(len(sample["legal_moves"])) if index != sample["action_index"])
        sample["winning_alternatives"] = [
            {"action_index": alternate, "step_index": 0, "trace_provenance": {"id": "alternative"}},
        ]
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "supervision.jsonl"
            write_jsonl_file(path, [sample])
            raw, prepared = train_policy._load_training_supervision(path, device, torch)
            with patch.object(train_policy, "SUPERVISION_INPUT_CACHE_BYTES", 0):
                self.assertEqual((raw, None), train_policy._load_training_supervision(path, device, torch))
            self.assertEqual((raw, None), train_policy._load_training_supervision(path, torch.device("cuda"), torch))

        model = learned_policy.create_model(hidden_size=16, torch=torch).eval()
        options = dict(progress_loss_weight=0.1, winning_set_loss_weight=0.5)
        with torch.no_grad():
            self.assertEqual(
                train_policy._sample_loss(model, raw[0], device, torch, **options),
                train_policy._sample_loss(model, prepared[id(raw[0])], device, torch, **options),
            )

    def test_rejects_invalid_winning_set_weight_before_training(self):
        for value in ("-0.1", "1.1", "nan", "inf"):
            with self.subTest(value=value), patch("learned_policy._import_torch") as import_torch:
                args = train_policy.parse_args([
                    "--dataset", "data.jsonl", "--output", "model.pt", "--winning-set-loss-weight", value,
                ])
                with self.assertRaisesRegex(ValueError, "winning-set-loss-weight must be between 0 and 1"):
                    train_policy.train(args)
                import_torch.assert_not_called()

    def test_seed_split_groups_samples_and_holds_out_at_least_one_deal(self):
        samples = [{"seed": seed} for seed in (1, 1, 2, 3, 2, 3)]

        train, validation = train_policy.split_samples(samples, 0.1, 123)
        reordered_train, reordered_validation = train_policy.split_samples(list(reversed(samples)), 0.1, 123)

        self.assertEqual(1, len({sample["seed"] for sample in validation}))
        self.assertEqual(2, len(validation))
        self.assertEqual(train, list(reversed(reordered_train)))
        self.assertEqual(validation, list(reversed(reordered_validation)))
        self.assertTrue({sample["seed"] for sample in train}.isdisjoint(sample["seed"] for sample in validation))

    def test_single_or_unknown_deal_requires_disabling_validation(self):
        for samples, message in (([{"seed": 1}] * 2, "--validation-split 0"), ([{}], "integer deal seed")):
            with self.subTest(samples=samples):
                with self.assertRaisesRegex(ValueError, message):
                    train_policy.split_samples(samples, 0.2, 123)
                self.assertEqual((samples, []), train_policy.split_samples(samples, 0, 123))

    def test_cli_missing_dataset_returns_nonzero(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = train_policy.main(
                [
                    "--dataset",
                    "missing.jsonl",
                    "--output",
                    "models/policy.pt",
                    "--epochs",
                    "1",
                    "--device",
                    "cpu",
                ]
            )

        self.assertEqual(1, exit_code)
        self.assertIn("dataset does not exist", stderr.getvalue())

    def test_cli_rejects_invalid_hidden_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                exit_code = train_policy.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--epochs",
                        "1",
                        "--hidden-size",
                        "0",
                        "--device",
                        "cpu",
                    ]
                )

            self.assertEqual(1, exit_code)
            self.assertIn("hidden-size must be >= 1", stderr.getvalue())
            self.assertFalse(output.exists())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_tiny_dataset_trains_saves_and_loads_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = train_policy.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--epochs",
                        "1",
                        "--seed",
                        "123",
                        "--device",
                        "cpu",
                        "--batch-size",
                        "1",
                        "--hidden-size",
                        "32",
                        "--validation-split",
                        "0",
                    ]
                )

            self.assertEqual(0, exit_code)
            self.assertTrue(output.exists())
            self.assertIn("samples: 1", stdout.getvalue())
            self.assertIn("batch_size: 1", stdout.getvalue())
            self.assertIn("hidden_size: 32", stdout.getvalue())
            self.assertIn("lr: 0.001000", stdout.getvalue())
            self.assertIn("progress_loss:", stdout.getvalue())
            self.assertIn("progress_loss_weight: 0.100000", stdout.getvalue())
            self.assertIn("device: cpu", stdout.getvalue())

            bundle = learned_policy.load_model(output, device="cpu")
            self.assertEqual(learned_policy.MODEL_TYPE, bundle.metadata["model_type"])
            self.assertEqual(["progress_value", "solver_outcome_state_value"], bundle.metadata["auxiliary_targets"])
            self.assertEqual(0.1, bundle.metadata["progress_loss_weight"])
            self.assertEqual(32, bundle.metadata["hidden_size"])
            self.assertEqual(32, bundle.metadata["training_args"]["hidden_size"])
            self.assertEqual(0.1, bundle.metadata["training_args"]["progress_loss_weight"])
            self.assertEqual(32, bundle.model.action_progress[0].out_features)
            self.assertEqual(2, bundle.model.action_progress[-1].out_features)
            self.assertEqual(1, bundle.model.state_value.out_features)
            game = FreeCellGame(deal=empty_deal())
            game.columns[0] = [card(Suit.SPADES, 1)]
            self.assertIn(learned_policy.choose_action(game, bundle, device="cpu"), game.generate_legal_moves())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_progress_sample_reports_progress_loss(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            args = type(
                "Args",
                (),
                {
                    "dataset": dataset,
                    "output": output,
                    "epochs": 1,
                    "batch_size": 1,
                    "hidden_size": 16,
                    "lr": 0.001,
                    "seed": 123,
                    "device": "cpu",
                    "validation_split": 0,
                    "progress_loss_weight": 0.1,
                },
            )()

            summary = train_policy.train(args)

        self.assertIn("progress_loss", summary)
        self.assertGreaterEqual(summary["progress_loss"], 0.0)
        self.assertEqual(0.1, summary["progress_loss_weight"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_progress_loss_weight_zero_is_recorded_in_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                exit_code = train_policy.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--epochs",
                        "1",
                        "--seed",
                        "123",
                        "--device",
                        "cpu",
                        "--validation-split",
                        "0",
                        "--progress-loss-weight",
                        "0",
                    ]
                )

            bundle = learned_policy.load_model(output, device="cpu")

        self.assertEqual(0, exit_code)
        self.assertEqual(0.0, bundle.metadata["progress_loss_weight"])
        self.assertEqual(0.0, bundle.metadata["training_args"]["progress_loss_weight"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_old_sample_without_progress_still_trains(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "old.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample_without_progress()])
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                exit_code = train_policy.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--epochs",
                        "1",
                        "--seed",
                        "123",
                        "--device",
                        "cpu",
                        "--validation-split",
                        "0",
                    ]
                )
            output_exists = output.exists()

        self.assertEqual(0, exit_code)
        self.assertTrue(output_exists)
        self.assertIn("progress_loss: 0.000000", stdout.getvalue())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_no_comparison_dataset_keeps_comparison_metrics_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            args = type(
                "Args",
                (),
                {
                    "dataset": dataset,
                    "comparison_dataset": None,
                    "output": output,
                    "epochs": 1,
                    "batch_size": 1,
                    "hidden_size": 16,
                    "lr": 0.001,
                    "seed": 123,
                    "device": "cpu",
                    "validation_split": 0,
                    "progress_loss_weight": 0.1,
                    "comparison_loss_weight": 0.1,
                },
            )()

            summary = train_policy.train(args)

        self.assertEqual(0, summary["comparison_samples"])
        self.assertEqual(0, summary["comparison_datasets"])
        self.assertEqual(0.0, summary["comparison_loss"])
        self.assertEqual(0.0, summary["comparison_accuracy"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_no_value_dataset_keeps_value_metrics_zero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            args = train_policy.parse_args([
                "--dataset", str(dataset), "--output", str(output),
                "--epochs", "1", "--device", "cpu", "--validation-split", "0",
            ])

            summary = train_policy.train(args)
            bundle = learned_policy.load_model(output, device="cpu")

        self.assertEqual(0, summary["value_datasets"])
        self.assertEqual(0, summary["value_samples"])
        self.assertEqual(0.0, summary["value_loss"])
        self.assertEqual(0.0, summary["value_loss_weight"])
        self.assertEqual([], bundle.metadata["value_datasets"])
        self.assertIsNone(bundle.metadata["training_args"]["value_dataset"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_value_dataset_trains_and_records_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            value_dataset = Path(tmpdir) / "values.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            write_jsonl_file(value_dataset, [value_sample()])
            args = train_policy.parse_args([
                "--dataset", str(dataset), "--output", str(output),
                "--epochs", "1", "--device", "cpu", "--validation-split", "0",
                "--value-dataset", str(value_dataset), "--value-loss-weight", "0.1",
            ])

            summary = train_policy.train(args)
            bundle = learned_policy.load_model(output, device="cpu")

        self.assertEqual(1, summary["value_datasets"])
        self.assertEqual(1, summary["value_samples"])
        self.assertGreater(summary["value_loss"], 0.0)
        self.assertEqual(0.1, summary["value_loss_weight"])
        self.assertEqual([str(value_dataset)], bundle.metadata["value_datasets"])
        self.assertEqual(0.1, bundle.metadata["value_loss_weight"])
        self.assertEqual(["solver_outcome_state_value"], bundle.metadata["value_targets"])
        self.assertEqual(str(value_dataset), bundle.metadata["training_args"]["value_dataset"])
        self.assertEqual([str(value_dataset)], bundle.metadata["training_args"]["value_datasets"])
        self.assertEqual(0.1, bundle.metadata["training_args"]["value_loss_weight"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_multiple_value_datasets_are_merged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            first = Path(tmpdir) / "first.jsonl"
            second = Path(tmpdir) / "second.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample(), tiny_sample()])
            write_jsonl_file(first, [value_sample(0.25)])
            write_jsonl_file(second, [value_sample(0.75)])
            args = train_policy.parse_args([
                "--dataset", str(dataset), "--output", str(output),
                "--epochs", "1", "--device", "cpu", "--validation-split", "0",
                "--value-dataset", str(first), "--value-dataset", str(second),
                "--value-loss-weight", "0.1",
            ])

            summary = train_policy.train(args)
            bundle = learned_policy.load_model(output, device="cpu")

        self.assertEqual(2, summary["value_datasets"])
        self.assertEqual(2, summary["value_rows"])
        self.assertEqual(1, summary["value_samples"])
        self.assertEqual(2, summary["value_draws"])
        self.assertEqual(1, summary["value_unique_states_seen"])
        self.assertEqual(0, summary["value_validation"]["states"])
        self.assertIsNone(summary["value_validation"]["rmse"])
        self.assertEqual([str(first), str(second)], bundle.metadata["value_datasets"])
        self.assertEqual(str(first), bundle.metadata["training_args"]["value_dataset"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_auxiliary_data_excludes_validation_deals_and_value_draws_cycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            imitation_path = Path(tmpdir) / "imitation.jsonl"
            comparison_path = Path(tmpdir) / "comparison.jsonl"
            value_path = Path(tmpdir) / "value.jsonl"
            model_path = Path(tmpdir) / "policy.pt"
            samples = [{**tiny_sample(), "seed": seed} for seed in (1, 2)]
            train_samples, validation_samples = train_policy.split_samples(samples, 0.2, 123)
            train_seed = train_samples[0]["seed"]
            validation_seed = validation_samples[0]["seed"]
            write_jsonl_file(imitation_path, samples)
            write_jsonl_file(comparison_path, [{**comparison_pair(), "seed": seed} for seed in (1, 2)])
            write_jsonl_file(value_path, [
                {**value_sample(), "seed": train_seed, "state_key": [1]},
                {**value_sample(0.25), "seed": train_seed, "state_key": [1]},
                {**value_sample(), "seed": train_seed, "state_key": [2]},
                {**value_sample(), "seed": train_seed, "state_key": [3]},
                {**value_sample(), "seed": validation_seed, "state_key": [1]},
                {**value_sample(0.25), "seed": validation_seed, "state_key": [1]},
            ])
            args = train_policy.parse_args([
                "--dataset", str(imitation_path), "--output", str(model_path),
                "--epochs", "4", "--device", "cpu",
                "--comparison-dataset", str(comparison_path), "--comparison-loss-weight", "0.1",
                "--value-dataset", str(value_path), "--value-loss-weight", "0.1",
            ])
            with patch("train_policy._value_loss", wraps=train_policy._value_loss) as value_loss:
                summary = train_policy.train(args)
            bundle = learned_policy.load_model(model_path, device="cpu")

        self.assertEqual({
            "train_seeds": [train_seed],
            "validation_seeds": [validation_seed],
            "comparison_train_seeds": [train_seed],
            "comparison_validation_rows_excluded": 1,
            "value_train_seeds": [train_seed],
            "value_validation_rows_excluded": 2,
        }, summary["data_split"])
        drawn_samples = [call.args[1] for call in value_loss.call_args_list]
        self.assertEqual({train_seed}, {sample["seed"] for sample in drawn_samples})
        drawn_keys = [sample["state_key"][0] for sample in drawn_samples]
        self.assertCountEqual([1, 2, 3], drawn_keys[:3])
        self.assertEqual(drawn_keys[0], drawn_keys[3])
        prepared = [call.kwargs["model_input"] for call in value_loss.call_args_list]
        self.assertTrue(all(torch.is_tensor(input_vector) and input_vector.ndim == 1 for input_vector in prepared))
        self.assertIs(prepared[0], prepared[3])
        self.assertEqual({0.5}, {sample["state_value"] for sample in drawn_samples if sample["state_key"] == [1]})
        self.assertEqual(6, summary["value_rows"])
        self.assertEqual(3, summary["value_samples"])
        self.assertEqual(4, summary["value_draws"])
        self.assertEqual(3, summary["value_unique_states_seen"])
        self.assertEqual(summary["data_split"], bundle.metadata["data_split"])
        self.assertEqual(3, bundle.metadata["value_sampling"]["value_unique_states_seen"])
        validation = summary["value_validation"]
        self.assertEqual(1, validation["states"])
        self.assertGreaterEqual(validation["rmse"], 0.0)
        self.assertAlmostEqual(1 / 6, validation["train_mean_rmse"])
        self.assertAlmostEqual(1 / 6, validation["foundation_count_rmse"])
        self.assertEqual(validation, bundle.metadata["value_validation"])

    def test_value_loader_reports_file_and_line_for_invalid_rows(self):
        bad_state = value_sample()
        bad_state["state"]["columns"][0][0]["value"] = "invalid rank"
        bad_action = value_sample()
        bad_action["action"]["count"] = 1.0
        bad_rows = [
            {**value_sample(), "state": None},
            {**value_sample(), "state_value": None},
            {**value_sample(), "state_value": 1.1},
            {**value_sample(), "state_value": True},
            {**value_sample(), "state_value": 10 ** 1000},
            {**value_sample(), "action": None},
            bad_state,
            bad_action,
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "values.jsonl"
            for bad in bad_rows:
                with self.subTest(bad=bad):
                    write_jsonl_file(path, [value_sample(), bad])
                    with self.assertRaisesRegex(ValueError, r"values\.jsonl at line 2"):
                        train_policy.load_value_samples(path)

    def test_value_loader_reuses_validation_for_matching_state_with_the_same_key(self):
        first = value_sample(0.25)
        duplicate = value_sample(0.5)
        same_key_other_state = value_sample(0.75)
        same_key_other_state["state"]["columns"][0][0]["value"] = 2
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "values.jsonl"
            write_jsonl_file(path, [first, duplicate, same_key_other_state])
            with patch.object(
                train_policy, "features_from_state_and_moves", wraps=train_policy.features_from_state_and_moves,
            ) as full, patch.object(train_policy, "move_to_features", wraps=train_policy.move_to_features) as move:
                samples, rows_read, validation_rows = train_policy.load_value_samples(path)

        self.assertEqual(2, full.call_count)
        move.assert_called_once()
        self.assertEqual([dict(first, state_value=0.5)], samples)
        self.assertEqual((3, 0), (rows_read, validation_rows))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_bounded_opening_value_uses_state_only_inputs_in_both_loader_paths(self):
        sample = {"seed": 1, "source": BOUNDED_OPENING_VALUE_SOURCE, "state": value_sample()["state"], "state_value": 1.0}
        other = {**sample, "seed": 2, "state_value": 0.0}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "values.jsonl"
            write_jsonl_file(path, [sample, other])
            cached = {}
            train, validation, total, held_out = train_policy._load_value_partitions(path, {2}, prepared_inputs=cached, torch=torch)
            self.assertEqual(([sample], [other], 2, 1), (train, validation, total, held_out))
            for row in train + validation:
                state, move = train_policy.value_features_from_sample(row)
                self.assertEqual([0.0] * learned_policy.MOVE_FEATURE_SIZE, move)
                torch.testing.assert_close(cached[id(row)], torch.tensor(state + move, dtype=torch.float32))
            write_jsonl_file(path, [{**sample, "action": value_sample()["action"]}])
            with self.assertRaisesRegex(ValueError, "must omit action"):
                train_policy.load_value_samples(path)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_prepared_value_inputs_are_discarded_when_the_cache_budget_is_exceeded(self):
        samples = [value_sample(), {**value_sample(), "seed": 2}]
        one_input_bytes = 4 * (learned_policy.STATE_FEATURE_SIZE + learned_policy.MOVE_FEATURE_SIZE)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "values.jsonl"
            write_jsonl_file(path, samples)
            prepared = {}
            with patch.object(train_policy, "VALUE_INPUT_CACHE_BYTES", one_input_bytes):
                partitions = train_policy._load_value_partitions(path, {2}, prepared_inputs=prepared, torch=torch)

        self.assertEqual(([samples[0]], [samples[1]], 2, 1), partitions)
        self.assertEqual({}, prepared)

    def test_cli_rejects_missing_value_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = train_policy.main([
                    "--dataset", str(dataset), "--output", str(output),
                    "--value-dataset", str(Path(tmpdir) / "missing.jsonl"),
                ])
            self.assertEqual(1, code)
            self.assertIn("value dataset does not exist", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_cli_rejects_negative_value_weight(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = train_policy.main([
                    "--dataset", str(dataset), "--output", str(output),
                    "--value-loss-weight", "-0.1",
                ])
            self.assertEqual(1, code)
            self.assertIn("value-loss-weight", stderr.getvalue())
            self.assertFalse(output.exists())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_value_loss_uses_third_output_only(self):
        class FixedOutputModel:
            def __call__(self, model_input):
                return torch.tensor([[100.0, 0.99, 0.25]], dtype=torch.float32, device=model_input.device)

        loss = train_policy._value_loss(FixedOutputModel(), value_sample(0.75), torch.device("cpu"), torch)

        self.assertAlmostEqual(0.25, float(loss.detach().cpu()))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_progress_loss_uses_second_output_only(self):
        sample = tiny_sample()
        target = train_policy._progress_target(sample)
        outputs = torch.tensor([[100.0, 0.25, 0.99]], dtype=torch.float32)

        loss = train_policy._progress_loss(outputs, sample, 0, torch.device("cpu"), torch)

        self.assertAlmostEqual((0.25 - target) ** 2, float(loss.detach().cpu()))

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_comparison_dataset_computes_loss_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            comparison_dataset = Path(tmpdir) / "pairs.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            write_jsonl_file(comparison_dataset, [comparison_pair()])
            args = type(
                "Args",
                (),
                {
                    "dataset": dataset,
                    "comparison_dataset": comparison_dataset,
                    "output": output,
                    "epochs": 1,
                    "batch_size": 1,
                    "hidden_size": 16,
                    "lr": 0.001,
                    "seed": 123,
                    "device": "cpu",
                    "validation_split": 0,
                    "progress_loss_weight": 0.1,
                    "comparison_loss_weight": 0.1,
                },
            )()

            summary = train_policy.train(args)
            bundle = learned_policy.load_model(output, device="cpu")

        self.assertEqual(1, summary["comparison_samples"])
        self.assertEqual(1, summary["comparison_datasets"])
        self.assertGreaterEqual(summary["comparison_loss"], 0.0)
        self.assertGreaterEqual(summary["comparison_accuracy"], 0.0)
        self.assertEqual(0.1, summary["comparison_loss_weight"])
        self.assertEqual(0.1, bundle.metadata["comparison_loss_weight"])
        self.assertEqual(["trace_action_preferred_over_sampled_legal_move"], bundle.metadata["comparison_targets"])
        self.assertEqual(0.1, bundle.metadata["training_args"]["comparison_loss_weight"])
        self.assertEqual(str(comparison_dataset), bundle.metadata["training_args"]["comparison_dataset"])
        self.assertEqual([str(comparison_dataset)], bundle.metadata["training_args"]["comparison_datasets"])
        self.assertEqual([str(comparison_dataset)], bundle.metadata["comparison_datasets"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_multiple_comparison_datasets_are_merged_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            comparison_a = Path(tmpdir) / "pairs_a.jsonl"
            comparison_b = Path(tmpdir) / "pairs_b.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            write_jsonl_file(comparison_a, [comparison_pair()])
            write_jsonl_file(comparison_b, [comparison_pair()])
            args = type(
                "Args",
                (),
                {
                    "dataset": dataset,
                    "comparison_dataset": [comparison_a, comparison_b],
                    "output": output,
                    "epochs": 1,
                    "batch_size": 1,
                    "hidden_size": 16,
                    "lr": 0.001,
                    "seed": 123,
                    "device": "cpu",
                    "validation_split": 0,
                    "progress_loss_weight": 0.1,
                    "comparison_loss_weight": 0.1,
                },
            )()

            summary = train_policy.train(args)
            bundle = learned_policy.load_model(output, device="cpu")

        self.assertEqual(2, summary["comparison_datasets"])
        self.assertEqual(2, summary["comparison_samples"])
        self.assertEqual(
            [str(comparison_a), str(comparison_b)],
            bundle.metadata["comparison_datasets"],
        )
        self.assertEqual(str(comparison_a), bundle.metadata["training_args"]["comparison_dataset"])
        self.assertEqual(
            [str(comparison_a), str(comparison_b)],
            bundle.metadata["training_args"]["comparison_datasets"],
        )

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_comparison_loss_uses_action_score_only(self):
        class FixedOutputModel:
            def __call__(self, model_input):
                return torch.tensor(
                    [
                        [0.0, 100.0, -1000.0],
                        [1.0, -100.0, 1000.0],
                    ],
                    dtype=torch.float32,
                    device=model_input.device,
                )

        loss, is_correct = train_policy._comparison_loss(
            FixedOutputModel(),
            comparison_pair(),
            torch.device("cpu"),
            torch,
        )

        self.assertGreater(float(loss.detach().cpu()), 0.0)
        self.assertFalse(is_correct)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_comparison_accuracy_uses_preferred_greater_than_rejected(self):
        class FixedOutputModel:
            def eval(self):
                return None

            def __call__(self, model_input):
                return torch.tensor(
                    [
                        [2.0, -100.0, 1000.0],
                        [1.0, 100.0, -1000.0],
                    ],
                    dtype=torch.float32,
                    device=model_input.device,
                )

        _, accuracy = train_policy._evaluate_comparison_samples(
            FixedOutputModel(),
            [comparison_pair()],
            torch.device("cpu"),
            torch,
        )

        self.assertEqual(1.0, accuracy)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_cpu_comparison_inputs_reuse_the_same_loss_and_respect_cache_budget(self):
        pairs = [dict(comparison_pair(), seed=1), dict(comparison_pair(), seed=2)]
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "comparisons.jsonl"
            write_jsonl_file(path, pairs)
            with patch.object(train_policy, "_comparison_model_input", wraps=train_policy._comparison_model_input) as encode:
                retained, rows, prepared = train_policy._load_training_comparisons(
                    [path], {2}, device, torch, prepare_inputs=True,
                )
                encode.assert_called_once()
            with patch.object(train_policy, "COMPARISON_INPUT_CACHE_BYTES", 0):
                uncached = train_policy._load_training_comparisons([path], {2}, device, torch, prepare_inputs=True)
            other_device = train_policy._load_training_comparisons([path], {2}, torch.device("cuda"), torch, prepare_inputs=True)

        self.assertEqual(pairs[:1], retained)
        self.assertEqual(2, rows)
        self.assertEqual((retained, rows, None), uncached)
        self.assertEqual((retained, rows, None), other_device)
        model = learned_policy.create_model(hidden_size=16, torch=torch).eval()
        self.assertTrue(torch.is_tensor(prepared[0]))
        self.assertEqual(
            train_policy._evaluate_comparison_samples(model, retained, device, torch),
            train_policy._evaluate_comparison_samples(model, prepared, device, torch),
        )

    def test_cli_rejects_negative_comparison_loss_weight(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                exit_code = train_policy.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--comparison-loss-weight",
                        "-0.1",
                    ]
                )

        self.assertEqual(1, exit_code)
        self.assertIn("comparison-loss-weight", stderr.getvalue())

    def test_cli_missing_second_comparison_dataset_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "tiny.jsonl"
            comparison_dataset = Path(tmpdir) / "pairs.jsonl"
            missing = Path(tmpdir) / "missing_pairs.jsonl"
            output = Path(tmpdir) / "policy.pt"
            write_jsonl(dataset, [tiny_sample()])
            write_jsonl_file(comparison_dataset, [comparison_pair()])
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                exit_code = train_policy.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--comparison-dataset",
                        str(comparison_dataset),
                        "--comparison-dataset",
                        str(missing),
                    ]
                )

        self.assertEqual(1, exit_code)
        self.assertIn("comparison dataset does not exist", stderr.getvalue())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
    def test_run_epoch_uses_batch_size_for_optimizer_steps(self):
        class CountingOptimizer:
            def __init__(self, model):
                self.model = model
                self.steps = 0
                self.zeroes = 0

            def zero_grad(self):
                self.zeroes += 1
                self.model.zero_grad(set_to_none=True)

            def step(self):
                self.steps += 1

        model = learned_policy.create_model(hidden_size=16, torch=torch)
        optimizer = CountingOptimizer(model)
        samples = [tiny_sample(), tiny_sample(), tiny_sample(), tiny_sample()]

        loss, accuracy, progress_loss, value_loss = train_policy._run_epoch(
            model,
            samples,
            optimizer,
            torch.device("cpu"),
            torch,
            batch_size=2,
            progress_loss_weight=0.1,
        )

        self.assertGreaterEqual(loss, 0.0)
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertGreaterEqual(progress_loss, 0.0)
        self.assertEqual(0.0, value_loss)
        self.assertEqual(2, optimizer.steps)
        self.assertEqual(3, optimizer.zeroes)


if __name__ == "__main__":
    unittest.main()
