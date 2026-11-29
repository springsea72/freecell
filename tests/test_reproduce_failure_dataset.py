import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import failure_dataset_builder
import reproduce_failure_dataset


def window(seed, _bundle, *, max_steps, device, window_size):
    return {
        "won": False,
        "terminal_reason": "loop_detected",
        "samples": [{"seed": seed, "steps": max_steps, "window_size": window_size}],
    }


class ReproduceFailureDatasetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "model.pt"
        self.model.write_bytes(b"checkpoint")
        self.manifest_path = self.root / "metadata" / "manifest.json"
        self.dataset = self.root / "windows.jsonl"
        self.output = self.root / "reproduced.jsonl"

        load = patch.object(failure_dataset_builder.learned_policy, "load_model", return_value=SimpleNamespace(device="cpu"))
        play = patch.object(failure_dataset_builder, "collect_failure_window", side_effect=window)
        self.load = load.start()
        self.addCleanup(load.stop)
        self.play = play.start()
        self.addCleanup(play.stop)
        failure_dataset_builder.build_failure_dataset(
            self.model, [3, 1, 3], self.dataset, max_steps=12, window_size=3, manifest_path=self.manifest_path,
        )
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.load.reset_mock()
        self.play.reset_mock()

    def test_reproduces_without_the_original_jsonl(self):
        expected = self.dataset.read_bytes()
        self.dataset.unlink()
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            code = reproduce_failure_dataset.main([
                "--manifest", str(self.manifest_path), "--output", str(self.output),
            ])

        self.assertEqual(0, code)
        self.assertIn("verified: True", stdout.getvalue())
        self.assertEqual(expected, self.output.read_bytes())
        self.assertEqual([3, 1, 3], [call.args[0] for call in self.play.call_args_list])
        self.assertEqual("cpu", self.load.call_args.kwargs["device"])

    def test_changed_checkpoint_is_rejected_before_loading_or_play(self):
        self.model.write_bytes(b"changed")
        self.output.write_bytes(b"previous")
        stderr = io.StringIO()

        with redirect_stderr(stderr):
            code = reproduce_failure_dataset.main([
                "--manifest", str(self.manifest_path), "--output", str(self.output),
            ])

        self.assertEqual(1, code)
        self.assertIn("checkpoint SHA-256 mismatch", stderr.getvalue())
        self.load.assert_not_called()
        self.play.assert_not_called()
        self.assertEqual(b"previous", self.output.read_bytes())

    def test_mismatched_dataset_or_summary_preserves_previous_output(self):
        self.output.write_bytes(b"previous")
        for field, key, value, message in (
            ("dataset", "sha256", "0" * 64, "dataset SHA-256 mismatch"),
            ("summary", "samples_written", 42, "summary does not match"),
        ):
            with self.subTest(field=field):
                changed = {**self.manifest, field: {**self.manifest[field], key: value}}
                self.manifest_path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    reproduce_failure_dataset.reproduce_failure_dataset(self.manifest_path, self.output)

                self.assertEqual(b"previous", self.output.read_bytes())
                self.assertEqual([], list(self.root.glob(".failure-reproduction-*")))
