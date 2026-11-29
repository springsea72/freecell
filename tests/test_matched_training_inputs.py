import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path

import matched_training_inputs as matched


class MatchedTrainingInputsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "manifest.json"
        files = {
            "matched_repeats.jsonl": b'{"seed": 1}\n',
            "combined.jsonl": b'{"seed": 2}\n',
            "common_comparison.jsonl": b'{"seed": 1}\n',
        }
        for name, payload in files.items():
            (self.root / name).write_bytes(payload)
        self.data = {"rows": 1, "common_comparison_rows": 1,
                     "sha256": {name: sha256(payload).hexdigest() for name, payload in files.items()}}
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")

    def test_verifies_both_arms_next_to_the_manifest(self):
        for arm, filename in (("control", "matched_repeats.jsonl"), ("candidate", "combined.jsonl")):
            with self.subTest(arm=arm):
                inputs = matched.load_matched_training_inputs(self.manifest, arm)
                self.assertEqual(self.root / filename, inputs.supervision_path)
                self.assertEqual(self.root / "common_comparison.jsonl", inputs.comparison_path)
                self.assertEqual(sha256(self.manifest.read_bytes()).hexdigest(), inputs.manifest_sha256)
                matched.verify_matched_training_inputs(inputs)

    def test_cli_rejects_an_edited_input_without_printing_verified(self):
        path = self.root / "combined.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = matched.main(["--manifest", str(self.manifest), "--arm", "candidate"])
        self.assertEqual(1, result)
        self.assertIn("dataset SHA-256 mismatch", stderr.getvalue())
        self.assertEqual("", stdout.getvalue())

    def test_row_count_is_checked_even_when_bytes_match(self):
        self.data["common_comparison_rows"] = 2
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")
        inputs = matched.load_matched_training_inputs(self.manifest, "control")
        with self.assertRaisesRegex(ValueError, "expected 2 rows"):
            matched.verify_matched_training_inputs(inputs)
