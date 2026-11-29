import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path

import experiment_manifest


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
