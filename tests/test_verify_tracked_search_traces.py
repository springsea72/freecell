import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks import verify_tracked_search_traces as audit


class TrackedSearchTraceAuditTests(unittest.TestCase):
    def test_mismatched_checkout_is_recorded_before_reproduction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace.json"
            archived, alternate = b'{"seed": 8}', b'{"seed": 8}\r\n'
            for checkout, other_mode in ((b'{"seed": 9}', archived), (archived, alternate)):
                with self.subTest(checkout=checkout, other_mode=other_mode), patch.object(
                    audit, "ROOT", root,
                ), patch.object(audit.subprocess, "run") as reproduce:
                    trace.write_bytes(checkout)
                    result = audit._audit_trace(trace, archived, other_mode, {"seed": 8}, root / "audit.json")

                reproduce.assert_not_called()
                self.assertEqual("archive_bytes_differ", result["status"])
                self.assertEqual(8, result["seed"])
                self.assertEqual(checkout, trace.read_bytes())

    def test_failure_records_path_counts_and_validation_diagnostics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace.json"
            content = b'{"seed": 8}'
            trace.write_bytes(content)
            for stdout, stderr, expected in (
                ("same_path: False\nsame_search_counts: True\n", "", "path_differs"),
                ("same_path: True\nsame_search_counts: False\n", "", "counts_differ"),
                ("same_path: False\nsame_search_counts: False\n", "", "path_and_counts_differ"),
                ("verified: True\n", "trace is missing search counts: generated_nodes\n", "verification_failed"),
            ):
                with self.subTest(expected=expected), patch.object(audit, "ROOT", root), patch.object(
                    audit.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, stdout, stderr),
                ) as reproduce:
                    result = audit._audit_trace(trace, content, content, {"seed": 8}, root / "audit.json")
                self.assertEqual(expected, result["status"])
                self.assertEqual(1, result["exit_code"])
                self.assertEqual(stderr.splitlines(), result["stderr"])
                self.assertEqual(["--reproduce-search", "--check-search-counts"], reproduce.call_args.args[0][-2:])
                self.assertTrue(result["bytes_unchanged_after_replay"])
