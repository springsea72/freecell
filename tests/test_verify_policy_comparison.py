import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from artifact_integrity import file_fingerprint
from game_model import FreeCellGame
from solver import solve
from trace_io import load_trace, moves_from_trace, save_trace
from verify_policy_comparison import verify_comparison, verify_sweep


class PolicyComparisonVerificationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        path = root / "report/comparison.json"
        path.parent.mkdir()
        settings = {"max_steps": 500, "max_backtracks": 32, "scoring": "combined", "visited_identity": "exact"}
        checkpoints = {}
        for arm in ("control", "candidate"):
            checkpoint = root / f"{arm}.pt"
            checkpoint.write_bytes(arm.encode())
            checkpoints[arm] = {"reference": f"../{checkpoint.name}", "sha256": file_fingerprint(checkpoint)[1]}
        self.control = root / "control.pt"
        self.trace = path.parent / "control/seed_000001.json"
        game = FreeCellGame(seed=1)
        result = solve(game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(result.solved)
        steps = len(result.moves) + 2
        policy = {**settings, "played_steps": steps, "backtracks": 2, "checkpoint_sha256": checkpoints["control"]["sha256"]}
        save_trace(self.trace, 1, 0, 500, result, policy_play=policy)
        size, digest = file_fingerprint(self.trace)
        self.data = {
            "version": 1, "deals": [1], "settings": settings, "checkpoints": checkpoints,
            "summary": {"control": {"wins": 1}, "candidate": {"wins": 0}},
            "paired_win_statistics": {"distinct_deals": 1},
            "rows": [{"deal_seed": 1, "control": {
                "won": True, "won_trace": "control/seed_000001.json", "steps": steps, "backtracks": 2,
                "won_trace_fingerprint": {"bytes": size, "sha256": digest},
            }, "candidate": {"won": False, "won_trace": None}}],
        }
        self.report = path
        self.report.write_text(json.dumps(self.data), encoding="utf-8")

    def test_verifies_trace_and_reports_missing_or_altered_artifacts(self):
        self.assertEqual(
            {"verified": True, "files": 3, "win_traces": 1, "verified_files": 3, "issues": []},
            verify_comparison(self.report),
        )
        self.control.write_bytes(b"changed")
        self.trace.unlink()
        report = verify_comparison(self.report)

        self.assertFalse(report["verified"])
        self.assertEqual(1, report["verified_files"])
        self.assertEqual(["content_mismatch", "missing"], [item["reason"] for item in report["issues"]])

    def test_trace_metadata_is_checked_even_when_all_digests_match(self):
        self.data["rows"][0]["control"]["backtracks"] += 1
        self.report.write_text(json.dumps(self.data), encoding="utf-8")

        report = verify_comparison(self.report)

        self.assertFalse(report["verified"])
        self.assertEqual(2, report["verified_files"])
        self.assertEqual("trace_metadata_mismatch", report["issues"][0]["reason"])

    def test_reproduction_checks_moves_and_counts_with_the_archived_checkpoint(self):
        moves = moves_from_trace(load_trace(self.trace))
        wrong_steps = self.data["rows"][0]["control"]["steps"] + 1
        result = SimpleNamespace(won=True, steps=wrong_steps)
        with patch("replay.reproduce_policy", return_value=(result, moves)) as replay:
            report = verify_comparison(self.report, reproduce_wins=True)

        self.assertTrue(report["verified"])
        self.assertEqual(0, report["reproduction"]["matched"])
        check, = report["reproduction"]["results"]
        self.assertTrue(check["same_path"])
        self.assertFalse(check["same_counts"])
        self.assertEqual(self.control.resolve(), replay.call_args.args[1].resolve())

    def test_sweep_keeps_verified_budgets_when_another_report_is_missing(self):
        metadata = {field: self.data[field] for field in ("summary", "paired_win_statistics")}
        index = self.report.parent / "sweep.json"
        index.write_text(json.dumps({"version": 1, "budgets": [
            {**metadata, "max_backtracks": 32, "comparison": self.report.name},
            {**metadata, "max_backtracks": 64, "comparison": "missing.json"},
        ]}), encoding="utf-8")

        result = verify_sweep(index)

        self.assertFalse(result["verified"])
        self.assertEqual(1, result["verified_budgets"])
        self.assertEqual(3, result["budgets"][0]["result"]["verified_files"])
        self.assertIn("missing.json", result["budgets"][1]["error"])
