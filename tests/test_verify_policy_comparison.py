import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from artifact_integrity import file_fingerprint
from game_model import FreeCellGame
from learned_policy_eval import BacktrackExtension, PlayResult
from solver import solve
from trace_io import load_trace, moves_from_trace, save_trace
from verify_policy_comparison import main, verify_comparison, verify_sweep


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

    def test_normal_comparison_rejects_a_trace_with_recorded_intervention(self):
        trace = load_trace(self.trace)
        trace["policy_play"]["intervention"] = {"step": 1, "move": trace["moves"][0]}
        self.trace.write_text(json.dumps(trace), encoding="utf-8")
        size, digest = file_fingerprint(self.trace)
        self.data["rows"][0]["control"]["won_trace_fingerprint"] = {"bytes": size, "sha256": digest}
        self.report.write_text(json.dumps(self.data), encoding="utf-8")

        result = verify_comparison(self.report)

        self.assertFalse(result["verified"])
        issue, = result["issues"]
        self.assertEqual("trace_metadata_mismatch", issue["reason"])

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

        receipt = self.report.parent / "receipt.json"
        with patch("replay.reproduce_policy", return_value=(result, moves)), redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(1, main(["--report", str(self.report), "--reproduce-wins", "--output", str(receipt)]))
        recorded = json.loads(receipt.read_bytes())
        size, digest = file_fingerprint(self.report)
        self.assertEqual(report, json.loads(stdout.getvalue()))
        self.assertEqual(report, {key: recorded[key] for key in report})
        self.assertEqual({"kind": "report", "path": "comparison.json", "size_bytes": size, "sha256": digest}, recorded["source"])
        self.assertEqual("reproduce_wins", recorded["mode"])
        self.assertEqual("cpu", recorded["device"])
        self.assertFalse(recorded["matched"])

    def test_full_reproduction_checks_losses_and_exact_winning_actions(self):
        trace = load_trace(self.trace)
        moves = moves_from_trace(trace)
        won = PlayResult(1, "learned", True, len(moves) + 2, "won", 52, 100)
        lost = PlayResult(1, "learned", False, 4, "loop_detected", 1, 5)
        extension = {"initial_max_backtracks": 16, "min_home_cards": 8}
        self.data["settings"]["backtrack_extension"] = extension
        trace["policy_play"]["backtrack_extension"] = extension
        self.trace.write_text(json.dumps(trace), encoding="utf-8")
        size, digest = file_fingerprint(self.trace)
        row = self.data["rows"][0]
        row["control"].update(asdict(won), won_trace_fingerprint={"bytes": size, "sha256": digest})
        row["candidate"].update(asdict(lost), backtracks=0)
        self.report.write_text(json.dumps(self.data), encoding="utf-8")

        receipt = self.report.parent / "receipt.json"
        wrong_loss = PlayResult(1, "learned", False, 4, "no_legal_moves", 1, 5)
        with patch("verify_policy_comparison.load_checkpoint", return_value=(object(), "unused")) as load, patch(
            "verify_policy_comparison._play_game_with_moves",
            side_effect=[(won, list(reversed(moves))), (wrong_loss, moves[:4])],
        ) as play, redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as progress:
            self.assertEqual(1, main(["--report", str(self.report), "--reproduce-all-games", "--output", str(receipt), "--progress"]))
        self.assertEqual([
            "checking checkpoints and traces", "checked 1/1 seed 1", "loading control checkpoint",
            "replayed control 1/1 seed 1", "loading candidate checkpoint", "replayed candidate 1/1 seed 1",
        ], progress.getvalue().splitlines())

        self.assertEqual(2, load.call_count)
        for call, arm in zip(load.call_args_list, ("control", "candidate"), strict=True):
            self.assertEqual(self.data["checkpoints"][arm]["sha256"], call.kwargs["expected_sha256"])
        for call in play.call_args_list:
            self.assertEqual({"max_steps": 500, "max_backtracks": 16, "scoring": "combined",
                              "collapse_symmetries": False, "backtrack_extension": BacktrackExtension(32, 8)}, call.kwargs)
        result = json.loads(stdout.getvalue())
        self.assertTrue(result["verified"])
        reproduced = result["game_reproduction"]
        self.assertEqual((2, 0), (reproduced["games"], reproduced["matched"]))
        path_issue, loss_issue = reproduced["issues"]
        self.assertEqual(("control", 1, "path_mismatch"), (path_issue["arm"], path_issue["deal_seed"], path_issue["reason"]))
        self.assertEqual(("candidate", 1, "result_mismatch"), (loss_issue["arm"], loss_issue["deal_seed"], loss_issue["reason"]))
        self.assertEqual({"reason": {"expected": "loop_detected", "actual": "no_legal_moves"}}, loss_issue["differences"])
        recorded = json.loads(receipt.read_bytes())
        self.assertEqual("reproduce_all_games", recorded["mode"])
        self.assertFalse(recorded["matched"])
        self.assertEqual(reproduced, recorded["game_reproduction"])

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

        receipt = self.report.parent / "receipt.json"
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as progress:
            self.assertEqual(1, main(["--sweep", str(index), "--output", str(receipt), "--progress"]))
        self.assertEqual([
            "budget 32 (1/2) checking report", "budget 32 (1/2) checking checkpoints and traces",
            "budget 32 (1/2) checked 1/1 seed 1", "budget 64 (2/2) checking report",
        ], progress.getvalue().splitlines())
        recorded = json.loads(receipt.read_bytes())
        size, digest = file_fingerprint(index)
        report_size, report_digest = file_fingerprint(self.report)
        self.assertEqual(result, json.loads(stdout.getvalue()))
        self.assertEqual(result, {key: recorded[key] for key in result})
        self.assertEqual({"kind": "sweep", "path": "sweep.json", "size_bytes": size, "sha256": digest}, recorded["source"])
        self.assertEqual([{"path": "comparison.json", "size_bytes": report_size, "sha256": report_digest}], recorded["reports"])
        self.assertEqual("replay", recorded["mode"])
        self.assertIsNone(recorded["device"])

    def test_output_cannot_replace_inputs_even_if_sweep_checks_fail(self):
        index = self.report.parent / "sweep.json"
        missing = self.report.parent / "missing.json"
        index.write_text(json.dumps({"version": 1, "budgets": [
            {"max_backtracks": 32, "comparison": self.report.name, "summary": {}},
            {"max_backtracks": 64, "comparison": missing.name},
        ]}), encoding="utf-8")
        for target in (index, self.report, self.control, self.trace, missing):
            before = target.read_bytes() if target.exists() else None
            for hard_link in ((False, True) if before is not None else (False,)):
                with self.subTest(target=target, hard_link=hard_link):
                    output = target
                    if hard_link:
                        output = target.with_suffix(".alias")
                        try:
                            output.hardlink_to(target)
                        except OSError as exc:
                            self.skipTest(f"hard links unavailable: {exc}")
                    with redirect_stderr(io.StringIO()) as stderr, redirect_stdout(io.StringIO()) as stdout:
                        self.assertEqual(1, main(["--sweep", str(index), "--output", str(output)]))
                    self.assertIn("output must differ", stderr.getvalue())
                    self.assertEqual("", stdout.getvalue())
                    self.assertEqual(before, target.read_bytes() if target.exists() else None)
                    if hard_link:
                        self.assertTrue(output.samefile(target))

    def test_changed_report_does_not_replace_existing_record(self):
        receipt = self.report.parent / "receipt.json"
        receipt.write_bytes(b"old receipt")

        def change_report(*_args, **_kwargs):
            self.report.write_bytes(self.report.read_bytes() + b" ")
            return {"verified": True}

        with patch("verify_policy_comparison.verify_comparison_data", side_effect=change_report), redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(1, main(["--report", str(self.report), "--output", str(receipt)]))
        self.assertIn("source report changed", stderr.getvalue())
        self.assertEqual(b"old receipt", receipt.read_bytes())
