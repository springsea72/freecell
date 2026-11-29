import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import summarize_policy_comparisons as summaries


def write_report(path, pair, games, budget=32):
    data = {
        "version": 1,
        "settings": {"scoring": "combined", "max_backtracks": budget},
        "checkpoints": {"control": {"sha256": pair[0] * 64}, "candidate": {"sha256": pair[1] * 64}},
        "deals": list(games),
        "rows": [
            {"deal_seed": seed, "control": {"won": control}, "candidate": {"won": candidate}}
            for seed, (control, candidate) in games.items()
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")


class SummarizePolicyComparisonsTests(unittest.TestCase):
    def test_groups_repeated_deals_and_keeps_budgets_separate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            first, second, larger = (Path(tmpdir) / name for name in ("first.json", "second.json", "larger.json"))
            write_report(first, ("a", "b"), {41: (False, True), 42: (True, False), 43: (False, False)})
            write_report(second, ("c", "d"), {41: (True, False), 42: (False, False), 44: (True, True)})
            write_report(larger, ("a", "b"), {41: (False, True)}, budget=64)
            content = first.read_bytes() + b"\r\n"
            first.write_bytes(content)

            fixed, higher_budget = summaries.summarize_policy_comparisons([first, second, larger])["groups"]

        source = fixed["sources"][0]
        self.assertEqual(str(first), source["path"])
        self.assertEqual(len(content), source["report_size_bytes"])
        self.assertEqual(sha256(content).hexdigest(), source["report_sha256"])
        self.assertEqual(
            {"distinct_deals": 4, "distinct_checkpoint_pairs": 2, "paired_observations": 6,
             "control_wins": 3, "candidate_wins": 2, "control_win_rate": 0.5, "candidate_win_rate": 2 / 6,
             "deals_with_more_candidate_wins": 0, "deals_with_more_control_wins": 1, "deals_with_equal_wins": 3,
             "deals_with_both_exclusive_win_directions": 1, "mean_deal_win_rate_difference": -0.125},
            fixed["summary"],
        )
        self.assertEqual({"neither": 0, "both": 0, "control_only": 1, "candidate_only": 1}, fixed["deals"][0]["paired_wins"])
        self.assertEqual(2, fixed["deals"][0]["checkpoint_pairs"])
        self.assertEqual(1, higher_budget["summary"]["distinct_deals"])
        self.assertEqual(64, higher_budget["settings"]["max_backtracks"])

    def test_repeated_checkpoint_on_same_deal_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            output = source.parent / "output.json"
            write_report(source, ("a", "b"), {41: (False, True)})
            output.write_bytes(b"previous")
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                code = summaries.main([
                    "--comparison", str(source), "--comparison", str(source), "--output", str(output),
                ])

            self.assertEqual(1, code)
            self.assertIn("checkpoint pair already counted for deal seed 41", stderr.getvalue())
            self.assertEqual(b"previous", output.read_bytes())

    def test_archive_verification_failure_preserves_existing_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            output = source.parent / "output.json"
            write_report(source, ("a", "b"), {41: (False, True)})
            output.write_bytes(b"previous summary")
            stderr = io.StringIO()

            with redirect_stderr(stderr):
                code = summaries.main(["--comparison", str(source), "--verify-archives", "--output", str(output)])

            self.assertEqual(1, code)
            self.assertIn("missing portable checkpoint reference", stderr.getvalue())
            self.assertEqual(b"previous summary", output.read_bytes())
            self.assertEqual(1, summaries.summarize_policy_comparisons([source])["groups"][0]["summary"]["candidate_wins"])

    def test_output_cannot_replace_a_report_checkpoint_or_winning_trace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "archive" / "comparison.json"
            source.parent.mkdir()
            checkpoint = root / "control.pt"
            legacy_checkpoint = root / "candidate.pt"
            trace = source.parent / "win.json"
            for path in (checkpoint, legacy_checkpoint, trace):
                path.write_bytes(path.name.encode())

            write_report(source, ("a", "b"), {41: (True, False)})
            report = json.loads(source.read_bytes())
            report["checkpoints"]["control"]["reference"] = "../control.pt"
            report["checkpoints"]["candidate"]["path"] = str(legacy_checkpoint)
            report["rows"][0]["control"]["won_trace"] = "win.json"
            source.write_text(json.dumps(report), encoding="utf-8")

            for target in (source, checkpoint, legacy_checkpoint, trace):
                before = target.read_bytes()
                for hard_link in (False, True):
                    with self.subTest(target=target, hard_link=hard_link):
                        alias = target.parent / ".." / target.parent.name / target.name
                        if hard_link:
                            alias = target.with_suffix(".alias")
                            try:
                                alias.hardlink_to(target)
                            except OSError as exc:
                                self.skipTest(f"hard links unavailable: {exc}")
                        with redirect_stderr(io.StringIO()) as stderr, patch(
                            "summarize_policy_comparisons.verify_comparison_data",
                        ) as verify:
                            code = summaries.main(["--comparison", str(source), "--verify-archives", "--output", str(alias)])
                        self.assertEqual(1, code)
                        self.assertIn("output must be distinct", stderr.getvalue())
                        self.assertTrue(alias.samefile(target))
                        self.assertEqual(before, alias.read_bytes())
                        verify.assert_not_called()

    def test_same_size_report_change_preserves_existing_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            output = source.parent / "output.json"
            write_report(source, ("a", "b"), {41: (False, True)})
            content = source.read_bytes()
            output.write_bytes(b"previous summary")
            summarize = summaries._summarize_group

            def change_source(group):
                source.write_bytes(content.replace(b"41", b"42"))
                return summarize(group)

            with patch.object(summaries, "_summarize_group", side_effect=change_source), redirect_stderr(io.StringIO()) as stderr:
                code = summaries.main(["--comparison", str(source), "--output", str(output)])

            self.assertEqual(1, code)
            self.assertIn("source comparison report changed", stderr.getvalue())
            self.assertEqual(len(content), source.stat().st_size)
            self.assertEqual(b"previous summary", output.read_bytes())

    def test_verify_summary_rebuilds_groups_and_identifies_report_or_summary_changes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source, larger = (root / name for name in ("source.json", "larger.json"))
            output = root / "summary.json"
            write_report(source, ("a", "b"), {41: (False, True)})
            write_report(larger, ("a", "b"), {41: (False, False)}, budget=64)
            result = summaries.summarize_policy_comparisons([source, larger])
            for group in result["groups"]:
                group["sources"][0]["path"] = Path(group["sources"][0]["path"]).name

            output.write_text(json.dumps(result), encoding="utf-8")
            args = ["--verify-summary", str(output), "--source-root", str(root)]
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(0, summaries.main(args))
            self.assertEqual({"verified": True, "groups": 2, "sources": 2, "issues": []}, json.loads(stdout.getvalue()))

            result["groups"][0]["summary"]["candidate_wins"] = True
            result["groups"][1]["deals"][0]["paired_wins"]["neither"] = 0
            output.write_text(json.dumps(result), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(1, summaries.main(args))
            self.assertEqual([{"group": 1, "reason": "summary_mismatch"}, {"group": 2, "reason": "deals_mismatch"}],
                             json.loads(stdout.getvalue())["issues"])

            source.write_bytes(source.read_bytes().replace(b"41", b"42"))
            checked = summaries.verify_policy_summary(output, source_root=root)
            self.assertEqual([{"path": "source.json", "reason": "source_fingerprint_mismatch"}], checked["issues"])
