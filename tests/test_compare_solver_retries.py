import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import compare_solver_retries
from artifact_integrity import file_fingerprint
from game_model import FreeCellGame
from learned_policy_eval import PlayResult
from replay import reproduce_search
from trace_io import load_trace, moves_from_trace, verify_trace
from verify_solver_retries import main as verify_retry_main, verify_retry_report


class CompareSolverRetriesTests(unittest.TestCase):
    def test_summary_counts_solver_expansions_across_stages(self):
        def stage(generated, expanded, solved=False):
            return {"generated_nodes": generated, "expanded_nodes": expanded, "solved": solved, "elapsed_seconds": 0.1}

        row = {
            "seed": 1, "single": stage(6, 4), "first": stage(3, 2), "priority_retry": stage(4, 3, solved=True),
            "policy": {"won": False, "elapsed_seconds": 0.2}, "rewind_retry": stage(3, 2, solved=True),
        }
        summary = compare_solver_retries._summarize([row], include_model=True)

        self.assertEqual({"single": 4, "priority": 5, "model": 4}, {key: value["expanded_nodes"] for key, value in summary.items()})
        self.assertEqual({"single": 6, "priority": 7, "model": 6}, {key: value["generated_nodes"] for key, value in summary.items()})

    def test_retries_share_a_failed_first_search_and_use_the_remaining_budget(self):
        seed = 1
        game = FreeCellGame(seed=seed)
        moves = []
        for _ in range(3):
            move = game.generate_legal_moves()[0]
            self.assertTrue(game.apply_move(move))
            moves.append(move)
        result = PlayResult(seed, "learned", False, 3, "max_steps", 0, 4)
        with patch("compare_solver_retries._search", return_value={"solved": False}) as search:
            row = compare_solver_retries._single_deal(seed, 10000, 3000, 200, lambda _: (result, moves), 2)

        self.assertEqual([10000, 3000, 7000, 7000], [call.args[1] for call in search.call_args_list])
        self.assertEqual({"search_priority": "buried-first"}, search.call_args_list[2].kwargs)
        self.assertEqual({"prefix": moves[:1]}, search.call_args_list[3].kwargs)
        self.assertFalse(row["policy"]["won"])

    def test_successful_first_search_skips_both_retries_and_policy(self):
        with patch("compare_solver_retries._search", return_value={"solved": True}) as search:
            row = compare_solver_retries._single_deal(
                2, 10000, 5000, 200, lambda _: self.fail("unexpected policy play"), 4, (6000, 7500),
            )

        self.assertEqual(2, search.call_count)
        self.assertIsNone(row["priority_retry"])
        self.assertIsNone(row["priority_retry_6000"])
        self.assertIsNone(row["priority_retry_7500"])
        self.assertIsNone(row["policy"])
        self.assertIsNone(row["rewind_retry"])

    def test_extra_priority_budgets_share_the_first_search_and_report_each_limit(self):
        def search_result(_game, budget, _depth, **_kwargs):
            return {
                "solved": budget >= 7500, "generated_nodes": budget - 1,
                "expanded_nodes": budget // 1000, "elapsed_seconds": 0.01,
            }

        with TemporaryDirectory() as tmpdir, patch(
            "compare_solver_retries._search", side_effect=search_result,
        ) as search:
            report = compare_solver_retries.compare_retries(
                [1], Path(tmpdir) / "comparison", priority_retry_budgets=(7500, 5000, 6000, 6000),
            )

        self.assertEqual([10000, 5000, 5000, 6000, 7500], [call.args[1] for call in search.call_args_list])
        self.assertEqual([6000, 7500], report["additional_priority_retry_budgets"])
        self.assertEqual(11, report["summary"]["priority_6000"]["expanded_nodes"])
        self.assertEqual([], report["summary"]["priority_6000"]["winning_seeds"])
        self.assertEqual(12, report["summary"]["priority_7500"]["expanded_nodes"])
        self.assertEqual([1], report["summary"]["priority_7500"]["winning_seeds"])

    def test_exported_rewind_trace_keeps_the_played_prefix_and_search_offset(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        moves = list(game.move_available_home_cards())
        self.assertEqual(2, len(moves))
        played = PlayResult(seed, "learned", False, 2, "max_steps", 2, 2)

        with TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "model.pt"
            model.write_bytes(b"test checkpoint")
            output = Path(tmpdir) / "comparison"
            with patch("learned_policy.load_model"), patch(
                "learned_policy_eval._play_game_with_moves", return_value=(played, moves),
            ):
                report = compare_solver_retries.compare_retries(
                    [seed], output, first_nodes=1, total_nodes=5001, model_path=model, rewind_moves=1, save_traces=True,
                )
            stage = report["games"][0]["rewind_retry"]
            reference = stage["trace"]
            path = output / reference["path"]
            self.assertEqual((reference["size_bytes"], reference["sha256"]), file_fingerprint(path))
            trace = load_trace(path)

        self.assertEqual(5000, trace["max_nodes"])
        self.assertEqual(1, trace["search_start_step"])
        self.assertEqual(moves[:1], moves_from_trace(trace)[:1])
        self.assertTrue(verify_trace(trace))
        repeated = reproduce_search(trace)
        self.assertEqual(moves_from_trace(trace), repeated.moves)
        self.assertEqual(stage["expanded_nodes"], repeated.expanded_nodes)

    def test_retry_archive_can_move_and_detects_trace_and_summary_changes(self):
        with TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "original"
            report = compare_solver_retries.compare_retries([56], output, save_traces=True)
            moved = output.rename(Path(tmpdir) / "moved")
            report_path = moved / "comparison.json"
            result = verify_retry_report(report_path, reproduce_search=True)
            self.assertTrue(result["verified"])
            self.assertEqual(2, result["reproduced_traces"])

            trace_path = moved / report["games"][0]["first"]["trace"]["path"]
            saved = trace_path.read_bytes()
            altered = saved.replace(b'"version": 1', b'"version": 2', 1)
            self.assertNotEqual(saved, altered)
            trace_path.write_bytes(altered)
            report["summary"]["priority"]["won"] = 0
            report_path.write_text(json.dumps(report), encoding="utf-8")
            invalid = verify_retry_report(report_path)

        self.assertFalse(invalid["verified"])
        self.assertEqual(1, invalid["verified_traces"])
        self.assertEqual("first", invalid["issues"][0]["stage"])
        self.assertIn("SHA-256 mismatch", invalid["issues"][0]["reason"])
        self.assertEqual({"reason": "summary differs from the game records"}, invalid["issues"][1])

    def test_cli_accepts_fixed_nonconsecutive_seeds_and_rejects_repeated_entries(self):
        with TemporaryDirectory() as tmpdir:
            seeds = Path(tmpdir) / "seeds.txt"
            output = Path(tmpdir) / "output"
            arguments = ["--seed-file", str(seeds), "--output-dir", str(output)]
            seeds.write_text("# chosen deals\n3041\n\n3005 # second\n3012\n", encoding="utf-8-sig")
            with patch("compare_solver_retries.compare_retries", return_value={"summary": {}}) as compare, redirect_stdout(
                io.StringIO(),
            ):
                self.assertEqual(0, compare_solver_retries.main(arguments))
            self.assertEqual(([3041, 3005, 3012], output), compare.call_args.args)

            seeds.write_text("3041\n3041\n", encoding="utf-8")
            with redirect_stderr(io.StringIO()) as error:
                self.assertEqual(1, compare_solver_retries.main(arguments))
            self.assertIn("duplicate seed 3041", error.getvalue())
            self.assertFalse(output.exists())

    def test_comparison_progress_reports_completed_deals_on_standard_error(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "seeds.txt"
            source.write_text("56\n15\n", encoding="utf-8")
            output = root / "report"
            with redirect_stderr(io.StringIO()) as progress, redirect_stdout(io.StringIO()) as summary:
                self.assertEqual(0, compare_solver_retries.main([
                    "--seed-file", str(source), "--first-nodes", "1", "--total-nodes", "2",
                    "--progress", "--output-dir", str(output),
                ]))
            report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))

        self.assertEqual(["searched 1/2 seed 56", "searched 2/2 seed 15"], progress.getvalue().splitlines())
        self.assertNotIn("searched", summary.getvalue())
        self.assertEqual([56, 15], [row["seed"] for row in report["games"]])

    def test_full_reproduction_checks_failed_search_reasons(self):
        with TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "retry"
            report = compare_solver_retries.compare_retries(
                [56], output, first_nodes=1, total_nodes=2, priority_retry_budgets=(5000,), save_traces=True,
            )
            path = output / "comparison.json"
            verified = verify_retry_report(path, reproduce_all_searches=True)
            self.assertTrue(verified["verified"])
            self.assertEqual(4, verified["reproduced_searches"])
            self.assertEqual(3, verified["reproduced_failures"])

            report["games"][0]["first"]["reason"] = "max_depth_exceeded"
            path.write_text(json.dumps(report), encoding="utf-8")
            result = verify_retry_report(path, reproduce_all_searches=True)

        self.assertFalse(result["verified"])
        self.assertEqual(3, result["reproduced_searches"])
        self.assertEqual([{"seed": 56, "stage": "first", "reason": "reproduced search differs in reason"}], result["issues"])

    def test_full_reproduction_supports_legacy_reports_without_traces_or_expansions(self):
        with TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "retry"
            report = compare_solver_retries.compare_retries([56], output)
            for stage in report["games"][0].values():
                if isinstance(stage, dict):
                    stage.pop("expanded_nodes")
            for summary in report["summary"].values():
                summary.pop("expanded_nodes")
            path = output / "comparison.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            verified = verify_retry_report(path, reproduce_all_searches=True)
            self.assertTrue(verified["verified"])
            self.assertEqual(2, verified["reproduced_searches"])
            self.assertEqual(0, verified["winning_traces"])

            report["games"][0]["first"]["moves"][0]["count"] = 9
            path.write_text(json.dumps(report), encoding="utf-8")
            invalid = verify_retry_report(path, reproduce_all_searches=True)

        self.assertFalse(invalid["verified"])
        self.assertEqual([{"seed": 56, "stage": "first", "reason": "reproduced search differs in moves"}], invalid["issues"])

    def test_verification_output_records_source_digest_and_keeps_source_file(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "archive"
            compare_solver_retries.compare_retries([56], output, save_traces=True)
            report = output / "comparison.json"
            original = report.read_bytes()
            receipt_path = root / "verification.json"

            with redirect_stdout(io.StringIO()) as summary, redirect_stderr(io.StringIO()) as error:
                self.assertEqual(1, verify_retry_main(["--report", str(report), "--output", str(report)]))
                self.assertIn("must differ from the source report", error.getvalue())
                self.assertEqual(original, report.read_bytes())
                self.assertEqual(0, verify_retry_main(["--report", str(report), "--output", str(receipt_path), "--progress"]))
                self.assertIn("checked 1/1 seed 56", error.getvalue())
                self.assertTrue(json.loads(summary.getvalue())["verified"])

            evidence = receipt_path.read_bytes()
            receipt = json.loads(evidence)
            fingerprint = receipt["report"]
            self.assertEqual(report, root / fingerprint["path"])
            self.assertEqual(file_fingerprint(report), (fingerprint["size_bytes"], fingerprint["sha256"]))
            self.assertEqual("replay", receipt["mode"])
            self.assertTrue(receipt["verified"])

            invalid = root / "invalid.json"
            invalid.write_text("{}", encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(1, verify_retry_main(["--report", str(invalid), "--output", str(receipt_path)]))
            self.assertEqual(evidence, receipt_path.read_bytes())

    def test_reusing_priority_search_preserves_stage_results_and_trace_bytes(self):
        seeds = [56]
        budgets = (5000, 200, 4200)
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            direct = compare_solver_retries.compare_retries(
                seeds, root / "direct", first_nodes=100, total_nodes=600, priority_retry_budgets=budgets, save_traces=True,
            )
            shared = compare_solver_retries.compare_retries(
                seeds, root / "shared", first_nodes=100, total_nodes=600, priority_retry_budgets=budgets,
                save_traces=True, reuse_priority_search=True,
            )
            for expected, actual in zip(direct["games"], shared["games"], strict=True):
                for name in compare_solver_retries._trace_stage_settings(shared):
                    if expected[name] is None:
                        self.assertIsNone(actual[name])
                        continue
                    old, new = expected[name].copy(), actual[name].copy()
                    old.pop("elapsed_seconds")
                    new.pop("elapsed_seconds")
                    self.assertEqual(old, new, (actual["seed"], name))
                    if "trace" in new:
                        relative = new["trace"]["path"]
                        self.assertEqual((root / "direct" / relative).read_bytes(), (root / "shared" / relative).read_bytes())

        self.assertTrue(shared["priority_retry_reuses_search"])
        early_win = shared["games"][0]
        self.assertTrue(early_win["priority_retry_4200"]["solved"])
        self.assertEqual(early_win["priority_retry_4200"]["elapsed_seconds"],
                         early_win["priority_retry_5000"]["elapsed_seconds"])
