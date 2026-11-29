import json
import tempfile
import unittest
from hashlib import sha256
from os import linesep
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_policy
from learned_policy_eval import BacktrackExtension, PlayResult


class ComparePolicyTests(unittest.TestCase):
    def test_paired_statistics_use_discordant_deals_for_exact_probability(self):
        stats = compare_policy.paired_win_statistics({"control_only": 1, "candidate_only": 7, "both": 2, "neither": 10})
        self.assertEqual(
            {"distinct_deals": 20, "discordant_deals": 8, "candidate_minus_control_wins": 6,
             "candidate_minus_control_win_rate": 0.3, "mcnemar_exact_two_sided_p_value": 0.0703125},
            stats,
        )
        all_ties = compare_policy.paired_win_statistics({"control_only": 0, "candidate_only": 0, "both": 2, "neither": 10})
        self.assertEqual(0, all_ties["discordant_deals"])
        self.assertEqual(1.0, all_ties["mcnemar_exact_two_sided_p_value"])

    def test_pairs_same_deals_and_settings_and_records_winning_traces(self):
        calls = []
        saved_traces = []
        extension = BacktrackExtension(6, 8)

        def load(checkpoint, device):
            return SimpleNamespace(metadata={}, device=device, name=checkpoint.read().decode())

        def play(seed, model, **settings):
            calls.append(((seed, model.name), settings))
            won = (seed, model.name) in {(21, "control"), (22, "candidate")}
            return PlayResult(seed, "learned", won, 4, "won" if won else "loop_detected", 52 if won else 5, 5), [None] * 3

        def save(trace_dir, result, moves, **settings):
            saved_traces.append((trace_dir.name, result.seed, settings))
            trace_dir.mkdir(parents=True, exist_ok=True)
            path = trace_dir / f"seed_{result.seed:06d}.json"
            path.write_bytes(b"trace")
            return path

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "牌局"
            root.mkdir()
            control, candidate = root / "control.pt", root / "candidate.pt"
            control.write_bytes(b"control")
            candidate.write_bytes(b"candidate")
            output = root / "output"
            with patch("learned_policy.load_model", side_effect=load), patch(
                "compare_policy._play_game_with_moves", side_effect=play,
            ), patch("compare_policy._save_won_play_trace", side_effect=save):
                result = compare_policy.compare_policies(
                    [21, 22], control, candidate, output, max_steps=10, max_backtracks=4,
                    collapse_symmetries=True, scoring="model", backtrack_extension=extension,
                )
            report = output / "comparison.json"
            self.assertEqual(result, json.loads(report.read_text(encoding="utf-8")))
            legacy_bytes = (json.dumps(result, indent=2) + "\n").replace("\n", linesep).encode("utf-8")
            self.assertEqual(legacy_bytes, report.read_bytes())

        options = dict(max_steps=10, max_backtracks=4, collapse_symmetries=True, scoring="model", backtrack_extension=extension)
        order = [(21, "control"), (21, "candidate"), (22, "candidate"), (22, "control")]
        self.assertEqual([(item, options) for item in order], calls)
        self.assertEqual({"control_only": 1, "candidate_only": 1, "both": 0, "neither": 0}, result["paired_wins"])
        self.assertEqual(1.0, result["paired_win_statistics"]["mcnemar_exact_two_sided_p_value"])
        self.assertEqual(1, result["summary"]["candidate"]["mean_backtracks"])
        self.assertEqual(6, result["settings"]["max_backtracks"])
        self.assertEqual(dict(initial_max_backtracks=4, min_home_cards=8), result["settings"]["backtrack_extension"])
        self.assertEqual("candidate/seed_000022.json", result["rows"][1]["candidate"]["won_trace"])
        self.assertEqual({"bytes": 5, "sha256": sha256(b"trace").hexdigest()},
                         result["rows"][1]["candidate"]["won_trace_fingerprint"])
        self.assertIsNone(result["rows"][1]["control"]["won_trace"])
        self.assertEqual(sha256(b"control").hexdigest(), result["checkpoints"]["control"]["sha256"])
        self.assertEqual("../control.pt", result["checkpoints"]["control"]["reference"])
        self.assertEqual(list(compare_policy.SPLIT_FIELDS), result["checkpoints"]["candidate"]["missing_split_fields"])
        trace_options = dict(max_steps=10, max_backtracks=4, visited_identity="symmetric", scoring="model", backtrack_extension=extension)
        expected_traces = [
            (arm, seed, {**trace_options, "checkpoint_sha256": sha256(arm.encode()).hexdigest()})
            for arm, seed in (("control", 21), ("candidate", 22))
        ]
        self.assertEqual(expected_traces, saved_traces)

    def test_strict_holdout_rejects_unknown_or_overlapping_split_before_play(self):
        complete = dict.fromkeys(compare_policy.SPLIT_FIELDS, [])
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            output = root / "output"
            for split, message in (
                ({**complete, "validation_seeds": None}, "missing or invalid validation_seeds"),
                ({**complete, "comparison_train_seeds": [321]}, r"comparison_train_seeds overlaps \[321\]"),
            ):
                with self.subTest(split=split), patch(
                    "learned_policy.load_model", return_value=SimpleNamespace(metadata={"data_split": split}, device="cpu"),
                ), patch("compare_policy._play_game_with_moves") as play:
                    with self.assertRaisesRegex(ValueError, message):
                        compare_policy.compare_policies([321], checkpoint, checkpoint, output, require_holdout=True)
                    play.assert_not_called()
                    self.assertFalse(output.exists())

    def test_sweep_loads_each_checkpoint_once_and_preserves_per_budget_reports(self):
        budgets = (0, 4)
        seeds = [21, 22]
        split = dict.fromkeys(compare_policy.SPLIT_FIELDS, [])

        def load(path, device):
            return SimpleNamespace(metadata={"data_split": split}, device=device, name=path.stem), path.stem

        def play(seed, model, *, max_backtracks, **settings):
            won = (seed, model.name, max_backtracks) == (21, "control", 4)
            return PlayResult(seed, "learned", won, 4, "won" if won else "loop_detected", 52 if won else 5, 5), [None] * 3

        def sweep(seed, model, budgets, **settings):
            return {budget: play(seed, model, max_backtracks=budget, **settings) for budget in budgets}

        def save(trace_dir, result, moves, **settings):
            trace_dir.mkdir(parents=True, exist_ok=True)
            path = trace_dir / f"seed_{result.seed:06d}.json"
            path.write_bytes(b"trace")
            return path

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            inputs = (seeds, root / "control.pt", root / "candidate.pt")
            output = root / "sweep"
            with patch("compare_policy.load_checkpoint", side_effect=load) as load_model, patch(
                "compare_policy._play_game_with_moves", side_effect=play,
            ) as single, patch("compare_policy.play_game_backtrack_sweep", side_effect=sweep) as shared, patch(
                "compare_policy._save_won_play_trace", side_effect=save,
            ):
                progress = []

                def record_progress(index, seed):
                    progress.append((index, seed, shared.call_count))

                sweep_index = compare_policy.compare_policy_backtrack_sweep(
                    *inputs, output, budgets, require_holdout=True, on_game_finished=record_progress,
                )
                self.assertEqual([(1, 21, 2), (2, 22, 4)], progress)
                self.assertEqual(2, load_model.call_count)
                self.assertEqual(4, shared.call_count)
                self.assertTrue(all(call.args[2] == budgets for call in shared.call_args_list))
                single.assert_not_called()
                self.assertEqual(sweep_index, json.loads((output / "sweep.json").read_text(encoding="utf-8")))
                for entry in sweep_index["budgets"]:
                    budget = entry["max_backtracks"]
                    standalone = compare_policy.compare_policies(
                        *inputs, root / f"standalone_{budget}", max_backtracks=budget, require_holdout=True,
                    )
                    report = json.loads((output / entry["comparison"]).read_text(encoding="utf-8"))
                    for arm in compare_policy.ARMS:
                        swept = report["checkpoints"][arm].pop("reference")
                        single_run = standalone["checkpoints"][arm].pop("reference")
                        self.assertEqual(root / f"{arm}.pt", ((output / entry["comparison"]).parent / swept).resolve())
                        self.assertEqual(root / f"{arm}.pt", (root / f"standalone_{budget}" / single_run).resolve())
                    self.assertEqual(standalone, report)
                    self.assertEqual(standalone["summary"], entry["summary"])
                    self.assertEqual(standalone["paired_win_statistics"], entry["paired_win_statistics"])

    def test_index_publication_failure_leaves_complete_budget_reports(self):
        model = SimpleNamespace(metadata={}, device="cpu")
        loss = PlayResult(21, "learned", False, 4, "loop_detected", 5, 5)
        budgets = (0, 4)
        original_replace = Path.replace

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "sweep"
            index = output / "sweep.json"

            def replace(source, target):
                if target == index.resolve():
                    self.assertFalse(index.exists())
                    self.assertEqual(2, len(json.loads(source.read_bytes())["budgets"]))
                    raise PermissionError("index could not be published")
                return original_replace(source, target)

            with patch("compare_policy.load_checkpoint", return_value=(model, "checksum")), patch(
                "compare_policy.play_game_backtrack_sweep", return_value={budget: (loss, []) for budget in budgets},
            ), patch.object(Path, "replace", replace):
                with self.assertRaisesRegex(PermissionError, "index could not be published"):
                    compare_policy.compare_policy_backtrack_sweep([21], root / "model.pt", root / "model.pt", output, budgets)

            self.assertFalse(index.exists())
            self.assertEqual([], list(output.rglob("*.partial")))
            for budget in budgets:
                report = json.loads((output / f"backtracks_{budget}" / "comparison.json").read_bytes())
                self.assertEqual(budget, report["settings"]["max_backtracks"])
                self.assertEqual([21], report["deals"])


if __name__ == "__main__":
    unittest.main()
