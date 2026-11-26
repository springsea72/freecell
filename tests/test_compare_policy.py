import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_policy
from learned_policy_eval import BacktrackExtension, PlayResult


class ComparePolicyTests(unittest.TestCase):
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
            return trace_dir / f"seed_{result.seed:06d}.json"

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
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
            self.assertEqual(result, json.loads((output / "comparison.json").read_text(encoding="utf-8")))

        options = dict(max_steps=10, max_backtracks=4, collapse_symmetries=True, scoring="model", backtrack_extension=extension)
        order = [(21, "control"), (21, "candidate"), (22, "candidate"), (22, "control")]
        self.assertEqual([(item, options) for item in order], calls)
        self.assertEqual({"control_only": 1, "candidate_only": 1, "both": 0, "neither": 0}, result["paired_wins"])
        self.assertEqual(1, result["summary"]["candidate"]["mean_backtracks"])
        self.assertEqual(6, result["settings"]["max_backtracks"])
        self.assertEqual(dict(initial_max_backtracks=4, min_home_cards=8), result["settings"]["backtrack_extension"])
        self.assertEqual("candidate/seed_000022.json", result["rows"][1]["candidate"]["won_trace"])
        self.assertIsNone(result["rows"][1]["control"]["won_trace"])
        self.assertEqual(sha256(b"control").hexdigest(), result["checkpoints"]["control"]["sha256"])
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


if __name__ == "__main__":
    unittest.main()
