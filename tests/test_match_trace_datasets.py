import json
import tempfile
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path

from comparison_dataset_builder import load_samples
from dataset_builder import write_jsonl
from game_model import Move, MoveType
from match_trace_datasets import prepare
from trace_io import move_to_dict


def sample(seed, trace_id, action_index):
    moves = [
        move_to_dict(Move(MoveType.COL_TO_HOME, 0)),
        move_to_dict(Move(MoveType.COL_TO_FREE, 0, 0)),
        move_to_dict(Move(MoveType.COL_TO_FREE, 0, 1)),
    ]
    return {
        "version": 1, "seed": seed, "step_index": 0,
        "source_trace": "seed.json", "trace_provenance": {"id": trace_id},
        "state": {
            "columns": [[{"suit": "SPADES", "value": 1}], [], [], [], [], [], [], []],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        },
        "action": moves[action_index], "action_index": action_index, "legal_moves": moves,
    }


class MatchTraceDatasetsTests(unittest.TestCase):
    def test_matches_rows_and_uses_only_shared_comparison_sources(self):
        primary = sample(1, "primary", 0)
        secondary = sample(1, "alternative", 1)
        additional_seed = sample(2, "additional", 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            output = root / "prepared"
            write_jsonl(first, [primary])
            write_jsonl(second, [secondary, additional_seed])
            summary = prepare(first, second, output)
            control = load_samples(output / "matched_repeats.jsonl")
            combined = load_samples(output / "combined.jsonl")
            pairs = load_samples(output / "common_comparison.jsonl")

        self.assertEqual([primary, primary, additional_seed], control)
        self.assertEqual([primary, secondary, additional_seed], combined)
        self.assertEqual(Counter(row["seed"] for row in combined), Counter(row["seed"] for row in control))
        self.assertEqual({"primary", "additional"}, {pair["trace_provenance"]["id"] for pair in pairs})
        primary_pair = next(pair for pair in pairs if pair["seed"] == 1)
        self.assertEqual(2, primary_pair["rejected_action_index"])
        self.assertEqual(2, summary["common_comparison_rows"])

    def test_total_row_matching_keeps_new_deals_out_of_the_control_and_common_pairs(self):
        primary = sample(1, "primary", 0)
        new_first = sample(7, "new-first", 0)
        new_second = sample(49, "new-second", 1)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first, second = root / "first.jsonl", root / "second.jsonl"
            output = root / "coverage"
            write_jsonl(first, [primary])
            write_jsonl(second, [new_first, new_second])
            summary = prepare(first, second, output, match_total_rows=True)

            self.assertEqual([primary] * 3, load_samples(output / "matched_repeats.jsonl"))
            self.assertEqual([primary, new_first, new_second], load_samples(output / "combined.jsonl"))
            self.assertEqual({1}, {pair["seed"] for pair in load_samples(output / "common_comparison.jsonl")})
            self.assertEqual("total_rows", summary["matching"])
            self.assertEqual({1: 3}, summary["matched_repeats_rows_by_seed"])
            self.assertEqual({1: 1, 7: 1, 49: 1}, summary["rows_by_seed"])
            with self.assertRaisesRegex(ValueError, "requires new deal seeds"):
                prepare(first, first, root / "overlap", match_total_rows=True)

    def test_progress_matching_uses_each_control_at_most_once_and_records_exclusions(self):
        primary = sample(1, "primary", 0)
        matched = sample(7, "matched", 0)
        no_spare_control = sample(8, "no-spare-control", 0)
        different_action = sample(9, "different-action", 1)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first, second, output = root / "first.jsonl", root / "second.jsonl", root / "prepared"
            write_jsonl(first, [primary])
            write_jsonl(second, [matched, no_spare_control, different_action])

            summary = prepare(first, second, output, match_progress_actions=True, selection_seed=76)

            self.assertEqual([primary, primary], load_samples(output / "matched_repeats.jsonl"))
            self.assertEqual([primary, matched], load_samples(output / "combined.jsonl"))
        details = summary["progress_action_matches"]
        self.assertEqual("progress_actions", summary["matching"])
        self.assertEqual(76, details["selection_seed"])
        self.assertEqual((0, "COL_TO_HOME", 1), details["pairs"][0]["group"])
        self.assertEqual([8, 9], [row["seed"] for row in details["excluded"]])

    def test_shared_comparison_is_preserved_and_cannot_include_candidate_only_deals(self):
        primary = sample(1, "primary", 0)
        candidate = sample(7, "candidate", 0)
        actions = primary["legal_moves"]
        pair = {"seed": 1, "state": primary["state"], "preferred_action": actions[0], "rejected_action": actions[1]}
        payload = b"  " + json.dumps(pair).encode("utf-8") + b"\r\n\r\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first, second, comparison = (root / name for name in ("first.jsonl", "second.jsonl", "shared.jsonl"))
            write_jsonl(first, [primary])
            write_jsonl(second, [candidate])
            comparison.write_bytes(payload)

            result = prepare(first, second, root / "out", match_total_rows=True, common_comparison_input=comparison)

            self.assertEqual(payload, (root / "out" / "common_comparison.jsonl").read_bytes())
            self.assertEqual(sha256(payload).hexdigest(), result["comparison_source"]["sha256"])
            self.assertEqual(1, result["common_comparison_rows"])
            for changed, message in (
                ({**pair, "seed": 7}, "candidate-only deal 7"),
                ({**pair, "preferred_action": actions[1], "rejected_action": actions[0]}, "known winning action"),
            ):
                with self.subTest(message=message):
                    comparison.write_text(json.dumps(changed) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        prepare(first, second, root / "invalid", match_total_rows=True, common_comparison_input=comparison)
                    self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
