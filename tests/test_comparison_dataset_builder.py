import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import comparison_dataset_builder


def sample(action_index=1, legal_count=3, step_index=12):
    legal_moves = [
        {"move_type": "COL_TO_FREE", "from_idx": 0, "to_idx": 0, "count": 1},
        {"move_type": "COL_TO_HOME", "from_idx": 0, "to_idx": None, "count": 1},
        {"move_type": "COL_TO_COL", "from_idx": 0, "to_idx": 1, "count": 1},
    ][:legal_count]
    return {
        "version": 1,
        "source_trace": "seed_000001.json",
        "seed": 1,
        "step_index": step_index,
        "remaining_moves": 42,
        "state": {
            "columns": [[{"suit": "SPADES", "value": 1}], [], [], [], [], [], [], []],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        },
        "legal_moves": legal_moves,
        "action": legal_moves[action_index],
        "action_index": action_index,
        "progress": {
            "home_cards": 12,
            "home_cards_after": 13,
            "home_delta": 1,
            "remaining_moves": 42,
            "remaining_moves_after": 41,
            "won_after": False,
        },
    }


class ComparisonDatasetBuilderTests(unittest.TestCase):
    def test_single_sample_with_multiple_legal_moves_generates_pair(self):
        pairs, summary = comparison_dataset_builder.build_comparison_samples([sample()], seed=123)

        self.assertEqual({"samples_read": 1, "pairs_written": 1, "skipped_no_negative": 0}, summary)
        self.assertEqual(1, len(pairs))
        pair = pairs[0]
        self.assertEqual(1, pair["seed"])
        self.assertEqual(12, pair["step_index"])
        self.assertEqual("seed_000001.json:12", pair["source_sample"])
        self.assertEqual("trace_action_vs_non_trace", pair["reason"])
        self.assertEqual("random", pair["negative_strategy"])
        self.assertEqual(0, pair["rejected_rank"])
        self.assertEqual(sample()["action"], pair["preferred_action"])

    def test_rejected_action_index_differs_from_preferred_index(self):
        pairs, _ = comparison_dataset_builder.build_comparison_samples([sample()], seed=123)
        pair = pairs[0]

        self.assertNotEqual(pair["preferred_action_index"], pair["rejected_action_index"])
        self.assertNotEqual(pair["preferred_action"], pair["rejected_action"])

    def test_pairs_reference_distinct_trace_ids_for_same_filename_and_step(self):
        samples = [
            {**sample(), "trace_provenance": {"id": "a" * 64, "max_nodes": 5000}},
            {**sample(), "trace_provenance": {"id": "b" * 64, "max_nodes": 10000}},
        ]
        pairs, _ = comparison_dataset_builder.build_comparison_samples(samples)

        self.assertEqual(["a" * 64 + ":12", "b" * 64 + ":12"], [pair["source_sample"] for pair in pairs])
        for row, pair in zip(samples, pairs):
            self.assertEqual(row["trace_provenance"], pair["trace_provenance"])
            self.assertEqual(row["source_trace"], pair["source_trace"])
            self.assertEqual(row["action"], pair["preferred_action"])

    def test_sample_with_one_legal_move_is_skipped(self):
        pairs, summary = comparison_dataset_builder.build_comparison_samples([sample(action_index=0, legal_count=1)])

        self.assertEqual([], pairs)
        self.assertEqual({"samples_read": 1, "pairs_written": 0, "skipped_no_negative": 1}, summary)

    def test_known_winning_actions_are_only_excluded_for_same_deal_and_board(self):
        rows = [sample(action_index=1), sample(action_index=0), {**sample(), "seed": 2}]

        pairs, summary = comparison_dataset_builder.build_comparison_samples(
            rows, negatives_per_sample=2, exclude_known_winning_actions=True,
        )

        self.assertEqual([2, 2], [pair["rejected_action_index"] for pair in pairs if pair["seed"] == 1])
        self.assertEqual({0, 2}, {pair["rejected_action_index"] for pair in pairs if pair["seed"] == 2})
        self.assertEqual(2, summary["known_winning_candidates_excluded"])

    def test_sample_with_only_known_winning_actions_is_skipped(self):
        rows = [sample(action_index=index, legal_count=2) for index in (0, 1)]

        pairs, summary = comparison_dataset_builder.build_comparison_samples(
            rows, exclude_known_winning_actions=True,
        )

        self.assertEqual([], pairs)
        self.assertEqual(2, summary["skipped_no_negative"])

        annotated = {**rows[0], "winning_alternatives": [
            {"action_index": 1, "step_index": 0, "trace_provenance": {"id": "alternate"}},
        ]}
        pairs, summary = comparison_dataset_builder.build_comparison_samples(
            [annotated], exclude_known_winning_actions=True,
        )
        self.assertEqual([], pairs)
        self.assertEqual(1, summary["skipped_no_negative"])

    def test_seed_makes_output_stable(self):
        samples = [sample(step_index=0), sample(step_index=1), sample(step_index=2)]

        first, _ = comparison_dataset_builder.build_comparison_samples(samples, negatives_per_sample=1, seed=99)
        second, _ = comparison_dataset_builder.build_comparison_samples(samples, negatives_per_sample=1, seed=99)

        self.assertEqual(first, second)

    def test_default_random_matches_explicit_random_strategy(self):
        default_pairs, default_summary = comparison_dataset_builder.build_comparison_samples([sample()], seed=99)
        random_pairs, random_summary = comparison_dataset_builder.build_comparison_samples(
            [sample()],
            seed=99,
            negative_strategy="random",
        )

        self.assertEqual(default_pairs, random_pairs)
        self.assertEqual(default_summary, random_summary)
        self.assertEqual("random", default_pairs[0]["negative_strategy"])

    def test_negatives_per_sample_is_capped_by_available_negatives(self):
        pairs, summary = comparison_dataset_builder.build_comparison_samples(
            [sample()],
            negatives_per_sample=5,
            seed=123,
        )

        self.assertEqual(2, len(pairs))
        self.assertEqual(2, summary["pairs_written"])
        self.assertEqual({0, 2}, {pair["rejected_action_index"] for pair in pairs})
        self.assertEqual([0, 1], [pair["rejected_rank"] for pair in pairs])

    def test_heuristic_bad_prefers_ordinary_col_to_free(self):
        test_sample = sample(action_index=1)
        test_sample["state"]["columns"][0] = [
            {"suit": "CLUBS", "value": 10},
            {"suit": "SPADES", "value": 9},
        ]

        pairs, _ = comparison_dataset_builder.build_comparison_samples(
            [test_sample],
            seed=123,
            negative_strategy="heuristic_bad",
        )

        self.assertEqual("COL_TO_FREE", pairs[0]["rejected_action"]["move_type"])
        self.assertEqual("heuristic_bad", pairs[0]["negative_strategy"])
        self.assertEqual(0, pairs[0]["rejected_rank"])

    def test_heuristic_bad_avoids_home_negative_when_other_candidates_exist(self):
        test_sample = sample(action_index=2)
        test_sample["state"]["columns"][0] = [
            {"suit": "CLUBS", "value": 10},
            {"suit": "SPADES", "value": 9},
        ]

        pairs, _ = comparison_dataset_builder.build_comparison_samples(
            [test_sample],
            seed=123,
            negative_strategy="heuristic_bad",
        )

        self.assertNotIn("HOME", pairs[0]["rejected_action"]["move_type"])

    def test_output_jsonl_is_parseable_and_fields_are_stable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "pairs.jsonl"
            pairs, _ = comparison_dataset_builder.build_comparison_samples([sample()], seed=123)
            comparison_dataset_builder.write_jsonl(output, pairs)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(1, len(rows))
        self.assertEqual(
            {
                "version",
                "source_sample",
                "seed",
                "step_index",
                "state",
                "preferred_action",
                "rejected_action",
                "preferred_action_index",
                "rejected_action_index",
                "negative_strategy",
                "rejected_rank",
                "reason",
                "progress",
            },
            set(rows[0]),
        )

    def test_progress_field_is_preserved(self):
        pairs, _ = comparison_dataset_builder.build_comparison_samples([sample()], seed=123)

        self.assertEqual(sample()["progress"], pairs[0]["progress"])

    def test_cli_missing_dataset_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            stderr = io.StringIO()
            output = Path(tmpdir) / "pairs.jsonl"

            with redirect_stderr(stderr):
                exit_code = comparison_dataset_builder.main(
                    ["--dataset", str(Path(tmpdir) / "missing.jsonl"), "--output", str(output)]
                )

        self.assertEqual(1, exit_code)
        self.assertIn("dataset does not exist", stderr.getvalue())

    def test_cli_rejects_invalid_negative_strategy(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            comparison_dataset_builder.parse_args(
                [
                    "--dataset",
                    "dataset.jsonl",
                    "--output",
                    "pairs.jsonl",
                    "--negative-strategy",
                    "unknown",
                ]
            )

    def test_cli_writes_summary_and_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "dataset.jsonl"
            output = Path(tmpdir) / "pairs.jsonl"
            dataset.write_text(json.dumps(sample()) + "\n", encoding="utf-8")
            stdout = io.StringIO()

            with redirect_stdout(stdout):
                exit_code = comparison_dataset_builder.main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--negatives-per-sample",
                        "2",
                        "--seed",
                        "123",
                        "--negative-strategy",
                        "heuristic_bad",
                    ]
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(0, exit_code)
        self.assertEqual(2, len(rows))
        self.assertEqual("heuristic_bad", rows[0]["negative_strategy"])
        self.assertIn("samples_read: 1", stdout.getvalue())
        self.assertIn("pairs_written: 2", stdout.getvalue())

    def test_bad_last_line_preserves_existing_comparisons(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset = root / "dataset.jsonl"
            output = root / "pairs.jsonl"
            dataset.write_text(json.dumps(sample()) + "\n{\n", encoding="utf-8")
            output.write_bytes(b"existing comparisons\n")

            with self.assertRaisesRegex(ValueError, "line 2"):
                comparison_dataset_builder.build_comparison_dataset(dataset, output)

            self.assertEqual(b"existing comparisons\n", output.read_bytes())
            self.assertEqual({dataset, output}, set(root.iterdir()))

    def test_winning_action_filter_requires_the_same_input_for_both_passes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset = root / "dataset.jsonl"
            output = root / "pairs.jsonl"
            source = json.dumps(sample()) + "\n"
            dataset.write_text(source, encoding="utf-8")
            output.write_bytes(b"existing comparisons\n")
            index_actions = comparison_dataset_builder.observed_actions_by_state

            def change_source_after_indexing(samples):
                actions = index_actions(samples)
                dataset.write_text(source.replace('"step_index": 12', '"step_index": 13'), encoding="utf-8")
                return actions

            with patch.object(comparison_dataset_builder, "observed_actions_by_state", change_source_after_indexing):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    comparison_dataset_builder.build_comparison_dataset(dataset, output, exclude_known_winning_actions=True)

            self.assertEqual(b"existing comparisons\n", output.read_bytes())
            self.assertEqual({dataset, output}, set(root.iterdir()))


if __name__ == "__main__":
    unittest.main()
