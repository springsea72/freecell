import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import failure_dataset_builder
import solver
from game_model import Card, FreeCellGame, Move, MoveType, Suit
from trace_io import move_to_dict


def card(suit, value):
    return Card(suit, value)


MOVE_FREE = Move(MoveType.COL_TO_FREE, 0, 0)
MOVE_HOME = Move(MoveType.COL_TO_HOME, 0)


class FakeGameBase:
    def __init__(self, seed=None, steps=0):
        self.seed = seed
        self.steps = steps
        self.columns = [[card(Suit.SPADES, 1)], [], [], [], [], [], [], []]
        self.free_cells = [None, None, None, None]
        self.home_cells = {suit: [] for suit in Suit}

    def state_key(self):
        return (type(self).__name__, self.seed, self.steps)

    def is_won(self):
        return False

    def _clone_search_layout(self):
        return type(self)(self.seed, self.steps)

    def apply_move(self, move):
        if move not in self.generate_legal_moves():
            return False
        self.steps += 1
        return True


class WonGame(FakeGameBase):
    def is_won(self):
        return True

    def generate_legal_moves(self):
        return []


class NoLegalAfterOneGame(FakeGameBase):
    def generate_legal_moves(self):
        if self.steps == 0:
            return [MOVE_FREE, MOVE_HOME]
        return []


class LoopGame(FakeGameBase):
    def state_key(self):
        return ("loop",)

    def generate_legal_moves(self):
        return [MOVE_FREE]


def prepare_score(model_bundle, device=None):
    def score_game(game, *, state_key):
        assert state_key == game.state_key()
        return [(move, 1.0 if move == MOVE_HOME else 0.2) for move in game.generate_legal_moves()]

    return score_game


class FailureDatasetBuilderTests(unittest.TestCase):
    def test_seed_list_args_parse(self):
        args = failure_dataset_builder.parse_args(
            ["--model", "model.pt", "--seeds", "1", "2", "3", "--output", "failures.jsonl"]
        )
        self.assertEqual([1, 2, 3], failure_dataset_builder.seeds_from_args(args))

        args = failure_dataset_builder.parse_args(
            [
                "--model",
                "model.pt",
                "--seed-start",
                "5",
                "--seed-count",
                "3",
                "--output",
                "failures.jsonl",
            ]
        )
        self.assertEqual([5, 6, 7], failure_dataset_builder.seeds_from_args(args))

    def test_wins_do_not_write_samples_but_count_wins(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            with patch("failure_dataset_builder.FreeCellGame", WonGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score):
                summary = failure_dataset_builder.build_failure_dataset("model.pt", [1], output, device="cpu")

            rows = output.read_text(encoding="utf-8").splitlines()

        self.assertEqual(1, summary["games"])
        self.assertEqual(1, summary["wins"])
        self.assertEqual(0, summary["failures"])
        self.assertEqual(0, summary["samples_written"])
        self.assertEqual([], rows)

    def test_failed_export_preserves_existing_file_and_can_be_retried(self):
        first = {"won": False, "terminal_reason": "loop_detected", "samples": [{"seed": 1}]}
        second = {"won": False, "terminal_reason": "max_steps", "samples": [{"seed": 2}]}
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            output.write_bytes(b'{"previous": true}\n')
            with patch.object(failure_dataset_builder.learned_policy, "load_model"), patch.object(
                failure_dataset_builder, "collect_failure_window", side_effect=[first, RuntimeError("interrupted")],
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    failure_dataset_builder.build_failure_dataset("model.pt", [1, 2], output)

            self.assertEqual(b'{"previous": true}\n', output.read_bytes())
            self.assertEqual([output], list(output.parent.iterdir()))

            with patch.object(failure_dataset_builder.learned_policy, "load_model"), patch.object(
                failure_dataset_builder, "collect_failure_window", side_effect=[first, second],
            ):
                summary = failure_dataset_builder.build_failure_dataset("model.pt", [1, 2], output)

            self.assertEqual(b'{"seed": 1}\n{"seed": 2}\n', output.read_bytes())
            self.assertEqual([output], list(output.parent.iterdir()))
            self.assertEqual(
                {"games": 2, "wins": 0, "failures": 2, "samples_written": 2,
                 "reasons": {"loop_detected": 1, "max_steps": 1}},
                summary,
            )

    def test_no_legal_failure_writes_last_window_sample(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            with patch("failure_dataset_builder.FreeCellGame", NoLegalAfterOneGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score) as prepare, patch.object(
                NoLegalAfterOneGame, "apply_move", autospec=True, side_effect=NoLegalAfterOneGame.apply_move,
            ) as apply:
                summary = failure_dataset_builder.build_failure_dataset("model.pt", [1], output, device="cpu")
                prepare.assert_called_once()
                apply.assert_called_once()

            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual({"no_legal_moves": 1}, summary["reasons"])
        self.assertEqual(1, len(rows))
        row = rows[0]
        self.assertEqual("no_legal_moves", row["terminal_reason"])
        self.assertEqual(1, row["terminal_step"])
        self.assertTrue(row["is_terminal_step"])
        self.assertFalse(row["would_loop"])
        self.assertEqual(4, row["empty_free_cells"])
        self.assertEqual(7, row["empty_columns"])
        self.assertEqual(11, row["buffer_slots"])
        self.assertEqual(0, row["buried_low_cards"])
        self.assertEqual(1, row["movable_suffix_total"])
        self.assertEqual(1, row["top_cards_to_home"])
        self.assertFalse(row["chosen_reduces_buffer"])
        self.assertFalse(row["chosen_releases_low_card"])
        self.assertTrue(row["chosen_is_home_move"])

    def test_loop_failure_writes_terminal_candidate_sample(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            with patch("failure_dataset_builder.FreeCellGame", LoopGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score):
                summary = failure_dataset_builder.build_failure_dataset("model.pt", [1], output, device="cpu")

            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual({"loop_detected": 1}, summary["reasons"])
        self.assertEqual(1, len(rows))
        self.assertEqual("loop_detected", rows[0]["terminal_reason"])
        self.assertTrue(rows[0]["would_loop"])
        self.assertEqual([0], rows[0]["loop_rejected_action_indices"])

    def test_only_retained_steps_are_materialized_with_their_original_boards(self):
        game = FreeCellGame(seed=1)

        def score(position, *, state_key):
            index = sum(card is not None for card in position.free_cells)
            return [(Move(MoveType.COL_TO_FREE, index, index), 1.0)]

        with patch("failure_dataset_builder.FreeCellGame", return_value=game), patch(
            "failure_dataset_builder.learned_policy.prepare_legal_move_scorer", return_value=score,
        ), patch.object(
            failure_dataset_builder, "_record_from_scored_moves", wraps=failure_dataset_builder._record_from_scored_moves,
        ) as materialize:
            result = failure_dataset_builder.collect_failure_window(1, object(), max_steps=4, window_size=2)

        self.assertEqual(2, materialize.call_count)
        self.assertEqual("max_steps", result["terminal_reason"])
        rows = result["samples"]
        self.assertEqual([2, 3], [row["step_index"] for row in rows])
        self.assertEqual([2, 1], [row["empty_free_cells"] for row in rows])
        self.assertEqual([False, True], [row["is_terminal_step"] for row in rows])
        self.assertTrue(all(row["chosen_reduces_buffer"] for row in rows))

    def test_winning_play_skips_record_materialization(self):
        game = FreeCellGame(deal=[[] for _ in range(8)])
        game.home_cells = {suit: [card(suit, value) for value in range(1, 14)] for suit in Suit}
        game.columns[0] = [game.home_cells[Suit.SPADES].pop()]
        with patch("failure_dataset_builder.FreeCellGame", return_value=game), patch(
            "failure_dataset_builder.learned_policy.prepare_legal_move_scorer", return_value=lambda *args, **kw: [(MOVE_HOME, 1.0)],
        ), patch.object(failure_dataset_builder, "_record_from_scored_moves") as materialize:
            result = failure_dataset_builder.collect_failure_window(1, object())

        materialize.assert_not_called()
        self.assertEqual({"won": True, "terminal_reason": "won", "terminal_step": 1, "samples": []}, result)

    def test_model_scores_align_with_legal_moves(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            with patch("failure_dataset_builder.FreeCellGame", NoLegalAfterOneGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score):
                failure_dataset_builder.build_failure_dataset("model.pt", [1], output, device="cpu")

            row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])

        self.assertEqual(len(row["legal_moves"]), len(row["model_scores"]))

    def test_chosen_action_index_points_to_chosen_action(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            with patch("failure_dataset_builder.FreeCellGame", NoLegalAfterOneGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score):
                failure_dataset_builder.build_failure_dataset("model.pt", [1], output, device="cpu")

            row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])

        self.assertEqual(row["chosen_action"], row["legal_moves"][row["chosen_action_index"]])
        self.assertEqual(move_to_dict(MOVE_HOME), row["chosen_action"])

    def test_diagnostics_detect_buffer_reduction_without_mutating_game(self):
        game = FreeCellGame(deal=[[] for _ in range(8)])
        game.columns[0] = [card(Suit.CLUBS, 6), card(Suit.SPADES, 5)]
        move = Move(MoveType.COL_TO_COL, 0, 1)
        before = game.state_key()

        diagnostics = failure_dataset_builder._diagnostics_from_game(game, move)

        self.assertTrue(diagnostics["chosen_reduces_buffer"])
        self.assertEqual(before, game.state_key())

    def test_diagnostics_detect_released_low_card(self):
        game = FreeCellGame(deal=[[] for _ in range(8)])
        game.columns[0] = [card(Suit.SPADES, 1), card(Suit.HEARTS, 5)]
        move = Move(MoveType.COL_TO_COL, 0, 1)

        diagnostics = failure_dataset_builder._diagnostics_from_game(game, move)

        self.assertEqual(1, diagnostics["buried_low_cards"])
        self.assertTrue(diagnostics["chosen_releases_low_card"])

    def test_builder_does_not_call_solver(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            with patch("failure_dataset_builder.FreeCellGame", NoLegalAfterOneGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score), patch.object(
                solver, "solve"
            ) as solve:
                failure_dataset_builder.build_failure_dataset("model.pt", [1], output, device="cpu")

        solve.assert_not_called()

    def test_output_jsonl_is_parseable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "failures.jsonl"
            with patch("failure_dataset_builder.FreeCellGame", NoLegalAfterOneGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score):
                failure_dataset_builder.build_failure_dataset("model.pt", [1], output, device="cpu")

            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(1, len(rows))
        self.assertEqual(failure_dataset_builder.FAILURE_DATASET_VERSION, rows[0]["version"])

    def test_cli_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "model.pt"
            model.write_text("fake", encoding="utf-8")
            output = Path(tmpdir) / "failures.jsonl"
            stdout = io.StringIO()
            with patch("failure_dataset_builder.FreeCellGame", NoLegalAfterOneGame), patch(
                "failure_dataset_builder.learned_policy.load_model", return_value=object()
            ), patch("failure_dataset_builder.learned_policy.prepare_legal_move_scorer", side_effect=prepare_score), redirect_stdout(
                stdout
            ):
                exit_code = failure_dataset_builder.main(
                    ["--model", str(model), "--seeds", "1", "--output", str(output), "--device", "cpu"]
                )

        self.assertEqual(0, exit_code)
        self.assertIn("games: 1", stdout.getvalue())
        self.assertIn('"no_legal_moves": 1', stdout.getvalue())

    def test_cli_missing_model_returns_nonzero(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = failure_dataset_builder.main(
                ["--model", "missing.pt", "--seeds", "1", "--output", "failures.jsonl"]
            )

        self.assertEqual(1, exit_code)
        self.assertIn("model does not exist", stderr.getvalue())

    def test_cli_manifest_records_checkpoint_output_and_ordered_seeds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "model.pt"
            model.write_bytes(b"checkpoint")
            output = model.parent / "failures.jsonl"
            manifest_path = model.parent / "metadata" / "manifest.json"
            with patch.object(failure_dataset_builder, "FreeCellGame", NoLegalAfterOneGame), patch.object(
                failure_dataset_builder.learned_policy, "load_model", return_value=SimpleNamespace(device="cpu"),
            ) as load, patch.object(
                failure_dataset_builder.learned_policy, "prepare_legal_move_scorer", side_effect=prepare_score,
            ), redirect_stdout(io.StringIO()):
                exit_code = failure_dataset_builder.main([
                    "--model", str(model), "--seeds", "3", "1", "3", "--output", str(output),
                    "--manifest", str(manifest_path), "--max-steps", "8", "--window-size", "4",
                ])

            self.assertEqual(0, exit_code)
            self.assertEqual(b"checkpoint", load.call_args.args[0].getvalue())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual({"path": "../model.pt", "sha256": sha256(b"checkpoint").hexdigest()}, manifest["checkpoint"])
            self.assertEqual({"path": "../failures.jsonl", "sha256": sha256(output.read_bytes()).hexdigest()}, manifest["dataset"])
            self.assertEqual(3, manifest["summary"]["samples_written"])
            self.assertEqual(
                {"seeds": [3, 1, 3], "max_steps": 8, "window_size": 4, "device_requested": "auto",
                 "device_resolved": "cpu", "scoring": "combined", "visit_key": "exact"},
                manifest["config"],
            )

    def test_manifest_cannot_replace_the_dataset_or_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "model.pt"
            output = model.parent / "existing.jsonl"
            model.write_bytes(b"checkpoint")
            output.write_bytes(b"dataset")
            for manifest_path in (model, output):
                with self.subTest(manifest_path=manifest_path):
                    with self.assertRaisesRegex(ValueError, "must be distinct files"):
                        failure_dataset_builder.build_failure_dataset(model, [1], output, manifest_path=manifest_path)
            self.assertEqual(b"checkpoint", model.read_bytes())
            self.assertEqual(b"dataset", output.read_bytes())


if __name__ == "__main__":
    unittest.main()
