import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

import learned_policy_eval
import solver
import trace_io
from game_model import Card, FreeCellGame, Move, MoveType, Suit


def sample(action_index=1):
    legal_moves = [
        {"move_type": "COL_TO_FREE", "from_idx": 0, "to_idx": 0, "count": 1},
        {"move_type": "COL_TO_HOME", "from_idx": 0, "to_idx": None, "count": 1},
    ]
    return {
        "version": 1,
        "seed": 1,
        "step_index": 0,
        "remaining_moves": 1,
        "state": {
            "columns": [[{"suit": "SPADES", "value": 1}], [], [], [], [], [], [], []],
            "free_cells": [None, None, None, None],
            "home_cells": {"SPADES": [], "HEARTS": [], "CLUBS": [], "DIAMONDS": []},
        },
        "legal_moves": legal_moves,
        "action": legal_moves[action_index],
        "action_index": action_index,
    }


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


class RecordingGame:
    instance = None
    total_generate_calls = 0
    total_apply_calls = 0

    def __init__(self, seed=None, steps=0):
        self.seed = seed
        self.steps = steps
        self.generate_calls = 0
        self.apply_calls = 0
        self.columns = [[] for _ in range(8)]
        self.free_cells = [None] * 4
        self.home_cells = {}
        RecordingGame.instance = self

    def state_key(self):
        return ("recording", self.steps)

    def _state_key_after_search_move(self, previous_key):
        return self.state_key()

    def is_won(self):
        return self.steps >= 1

    def generate_legal_moves(self):
        self.generate_calls += 1
        type(self).total_generate_calls += 1
        return [Move(MoveType.COL_TO_HOME, 0)]

    def clone(self):
        return RecordingGame(self.seed, self.steps)

    def _clone_search_layout(self):
        return self.clone()

    def apply_move(self, move):
        self.apply_calls += 1
        type(self).total_apply_calls += 1
        self.steps += 1
        return True


class LoopGame(RecordingGame):
    instance = None

    def __init__(self, seed=None, steps=0):
        super().__init__(seed, steps)
        LoopGame.instance = self

    def state_key(self):
        return ("loop",)

    def is_won(self):
        return False

    def clone(self):
        return LoopGame(self.seed, self.steps)


class SlowGame(RecordingGame):
    instance = None

    def __init__(self, seed=None, steps=0):
        super().__init__(seed, steps)
        SlowGame.instance = self

    def state_key(self):
        return ("slow", self.steps)

    def is_won(self):
        return False

    def clone(self):
        return SlowGame(self.seed, self.steps)


class LearnedPolicyEvalTests(unittest.TestCase):
    def setUp(self):
        for cls in (RecordingGame, LoopGame, SlowGame):
            cls.total_generate_calls = 0
            cls.total_apply_calls = 0

    def test_dataset_accuracy_calculation(self):
        samples = [sample(action_index=1), sample(action_index=1)]
        bundle = type("Bundle", (), {"device": "cpu"})()
        score = Mock(side_effect=[[0.1, 0.9], [0.2, 0.1]])
        with patch("learned_policy.prepare_candidate_scorer", return_value=score) as prepare, patch(
            "learned_policy_eval.features_from_sample", wraps=learned_policy_eval.features_from_sample,
        ) as encode:
            summary = learned_policy_eval.evaluate_samples(iter(samples), model_bundle=bundle)

        prepare.assert_called_once_with(bundle, None)
        self.assertEqual(2, score.call_count)
        self.assertEqual(2, encode.call_count)
        self.assertEqual("dataset", summary["mode"])
        self.assertEqual(2, summary["samples"])
        self.assertEqual(1, summary["correct"])

    def test_dataset_accuracy_accepts_a_verified_alternative(self):
        annotated = sample(action_index=1)
        annotated["winning_alternatives"] = [
            {"action_index": 0, "step_index": 0, "trace_provenance": {"id": "alternate"}},
        ]
        bundle = type("Bundle", (), {"device": "cpu"})()
        with patch("learned_policy.prepare_candidate_scorer", return_value=lambda state, moves: [1.0, 0.0]):
            summary = learned_policy_eval.evaluate_samples([sample(action_index=1), annotated], bundle)
        self.assertEqual(1, summary["correct"])
        self.assertEqual(0.5, summary["accuracy"])

    def test_dataset_accuracy_does_not_use_direct_play_rerank(self):
        samples = [sample(action_index=1)]
        bundle = type("Bundle", (), {"device": "cpu"})()

        with patch("learned_policy.prepare_candidate_scorer", return_value=lambda state, moves: [0.9, 0.1]), patch(
            "learned_policy_eval._reranked_score",
            side_effect=AssertionError("dataset evaluation must not use rerank"),
        ):
            summary = learned_policy_eval.evaluate_samples(samples, model_bundle=bundle)

        self.assertEqual(0.0, summary["accuracy"])

    def test_dataset_skips_model_preparation_until_first_valid_sample(self):
        bundle = type("Bundle", (), {"device": "cpu"})()
        invalid = dict(sample(), legal_moves=[])
        with patch("learned_policy.prepare_candidate_scorer") as prepare:
            self.assertEqual(0, learned_policy_eval.evaluate_samples([], bundle)["samples"])
            with self.assertRaisesRegex(ValueError, "sample has no legal moves"):
                learned_policy_eval.evaluate_samples([invalid], bundle)

        prepare.assert_not_called()

    def test_play_uses_generate_legal_moves_and_apply_move(self):
        with patch("learned_policy_eval.FreeCellGame", RecordingGame), patch(
            "learned_policy.prepare_legal_move_scorer",
            return_value=lambda game, legal_moves, *, state_key: [(legal_moves[0], 1.0)],
        ):
            result = learned_policy_eval.play_game(1, model_bundle=object(), max_steps=5)

        self.assertTrue(result.won)
        self.assertEqual(1, RecordingGame.total_generate_calls)
        self.assertEqual(1, RecordingGame.total_apply_calls)

    def test_loop_detection(self):
        with patch("learned_policy_eval.FreeCellGame", LoopGame), patch(
            "learned_policy.prepare_legal_move_scorer",
            return_value=lambda game, legal_moves, *, state_key: [(legal_moves[0], 1.0)],
        ):
            result = learned_policy_eval.play_game(1, model_bundle=object(), max_steps=5)

        self.assertFalse(result.won)
        self.assertEqual("loop_detected", result.reason)

    def test_policy_intervention_rejects_revisited_positions_and_unreached_steps(self):
        move = Move(MoveType.COL_TO_HOME, 0)
        for game, step, message in (
            (LoopGame, 1, "revisits a position at step 1"),
            (RecordingGame, 2, "ended before intervention step 2"),
        ):
            with self.subTest(game=game.__name__), patch("learned_policy_eval.FreeCellGame", game):
                with self.assertRaisesRegex(ValueError, message):
                    learned_policy_eval._play_game_with_moves(
                        1, None, max_steps=2, scoring="heuristic",
                        intervention=learned_policy_eval.PolicyIntervention(step, move),
                    )

    def test_max_steps_limit(self):
        bundle = object()
        with patch("learned_policy_eval.FreeCellGame", SlowGame), patch(
            "learned_policy.prepare_legal_move_scorer",
            return_value=lambda game, legal_moves, *, state_key: [(legal_moves[0], 1.0)],
        ) as prepare:
            idle = learned_policy_eval.play_game(1, bundle, max_steps=0)
            prepare.assert_not_called()
            result = learned_policy_eval.play_game(1, bundle, max_steps=2, device="cpu")
            prepare.assert_called_once_with(bundle, "cpu")

        self.assertEqual(0, idle.steps)
        self.assertFalse(result.won)
        self.assertEqual("max_steps", result.reason)
        self.assertEqual(2, result.steps)

    def test_model_eval_does_not_call_solver(self):
        with patch("learned_policy_eval.FreeCellGame", RecordingGame), patch(
            "learned_policy.prepare_legal_move_scorer",
            return_value=lambda game, legal_moves, *, state_key: [(legal_moves[0], 1.0)],
        ), patch.object(solver, "solve") as solve:
            learned_policy_eval.play_game(1, model_bundle=object(), max_steps=5)

        solve.assert_not_called()

    def test_non_looping_selection_does_not_mutate_game(self):
        game = FreeCellGame(seed=1)
        legal_move = game.generate_legal_moves()[0]
        invalid_move = Move(MoveType.COL_TO_HOME, 8)
        before = game.state_key()

        with patch("learned_policy.score_legal_moves", return_value=[(invalid_move, 2.0), (legal_move, 1.0)]):
            selected, after, key, identity = learned_policy_eval._choose_non_looping_successor(game, object(), visited={before})

        self.assertEqual(legal_move, selected)
        self.assertEqual(before, game.state_key())
        expected = game.clone()
        self.assertTrue(expected.apply_move(legal_move))
        self.assertEqual(expected, after)
        self.assertEqual(expected.state_key(), key)
        self.assertEqual(key, identity)

    def test_successor_key_tracks_the_implicit_first_free_cell(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.SPADES, 9)]
        game.free_cells[0] = card(Suit.HEARTS, 6)
        before = game.state_key()
        implicit = Move(MoveType.COL_TO_FREE, 0)
        explicit = Move(MoveType.COL_TO_FREE, 0, 3)
        visited = game.clone()
        self.assertTrue(visited.apply_move(implicit))
        self.assertEqual(card(Suit.SPADES, 9), visited.free_cells[1])

        selected, after, key, identity = learned_policy_eval._choose_non_looping_successor(
            game, None, visited={visited.state_key()}, candidates=(implicit, explicit), game_key=before,
        )

        self.assertEqual(explicit, selected)
        self.assertEqual(card(Suit.SPADES, 9), after.free_cells[3])
        self.assertEqual(after.state_key(), key)
        self.assertEqual(key, identity)
        self.assertEqual(before, game.state_key())

    def test_choose_non_looping_prefers_home_move_when_scores_are_close(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.SPADES, 1)]
        home_move = Move(MoveType.COL_TO_HOME, 0)
        free_move = Move(MoveType.COL_TO_FREE, 0, 0)

        with patch("learned_policy.score_legal_moves", return_value=[(free_move, 1.0), (home_move, 0.95)]):
            selected, _, _, _ = learned_policy_eval._choose_non_looping_successor(game, object(), visited={game.state_key()})

        self.assertEqual(home_move, selected)

    def test_symmetric_play_skips_relocating_an_entire_column(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.SPADES, 13)]
        relocation = Move(MoveType.COL_TO_COL, 0, 1)
        free_move = Move(MoveType.COL_TO_FREE, 0, 0)
        with patch("learned_policy_eval.FreeCellGame", side_effect=lambda seed=None: game.clone()), patch(
            "learned_policy.prepare_legal_move_scorer",
            return_value=lambda game, legal_moves, *, state_key: [(relocation, 2.0), (free_move, 1.0)],
        ):
            exact, exact_moves = learned_policy_eval._play_game_with_moves(1, object(), max_steps=1)
            symmetric, symmetric_moves = learned_policy_eval._play_game_with_moves(
                1, object(), max_steps=1, collapse_symmetries=True,
            )

        self.assertEqual([relocation], exact_moves)
        self.assertEqual([free_move], symmetric_moves)
        self.assertEqual(2, exact.visited_states)
        self.assertEqual(2, symmetric.visited_states)

    def test_choose_non_looping_avoids_ordinary_col_to_free_when_scores_are_close(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.DIAMONDS, 9), card(Suit.SPADES, 5)]
        game.columns[1] = [card(Suit.HEARTS, 6)]
        free_move = Move(MoveType.COL_TO_FREE, 0, 0)
        col_move = Move(MoveType.COL_TO_COL, 0, 1)

        with patch("learned_policy.score_legal_moves", return_value=[(free_move, 1.0), (col_move, 0.95)]):
            selected, _, _, _ = learned_policy_eval._choose_non_looping_successor(game, object(), visited={game.state_key()})
            model_only, _, _, _ = learned_policy_eval._choose_non_looping_successor(
                game, object(), visited={game.state_key()}, scoring="model",
            )

        self.assertEqual(col_move, selected)
        self.assertEqual(free_move, model_only)

    def test_bounded_backtracking_abandons_a_branch_and_returns_only_the_winning_path(self):
        game = FreeCellGame(deal=empty_deal())
        for suit in Suit:
            home_top = {Suit.SPADES: 12, Suit.HEARTS: 11}.get(suit, 13)
            game.home_cells[suit] = [card(suit, rank) for rank in range(1, home_top + 1)]
        game.columns[0] = [card(Suit.SPADES, 13), card(Suit.HEARTS, 12)]
        game.columns[1] = [card(Suit.HEARTS, 13)]
        dead_move = Move(MoveType.COL_TO_FREE, 0, 0)
        winning_moves = [Move(MoveType.COL_TO_HOME, index) for index in (0, 0, 1)]
        initial_key = game.state_key()
        scored_positions = []
        generated_positions = []
        generate_legal_moves = FreeCellGame.generate_legal_moves

        def generate(position):
            generated_positions.append(position.state_key())
            return generate_legal_moves(position)

        def score(position, legal_moves, *, state_key):
            key = position.state_key()
            self.assertEqual(key, state_key)
            scored_positions.append(key)
            if key == initial_key:
                return [(dead_move, 2.0), (winning_moves[0], 1.0)]
            if position.free_cells[0] is not None:
                return [(Move(MoveType.FREE_TO_COL, 0, 0), 1.0)]
            return [(move, 1.0) for move in winning_moves if move in legal_moves]

        with patch("learned_policy_eval.FreeCellGame", side_effect=lambda seed=None: game._clone_search_layout()), patch(
            "learned_policy.prepare_legal_move_scorer", return_value=score,
        ), patch.object(FreeCellGame, "generate_legal_moves", generate), patch.object(
            FreeCellGame, "clone", side_effect=AssertionError("rollout should copy only the search layout"),
        ):
            greedy, greedy_path = learned_policy_eval._play_game_with_moves(1, object(), max_steps=4)
            scored_positions.clear()
            generated_positions.clear()
            recovered, path = learned_policy_eval._play_game_with_moves(
                1, object(), max_steps=4, max_backtracks=1,
            )
            root_scores = scored_positions.count(initial_key)
            root_generations = generated_positions.count(initial_key)
            limited, _ = learned_policy_eval._play_game_with_moves(1, object(), max_steps=3, max_backtracks=1)
            extended, extended_path = learned_policy_eval._play_game_with_moves(
                1, object(), max_steps=4, backtrack_extension=learned_policy_eval.BacktrackExtension(1, 49),
            )
            below_threshold, below_threshold_path = learned_policy_eval._play_game_with_moves(
                1, object(), max_steps=4, backtrack_extension=learned_policy_eval.BacktrackExtension(1, 50),
            )
            sweep = learned_policy_eval.play_game_backtrack_sweep(1, object(), (0, 1, 2), max_steps=4)

        self.assertEqual("loop_detected", greedy.reason)
        self.assertEqual([dead_move], greedy_path)
        self.assertTrue(recovered.won)
        self.assertEqual(1, root_scores)
        self.assertEqual(1, root_generations)
        self.assertEqual(4, recovered.steps)
        self.assertEqual(winning_moves, path)
        self.assertEqual("max_steps", limited.reason)
        self.assertEqual((recovered, path), (extended, extended_path))
        self.assertEqual((greedy, greedy_path), (below_threshold, below_threshold_path))
        self.assertEqual({0: (greedy, greedy_path), 1: (recovered, path), 2: (recovered, path)}, sweep)
        self.assertIsNot(sweep[1][1], sweep[2][1])
        for move in path:
            self.assertTrue(game.apply_move(move))
        self.assertTrue(game.is_won())

    def test_backtrack_sweep_requires_strictly_increasing_non_negative_limits(self):
        for budgets in ((), (-1, 2), (False, 1), (3, 1), (1, 1)):
            with self.subTest(budgets=budgets), self.assertRaisesRegex(ValueError, "backtrack budgets"):
                learned_policy_eval.play_game_backtrack_sweep(1, None, budgets, scoring="heuristic")

    def test_invalid_backtrack_extension_limits_are_rejected(self):
        for extension, message in (
            (learned_policy_eval.BacktrackExtension(16, 8), "greater than the initial limit"),
            (learned_policy_eval.BacktrackExtension(64, 53), "threshold must be an integer from 0 to 52"),
        ):
            with self.subTest(extension=extension), self.assertRaisesRegex(ValueError, message):
                learned_policy_eval.play_game(1, object(), max_backtracks=32, backtrack_extension=extension)

    def test_choose_non_looping_respects_clear_model_score_lead(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.DIAMONDS, 9), card(Suit.SPADES, 5)]
        game.columns[1] = [card(Suit.HEARTS, 6)]
        free_move = Move(MoveType.COL_TO_FREE, 0, 0)
        col_move = Move(MoveType.COL_TO_COL, 0, 1)

        with patch("learned_policy.score_legal_moves", return_value=[(free_move, 1.5), (col_move, 0.95)]):
            selected, _, _, _ = learned_policy_eval._choose_non_looping_successor(game, object(), visited={game.state_key()})

        self.assertEqual(free_move, selected)

    def test_cli_missing_model_returns_nonzero(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = learned_policy_eval.main(["--model", "missing.pt", "--seed", "1"])

        self.assertEqual(1, exit_code)
        self.assertIn("model does not exist", stderr.getvalue())

    def test_heuristic_scoring_cli_uses_no_model_and_emits_json(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch("learned_policy.load_model") as load, patch(
            "learned_policy.prepare_legal_move_scorer"
        ) as prepare, redirect_stdout(output), redirect_stderr(io.StringIO()) as progress:
            seed_file = Path(directory) / "deals.txt"
            seed_file.write_text("5 # first\n1\n", encoding="utf-8-sig")
            exit_code = learned_policy_eval.main([
                "--scoring", "heuristic", "--seed-file", str(seed_file), "--max-steps", "2", "--format", "json", "--progress",
            ])

        load.assert_not_called()
        prepare.assert_not_called()
        self.assertEqual(0, exit_code)
        summary = json.loads(output.getvalue())
        self.assertEqual("heuristic", summary["scoring"])
        self.assertIsNone(summary["model_path"])
        self.assertEqual(2, summary["max_steps"])
        self.assertEqual("heuristic", summary["results"][0]["policy"])
        self.assertEqual(2, summary["results"][0]["steps"])
        self.assertEqual([5, 1], [result["seed"] for result in summary["results"]])
        self.assertEqual(["learned_policy 1/2 seed 5", "learned_policy 2/2 seed 1"], progress.getvalue().splitlines())

    def test_save_won_traces_saves_verified_trace_for_won_seed(self):
        move = Move(MoveType.COL_TO_HOME, 0)
        result = learned_policy_eval.PlayResult(7, "learned", True, 4, "won", 52, 5)

        bundle = type("Bundle", (), {"device": "cpu"})()

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "learned_policy.load_model", return_value=bundle
        ), patch(
            "learned_policy_eval._play_game_with_moves", return_value=(result, [move])
        ), patch(
            "learned_policy_eval._moves_replay_to_win", return_value=True
        ):
            model_path = Path(tmpdir) / "model.pt"
            model_path.write_bytes(b"checkpoint")
            summary = learned_policy_eval.evaluate_seeds(
                [7],
                model_path,
                max_steps=5,
                device="cpu",
                save_won_traces=tmpdir,
                collapse_symmetries=True,
                max_backtracks=3,
            )
            trace_path = Path(tmpdir) / "seed_000007.json"
            trace = trace_io.load_trace(trace_path)

            with patch("trace_io.FreeCellGame", RecordingGame):
                verified = trace_io.verify_trace(trace)

            self.assertEqual(1, summary["won_traces_saved"])
            self.assertEqual(tmpdir, summary["won_trace_dir"])
            self.assertTrue(trace_path.exists())
            self.assertTrue(verified)
            details = {
                "max_steps": 5, "max_backtracks": 3, "played_steps": 4,
                "backtracks": 3, "visited_identity": "symmetric",
                "checkpoint_sha256": sha256(b"checkpoint").hexdigest(),
            }
            self.assertEqual(details, trace["policy_play"])
            self.assertEqual(1, trace["stats"]["path_length"])
            self.assertEqual(details, trace_io.trace_provenance(trace, [move])["policy_play"])

    def test_save_won_traces_skips_non_winning_seed(self):
        result = learned_policy_eval.PlayResult(7, "learned", False, 1, "loop_detected", 3, 2)

        bundle = type("Bundle", (), {"device": "cpu"})()

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "learned_policy.load_model", return_value=bundle
        ), patch("learned_policy_eval._play_game_with_moves", return_value=(result, [])):
            model_path = Path(tmpdir) / "model.pt"
            model_path.write_bytes(b"checkpoint")
            summary = learned_policy_eval.evaluate_seeds(
                [7],
                model_path,
                max_steps=5,
                device="cpu",
                save_won_traces=tmpdir,
            )

        self.assertEqual(0, summary["won_traces_saved"])
        self.assertFalse(list(Path(tmpdir).glob("*.json")))

    def test_save_won_traces_replay_failure_returns_nonzero_and_saves_nothing(self):
        result = learned_policy_eval.PlayResult(7, "learned", True, 1, "won", 52, 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pt"
            model_path.write_text("not a real model", encoding="utf-8")
            trace_dir = Path(tmpdir) / "traces"
            stderr = io.StringIO()

            bundle = type("Bundle", (), {"device": "cpu"})()
            with patch("learned_policy.load_model", return_value=bundle), patch(
                "learned_policy_eval._play_game_with_moves", return_value=(result, [Move(MoveType.COL_TO_HOME, 0)])
            ), patch("learned_policy_eval._moves_replay_to_win", return_value=False), redirect_stderr(stderr):
                exit_code = learned_policy_eval.main(
                    [
                        "--model",
                        str(model_path),
                        "--seed",
                        "7",
                        "--save-won-traces",
                        str(trace_dir),
                    ]
                )

        self.assertEqual(1, exit_code)
        self.assertIn("failed replay verification", stderr.getvalue())
        self.assertFalse(trace_dir.exists())

    def test_dataset_mode_rejects_save_won_traces(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            learned_policy_eval.parse_args(
                [
                    "--model",
                    "model.pt",
                    "--dataset",
                    "dataset.jsonl",
                    "--save-won-traces",
                    "traces",
                ]
            )

    def test_trace_replay_uses_fresh_game_without_polluting_existing_state(self):
        existing_game = RecordingGame(seed=7)
        before = existing_game.state_key()

        with patch("learned_policy_eval.FreeCellGame", RecordingGame):
            verified = learned_policy_eval._moves_replay_to_win(7, [Move(MoveType.COL_TO_HOME, 0)])

        self.assertTrue(verified)
        self.assertEqual(before, existing_game.state_key())

    def test_evaluate_file_loads_model_and_reports_accuracy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir) / "dataset.jsonl"
            dataset.write_text(json.dumps(sample(action_index=1)) + "\n", encoding="utf-8")
            with patch("learned_policy.load_model", return_value=type("Bundle", (), {"device": "cpu"})()), patch(
                "learned_policy.prepare_candidate_scorer", return_value=lambda state, moves: [0.1, 0.9],
            ):
                summary = learned_policy_eval.evaluate_file(dataset, "model.pt", device="cpu")

        self.assertEqual("model.pt", summary["model_path"])
        self.assertEqual(1.0, summary["accuracy"])


if __name__ == "__main__":
    unittest.main()
