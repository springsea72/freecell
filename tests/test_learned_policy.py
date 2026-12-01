import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from game_model import Card, FreeCellGame, Move, MoveType, Suit
import learned_policy


try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; optional ML tests skipped")
class LearnedPolicyTests(unittest.TestCase):
    def test_prepared_model_scoring_avoids_mutating_shared_model(self):
        game = FreeCellGame(seed=56)
        bundle = learned_policy.create_model_bundle(seed=17, device="cpu", hidden_size=16)
        expected = learned_policy.score_legal_moves(game, bundle)
        with patch.object(bundle.model, "to") as move_model, patch.object(bundle.model, "eval") as switch_mode:
            first = learned_policy.prepare_legal_move_scorer(bundle, reuse_prepared_model=True)
            second = learned_policy.prepare_legal_move_scorer(bundle, reuse_prepared_model=True)
            self.assertEqual(expected, first(game, state_key=game.state_key()))
            self.assertEqual(expected, second(game, state_key=game.state_key()))
            move_model.assert_not_called()
            switch_mode.assert_not_called()

    def test_cached_column_locations_follow_the_actual_column_index(self):
        game = FreeCellGame(deal=[[Card(Suit.SPADES, 5)], *[[] for _ in range(7)]])
        device = torch.device("cpu")
        bundle = learned_policy.ModelBundle(learned_policy.create_model(hidden_size=16, torch=torch), {}, device)
        score = learned_policy.prepare_legal_move_scorer(bundle)

        with patch.object(learned_policy, "column_card_locations", wraps=learned_policy.column_card_locations) as encode:
            self.assertEqual(learned_policy.score_legal_moves(game, bundle), score(game, state_key=game.state_key()))
            self.assertTrue(game.apply_move(Move(MoveType.COL_TO_COL, 0, 7)))
            self.assertEqual(learned_policy.score_legal_moves(game, bundle), score(game, state_key=game.state_key()))
            self.assertEqual(2, encode.call_count)

    def test_keyed_scorer_reuses_existing_column_features_after_a_move(self):
        game = FreeCellGame(seed=56)
        device = torch.device("cpu")
        bundle = learned_policy.ModelBundle(learned_policy.create_model(hidden_size=16, torch=torch), {}, device)
        score = learned_policy.prepare_legal_move_scorer(bundle)
        first_key = game.state_key()
        move = game.generate_legal_moves()[0]

        with patch.object(learned_policy, "column_structure_features", wraps=learned_policy.column_structure_features) as encode:
            self.assertEqual(learned_policy.score_legal_moves(game, bundle), score(game, state_key=first_key))
            self.assertEqual(len(set(first_key[0])), encode.call_count)
            self.assertTrue(game.apply_move(move))
            second_key = game.state_key()
            self.assertEqual(learned_policy.score_legal_moves(game, bundle), score(game, state_key=second_key))
            self.assertEqual(len(set(first_key[0]) | set(second_key[0])), encode.call_count)

    def test_candidate_inputs_repeat_state_alongside_each_move(self):
        state = [0.25, 0.5, 0.75]
        device = torch.device("cpu")
        for moves in ([[0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]):
            with self.subTest(moves=moves):
                batch = learned_policy.candidate_model_input(state, moves, device=device, torch=torch)
                expected = torch.tensor([state + move for move in moves], dtype=torch.float32, device=device)
                self.assertTrue(torch.equal(expected, batch))
                self.assertTrue(batch.is_contiguous())

    def test_model_forward_outputs_action_progress_and_state_value_scores(self):
        model = learned_policy.create_model(hidden_size=16, torch=torch)
        input_size = learned_policy.STATE_FEATURE_SIZE + learned_policy.MOVE_FEATURE_SIZE
        outputs = model(torch.zeros((3, input_size), dtype=torch.float32))

        self.assertEqual((3, 3), tuple(outputs.shape))
        self.assertEqual((3,), tuple(learned_policy.action_scores_from_output(outputs).shape))
        self.assertEqual((3,), tuple(learned_policy.progress_scores_from_output(outputs).shape))
        self.assertEqual((3,), tuple(learned_policy.state_value_scores_from_output(outputs).shape))

    def test_state_value_is_independent_of_candidate_move(self):
        model = learned_policy.create_model(hidden_size=16, torch=torch)
        state = torch.randn(learned_policy.STATE_FEATURE_SIZE)
        first = torch.cat((state, torch.zeros(learned_policy.MOVE_FEATURE_SIZE)))
        second = torch.cat((state, torch.ones(learned_policy.MOVE_FEATURE_SIZE)))
        inputs = torch.stack((first, second)).requires_grad_()

        values = learned_policy.state_value_scores_from_output(model(inputs))
        values.sum().backward()

        self.assertEqual(values[0].item(), values[1].item())
        self.assertTrue(torch.equal(inputs.grad[:, learned_policy.STATE_FEATURE_SIZE:],
                                    torch.zeros_like(inputs.grad[:, learned_policy.STATE_FEATURE_SIZE:])))

    def test_value_only_update_changes_candidate_order(self):
        model = learned_policy.create_model(hidden_size=2, torch=torch)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.state_encoder[0].bias[0] = 0.25
            model.action_progress[0].weight[0, 0] = 1.0
            model.action_progress[0].bias[0] = -0.5
            model.action_progress[0].weight[0, 2] = -1.0
            model.action_progress[0].weight[1, 2] = 0.125
            model.action_progress[-1].weight[0, :] = 1.0
            model.state_value.weight[0, 0] = 1.0
        input_size = learned_policy.STATE_FEATURE_SIZE + learned_policy.MOVE_FEATURE_SIZE
        inputs = torch.zeros((2, input_size))
        inputs[1, learned_policy.STATE_FEATURE_SIZE] = 1.0

        before = learned_policy.action_scores_from_output(model(inputs)).argmax().item()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        value = learned_policy.state_value_scores_from_output(model(inputs[:1]))
        torch.nn.functional.mse_loss(value, torch.ones_like(value)).backward()
        optimizer.step()
        after = learned_policy.action_scores_from_output(model(inputs)).argmax().item()

        self.assertEqual((1, 0), (before, after))

    def test_shared_model_uses_the_same_inputs_for_trace_and_live_play(self):
        model = learned_policy.create_model(hidden_size=2, torch=torch)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(1.0)
        input_size = learned_policy.STATE_FEATURE_SIZE + learned_policy.MOVE_FEATURE_SIZE
        live_inputs = torch.zeros((1, input_size))
        trace_inputs = live_inputs.clone()
        trace_inputs[:, learned_policy.STATE_REMAINING_MOVES_IDX] = 1.0

        self.assertTrue(torch.equal(model(live_inputs), model(trace_inputs)))
        self.assertEqual(1.0, trace_inputs[0, learned_policy.STATE_REMAINING_MOVES_IDX].item())

    def test_partial_checkpoint_write_keeps_the_previously_saved_model(self):
        bundle = learned_policy.create_model_bundle(seed=1, device="cpu", hidden_size=8)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "policy.pt"
            learned_policy.save_model(path, bundle.model, bundle.metadata)
            original = path.read_bytes()

            def incomplete_save(_state, handle):
                handle.write(b"incomplete checkpoint")
                raise OSError("checkpoint write failed")

            with patch.object(torch, "save", incomplete_save):
                with self.assertRaisesRegex(OSError, "checkpoint write failed"):
                    learned_policy.save_model(path, bundle.model, bundle.metadata)

            self.assertEqual(original, path.read_bytes())
            self.assertEqual([path], list(Path(tmpdir).iterdir()))
            restored = learned_policy.load_model(path, device="cpu")
            self.assertEqual(bundle.metadata, restored.metadata)

    def test_previous_checkpoints_preserve_scores_and_choose_legal_moves(self):
        game = FreeCellGame(seed=1)
        for model_type in (learned_policy.LEGACY_MODEL_TYPE, learned_policy.INDEPENDENT_VALUE_MODEL_TYPE):
            with self.subTest(model_type=model_type):
                self._assert_checkpoint_round_trip(model_type, game)

    def _assert_checkpoint_round_trip(self, model_type, game):
        metadata = learned_policy.base_metadata(hidden_size=16, model_type=model_type)
        model = learned_policy.create_model(hidden_size=16, torch=torch, model_type=model_type)
        reference = learned_policy.ModelBundle(model=model, metadata=metadata, device=torch.device("cpu"))
        expected_scores = learned_policy.score_legal_moves(game, reference)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "policy.pt"
            learned_policy.save_model(path, model, metadata)
            bundle = learned_policy.load_model(path, device="cpu")

        self.assertEqual(model_type, bundle.metadata["model_type"])
        self.assertEqual(expected_scores, learned_policy.score_legal_moves(game, bundle))
        self.assertIn(learned_policy.choose_action(game, bundle), game.generate_legal_moves())

    def test_choose_action_returns_current_legal_move(self):
        game = FreeCellGame(seed=1)
        bundle = learned_policy.create_model_bundle(seed=123, device="cpu")

        action = learned_policy.choose_action(game, bundle, device="cpu")

        self.assertIn(action, game.generate_legal_moves())

    def test_scoring_and_choose_action_do_not_mutate_game(self):
        game = FreeCellGame(seed=1)
        bundle = learned_policy.create_model_bundle(seed=123, device="cpu")
        before = game.state_key()

        scores = learned_policy.score_legal_moves(game, bundle, device="cpu")
        action = learned_policy.choose_action(game, bundle, device="cpu")

        self.assertGreater(len(scores), 0)
        self.assertIn(action, [move for move, _ in scores])
        self.assertEqual(before, game.state_key())

    def test_score_legal_moves_uses_action_score_only(self):
        class ActionProgressValueModel:
            def to(self, device):
                return self

            def eval(self):
                return None

            def __call__(self, model_input):
                count = model_input.shape[0]
                action_scores = torch.arange(count, dtype=torch.float32, device=model_input.device)
                progress_scores = torch.arange(count, 0, -1, dtype=torch.float32, device=model_input.device) + 100.0
                value_scores = progress_scores + 100.0
                return torch.stack([action_scores, progress_scores, value_scores], dim=1)

        game = FreeCellGame(seed=1)
        bundle = learned_policy.ModelBundle(
            model=ActionProgressValueModel(),
            metadata=learned_policy.base_metadata(),
            device=torch.device("cpu"),
        )

        scored_moves = learned_policy.score_legal_moves(game, bundle, device="cpu")
        scores = [score for _, score in scored_moves]

        self.assertEqual([float(index) for index in range(len(scored_moves))], scores)
        self.assertEqual(scored_moves[-1][0], learned_policy.choose_action(game, bundle, device="cpu"))
        legal_moves = game.generate_legal_moves()
        with patch.object(game, "generate_legal_moves", side_effect=AssertionError("legal moves already provided")):
            reused = learned_policy.score_legal_moves(game, bundle, device="cpu", legal_moves=legal_moves)
            self.assertEqual(scored_moves, reused)
            self.assertEqual([], learned_policy.score_legal_moves(game, bundle, device="cpu", legal_moves=[]))
            score = learned_policy.prepare_legal_move_scorer(bundle, device="cpu")
            with patch("learned_policy.state_to_dict", side_effect=AssertionError("state key already provided")):
                self.assertEqual(scored_moves, score(game, legal_moves, state_key=game.state_key()))


if __name__ == "__main__":
    unittest.main()
