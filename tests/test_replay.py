import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import replay
from game_model import FreeCellGame, Move, MoveType
from learned_policy_eval import BacktrackExtension, PlayResult
from session_io import load_session, save_session_moves
from solver import SolveResult, solve
from trace_io import move_to_dict, save_trace


class ReplayTests(unittest.TestCase):
    def test_replay_cli_valid_trace_returns_zero(self):
        trace = {"version": 1, "seed": 1, "moves": [], "stats": {"path_length": 0}, "collapse_symmetries": True}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            with patch("replay.verify_trace", return_value=True):
                with redirect_stdout(StringIO()) as output:
                    exit_code = replay.main([str(path)])

        self.assertEqual(0, exit_code)
        self.assertIn("search_mode: symmetry", output.getvalue())

    def test_replay_cli_invalid_trace_returns_nonzero(self):
        trace = {"version": 1, "seed": 1, "moves": [], "stats": {"path_length": 0}}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            with patch("replay.verify_trace", return_value=False):
                with redirect_stdout(StringIO()):
                    exit_code = replay.main([str(path)])

        self.assertEqual(1, exit_code)

    def test_replay_cli_points_saved_sessions_to_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "game.json"
            output = Path(tmpdir) / "export.json"
            game = FreeCellGame(seed=56)
            save_session_moves(source, 56, [game.move_available_home_cards()])
            original = source.read_bytes()
            with redirect_stderr(StringIO()) as error:
                self.assertEqual(1, replay.main([str(source), "--save-session", str(output)]))
            self.assertFalse(output.exists())
            self.assertEqual(original, source.read_bytes())

        self.assertIn("input is a saved session", error.getvalue())
        self.assertIn("main.py --resume", error.getvalue())

    def test_replay_cli_handles_json_with_incorrect_trace_shape(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text("[]", encoding="utf-8")
            with redirect_stderr(StringIO()) as stderr:
                self.assertEqual(1, replay.main([str(path)]))
            self.assertIn("trace must be a JSON object", stderr.getvalue())

            path.write_text(json.dumps({"version": 1, "seed": 1, "solved": True, "moves": 5, "stats": None}),
                            encoding="utf-8")
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(1, replay.main([str(path)]))
            self.assertIn("verified: False", output.getvalue())

    def test_trace_exports_a_playable_session_at_the_requested_step(self):
        seed = 1
        game = FreeCellGame(seed=seed)
        result = solve(game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(result.solved)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            trace = root / "path.json"
            session = root / "session.json"
            save_trace(trace, seed, 5000, 200, result, collapse_symmetries=True)
            arguments = [str(trace), "--save-session", str(session)]
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(0, replay.main([*arguments, "--at-step", "5"]))
            original = session.read_bytes()
            seed_from_file, saved, history = load_session(session)
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(1, replay.main([*arguments, "--at-step", str(len(result.moves) + 1)]))
            self.assertEqual(original, session.read_bytes())

        for move in result.moves[:5]:
            self.assertTrue(game.apply_move(move))
        self.assertEqual(seed, seed_from_file)
        self.assertEqual(game.state_key(), saved.state_key())
        self.assertEqual([(move,) for move in result.moves[:5]], [turn.moves for turn in history])
        self.assertIn("session_saved_at_step: 5", output.getvalue())

    def test_session_export_cannot_replace_the_model_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trace = Path(tmpdir) / "trace.json"
            trace.write_text(json.dumps({"seed": 1, "moves": []}), encoding="utf-8")
            model = Path(tmpdir) / "model.pt"
            model.write_bytes(b"original checkpoint")
            arguments = [str(trace), "--reproduce-policy", "--model", str(model), "--save-session", str(model)]
            with patch("replay.verify_trace", return_value=True), patch("replay.save_session_moves") as save, patch(
                "replay.reproduce_policy",
            ) as run, redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error:
                self.assertEqual(1, replay.main(arguments))
            self.assertEqual(b"original checkpoint", model.read_bytes())
            self.assertIn("different path from the model checkpoint", error.getvalue())
            save.assert_not_called()
            run.assert_not_called()

    def test_session_export_rejects_hard_links_to_inputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            trace = root / "trace.json"
            trace.write_text(json.dumps({"seed": 1, "moves": []}), encoding="utf-8")
            model = root / "model.pt"
            model.write_bytes(b"original checkpoint")
            before = {path: path.read_bytes() for path in (trace, model)}
            for source, label in ((trace, "trace"), (model, "model checkpoint")):
                with self.subTest(source=label):
                    alias = source.with_suffix(".alias")
                    try:
                        alias.hardlink_to(source)
                    except OSError as exc:
                        self.skipTest(f"hard links unavailable: {exc}")
                    arguments = [str(trace), "--reproduce-policy", "--model", str(model), "--save-session", str(alias)]
                    with patch("replay.verify_trace", return_value=True), redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error:
                        self.assertEqual(1, replay.main(arguments))
                    self.assertIn(f"different path from the {label}", error.getvalue())
                    self.assertTrue(alias.samefile(source))
                    self.assertEqual(before[source], alias.read_bytes())
            self.assertEqual(before, {path: path.read_bytes() for path in (trace, model)})

    def test_named_session_export_matches_numeric_steps_and_preserves_output_on_invalid_marker(self):
        result = solve(FreeCellGame(seed=1), max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(result.solved)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "trace.json"
            destination = root / "session.json"
            marker = {"step": 4, "move": move_to_dict(result.moves[3])}
            save_trace(source, 1, 5000, 200, result, search_start_step=5, policy_play={"intervention": marker})
            arguments = [str(source), "--save-session", str(destination), "--at-step"]
            for selector, number in (("search-start", "5"), ("before-intervention", "3")):
                with self.subTest(selector=selector), redirect_stdout(StringIO()) as output:
                    self.assertEqual(0, replay.main([*arguments, number]))
                    expected = destination.read_bytes()
                    self.assertEqual(0, replay.main([*arguments, selector]))
                    self.assertEqual(expected, destination.read_bytes())
                    self.assertIn(f"session_saved_at_step: {number}", output.getvalue())

            marker["step"] = 0
            save_trace(source, 1, 5000, 200, result, policy_play={"intervention": marker})
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error:
                self.assertEqual(1, replay.main([*arguments, "before-intervention"]))
            self.assertIn("trace intervention step must be within the recorded path", error.getvalue())
            self.assertEqual(expected, destination.read_bytes())

    def test_reproduce_search_uses_recorded_limits_and_compares_moves(self):
        moves = [Move(MoveType.COL_TO_HOME, 1)]
        trace = {
            "version": 1, "seed": 56, "max_nodes": 5000, "max_depth": 200,
            "collapse_symmetries": True, "search_priority": "buried-first",
            "moves": [move_to_dict(move) for move in moves],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            for expected, result in (
                (True, SolveResult(True, moves, 2, 1, 1, "won")),
                (False, SolveResult(True, [Move(MoveType.COL_TO_HOME, 2)], 2, 1, 1, "won")),
                (False, SolveResult(False, [], 5000, 4999, 5, "max_nodes_exceeded")),
            ):
                with self.subTest(result=result), patch("replay.verify_trace", return_value=True), patch(
                    "replay.solve", return_value=result,
                ) as solve, redirect_stdout(StringIO()) as output:
                    exit_code = replay.main([str(path), "--reproduce-search"])
                    self.assertEqual(0 if expected else 1, exit_code)
                    self.assertIn("verified: True", output.getvalue())
                    self.assertIn("search_priority: buried-first", output.getvalue())
                    self.assertIn(f"same_path: {expected}", output.getvalue())
                    game, = solve.call_args.args
                    self.assertEqual(replay.FreeCellGame(seed=56), game)
                    self.assertEqual(
                        {"max_nodes": 5000, "max_depth": 200, "collapse_symmetries": True,
                         "search_priority": "buried-first"},
                        solve.call_args.kwargs,
                    )

    def test_reproduce_search_rejects_missing_metadata_without_searching(self):
        trace = {"version": 1, "seed": 1, "moves": []}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            for metadata, message in (
                ({}, "does not record the search mode"),
                ({"collapse_symmetries": False}, "does not record valid search limits"),
                ({"collapse_symmetries": True, "max_nodes": 5, "max_depth": 2, "search_start_step": 1},
                 "search_start_step must be a valid move offset"),
                ({"policy_play": {"max_backtracks": 16}}, "records learned policy play"),
            ):
                path.write_text(json.dumps({**trace, **metadata}), encoding="utf-8")
                with patch("replay.verify_trace", return_value=True), patch("replay.solve") as solve, redirect_stdout(
                    StringIO(),
                ), redirect_stderr(StringIO()) as output:
                    self.assertEqual(1, replay.main([str(path), "--reproduce-search"]))
                    self.assertIn(message, output.getvalue())
                    solve.assert_not_called()

    def test_reproduces_search_from_recorded_prefix_and_compares_full_path(self):
        prefix = Move(MoveType.COL_TO_FREE, 0, 0)
        suffix = Move(MoveType.FREE_TO_COL, 0, 1)
        trace = {
            "version": 1, "seed": 1, "max_nodes": 5000, "max_depth": 200,
            "collapse_symmetries": True, "search_start_step": 1,
            "moves": [move_to_dict(move) for move in (prefix, suffix)],
            "stats": {"explored_nodes": 2, "generated_nodes": 1, "max_frontier": 1, "path_length": 2},
        }
        initial = replay.FreeCellGame(seed=1)
        self.assertTrue(initial.apply_move(prefix))
        result = SolveResult(True, [suffix], 2, 1, 1, "won")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            with patch("replay.verify_trace", return_value=True), patch(
                "replay.solve", return_value=result,
            ) as solve, redirect_stdout(StringIO()) as output:
                output_session = Path(tmpdir) / "start.json"
                self.assertEqual(0, replay.main([str(path), "--reproduce-search", "--check-search-counts",
                                                 "--save-session", str(output_session), "--at-step", "search-start"]))
                _, exported, _ = load_session(output_session)

        solve.assert_called_once()
        self.assertEqual(initial.state_key(), solve.call_args.args[0].state_key())
        self.assertEqual(initial.state_key(), exported.state_key())
        self.assertEqual([suffix], result.moves)
        self.assertIn("search_start_step: 1", output.getvalue())
        self.assertIn("same_path: True", output.getvalue())
        self.assertIn("same_search_counts: True", output.getvalue())

    def test_search_count_check_requires_matching_path_and_counts_before_writing_a_session(self):
        moves = [Move(MoveType.COL_TO_HOME, 1)]
        result = SolveResult(True, moves, 2, 3, 1, "won")
        counts = {"explored_nodes": 2, "generated_nodes": 3, "max_frontier": 1}
        trace = {"version": 1, "seed": 1, "moves": list(map(move_to_dict, moves))}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            destination = Path(tmpdir) / "existing.json"
            preserved = b"existing session"
            destination.write_bytes(preserved)
            args = [str(path), "--reproduce-search"]
            with patch("replay.verify_trace", return_value=True), patch("replay.reproduce_search", return_value=result):
                for field, expected in counts.items():
                    with self.subTest(field=field), redirect_stdout(StringIO()) as output:
                        path.write_text(json.dumps({**trace, "stats": {**counts, field: expected + 1}}), encoding="utf-8")
                        self.assertEqual(1, replay.main([*args, "--check-search-counts",
                                                         "--save-session", str(destination)]))
                        self.assertEqual(preserved, destination.read_bytes())
                        self.assertIn("same_path: True", output.getvalue())
                        self.assertIn("same_search_counts: False", output.getvalue())
                        self.assertIn(f"search_count {field}: recorded={expected + 1}, reproduced={expected}", output.getvalue())

                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(0, replay.main(args))
                    self.assertIn("same_path: True", output.getvalue())
                    self.assertNotIn("same_search_counts", output.getvalue())

            alternative = SolveResult(True, [Move(MoveType.COL_TO_HOME, 2)], 2, 3, 1, "won")
            path.write_text(json.dumps({**trace, "stats": counts}), encoding="utf-8")
            with patch("replay.verify_trace", return_value=True), patch(
                "replay.reproduce_search", return_value=alternative,
            ), redirect_stdout(StringIO()) as output:
                self.assertEqual(1, replay.main([*args, "--check-search-counts", "--save-session", str(destination)]))
                self.assertEqual(preserved, destination.read_bytes())
                self.assertIn("same_path: False", output.getvalue())
                self.assertIn("same_search_counts: True", output.getvalue())

    def test_search_count_check_requires_three_nonnegative_integer_fields(self):
        counts = {"explored_nodes": 2, "generated_nodes": 3, "max_frontier": 1}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            for stats, message in (
                (None, "does not record search counts in stats"),
                ({"explored_nodes": 2}, "missing search counts: generated_nodes, max_frontier"),
                ({**counts, "explored_nodes": True, "max_frontier": -1}, "invalid search counts: explored_nodes, max_frontier"),
                ({**counts, "generated_nodes": 3.0}, "invalid search counts: generated_nodes"),
            ):
                with self.subTest(stats=stats), patch("replay.verify_trace", return_value=True), patch(
                    "replay.reproduce_search",
                ) as search, redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error:
                    path.write_text(json.dumps({"version": 1, "seed": 1, "moves": [], "stats": stats}), encoding="utf-8")
                    self.assertEqual(1, replay.main([str(path), "--reproduce-search", "--check-search-counts"]))
                    self.assertIn(message, error.getvalue())
                    search.assert_not_called()

    def test_search_count_check_requires_search_reproduction(self):
        for options in ([], ["--reproduce-policy"]):
            with self.subTest(options=options), redirect_stderr(StringIO()) as error:
                with self.assertRaises(SystemExit) as status:
                    replay.main(["trace.json", "--check-search-counts", *options])
                self.assertEqual(2, status.exception.code)
            self.assertIn("--check-search-counts requires --reproduce-search", error.getvalue())

    def test_reproduce_policy_restores_extension_and_checks_path_and_counts(self):
        moves = [Move(MoveType.COL_TO_HOME, 1)]
        play = dict(
            max_steps=500, max_backtracks=64, visited_identity="symmetric", scoring="model",
            played_steps=38, backtracks=37,
            backtrack_extension=dict(initial_max_backtracks=32, min_home_cards=8),
        )
        trace = {"version": 1, "seed": 56, "moves": [move_to_dict(moves[0])], "policy_play": play}
        bundle = object()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            model = Path(tmpdir) / "model.pt"
            for steps, played_moves, same_path, same_counts in (
                (38, moves, True, True),
                (39, moves, True, False),
                (38, [Move(MoveType.COL_TO_HOME, 2)], False, True),
            ):
                result = PlayResult(56, "learned", True, steps, "won", 52, steps + 1)
                with self.subTest(steps=steps, played_moves=played_moves), patch(
                    "replay.verify_trace", return_value=True,
                ), patch("replay.load_model", return_value=bundle) as load, patch(
                    "replay._play_game_with_moves", return_value=(result, played_moves),
                ) as run, redirect_stdout(StringIO()) as output:
                    exit_code = replay.main([str(path), "--reproduce-policy", "--model", str(model)])
                self.assertEqual(0 if same_path and same_counts else 1, exit_code)
                self.assertIn(f"same_path: {same_path}", output.getvalue())
                self.assertIn(f"same_policy_counts: {same_counts}", output.getvalue())
                load.assert_called_once_with(model, device="cpu")
                run.assert_called_once_with(
                    56, bundle, max_steps=500, max_backtracks=32, collapse_symmetries=True,
                    scoring="model", backtrack_extension=BacktrackExtension(64, 8),
                )

    def test_reproduce_policy_rejects_inconsistent_recorded_settings_before_play(self):
        play = dict(max_steps=500, max_backtracks=16, visited_identity="exact", played_steps=1, backtracks=0)
        trace = {"seed": 1, "moves": [move_to_dict(Move(MoveType.COL_TO_HOME, 0))]}
        cases = (
            ({"played_steps": 2}, "counts do not match"),
            ({"visited_identity": "unknown"}, "valid visited-state identity"),
            ({"backtrack_extension": {"initial_max_backtracks": 32, "min_home_cards": 8}}, "extended backtrack limit"),
            ({"checkpoint_sha256": None}, "valid checkpoint SHA-256"),
            ({}, "--model is required"),
        )
        for changes, message in cases:
            with self.subTest(changes=changes), patch("replay._play_game_with_moves") as run:
                with self.assertRaisesRegex(ValueError, message):
                    replay.reproduce_policy({**trace, "policy_play": {**play, **changes}})
                run.assert_not_called()

    def test_reproduce_policy_restores_a_matching_intervention_and_rejects_changed_metadata(self):
        first = Move(MoveType.COL_TO_HOME, 0)
        second = Move(MoveType.COL_TO_FREE, 1, 0)
        digest = "a" * 64
        play = dict(max_steps=500, max_backtracks=0, visited_identity="exact", played_steps=2,
                    backtracks=0, checkpoint_sha256=digest)
        trace = {"seed": 56, "moves": [move_to_dict(first), move_to_dict(second)]}
        record = {"step": 2, "move": move_to_dict(second)}
        model = Path("model.pt")
        bundle = object()
        with patch("replay.load_checkpoint", return_value=(bundle, digest)) as load, patch(
            "replay._play_game_with_moves",
        ) as run:
            for changed, reason in (
                ({**record, "step": True}, "step must be within"),
                ({**record, "step": 1}, "does not match the recorded action at step 1"),
                ({**record, "move": move_to_dict(first)}, "does not match the recorded action at step 2"),
            ):
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, reason):
                    replay.reproduce_policy({**trace, "policy_play": {**play, "intervention": changed}}, model)
            load.assert_not_called()
            run.assert_not_called()

            replay.reproduce_policy({**trace, "policy_play": {**play, "intervention": record}}, model)
            load.assert_called_once_with(model, device="cpu", expected_sha256=digest)
            self.assertEqual(replay.PolicyIntervention(2, second), run.call_args.kwargs["intervention"])

    def test_reproduce_policy_checks_checkpoint_bytes_before_loading_or_playing(self):
        payload = b"checkpoint used for the trace"
        move = Move(MoveType.COL_TO_HOME, 0)
        trace = {
            "seed": 1, "moves": [move_to_dict(move)],
            "policy_play": dict(max_steps=500, max_backtracks=0, visited_identity="exact", played_steps=1,
                                backtracks=0, checkpoint_sha256=sha256(payload).hexdigest()),
        }
        match = PlayResult(1, "learned", True, 1, "won", 52, 2), [move]

        def deserialize(checkpoint, device):
            self.assertEqual(payload, checkpoint.read())
            self.assertEqual("cpu", device)
            return object()

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "learned_policy.load_model", side_effect=deserialize,
        ) as load, patch("replay._play_game_with_moves", return_value=match) as run:
            path = Path(tmpdir) / "model.pt"
            path.write_bytes(b"another checkpoint")
            with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 mismatch"):
                replay.reproduce_policy(trace, path)
            load.assert_not_called()
            run.assert_not_called()

            path.write_bytes(payload)
            self.assertEqual(match, replay.reproduce_policy(trace, path))
            load.assert_called_once()
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
