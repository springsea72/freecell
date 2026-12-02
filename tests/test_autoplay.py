import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

import autoplay
from game_model import Card, FreeCellGame, Move, MoveType, Suit
from initial_branch_search import FoundationRoutedResult, OpeningBranchResult
from replay import reproduce_search
from session_io import Turn, save_session
from solver import FoundationStats, PendingSearchNode, SearchPause, SolveResult
from trace_io import load_trace, moves_from_trace, verify_trace


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


def won_game():
    game = FreeCellGame(deal=empty_deal())
    for suit in Suit:
        game.home_cells[suit] = [card(suit, value) for value in range(1, 14)]
    return game


def two_step_home_game():
    game = won_game()
    game.home_cells[Suit.SPADES] = [card(Suit.SPADES, value) for value in range(1, 12)]
    game.columns[0] = [card(Suit.SPADES, 13), card(Suit.SPADES, 12)]
    return game


class AutoplayTests(unittest.TestCase):
    def test_frozen_model_loads_verified_bytes_only_on_first_score(self):
        payload = b"checkpoint"
        game = FreeCellGame(seed=1)
        moves = game.generate_legal_moves()
        key = game.state_key()
        scores = [(moves[0], 1.0)]
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "policy.pt"
            checkpoint.write_bytes(payload)
            with (
                patch("autoplay.FOUNDATION_MODEL_SHA256", sha256(payload).hexdigest()),
                patch("learned_policy._import_torch") as torch,
                patch("learned_policy.load_model") as load,
                patch("learned_policy.prepare_legal_move_scorer") as prepare,
            ):
                prepare.return_value.return_value = scores
                score = autoplay._frozen_model_scorer(checkpoint)
                load.assert_not_called()
                torch.assert_not_called()
                prepare.assert_not_called()
                checkpoint.write_bytes(b"a different snapshot")
                self.assertEqual(scores, score(game, moves, state_key=key))
                self.assertEqual(scores, score(game, moves, state_key=key))
                load.assert_called_once()
                self.assertEqual(payload, load.call_args.args[0].getvalue())
                self.assertEqual({"device": "cpu"}, load.call_args.kwargs)
                torch.return_value.set_num_threads.assert_called_once_with(1)
                prepare.assert_called_once_with(load.return_value, "cpu")
                prepare.return_value.assert_called_with(game, moves, state_key=key)
                with self.assertRaisesRegex(ValueError, "checkpoint SHA-256 mismatch"):
                    autoplay._frozen_model_scorer(checkpoint)

    def test_foundation_routing_saves_the_stage_budget_and_original_path(self):
        moves = [Move(MoveType.COL_TO_HOME, 0)] * 2
        first = SolveResult(False, [], 100, 100, 10, "max_nodes_exceeded", expanded_nodes=70)
        cases = (
            ("continuation", None, moves, 5000, 200, 0, 80),
            ("model_branch", moves[0], moves[1:], 1250, 199, 1, 150),
        )
        for route, opening, suffix, budget, depth, offset, total in cases:
            with self.subTest(route=route), tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "routed.json"
                result = SolveResult(True, suffix, 80, 100, 25, "won", expanded_nodes=80)
                routed = FoundationRoutedResult(first, 30 if opening is None else 29, route, result, opening)
                game = two_step_home_game()
                scorer = object()
                with (
                    patch("autoplay._foundation_scorer", return_value=scorer),
                    patch("autoplay.FreeCellGame", return_value=game),
                    patch("autoplay.solve_foundation_routed_initial", return_value=routed) as solve,
                    redirect_stdout(io.StringIO()) as output,
                ):
                    code = autoplay.main([
                        "--seed", "1", "--foundation-routed", "verification.json",
                        "--model", "policy.pt", "--save-trace", str(path),
                    ])
                solve.assert_called_once_with(game, scorer)
                trace = load_trace(path)
                self.assertEqual(0, code)
                self.assertIn(f"route: {route}\n", output.getvalue())
                self.assertIn(f"peak_foundation_cards: {routed.peak_foundation_cards}\n", output.getvalue())
                self.assertIn(f"total_expanded_nodes: {total}\n", output.getvalue())
                self.assertIn("verified_won: True", output.getvalue())
                self.assertEqual((budget, depth, offset),
                                 (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
                self.assertEqual(moves, moves_from_trace(trace))
                self.assertTrue(trace["collapse_symmetries"])

    def test_foundation_routing_validates_arguments_before_loading_inputs(self):
        with patch("autoplay._foundation_scorer") as load, redirect_stderr(io.StringIO()):
            self.assertEqual(1, autoplay.main(["--foundation-routed", "verification.json"]))
            self.assertEqual(1, autoplay.main(["--model", "policy.pt"]))
            self.assertEqual(1, autoplay.main([
                "--foundation-routed", "verification.json", "--model", "policy.pt", "--resume", "game.json",
            ]))
        load.assert_not_called()

    def test_staged_initial_branch_win_saves_the_exact_search_prefix_and_budget(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "staged.json"
            with redirect_stdout(io.StringIO()) as output:
                code = autoplay.main(["--seed", "3618", "--staged-initial", "--save-trace", str(path)])
            trace = load_trace(path)

        self.assertEqual(0, code)
        self.assertIn("fallback_attempted: True", output.getvalue())
        self.assertIn("verified_won: True", output.getvalue())
        self.assertEqual((1250, 199, 1), (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
        self.assertTrue(trace["collapse_symmetries"])
        self.assertTrue(verify_trace(trace))
        self.assertEqual(moves_from_trace(trace), reproduce_search(trace).moves)

    def test_staged_initial_rejects_conflicting_settings_before_search(self):
        configurations = (
            ["--resume", "session.json"], ["--seed", "1", "--max-nodes", "5001"],
            ["--seed", "1", "--max-depth", "199"], ["--seed", "1", "--search-priority", "buried-first"],
        )
        for options in configurations:
            with self.subTest(options=options), patch("autoplay.solve_staged_initial") as search, redirect_stderr(io.StringIO()) as error:
                self.assertEqual(1, autoplay.main(["--staged-initial", *options]))
                self.assertIn("--staged-initial requires an initial deal", error.getvalue())
                search.assert_not_called()

    def test_tail_progress_routing_saves_continuation_and_branch_traces(self):
        cases = ((4088, "continuation", 5000, 200, 0), (3916, "heuristic_branch", 1250, 199, 1))
        for seed, route, nodes, depth, offset in cases:
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "routed.json"
                with redirect_stdout(io.StringIO()) as output:
                    code = autoplay.main(["--seed", str(seed), "--tail-progress-routed", "--save-trace", str(path)])
                trace = load_trace(path)
                self.assertEqual(0, code)
                self.assertIn("search_strategy: tail_progress_routed\n", output.getvalue())
                self.assertIn(f"route: {route}\n", output.getvalue())
                self.assertIn("first_peak_expansion: ", output.getvalue())
                self.assertEqual((nodes, depth, offset),
                                 (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
                self.assertTrue(verify_trace(trace))
                self.assertEqual(moves_from_trace(trace), reproduce_search(trace).moves)

    def test_two_stage_fusion_saves_the_selected_queue_budget_and_counts_all_probes(self):
        move = Move(MoveType.COL_TO_HOME, 0)
        first = SolveResult(False, [], 100, 99, 30, "max_nodes_exceeded", expanded_nodes=70)
        result = SolveResult(True, [move], 8, 12, 5, "won", expanded_nodes=8)
        branch = OpeningBranchResult(result, move, "continuation", 1250, 1080, 23)
        routed = FoundationRoutedResult(first, 29, "model_branch", result, move, 17, opening_branch=branch)
        game = two_step_home_game()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "routed.json"
            with (
                patch("autoplay.fusion_opening_search") as load,
                patch("autoplay.FreeCellGame", return_value=game),
                patch("autoplay.solve_tail_progress_initial", return_value=routed) as search,
                redirect_stdout(io.StringIO()) as output,
            ):
                code = autoplay.main(["--seed", "1", "--fusion-two-stage", "verification.json", "--save-trace", str(path)])
            load.assert_called_once_with(Path("verification.json"), str(path))
            search.assert_called_once_with(game, opening_selector=None, opening_search=load.return_value, tail_expansions=2500,
                                           retain_continuation=False)
            trace = load_trace(path)
        self.assertEqual(0, code)
        self.assertIn("opening_nodes_allocated: 1250\n", output.getvalue())
        self.assertIn("selected_opening_nodes: 1080\n", output.getvalue())
        self.assertIn("total_expanded_nodes: 93\n", output.getvalue())
        self.assertEqual((1080, 199, 1), (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
        self.assertEqual([move, move], moves_from_trace(trace))

    def test_two_stage_fusion_rejects_incompatible_limits_before_loading(self):
        cases = (["--resume", "session.json"], ["--max-nodes", "5001"], ["--max-depth", "199"],
                 ["--search-priority", "buried-first"])
        for options in cases:
            with (
                self.subTest(options=options),
                patch("autoplay.fusion_opening_search") as load,
                redirect_stderr(io.StringIO()) as error,
            ):
                self.assertEqual(1, autoplay.main(["--fusion-two-stage", "verification.json", *options]))
                self.assertIn("--fusion-two-stage requires an initial deal", error.getvalue())
                load.assert_not_called()

    def test_split_opening_retry_saves_the_fused_winning_prefix_and_limit(self):
        game = two_step_home_game()
        selected = Move(MoveType.COL_TO_FREE, 0, 0)
        fused = Move(MoveType.COL_TO_HOME, 0)
        child = game.clone()
        self.assertTrue(child.apply_move(fused))
        first = SolveResult(False, [], 100, 99, 30, "max_nodes_exceeded", expanded_nodes=70)
        primary = SolveResult(False, [], 23, 40, 18, "max_nodes_exceeded", expanded_nodes=23)
        resumed = SolveResult(False, [], 33, 55, 24, "max_nodes_exceeded", expanded_nodes=33)
        queue = Mock()
        queue.resume.return_value = resumed
        branch = OpeningBranchResult(primary, selected, "continuation", 1250, 1080, 40, queue)
        routed = FoundationRoutedResult(first, 29, "model_branch", primary, selected, 17, opening_branch=branch)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "split.json"
            with (
                patch("autoplay.FreeCellGame", return_value=game),
                patch("autoplay.load_fusion_routing") as load,
                patch("autoplay.solve_tail_progress_initial", return_value=routed) as search,
                redirect_stdout(io.StringIO()) as output,
            ):
                routing = load.return_value
                routing.select_opening.return_value = fused, child
                code = autoplay.main(["--seed", "1", "--fusion-two-stage", "verified.json", "--split-opening-retry",
                                      "--save-trace", str(path)])
                routing.check_output.assert_called_once_with(str(path))
                routing.select_opening.assert_called_once_with(game)
                opening_search = search.call_args.kwargs["opening_search"]
                self.assertIs(opening_search.func, routing.search_opening)
                self.assertEqual({"retain_continuation": True}, opening_search.keywords)
            trace = load_trace(path)
        self.assertEqual(0, code)
        queue.resume.assert_called_once_with(1780, on_pause=None, cancel_requested=None)
        self.assertIn("retry_resume_selected_expanded_nodes: 10\n", output.getvalue())
        self.assertIn("retry_final_stage: restart_fusion\n", output.getvalue())
        self.assertIn("retry_total_nodes_allocated: 1250\n", output.getvalue())
        self.assertIn(f"fallback_move: {fused}\n", output.getvalue())
        self.assertEqual((550, 199, 1), (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
        self.assertEqual([fused, fused], moves_from_trace(trace))

    def test_split_opening_retry_requires_two_stage_fusion_before_loading(self):
        with patch("autoplay.load_fusion_routing") as load, redirect_stderr(io.StringIO()) as error:
            self.assertEqual(1, autoplay.main(["--seed", "1", "--split-opening-retry"]))
        load.assert_not_called()
        self.assertIn("--split-opening-retry requires --fusion-two-stage", error.getvalue())

    def test_selected_retry_uses_the_fused_budget_when_the_branch_has_no_queue(self):
        game = two_step_home_game()
        fused = Move(MoveType.COL_TO_HOME, 0)
        child = game.clone()
        self.assertTrue(child.apply_move(fused))
        first = SolveResult(False, [], 100, 99, 30, "max_nodes_exceeded", expanded_nodes=70)
        failed = SolveResult(False, [], 23, 40, 18, "max_depth_exceeded", expanded_nodes=23)
        branch = OpeningBranchResult(failed, fused, "continuation", 1250, 1080, 40)
        routed = FoundationRoutedResult(first, 29, "model_branch", failed, fused, 17, opening_branch=branch)
        with (
            patch("autoplay.FreeCellGame", return_value=game),
            patch("autoplay.load_fusion_routing") as load,
            patch("autoplay.solve_tail_progress_initial", return_value=routed),
            redirect_stdout(io.StringIO()) as output,
        ):
            load.return_value.select_opening.return_value = fused, child
            code = autoplay.main(["--seed", "1", "--fusion-two-stage", "verified.json", "--resume-selected-opening-700"])
        self.assertEqual(0, code)
        self.assertIn("opening_retry: selected_700\n", output.getvalue())
        self.assertIn("retry_final_stage: restart_fusion\n", output.getvalue())
        self.assertIn("retry_restart_fusion_node_limit: 1250\n", output.getvalue())
        self.assertIn("verified_won: True\n", output.getvalue())

    def test_original_queue_extension_saves_the_cumulative_budget_and_initial_trace(self):
        game = two_step_home_game()
        moves = [Move(MoveType.COL_TO_HOME, 0)] * 2
        first = SolveResult(False, [], 65, 3749, 11, "max_nodes_exceeded", expanded_nodes=65)
        base = SolveResult(False, [], 80, 4999, 14, "max_nodes_exceeded", expanded_nodes=80)
        won = SolveResult(True, moves, 88, 5201, 19, "won", expanded_nodes=88)
        queue = Mock()
        queue.resume.return_value = won
        routed = FoundationRoutedResult(first, 30, "continuation", base, first_peak_expansion=17, continuation=queue)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "extended.json"
            with (
                patch("autoplay.FreeCellGame", return_value=game),
                patch("autoplay.load_fusion_routing") as load,
                patch("autoplay.solve_tail_progress_initial", return_value=routed) as search,
                redirect_stdout(io.StringIO()) as output,
            ):
                code = autoplay.main(["--seed", "1", "--fusion-two-stage", "verified.json", "--extend-original-queue",
                                      "--split-opening-retry", "--save-trace", str(path)])
                self.assertTrue(search.call_args.kwargs["retain_continuation"])
                load.return_value.select_opening.assert_not_called()
            trace = load_trace(path)
        self.assertEqual(0, code)
        queue.resume.assert_called_once_with(6250, cancel_requested=None, on_pause=None)
        self.assertIn("original_queue_extension_attempted: True\n", output.getvalue())
        self.assertIn("original_queue_extension_expanded_nodes: 8\n", output.getvalue())
        self.assertIn("opening_retry_attempted: False\n", output.getvalue())
        self.assertIn("total_expanded_nodes: 88\n", output.getvalue())
        self.assertEqual((6250, 200, 0), (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
        self.assertEqual(moves, moves_from_trace(trace))

    def test_original_queue_progress_stops_at_the_strict_recency_boundary(self):
        game = FreeCellGame(seed=6557)
        first = SolveResult(False, [], 2000, 3749, 11, "max_nodes_exceeded", expanded_nodes=2000)
        base = SolveResult(False, [], 3100, 4999, 14, "max_nodes_exceeded", expanded_nodes=2300)
        queue = Mock()
        routed = FoundationRoutedResult(first, 12, "continuation", base, first_peak_expansion=300, continuation=queue)
        active = PendingSearchNode(0, game.state_key(), 0, ())
        pause = SearchPause(base.expanded_nodes, active, False, ())

        def search(_game, *, on_original_queue_pause, **options):
            self.assertTrue(options["retain_continuation"])
            self.assertEqual(20, options["original_queue_pause_frontier_limit"])
            on_original_queue_pause(pause, FoundationStats(12, 300))
            return routed

        with (patch("autoplay.fusion_opening_search"), patch("autoplay.FreeCellGame", return_value=game),
              patch("autoplay.solve_tail_progress_initial", side_effect=search), redirect_stdout(io.StringIO()) as output):
            code = autoplay.main(["--seed", "6557", "--fusion-two-stage", "verified.json", "--extend-original-queue-on-progress"])
        self.assertEqual(0, code)
        queue.resume.assert_not_called()
        self.assertIn("original_queue_extension_expansions_since_peak: 2000\n", output.getvalue())
        self.assertIn("original_queue_extension_progress_matched: False\n", output.getvalue())
        self.assertIn("original_queue_extension_attempted: False\n", output.getvalue())
        self.assertIn("generated_nodes: 4999\n", output.getvalue())

    def test_autoplay_solved_path_verification_success_exits_zero(self):
        game = two_step_home_game()
        moves = [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)]
        result = SolveResult(True, moves, 2, 2, 1, "won")

        with patch("autoplay.FreeCellGame", return_value=game), patch("autoplay.solve", return_value=result):
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = autoplay.main(["--seed", "1"])

        self.assertEqual(0, exit_code)
        self.assertIn("verified_won: True", output.getvalue())

    def test_autoplay_solved_path_verification_failure_exits_nonzero(self):
        game = two_step_home_game()
        result = SolveResult(True, [], 1, 0, 0, "won")

        with patch("autoplay.FreeCellGame", return_value=game), patch("autoplay.solve", return_value=result):
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = autoplay.main(["--seed", "1"])

        self.assertEqual(1, exit_code)
        self.assertIn("verified_won: False", output.getvalue())

    def test_autoplay_save_trace_only_when_solved_and_verified(self):
        game = two_step_home_game()
        moves = [Move(MoveType.COL_TO_HOME, 0), Move(MoveType.COL_TO_HOME, 0)]
        result = SolveResult(True, moves, 2, 2, 1, "won")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}\\trace.json"
            with patch("autoplay.FreeCellGame", return_value=game), patch(
                "autoplay.solve", return_value=result
            ), patch("autoplay.save_trace") as save_trace:
                output = io.StringIO()
                with redirect_stdout(output):
                    exit_code = autoplay.main([
                        "--seed", "1", "--save-trace", path, "--collapse-symmetries",
                        "--search-priority", "buried-first",
                    ])

        self.assertEqual(0, exit_code)
        save_trace.assert_called_once_with(
            path, 1, 10000, 200, result, collapse_symmetries=True, search_priority="buried-first", search_start_step=None,
        )

    def test_autoplay_save_trace_skips_unverified_solution(self):
        game = two_step_home_game()
        result = SolveResult(True, [], 1, 0, 0, "won")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = f"{tmpdir}\\trace.json"
            with patch("autoplay.FreeCellGame", return_value=game), patch(
                "autoplay.solve", return_value=result
            ), patch("autoplay.save_trace") as save_trace:
                output = io.StringIO()
                with redirect_stdout(output):
                    exit_code = autoplay.main(["--seed", "1", "--save-trace", path])

        self.assertEqual(1, exit_code)
        save_trace.assert_not_called()

    def test_autoplay_from_session_saves_a_trace_with_all_grouped_moves(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        prefix = game.clone().move_available_home_cards()
        self.assertEqual(2, len(prefix))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "game.json"
            target = root / "trace.json"
            save_session(source, seed, [Turn(game, prefix)])
            original = source.read_bytes()
            with redirect_stdout(io.StringIO()) as output:
                code = autoplay.main(["--resume", str(source), "--save-trace", str(target), "--collapse-symmetries"])
            trace = load_trace(target)
            with patch("autoplay.solve") as solve, redirect_stderr(io.StringIO()):
                self.assertEqual(1, autoplay.main(["--resume", str(source), "--save-trace", str(source)]))
            solve.assert_not_called()
            self.assertEqual(original, source.read_bytes())

        self.assertEqual(0, code)
        self.assertIn("search_start_step: 2", output.getvalue())
        self.assertEqual(2, trace["search_start_step"])
        self.assertEqual(list(prefix), moves_from_trace(trace)[:2])
        self.assertTrue(verify_trace(trace))

    def test_resume_rejects_a_trace_destination_linked_to_the_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source, alias = root / "game.json", root / "linked.json"
            save_session(source, 56, [])
            try:
                alias.hardlink_to(source)
            except OSError as exc:
                self.skipTest(f"hard links unavailable: {exc}")
            original = source.read_bytes()

            with patch("autoplay.solve") as solve, redirect_stderr(io.StringIO()) as error:
                self.assertEqual(1, autoplay.main(["--resume", str(source), "--save-trace", str(alias)]))

            solve.assert_not_called()
            self.assertIn("different path from --resume", error.getvalue())
            self.assertTrue(alias.samefile(source))
            self.assertEqual(original, source.read_bytes())


if __name__ == "__main__":
    unittest.main()
