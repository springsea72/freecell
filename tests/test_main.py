import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import main
from game_model import Card, FreeCellGame, Move, MoveType, Suit
from initial_branch_search import FoundationRoutedResult
from session_io import Turn, load_session, save_session
from solver import SolveResult, solve
from trace_io import save_trace


class CommandLineGameTests(unittest.TestCase):
    def test_positions_are_numbered_to_match_the_action_list(self):
        game = FreeCellGame(seed=56)
        move = Move(MoveType.COL_TO_HOME, 2)
        index = game.generate_legal_moves().index(move)
        with patch("builtins.input", return_value="q"), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(0, main.main(seed=56))
        lines = output.getvalue().splitlines()
        columns = lines.index("牌列")
        self.assertEqual([str(number) for number in range(8)], [item.strip() for item in lines[columns + 1].split("|")])
        self.assertIn("空当  0 [空]  1 [空]  2 [空]  3 [空]", lines)
        bottom_row = columns + 1 + len(game.columns[2])
        self.assertEqual(str(game.columns[2][-1]), lines[bottom_row].split("|")[2].strip())
        self.assertIn(f"{index}: {move}（A♠）", lines)

    def test_descriptions_identify_the_head_card_for_a_group_and_a_free_cell_card(self):
        columns = [[Card(Suit.CLUBS, 6), Card(Suit.HEARTS, 5)], [Card(Suit.DIAMONDS, 7)]] + [[] for _ in range(6)]
        game = FreeCellGame(deal=columns)
        game.free_cells[0] = Card(Suit.SPADES, 1)
        run = Move(MoveType.COL_TO_COL, 0, 1, count=2)
        home = Move(MoveType.FREE_TO_HOME, 0)
        self.assertIn(run, game.generate_legal_moves())
        self.assertIn(home, game.generate_legal_moves())
        self.assertEqual("列 0 → 列 1 x2（6♣ 起）", main.describe_move(game, run))
        self.assertEqual("空当 0 → 目标堆（A♠）", main.describe_move(game, home))

    def test_final_move_announces_victory(self):
        game = FreeCellGame(deal=[[Card(Suit.SPADES, 13)]] + [[] for _ in range(7)])
        for suit in Suit:
            count = 12 if suit == Suit.SPADES else 13
            game.home_cells[suit] = [Card(suit, rank) for rank in range(1, count + 1)]
        winning_move = next(
            index for index, move in enumerate(game.generate_legal_moves())
            if move.move_type == MoveType.COL_TO_HOME
        )
        output = io.StringIO()
        with patch("main.FreeCellGame", return_value=game), patch(
            "builtins.input", return_value=str(winning_move),
        ) as read, redirect_stdout(output):
            main.main()

        read.assert_called_once()
        self.assertTrue(game.is_won())
        self.assertIn("全部 52 张牌已归堆", output.getvalue())

    def test_interactive_victory_can_be_undone_and_replayed(self):
        seed = 56
        game = FreeCellGame(deal=[[Card(Suit.SPADES, 13)]] + [[] for _ in range(7)])
        for suit in Suit:
            count = 12 if suit == Suit.SPADES else 13
            game.home_cells[suit] = [Card(suit, rank) for rank in range(1, count + 1)]
        fresh = FreeCellGame(seed=seed)
        winning_move = str(game.generate_legal_moves().index(Move(MoveType.COL_TO_HOME, 0)))
        commands = [winning_move, "h", "u", winning_move, "r", "q"]

        with TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "replayed.json"
            with patch("main.FreeCellGame", side_effect=[game, fresh]), patch(
                "builtins.input", side_effect=commands,
            ) as read, patch("main.solve_with_continuation") as solve, redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=target, stay_on_win=True))
            saved_seed, saved_game, saved_history = load_session(target)

        solve.assert_not_called()
        self.assertEqual(len(commands), read.call_count)
        self.assertIn("获胜后可选", read.call_args_list[2].args[0])
        progress = [line for line in output.getvalue().splitlines() if line.startswith("归堆 ")]
        self.assertEqual(["归堆 51/52", "归堆 52/52", "归堆 52/52", "归堆 51/52", "归堆 52/52", "归堆 0/52"], progress)
        self.assertEqual(seed, saved_seed)
        self.assertEqual(fresh.state_key(), saved_game.state_key())
        self.assertEqual([], saved_history)

    def test_closed_input_exits_without_asking_again(self):
        output = io.StringIO()
        with patch("main.FreeCellGame", return_value=FreeCellGame(seed=1)), patch(
            "builtins.input", side_effect=[EOFError, "q"],
        ) as read, redirect_stdout(output):
            main.main()

        read.assert_called_once()
        self.assertIn("退出游戏", output.getvalue())

    def test_resuming_a_trace_reports_the_playback_entry_point(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "solution.json"
            result = solve(FreeCellGame(seed=56), 5000, collapse_symmetries=True)
            save_trace(path, 56, 5000, 200, result, collapse_symmetries=True)
            with patch("builtins.input") as read, redirect_stderr(io.StringIO()) as error:
                self.assertEqual(1, main.main(resume_path=path))

        read.assert_not_called()
        self.assertIn("这是解法 trace", error.getvalue())
        self.assertIn("replay.py", error.getvalue())

    def test_hints_keep_the_current_position_and_report_a_selectable_number(self):
        seed = 56
        initial = FreeCellGame(seed=seed)
        hint = Move(MoveType.COL_TO_HOME, 2)
        index = initial.generate_legal_moves().index(hint)
        solved = SolveResult(True, [hint], 1, 1, 1, "won")

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "game.json"
            with patch(
                "main.solve_with_continuation", side_effect=[KeyboardInterrupt, (solved, None), (solved, None)],
            ) as search, patch(
                "builtins.input", side_effect=["h", "h", "h", "h2", "h2", "q"],
            ), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=path))
            saved_seed, game, history = load_session(path)

        self.assertEqual(seed, saved_seed)
        self.assertEqual(initial.state_key(), game.state_key())
        self.assertEqual([], history)
        self.assertIn("已取消走牌提示", output.getvalue())
        self.assertEqual(4, output.getvalue().count(f"走牌提示：输入 {index}，{hint}（A♠）。"))
        self.assertEqual(1, output.getvalue().count("当前牌局状态"))
        self.assertEqual([5000, 5000, 10000], [call.args[1] for call in search.call_args_list])
        self.assertEqual("buried-first", search.call_args.kwargs["search_priority"])

    def test_hint_can_resume_after_alternate_search_and_resets_after_a_move(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        move = game.generate_legal_moves()[0]
        limited = SolveResult(False, [], 5000, 4999, 1, "max_nodes_exceeded")
        continuation = Mock()
        continuation.resume.return_value = SolveResult(True, [move], 6000, 6999, 1, "won")
        with patch(
            "main.solve_with_continuation", side_effect=[(limited, continuation), (limited, None), (limited, None)],
        ) as search, patch("builtins.input", side_effect=["h", "h", "h2", "h2", "h+", "h+", "0", "h+", "q"]), redirect_stdout(
            io.StringIO(),
        ) as output:
            self.assertEqual(0, main.main(seed=seed))

        continuation.resume.assert_called_once_with(10000)
        self.assertEqual([(5000, "default"), (10000, "buried-first"), (10000, "default")],
                         [(call.args[1], call.kwargs["search_priority"]) for call in search.call_args_list])
        self.assertEqual(2, output.getvalue().count(f"走牌提示：输入 0，{main.describe_move(game, move)}。"))
        self.assertEqual(2, output.getvalue().count("当前牌局状态"))

    def test_extended_hints_resume_the_selected_order_and_recover_from_cancellation(self):
        game = FreeCellGame(seed=56)
        legal = game.generate_legal_moves()
        before = game.state_key()
        limited = SolveResult(False, [], 10000, 9999, 10, "max_nodes_exceeded")
        won = SolveResult(True, [legal[0]], 10001, 10002, 10, "won")
        interrupted = Mock()
        interrupted.resume.side_effect = KeyboardInterrupt
        alternate = Mock()
        alternate.resume.return_value = won
        restarted = Mock()
        restarted.resume.return_value = won
        commands = ["h++", "h+", "h2", "h++", "h2+", "h+", "h++", "h2+", "q"]
        with patch(
            "main.solve_with_continuation",
            side_effect=[(limited, interrupted), (limited, alternate), (limited, restarted)],
        ) as search, patch("builtins.input", side_effect=commands), redirect_stdout(io.StringIO()) as output:
            self.assertEqual("q", main.read_play_command(game, legal, ""))

        self.assertEqual(before, game.state_key())
        self.assertEqual([(10000, "default"), (10000, "buried-first"), (10000, "default")],
                         [(call.args[1], call.kwargs["search_priority"]) for call in search.call_args_list])
        for pending in (interrupted, alternate, restarted):
            pending.resume.assert_called_once_with(12500)
        self.assertEqual(3, output.getvalue().count("走牌提示：输入 0"))
        self.assertIn("先用 h+，用完 10,000 节点后可继续该排序。", output.getvalue())
        self.assertIn("可输入 h++ 继续默认排序 或 h2+ 继续低牌优先，累计上限为 12,500 节点。", output.getvalue())
        self.assertIn("可先重新输入 h+，再继续该排序。", output.getvalue())

    def test_staged_hint_uses_the_branch_move_and_is_available_again_after_undo(self):
        seed = 3618
        initial = FreeCellGame(seed=seed)
        legal = initial.generate_legal_moves()
        branch, suffix = legal[:2]
        limited = SolveResult(False, [], 3750, 3749, 1, "max_nodes_exceeded")
        won = SolveResult(True, [suffix], 10, 12, 4, "won")
        stages = (limited, branch, won)
        commands = ["hs", "hs", "hs", "0", "hs", "u", "hs", "q"]

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "game.json"
            with patch("main.solve_staged_initial", side_effect=[KeyboardInterrupt, stages, stages]) as search, patch(
                "builtins.input", side_effect=commands,
            ), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=path))
            saved_seed, game, history = load_session(path)

        self.assertEqual(seed, saved_seed)
        self.assertEqual(initial.state_key(), game.state_key())
        self.assertEqual([], history)
        self.assertEqual(3, search.call_count)
        self.assertEqual(1, output.getvalue().count("已取消走牌提示"))
        self.assertEqual(1, output.getvalue().count("回到发牌起点后可用两阶段提示"))
        self.assertEqual(3, output.getvalue().count(f"走牌提示：输入 0，{main.describe_move(initial, branch)}。"))
        self.assertNotIn("走牌提示：输入 1，", output.getvalue())

    def test_tail_progress_hint_uses_the_branch_opening_and_resets_after_undo(self):
        seed = 3916
        initial = FreeCellGame(seed=seed)
        branch, suffix = initial.generate_legal_moves()[:2]
        limited = SolveResult(False, [], 3750, 3749, 1, "max_nodes_exceeded")
        won = SolveResult(True, [suffix], 10, 12, 4, "won")
        routed = FoundationRoutedResult(limited, 20, "heuristic_branch", won, branch)
        commands = ["ht", "ht", "ht", "0", "ht", "u", "ht", "q"]

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "game.json"
            with patch("main.solve_tail_progress_initial", side_effect=[KeyboardInterrupt, routed, routed]) as search, patch(
                "builtins.input", side_effect=commands,
            ), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=path))
            saved_seed, game, history = load_session(path)

        self.assertEqual(seed, saved_seed)
        self.assertEqual(initial.state_key(), game.state_key())
        self.assertEqual([], history)
        self.assertEqual(3, search.call_count)
        self.assertEqual(1, output.getvalue().count("已取消走牌提示"))
        self.assertEqual(1, output.getvalue().count("回到发牌起点后可用末段分流提示"))
        self.assertEqual(3, output.getvalue().count(f"走牌提示：输入 0，{main.describe_move(initial, branch)}。"))

    def test_tail_progress_hint_reuses_a_budget_miss_without_suggesting_the_branch(self):
        game = FreeCellGame(seed=4082)
        legal = game.generate_legal_moves()
        first = SolveResult(False, [], 3750, 3749, 1, "max_nodes_exceeded")
        fallback = SolveResult(False, [], 1250, 1249, 1, "max_nodes_exceeded")
        routed = FoundationRoutedResult(first, 20, "heuristic_branch", fallback, legal[0])
        with patch("main.solve_tail_progress_initial", return_value=routed) as search, patch(
            "builtins.input", side_effect=["ht", "ht", "q"],
        ), redirect_stdout(io.StringIO()) as output:
            self.assertEqual("q", main.read_play_command(game, legal, "", initial_deal=True))

        search.assert_called_once_with(game)
        self.assertEqual(2, output.getvalue().count("当前求解预算内未找到走牌提示。"))
        self.assertEqual(2, output.getvalue().count("可输入 h+ 加预算 或 h2 换排序，重试上限为 10,000 节点。"))
        self.assertNotIn("走牌提示：输入", output.getvalue())

    def test_tail_progress_retry_guidance_tracks_completed_and_cancelled_attempts(self):
        game = FreeCellGame(seed=4054)
        legal = game.generate_legal_moves()
        limited = SolveResult(False, [], 5000, 4999, 1, "max_nodes_exceeded")
        staged = FoundationRoutedResult(limited, 20, "heuristic_branch", limited, legal[0])
        continuation = Mock()
        continuation.resume.return_value = limited
        commands = ["h", "ht", "h2", "ht", "h2", "ht", "h+", "ht", "h2", "h+", "q"]

        with patch("main.solve_tail_progress_initial", return_value=staged) as routed, patch(
            "main.solve_with_continuation", side_effect=[(limited, continuation), KeyboardInterrupt, (limited, None)],
        ) as search, patch(
            "builtins.input", side_effect=commands,
        ), redirect_stdout(io.StringIO()) as output:
            self.assertEqual("q", main.read_play_command(game, legal, "", initial_deal=True))

        routed.assert_called_once_with(game)
        continuation.resume.assert_called_once_with(10000)
        self.assertEqual(["default", "buried-first", "buried-first"],
                         [call.kwargs["search_priority"] for call in search.call_args_list])
        self.assertEqual(1, output.getvalue().count("已取消走牌提示"))
        self.assertEqual([
            "可输入 h+ 加预算 或 h2 换排序，重试上限为 10,000 节点。",
            "可输入 h+ 加预算 或 h2 换排序，重试上限为 10,000 节点。",
            "可输入 h+ 加预算，重试上限为 10,000 节点。",
            "可输入 h+ 加预算，重试上限为 10,000 节点。",
        ], [line for line in output.getvalue().splitlines() if "重试上限" in line])

    def test_tail_progress_depth_limit_does_not_offer_more_nodes(self):
        game = FreeCellGame(seed=4054)
        legal = game.generate_legal_moves()
        limited = SolveResult(False, [], 3750, 3749, 1, "max_depth_exceeded")
        outcome = FoundationRoutedResult(limited, 20, "first_stage", limited)
        with patch("main.solve_tail_progress_initial", return_value=outcome), patch(
            "builtins.input", side_effect=["ht", "q"],
        ), redirect_stdout(io.StringIO()) as output:
            self.assertEqual("q", main.read_play_command(game, legal, "", initial_deal=True))

        self.assertIn("当前求解预算内未找到走牌提示。", output.getvalue())
        self.assertNotIn("重试上限", output.getvalue())

    def test_batch_home_moves_are_saved_and_undone_as_one_turn(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        start = game.clone()
        moves = game.move_available_home_cards()
        self.assertEqual(2, len(moves))
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            target = Path(tmpdir) / "updated.json"
            with patch("builtins.input", side_effect=["a", "a", "q"]), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=source))
            self.assertIn("已将 2 张牌归堆", output.getvalue())
            self.assertIn("当前没有可归堆的牌", output.getvalue())
            self.assertIn("归堆 0/52", output.getvalue())
            self.assertIn("归堆 2/52", output.getvalue())
            with patch("builtins.input", side_effect=["u", "q"]), redirect_stdout(io.StringIO()) as restored_output:
                self.assertEqual(0, main.main(resume_path=source, save_path=target))
            progress = [line for line in restored_output.getvalue().splitlines() if line.startswith("归堆 ")]
            self.assertEqual(["归堆 2/52", "归堆 0/52"], progress)
            saved_seed, saved_game, saved_history = load_session(target)
            original_seed, original_game, original_history = load_session(source)

        self.assertEqual(seed, saved_seed)
        self.assertEqual(start.state_key(), saved_game.state_key())
        self.assertEqual([], saved_history)
        self.assertEqual(seed, original_seed)
        self.assertEqual(game.state_key(), original_game.state_key())
        self.assertEqual(1, len(original_history))
        self.assertEqual(moves, original_history[0].moves)

    def test_invalid_action_numbers_keep_the_display_and_hint_cache_for_the_same_turn(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        move = Move(MoveType.COL_TO_HOME, 2)
        index = game.generate_legal_moves().index(move)
        solved = SolveResult(True, [move], 1, 1, 1, "won")
        commands = ["h", "invalid", "-1", "999999", "h", str(index), "q"]
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "game.json"
            with patch("main.solve_with_continuation", return_value=(solved, None)) as solver, patch(
                "builtins.input", side_effect=commands,
            ), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=path))
            stored_seed, stored_game, history = load_session(path)

        solver.assert_called_once()
        self.assertEqual(2, output.getvalue().count("当前牌局状态"))
        self.assertEqual(3, output.getvalue().count("无效编号，请重新输入"))
        self.assertEqual(2, output.getvalue().count(f"走牌提示：输入 {index}，{move}（A♠）。"))
        self.assertEqual(seed, stored_seed)
        self.assertEqual(1, stored_game.home_card_count())
        self.assertEqual([(move,)], [turn.moves for turn in history])

    def test_redo_restores_saved_turns_and_clears_after_a_new_move(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        start = game.clone()
        home_moves = game.move_available_home_cards()
        after_home = game.clone()
        second = game.generate_legal_moves()[0]
        self.assertTrue(game.apply_move(second))
        initial_moves = start.generate_legal_moves()
        branch = next(move for move in initial_moves if move.move_type == MoveType.COL_TO_FREE)
        expected_branch = start.clone()
        self.assertTrue(expected_branch.apply_move(branch))

        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            restored = Path(tmpdir) / "restored.json"
            branched = Path(tmpdir) / "branched.json"
            save_session(source, seed, [Turn(start, home_moves), Turn(after_home, (second,))])
            with patch("builtins.input", side_effect=["u", "u", "d", "d", "q"]), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(resume_path=source, save_path=restored))
            progress = [line for line in output.getvalue().splitlines() if line.startswith("归堆 ")]
            self.assertEqual(["归堆 2/52", "归堆 2/52", "归堆 0/52", "归堆 2/52", "归堆 2/52"], progress)
            self.assertEqual(source.read_bytes(), restored.read_bytes())

            commands = ["u", "u", str(initial_moves.index(branch)), "d", "q"]
            with patch("builtins.input", side_effect=commands), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(resume_path=source, save_path=branched))
            branched_seed, branched_game, history = load_session(branched)

        self.assertIn("没有可重做的操作", output.getvalue())
        self.assertEqual(seed, branched_seed)
        self.assertEqual(expected_branch.state_key(), branched_game.state_key())
        self.assertEqual([(branch,)], [turn.moves for turn in history])

    def test_safe_batch_home_is_saved_and_redone_as_one_turn(self):
        seed = 15
        initial = FreeCellGame(seed=seed)
        expected = initial.clone()
        moves = expected.move_available_home_cards(safe_only=True)
        self.assertEqual(2, len(moves))
        self.assertEqual(5, len(initial.clone().move_available_home_cards()))
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "new" / "sessions" / "safe.json"
            restored = Path(tmpdir) / "restored.json"
            with patch("builtins.input", side_effect=["s", "s", "q"]), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=seed, save_path=source))
            self.assertIn("已安全归堆 2 张牌", output.getvalue())
            self.assertIn("当前没有可安全归堆的牌", output.getvalue())

            saved_seed, saved, history = load_session(source)
            self.assertEqual(seed, saved_seed)
            self.assertEqual(expected.state_key(), saved.state_key())
            self.assertEqual([moves], [turn.moves for turn in history])
            with patch("builtins.input", side_effect=["u", "d", "q"]), redirect_stdout(io.StringIO()):
                self.assertEqual(0, main.main(resume_path=source, save_path=restored))
            self.assertEqual(source.read_bytes(), restored.read_bytes())

    def test_save_does_not_replace_an_existing_parent_file_with_a_directory(self):
        with TemporaryDirectory() as tmpdir:
            parent = Path(tmpdir) / "not_a_directory"
            parent.write_bytes(b"existing file")
            with patch("builtins.input", return_value="q"), redirect_stdout(io.StringIO()), redirect_stderr(
                io.StringIO(),
            ) as error:
                self.assertEqual(1, main.main(seed=15, save_path=parent / "game.json"))
            self.assertIn("保存牌局失败", error.getvalue())
            self.assertEqual(b"existing file", parent.read_bytes())

    def test_manual_save_then_continue_playing_preserves_the_saved_checkpoint(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "new" / "checkpoint.json"
            commands = ["a", "w", "", "w", str(path), "u", "q"]
            with patch("builtins.input", side_effect=commands), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(0, main.main(seed=56))
            seed, game, history = load_session(path)

        self.assertEqual(56, seed)
        self.assertEqual(2, game.home_card_count())
        self.assertEqual([2], [len(turn.moves) for turn in history])
        self.assertIn("已取消保存", output.getvalue())
        self.assertEqual(1, output.getvalue().count("牌局已保存"))
        progress = [line for line in output.getvalue().splitlines() if line.startswith("归堆 ")]
        self.assertEqual("归堆 0/52", progress[-1])

    def test_interactive_exit_can_choose_another_destination_after_save_failures(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parent = root / "occupied"
            parent.write_bytes(b"existing file")
            blocked = parent / "game.json"
            recovered = root / "backup" / "game.json"
            commands = ["a", "q", str(blocked), str(recovered)]
            with patch("builtins.input", side_effect=commands), redirect_stdout(io.StringIO()) as output, redirect_stderr(
                io.StringIO(),
            ) as error:
                self.assertEqual(0, main.main(seed=56, save_path=blocked, retry_save_on_exit=True))
            self.assertEqual(b"existing file", parent.read_bytes())
            seed, game, history = load_session(recovered)

        self.assertEqual(2, error.getvalue().count("保存牌局失败"))
        self.assertEqual(1, output.getvalue().count("牌局已保存"))
        self.assertEqual(56, seed)
        self.assertEqual(2, game.home_card_count())
        self.assertEqual([2], [len(turn.moves) for turn in history])

    def test_replay_a_saved_deal_only_after_confirmation(self):
        seed = 56
        game = FreeCellGame(seed=seed)
        start = game.clone()
        moves = game.move_available_home_cards()
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.json"
            cancelled = Path(tmpdir) / "cancelled.json"
            replayed = Path(tmpdir) / "replayed.json"
            save_session(source, seed, [Turn(start, moves)])
            original = source.read_bytes()

            for confirmation, target in (("n", cancelled), ("yes", replayed)):
                with patch("builtins.input", side_effect=["r", confirmation, "q"]), redirect_stdout(io.StringIO()):
                    self.assertEqual(0, main.main(resume_path=source, save_path=target))

            cancelled_seed, cancelled_game, cancelled_history = load_session(cancelled)
            replayed_seed, replayed_game, replayed_history = load_session(replayed)
            self.assertEqual(original, source.read_bytes())

        self.assertEqual(seed, cancelled_seed)
        self.assertEqual(game.state_key(), cancelled_game.state_key())
        self.assertEqual([moves], [turn.moves for turn in cancelled_history])
        self.assertEqual(seed, replayed_seed)
        self.assertEqual(start.state_key(), replayed_game.state_key())
        self.assertEqual([], replayed_history)


if __name__ == "__main__":
    unittest.main()
