import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import tkinter
except ImportError as exc:
    raise unittest.SkipTest(f"Tkinter unavailable: {exc}") from exc

import gui
from game_model import Card, FreeCellGame, Move, MoveType, Suit
from initial_branch_search import FoundationRoutedResult, OpeningBranchResult
from opening_retry import RESTART_FUSION, RESUME_SELECTED, OpeningRetryStage
from solver import SolveResult


def card(suit, value):
    return Card(suit, value)


def empty_deal():
    return [[] for _ in range(8)]


def one_move_game():
    game = FreeCellGame(deal=empty_deal())
    game.columns[0] = [card(Suit.SPADES, 1)]
    return game


def two_move_game():
    game = FreeCellGame(deal=empty_deal())
    game.columns[0] = [card(Suit.SPADES, 2), card(Suit.SPADES, 1)]
    return game


class FakeRoot:
    def __init__(self):
        self.callbacks = {}
        self.delays = {}
        self.cancelled = set()
        self.next_id = 0
        self.destroyed = False

    def after(self, delay, callback):
        self.next_id += 1
        after_id = f"after-{self.next_id}"
        self.callbacks[after_id] = callback
        self.delays[after_id] = delay
        return after_id

    def after_cancel(self, after_id):
        self.cancelled.add(after_id)

    def run(self, after_id):
        if after_id not in self.cancelled:
            self.callbacks[after_id]()

    def destroy(self):
        self.destroyed = True


class FakeVar:
    def __init__(self, value=""):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


class FakeButton:
    def __init__(self):
        self.kwargs = {}

    def config(self, **kwargs):
        self.kwargs.update(kwargs)


class FakeEvent:
    x = 20
    y = 100


def make_app(game):
    app = gui.GameGUI.__new__(gui.GameGUI)
    app.root = FakeRoot()
    app.fusion_routing = None
    app.fusion_tail_button = None
    app.fusion_two_stage_button = None
    app.original_queue_auto_check = None
    app.original_queue_auto_var = FakeVar(False)
    app.opening_retry_menu = None
    app.opening_retry_var = FakeVar(gui.MANUAL_OPENING_MODE)
    app.selected_opening_retry_button = None
    app.split_opening_retry_button = None
    app.original_queue_retry_button = None
    app.canvas = Mock()
    app.canvas.bbox.return_value = None
    app.canvas.winfo_width.return_value = gui.CANVAS_WIDTH
    app.canvas.winfo_height.return_value = gui.CANVAS_HEIGHT
    app.canvas.yview.return_value = (0.0, 1.0)
    app.game = game
    app.current_seed = 1
    app.seed_var = FakeVar("1")
    app.last_solve_result = None
    app.last_solve_seed = None
    app.last_solve_max_nodes = None
    app.last_solve_max_depth = None
    app.last_solve_search_priority = gui.DEFAULT_SEARCH_PRIORITY
    app.last_solve_search_start_step = None
    app.last_solve_trace_verified = False
    app.pending_solve_seed = 1
    app.pending_solve_start_key = game.state_key()
    app.history = []
    app.redo_history = []
    app.saved_session_moves = ()
    app.saved_session_path = None
    app.session_directory = None
    app.trace_directory = None
    app.loaded_trace = None
    app.playback_moves = []
    app.playback_index = 0
    app.playback_search_start_step = 0
    app.playback_intervention_step = None
    app.playback_trace_details = ""
    app.playback_running = False
    app.playback_paused = False
    app.completed_playback_turn = None
    app.solve_running = False
    app.solve_cancel_event = None
    app.solve_poll_id = None
    app.press_point = None
    app.pressed_selection = None
    app.click_selection = None
    app.drag_pointer = None
    app.drag_scroll_after_id = None
    app.retry_hint = None
    app.retry_priorities = ()
    app.retry_continuations = {}
    app.selected_opening_retry = None
    app.original_queue_retry = None
    app.playback_after_id = None
    app.playback_generation = 0
    app.status_var = FakeVar()
    app.playback_position_var = FakeVar()
    app.playback_progress_var = FakeVar(0)
    app.trace_details_var = FakeVar()
    app.trace_details_label = Mock()
    app.pause_loaded_trace_var = FakeVar(False)
    app.hint_move = None
    app.cached_solution = None
    app.playback_speed_var = FakeVar(gui.PLAYBACK_INTERVAL_MS)
    app.safe_home_button = FakeButton()
    app.solve_button = FakeButton()
    app.staged_solve_button = FakeButton()
    app.tail_progress_button = FakeButton()
    app.hint_button = FakeButton()
    app.retry_button = FakeButton()
    app.alternate_retry_button = FakeButton()
    app.pause_button = FakeButton()
    app.step_button = FakeButton()
    app.back_step_button = FakeButton()
    app.seek_step_button = FakeButton()
    app.search_start_button = FakeButton()
    app.intervention_button = FakeButton()
    app.playback_progress_scale = FakeButton()
    app.stop_button = FakeButton()
    app.save_trace_button = FakeButton()
    app.load_trace_button = FakeButton()
    app.render_calls = 0

    def render():
        app.render_calls += 1

    app.render = render
    return app


class GuiAutoplayTests(unittest.TestCase):
    def test_staged_worker_skips_fallback_when_cancelled_before_search_finishes(self):
        app = make_app(FreeCellGame(seed=3618))
        app.current_seed = 3618
        original = app.game.state_key()
        with patch("gui.threading.Thread") as thread:
            app.solve_staged_and_play()
        worker = thread.call_args.kwargs
        _, cancel_event, results, _ = worker["args"]
        app.stop_playback()
        app._solve_worker(*worker["args"], **worker["kwargs"])

        stages, continuation, error = results.get_nowait()
        first, move, fallback = stages
        self.assertTrue(cancel_event.is_set())
        self.assertEqual("cancelled", first.reason)
        self.assertEqual((None, None, None, None), (move, fallback, continuation, error))
        self.assertEqual(original, app.game.state_key())
        self.assertFalse(app.is_autoplay_active())
        self.assertFalse(app.can_save_current_trace())

    def test_startup_passes_seed_zero_to_the_desktop_window(self):
        with patch("gui.tk.Tk") as tk_root, patch("gui.GameGUI") as make_window:
            self.assertEqual(0, gui.main(["--seed", "0"]))

        make_window.assert_called_once_with(tk_root.return_value, seed=0, session=None, session_path=None)
        tk_root.return_value.mainloop.assert_called_once()

    def test_startup_passes_verified_fusion_routing_to_the_window(self):
        with patch("gui.load_fusion_routing") as load, patch("gui.tk.Tk") as root, patch("gui.GameGUI") as window:
            self.assertEqual(0, gui.main(["--seed", "4809", "--fusion-tail-routed", "verification.json"]))
        load.assert_called_once_with(Path("verification.json"))
        window.assert_called_once_with(root.return_value, seed=4809, session=None, session_path=None,
                                       fusion_routing=load.return_value)

    def test_startup_passes_the_loaded_session_path_to_the_window(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "played.json"
            gui.save_session(path, 56, [])
            with patch("gui.tk.Tk") as tk_root, patch("gui.GameGUI") as make_window:
                self.assertEqual(0, gui.main(["--resume", str(path)]))
            self.assertEqual(str(path), make_window.call_args.kwargs["session_path"])
            loaded_seed, _, _ = make_window.call_args.kwargs["session"]
            self.assertEqual(56, loaded_seed)
            tk_root.return_value.mainloop.assert_called_once()

    def test_startup_passes_the_loaded_trace_to_the_window(self):
        moves = [Move(MoveType.COL_TO_HOME, 0)] * 3
        trace = gui.PlayableTrace(Path("solutions/solved.json").absolute(), b"", 56, moves, 2, 2, "搜索记录")
        for selector, step in (("0", 0), ("search-start", 2), ("before-intervention", 1)):
            with self.subTest(selector=selector), patch(
                "gui.load_playable_trace", return_value=trace,
            ), patch("gui.tk.Tk"), patch("gui.GameGUI") as window:
                self.assertEqual(0, gui.main(["--trace", "solutions/solved.json", "--at-step", selector]))

            self.assertEqual(56, window.call_args.kwargs["seed"])
            window.return_value.play_loaded_trace.assert_called_once_with(trace, at_step=step)

    def test_startup_requires_a_matching_intervention_for_named_pause(self):
        trace = gui.PlayableTrace(Path("ordinary.json").absolute(), b"", 56, [], 0, None, "")
        with patch("gui.load_playable_trace", return_value=trace), patch("gui.tk.Tk") as tk_root:
            with redirect_stderr(io.StringIO()) as output:
                self.assertEqual(1, gui.main(["--trace", "ordinary.json", "--at-step", "before-intervention"]))

        tk_root.assert_not_called()
        self.assertIn("requires a valid recorded intervention", output.getvalue())

    def test_startup_rejects_invalid_session_or_trace_before_opening_a_window(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "invalid.json"
            path.write_text("{}", encoding="utf-8")
            for option, expected in (("--resume", "恢复牌局失败"), ("--trace", "加载 trace 失败"),
                                     ("--fusion-tail-routed", "加载融合分流失败")):
                with self.subTest(option=option):
                    with patch("gui.tk.Tk") as tk_root, redirect_stderr(io.StringIO()) as output:
                        self.assertEqual(1, gui.main([option, str(path)]))
                    tk_root.assert_not_called()
                    self.assertIn(expected, output.getvalue())

    def test_playback_legal_path_updates_state_and_status(self):
        app = make_app(one_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)

        app.start_playback([move])
        app.root.run(app.playback_after_id)

        self.assertFalse(app.playback_running)
        self.assertEqual(1, app.playback_index)
        self.assertEqual([card(Suit.SPADES, 1)], app.game.home_cells[Suit.SPADES])
        self.assertEqual(1, len(app.history))
        self.assertEqual(1, app.render_calls)

    def test_single_step_preserves_pause_and_resuming_uses_the_remaining_path(self):
        app = make_app(two_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        app.start_playback([move, move])
        cancelled_callback = app.playback_after_id
        self.assertEqual(gui.tk.DISABLED, app.step_button.kwargs["state"])

        app.toggle_playback_pause()
        self.assertEqual(gui.tk.NORMAL, app.step_button.kwargs["state"])
        app.step_playback_once()
        app.root.run(cancelled_callback)

        self.assertEqual(1, app.playback_index)
        self.assertEqual(1, len(app.history))
        self.assertTrue(app.playback_paused)
        self.assertIsNone(app.playback_after_id)
        self.assertEqual("已暂停", app.status_var.get())
        self.assertEqual("步号 1/2", app.playback_position_var.get())

        app.toggle_playback_pause()
        app.root.run(app.playback_after_id)
        self.assertEqual(2, len(app.history))
        self.assertFalse(app.playback_running)
        self.assertEqual(gui.tk.DISABLED, app.step_button.kwargs["state"])
        self.assertEqual("播放完成", app.status_var.get())

    def test_paused_rewind_stops_at_the_original_playback_position(self):
        game = two_move_game()
        game.columns[0].insert(0, card(Suit.SPADES, 3))
        app = make_app(game)
        move = Move(MoveType.COL_TO_HOME, 0)
        self.assertTrue(app.apply_gui_move(move))
        original_turn = app.history[0]
        playback_start = app.game.state_key()
        app.start_playback([move, move])
        app.toggle_playback_pause()
        app.step_playback_once()
        after_step = app.game.state_key()
        self.assertEqual(gui.tk.NORMAL, app.back_step_button.kwargs["state"])

        app.step_playback_back()
        app.step_playback_back()
        self.assertEqual(gui.tk.DISABLED, app.back_step_button.kwargs["state"])
        self.assertEqual(0, app.playback_index)
        self.assertIsNone(app.playback_after_id)
        self.assertTrue(app.playback_paused)
        self.assertEqual(playback_start, app.game.state_key())
        self.assertEqual([original_turn], app.history)
        app.step_playback_once()
        self.assertEqual(after_step, app.game.state_key())

        self.assertTrue(app.seek_playback(2))
        self.assertEqual(3, app.game.home_card_count())
        self.assertTrue(app.playback_paused)
        self.assertEqual(2, app.playback_index)
        self.assertTrue(app.seek_playback(0))
        self.assertEqual([original_turn], app.history)
        self.assertEqual(playback_start, app.game.state_key())

    def test_failed_seek_preserves_the_original_playback_position(self):
        app = make_app(two_move_game())
        first = Move(MoveType.COL_TO_HOME, 0)
        illegal = Move(MoveType.COL_TO_HOME, 1)
        app.start_playback([first, illegal], paused=True)
        original = app.game.state_key()

        self.assertFalse(app.seek_playback(2))
        self.assertFalse(app.seek_playback(-1))
        self.assertEqual(original, app.game.state_key())
        self.assertEqual([], app.history)
        self.assertEqual(0, app.playback_index)
        self.assertTrue(app.playback_paused)
        self.assertIn("第 2 步无法执行", app.status_var.get())

    def test_seek_dialog_freezes_automatic_playback_and_resumes_only_on_cancel(self):
        app = make_app(two_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        app.start_playback([move, move])
        pending = app.playback_after_id

        def cancel_dialog(*_args, **_kwargs):
            self.assertTrue(app.playback_paused)
            self.assertIsNone(app.playback_after_id)
            app.root.run(pending)
            self.assertEqual(0, app.playback_index)
            return None

        with patch("gui.simpledialog.askinteger", side_effect=cancel_dialog):
            app.choose_playback_step()
        resumed = app.playback_after_id
        self.assertIsNotNone(resumed)
        self.assertNotEqual(pending, resumed)
        self.assertFalse(app.playback_paused)
        app.root.run(resumed)
        self.assertEqual(1, app.playback_index)

        with patch("gui.simpledialog.askinteger", return_value=2):
            app.choose_playback_step()
        self.assertTrue(app.playback_paused)
        self.assertEqual(2, app.playback_index)
        self.assertIsNone(app.playback_after_id)

    def test_stop_playback_prevents_scheduled_callback_from_consuming_move(self):
        app = make_app(two_move_game())
        first_move = Move(MoveType.COL_TO_HOME, 0)
        second_move = Move(MoveType.COL_TO_HOME, 0)

        app.start_playback([first_move, second_move])
        scheduled = app.playback_after_id
        app.stop_playback()
        app.root.run(scheduled)

        self.assertFalse(app.playback_running)
        self.assertEqual(0, app.playback_index)
        self.assertEqual([], app.game.home_cells[Suit.SPADES])
        self.assertEqual([], app.history)

    def test_loaded_search_start_can_be_revisited_during_and_after_playback(self):
        app = make_app(two_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        details = "解法搜索 · 上限 1,250 节点 · 深度 199 · 默认排序"
        trace = gui.PlayableTrace(Path("search.json").absolute(), b"", 1, [move, move], 1, None, details)
        app.play_loaded_trace(trace)
        pending = app.playback_after_id

        self.assertEqual(details, app.trace_details_var.get())
        self.assertEqual(gui.tk.NORMAL, app.search_start_button.kwargs["state"])
        self.assertTrue(app.jump_to_search_start())
        app.root.run(pending)
        self.assertTrue(app.playback_paused)
        self.assertIsNone(app.playback_after_id)
        self.assertEqual(1, app.playback_index)
        self.assertEqual([(move,)], [turn.moves for turn in app.history])
        start = app.game.state_key()

        app.toggle_playback_pause()
        app.root.run(app.playback_after_id)
        self.assertFalse(app.playback_running)
        self.assertEqual(gui.tk.NORMAL, app.search_start_button.kwargs["state"])
        self.assertTrue(app.jump_to_search_start())
        self.assertEqual(start, app.game.state_key())
        self.assertEqual(1, app.playback_index)
        self.assertEqual(1, app.playback_search_start_step)
        self.assertEqual(details, app.trace_details_var.get())

        app.stop_playback()
        self.assertEqual("", app.trace_details_var.get())
        self.assertEqual(gui.tk.DISABLED, app.search_start_button.kwargs["state"])
        self.assertFalse(app.jump_to_search_start())

    def test_intervention_on_first_move_can_pause_at_zero_and_single_step(self):
        app = make_app(two_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        trace = gui.PlayableTrace(Path("policy.json").absolute(), b"", 1, [move, move], 0, 1, "")
        app.play_loaded_trace(trace)
        timer = app.playback_after_id

        self.assertEqual(gui.tk.NORMAL, app.intervention_button.kwargs["state"])
        self.assertEqual(gui.tk.DISABLED, app.search_start_button.kwargs["state"])
        self.assertTrue(app.jump_before_intervention())
        app.root.run(timer)
        self.assertTrue(app.playback_paused)
        self.assertEqual(0, app.playback_index)
        self.assertEqual([], app.history)
        app.step_playback_once()
        self.assertEqual(1, app.playback_index)
        self.assertEqual((move,), app.history[0].moves)
        self.assertTrue(app.playback_paused)

    def test_solve_failure_does_not_modify_game_state(self):
        app = make_app(one_move_game())
        app.solve_running = True
        token = app.playback_generation
        before = app.game.state_key()

        app.on_solve_finished(
            SolveResult(False, [], 1, 0, 0, "max_nodes_exceeded"),
            token,
        )

        self.assertFalse(app.solve_running)
        self.assertFalse(app.playback_running)
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)
        self.assertIn("max_nodes_exceeded", app.status_var.get())

    def test_playback_uses_game_apply_move(self):
        app = make_app(one_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        calls = []
        original_apply_move = app.game.apply_move

        def spy_apply_move(candidate):
            calls.append(candidate)
            return original_apply_move(candidate)

        app.game.apply_move = spy_apply_move

        app.start_playback([move])
        app.root.run(app.playback_after_id)

        self.assertEqual([move], calls)

    def test_undo_during_playback_stops_playback_and_invalidates_callback(self):
        app = make_app(two_move_game())
        first_move = Move(MoveType.COL_TO_HOME, 0)
        second_move = Move(MoveType.COL_TO_HOME, 0)

        app.start_playback([first_move, second_move])
        app.root.run(app.playback_after_id)
        stale_after_id = app.playback_after_id

        self.assertEqual([card(Suit.SPADES, 1)], app.game.home_cells[Suit.SPADES])
        self.assertEqual(1, app.playback_index)

        app.undo()
        app.root.run(stale_after_id)

        self.assertEqual([card(Suit.SPADES, 2), card(Suit.SPADES, 1)], app.game.columns[0])
        self.assertEqual([], app.game.home_cells[Suit.SPADES])
        self.assertFalse(app.playback_running)
        self.assertFalse(app.playback_paused)
        self.assertFalse(app.solve_running)
        self.assertEqual([], app.playback_moves)
        self.assertEqual(0, app.playback_index)
        self.assertEqual([], app.history)

    def test_undo_during_solve_stops_pending_solve_result(self):
        app = make_app(one_move_game())
        app.solve_running = True
        token = app.playback_generation
        before = app.game.state_key()

        with redirect_stdout(io.StringIO()):
            app.undo()
        app.on_solve_finished(
            SolveResult(True, [Move(MoveType.COL_TO_HOME, 0)], 1, 1, 1, "won"),
            token,
        )

        self.assertFalse(app.solve_running)
        self.assertFalse(app.playback_running)
        self.assertFalse(app.playback_paused)
        self.assertEqual([], app.playback_moves)
        self.assertEqual(0, app.playback_index)
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)

    def test_manual_input_is_ignored_while_autoplay_active(self):
        app = make_app(one_move_game())
        app.playback_running = True
        card_to_drag = app.game.columns[0][-1]
        app.pressed_selection = gui.SelectedCards((card_to_drag,), 0, from_free_cell=False)
        app.start_pos = (0, 0)
        before = app.game.state_key()

        app.on_click(FakeEvent())
        app.on_drag(FakeEvent())
        app.on_release(FakeEvent())
        app.on_right_click(FakeEvent())

        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)
        self.assertTrue(app.playback_running)

    def test_speed_changes_replace_a_running_timer_and_leave_paused_playback_idle(self):
        app = make_app(one_move_game())
        app.playback_running = True
        app.playback_speed_var.set(1000)
        app.schedule_next_playback_step()
        old_timer = app.playback_after_id

        app.playback_speed_var.set(350)
        app.change_playback_speed("350")

        self.assertIn(old_timer, app.root.cancelled)
        self.assertEqual(350, app.root.delays[app.playback_after_id])
        app.toggle_playback_pause()
        app.playback_speed_var.set(50)
        app.change_playback_speed("50")
        self.assertIsNone(app.playback_after_id)
        self.assertTrue(app.playback_paused)
        app.toggle_playback_pause()
        self.assertEqual(50, app.root.delays[app.playback_after_id])

    def test_solve_success_status_text_contains_stats(self):
        app = make_app(one_move_game())
        app.solve_running = True
        token = app.playback_generation
        result = SolveResult(
            True,
            [Move(MoveType.COL_TO_HOME, 0)],
            explored_nodes=7,
            generated_nodes=8,
            max_frontier=9,
            reason="won",
        )

        app.on_solve_finished(result, token)

        status = app.status_var.get()
        self.assertIn("solved", status)
        self.assertIn("reason=won", status)
        self.assertIn("explored_nodes=7", status)
        self.assertIn("generated_nodes=8", status)
        self.assertIn("max_frontier=9", status)
        self.assertIn("path length=1", status)

    def test_solve_failure_status_text_contains_stats(self):
        app = make_app(one_move_game())
        app.solve_running = True
        token = app.playback_generation
        result = SolveResult(
            False,
            [],
            explored_nodes=5000,
            generated_nodes=4999,
            max_frontier=120,
            reason="max_nodes_exceeded",
        )

        app.on_solve_finished(result, token)

        status = app.status_var.get()
        self.assertIn("failed", status)
        self.assertIn("reason=max_nodes_exceeded", status)
        self.assertIn("explored_nodes=5000", status)
        self.assertIn("generated_nodes=4999", status)
        self.assertIn("max_frontier=120", status)
        self.assertIn("path length=0", status)

    def test_hint_worker_shows_first_legal_move_without_applying_it(self):
        app = make_app(one_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        before = app.game.state_key()
        result = SolveResult(True, [move], 1, 1, 1, "won")
        app.last_solve_result = result

        with patch("gui.threading.Thread") as thread:
            app.request_hint()
        game_snapshot, cancel_event, results, max_nodes = thread.call_args.kwargs["args"]
        self.assertIsNot(game_snapshot, app.game)
        self.assertEqual(before, game_snapshot.state_key())
        self.assertIn("正在查找走牌提示", app.status_var.get())
        self.assertEqual(gui.tk.DISABLED, app.hint_button.kwargs["state"])

        first_poll = app.solve_poll_id
        app.root.run(first_poll)
        self.assertNotEqual(first_poll, app.solve_poll_id)
        with patch("gui.solve_with_continuation", return_value=(result, None)) as solve:
            app._solve_worker(game_snapshot, cancel_event, results, max_nodes)
        app.root.run(app.solve_poll_id)

        self.assertTrue(solve.call_args.kwargs["collapse_symmetries"])
        self.assertEqual(cancel_event.is_set, solve.call_args.kwargs["cancel_requested"])
        self.assertIn("将 A♠ 从第 1 列移到♠ 归堆", app.status_var.get())
        self.assertFalse(app.is_autoplay_active())
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)
        self.assertIs(result, app.last_solve_result)
        app.set_status("牌局已保存")
        self.assertIsNone(app.hint_move)
        with patch("gui.threading.Thread") as repeat:
            app.request_hint()
        repeat.assert_not_called()
        self.assertEqual(move, app.hint_move)

        self.assertTrue(app.apply_gui_move(move))
        self.assertEqual("空闲", app.status_var.get())
        self.assertIsNone(app.hint_move)
        app.canvas.delete.assert_called_with("move_hint")
        with patch.object(app, "_start_solve") as start:
            app.request_hint()
        start.assert_called_once_with(hint=True)

    def test_solve_and_play_reuses_successful_alternate_hint_only_on_the_same_board(self):
        app = make_app(one_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        original_state = app.game.state_key()
        result = SolveResult(True, [move], 6, 5, 2, "won")
        with patch("gui.threading.Thread") as thread:
            app._start_solve(
                hint=True, max_nodes=gui.GUI_RETRY_MAX_NODES, search_priority=gui.GUI_ALTERNATE_RETRY_PRIORITY,
            )
            thread.call_args.kwargs["args"][2].put((result, None, None))
            app.root.run(app.solve_poll_id)

            with patch.object(app, "verify_result_from_seed", return_value=True) as verify:
                app.solve_and_play()
            self.assertEqual(1, thread.call_count)
            verify.assert_called_once_with(result, app.current_seed, [], original_state)
            self.assertEqual(original_state, app.game.state_key())
            self.assertEqual([], app.history)
            self.assertTrue(app.playback_running)
            self.assertEqual([move], app.playback_moves)
            self.assertTrue(app.can_save_current_trace())
            self.assertEqual(gui.GUI_RETRY_MAX_NODES, app.last_solve_max_nodes)
            self.assertEqual(gui.GUI_ALTERNATE_RETRY_PRIORITY, app.last_solve_search_priority)

            app.root.run(app.playback_after_id)
            self.assertNotEqual(original_state, app.game.state_key())
            app.solve_and_play()
            self.assertEqual(2, thread.call_count)

    def test_regular_solve_is_reusable_for_hint_and_playback_after_undo(self):
        app = make_app(two_move_game())
        first_move = Move(MoveType.COL_TO_HOME, 0)
        result = SolveResult(True, [first_move, first_move], 3, 2, 1, "won")
        before = app.game.state_key()

        with patch("gui.threading.Thread") as thread, patch.object(app, "verify_result_from_seed", return_value=True):
            app.solve_and_play()
            thread.call_args.kwargs["args"][2].put((result, None, None))
            app.root.run(app.solve_poll_id)
            app.root.run(app.playback_after_id)
            app.stop_playback()
            self.assertNotEqual(before, app.game.state_key())
            app.undo()

            app.request_hint()
            self.assertEqual(first_move, app.hint_move)
            self.assertEqual(before, app.game.state_key())
            self.assertEqual([], app.history)
            app.solve_and_play()
            thread.assert_called_once()

        self.assertTrue(app.playback_running)
        self.assertEqual(0, app.playback_index)
        self.assertEqual(result.moves, app.playback_moves)
        self.assertIs(result, app.last_solve_result)
        self.assertTrue(app.can_save_current_trace())

    def test_hint_outlines_a_movable_run_and_the_last_card_of_the_target_column(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [card(Suit.SPADES, 11), card(Suit.HEARTS, 8), card(Suit.SPADES, 7)]
        game.columns[2] = [card(Suit.DIAMONDS, 12), card(Suit.CLUBS, 9)]
        app = make_app(game)
        move = Move(MoveType.COL_TO_COL, 0, 2, count=2)
        result = SolveResult(True, [move], 1, 1, 1, "won")

        app.on_hint_finished(result, app.playback_generation)

        self.assertEqual(move, app.hint_move)
        source, target = app.canvas.create_rectangle.call_args_list
        self.assertEqual((18, 125, 82, 236), source.args)
        self.assertEqual((178, 125, 242, 209), target.args)
        self.assertIn("dash", target.kwargs)
        self.assertEqual(("move_hint", "hint_source"), source.kwargs["tags"])
        self.assertEqual("move_hint", target.kwargs["tags"])

    def test_hint_marks_the_first_empty_free_cell_or_the_matching_foundation(self):
        game = one_move_game()
        game.free_cells[0] = card(Suit.HEARTS, 1)
        app = make_app(game)

        for move, expected_target in (
            (Move(MoveType.COL_TO_FREE, 0), (98, 18, 162, 102)),
            (Move(MoveType.FREE_TO_HOME, 0), (478, 18, 542, 102)),
        ):
            with self.subTest(move=move):
                result = SolveResult(True, [move], 1, 1, 1, "won")
                app.on_hint_finished(result, app.playback_generation)
                self.assertEqual(expected_target, app.canvas.create_rectangle.call_args.args)

    def test_drag_uses_board_coordinates_after_scrolling(self):
        app = make_app(one_move_game())
        moved_card = app.game.columns[0][-1]
        app.card_widgets = {moved_card: (1, 2)}
        app.canvas.canvasx.side_effect = lambda x: x
        app.canvas.canvasy.side_effect = lambda y: y + 60

        app.on_click(SimpleNamespace(x=30, y=50))
        self.assertEqual(moved_card, app.selected_card)
        app.on_drag(SimpleNamespace(x=110, y=70))
        app.on_release(SimpleNamespace(x=110, y=70))

        app.canvas.move.assert_any_call(1, 80, 20)
        self.assertEqual([], app.game.columns[0])
        self.assertEqual([moved_card], app.game.columns[1])
        self.assertEqual((Move(MoveType.COL_TO_COL, 0, 1),), app.history[-1].moves)

    def test_hint_scrolls_to_source_if_both_outlines_do_not_fit(self):
        app = make_app(one_move_game())
        bounds = {"move_hint": (18, 18, 462, 340), "hint_source": (18, 256, 82, 340)}
        app.canvas.bbox.side_effect = bounds.get
        app.canvas.winfo_height.return_value = 240
        app.canvas.canvasy.return_value = 0
        app.canvas.cget.return_value = "0 0 700 500"

        app._reveal_hint()

        app.canvas.yview_moveto.assert_called_once_with((340 - 240 + gui.BOARD_PADDING) / 500)

    def test_drag_edge_scroll_follows_the_pointer_and_stops_on_release(self):
        app = make_app(one_move_game())
        moved_card = app.game.columns[0][-1]
        app.card_widgets = {moved_card: (1, 2)}
        app.canvas.canvasx.side_effect = lambda x: x
        app.canvas.canvasy.side_effect = lambda y: y + 60
        app.canvas.yview.return_value = (0.1, 0.9)
        app.on_click(SimpleNamespace(x=30, y=50))
        app.on_drag(SimpleNamespace(x=30, y=15))
        first_scroll = app.drag_scroll_after_id
        self.assertIsNotNone(first_scroll)

        app.canvas.canvasy.side_effect = lambda y: y + 40
        app.root.run(first_scroll)

        app.canvas.yview_scroll.assert_called_once_with(-1, "units")
        app.canvas.move.assert_any_call(1, 0, -20)
        next_scroll = app.drag_scroll_after_id
        self.assertIsNotNone(next_scroll)
        app.on_release(SimpleNamespace(x=30, y=15))
        app.root.run(next_scroll)

        self.assertIn(next_scroll, app.root.cancelled)
        self.assertIsNone(app.drag_scroll_after_id)
        self.assertEqual(1, app.canvas.yview_scroll.call_count)

    def test_drop_below_the_visible_canvas_cancels_the_move(self):
        app = make_app(one_move_game())
        source = app.game.columns[0][-1]
        before = app.game.state_key()
        app.card_widgets = {source: (1, 2)}
        app.canvas.winfo_height.return_value = 247
        app.canvas.canvasx.side_effect = lambda x: x
        app.canvas.canvasy.side_effect = lambda y: y

        app.on_click(SimpleNamespace(x=30, y=115))
        app.on_drag(SimpleNamespace(x=110, y=150))
        app.on_release(SimpleNamespace(x=110, y=255))

        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)
        self.assertIsNone(app.selected_card)
        self.assertIsNone(app.start_pos)
        self.assertEqual(1, app.render_calls)

    def test_selection_requires_the_full_tail_of_the_column(self):
        game = FreeCellGame(deal=empty_deal())
        game.columns[0] = [
            card(Suit.HEARTS, 8), card(Suit.SPADES, 7), card(Suit.DIAMONDS, 4), card(Suit.CLUBS, 3),
        ]
        game.columns[1] = [card(Suit.SPADES, 5)]
        app = make_app(game)
        app.card_widgets = {card: (1, 2) for card in game.columns[0]}
        app.canvas.canvasx.side_effect = lambda x: x
        app.canvas.canvasy.side_effect = lambda y: y
        before = game.state_key()

        app.on_click(SimpleNamespace(x=30, y=115))
        app.on_drag(SimpleNamespace(x=110, y=140))
        app.on_release(SimpleNamespace(x=110, y=140))

        self.assertEqual(before, game.state_key())
        self.assertEqual([], app.history)

    def test_retry_uses_larger_budget_and_preserves_requested_action(self):
        for hint in (False, True):
            with self.subTest(hint=hint):
                app = make_app(one_move_game())
                move = Move(MoveType.COL_TO_HOME, 0)
                result = SolveResult(True, [move], 6, 5, 2, "won")
                continuation = Mock()
                continuation.resume.return_value = result
                with patch("gui.threading.Thread") as thread:
                    request = app.request_hint if hint else app.solve_and_play
                    request()
                    _, _, results, max_nodes = thread.call_args.kwargs["args"]
                    self.assertEqual(gui.GUI_SOLVE_MAX_NODES, max_nodes)
                    results.put((SolveResult(False, [], 5000, 4999, 20, "max_nodes_exceeded"), continuation, None))
                    app.root.run(app.solve_poll_id)
                    self.assertEqual(gui.tk.NORMAL, app.retry_button.kwargs["state"])
                    self.assertEqual(gui.tk.NORMAL, app.alternate_retry_button.kwargs["state"])
                    self.assertEqual("默认续搜 10,000 节点", app.retry_button.kwargs["text"])
                    self.assertEqual("低牌重搜 10,000 节点", app.alternate_retry_button.kwargs["text"])

                    if hint:
                        app.set_status("牌局已保存")
                        app.request_hint(FakeEvent())
                        self.assertEqual(1, thread.call_count)
                        self.assertIs(continuation, app.retry_continuations[gui.DEFAULT_SEARCH_PRIORITY])
                        self.assertIn("可用 10,000 节点重试", app.status_var.get())
                    app.retry_search(FakeEvent())
                    action = "正在查找走牌提示" if hint else "求解中"
                    self.assertEqual(f"{action} · 默认排序 · 继续暂停队列（累计上限 10,000 节点）…",
                                     app.status_var.get())
                    worker = thread.call_args.kwargs
                    self.assertEqual(gui.GUI_RETRY_MAX_NODES, worker["args"][-1])
                    self.assertEqual(gui.tk.DISABLED, app.retry_button.kwargs["state"])
                    self.assertEqual(gui.tk.DISABLED, app.alternate_retry_button.kwargs["state"])

                with patch("gui.solve") as solve:
                    app._solve_worker(*worker["args"], **worker["kwargs"])
                with patch.object(app, "verify_result_from_seed", return_value=True):
                    app.root.run(app.solve_poll_id)

                solve.assert_not_called()
                continuation.resume.assert_called_once_with(
                    gui.GUI_RETRY_MAX_NODES, cancel_requested=worker["args"][1].is_set, on_pause=None,
                )
                self.assertEqual({}, app.retry_continuations)
                self.assertEqual(hint, app.hint_move is not None)
                self.assertEqual(not hint, app.playback_running)
                if not hint:
                    self.assertEqual(gui.GUI_RETRY_MAX_NODES, app.last_solve_max_nodes)

    def test_retry_is_cleared_when_board_changes(self):
        for operation in ("move", "undo", "new_deal", "stop"):
            with self.subTest(operation=operation):
                app = make_app(one_move_game())
                move = Move(MoveType.COL_TO_HOME, 0)
                if operation == "undo":
                    app.apply_gui_move(move)
                app.retry_hint = False
                app.retry_priorities = (gui.DEFAULT_SEARCH_PRIORITY,)
                app.retry_continuations = {gui.GUI_ALTERNATE_RETRY_PRIORITY: object()}
                app.update_playback_controls()
                self.assertEqual(gui.tk.NORMAL, app.retry_button.kwargs["state"])

                if operation == "move":
                    app.apply_gui_move(move)
                elif operation == "undo":
                    app.undo()
                elif operation == "new_deal":
                    app._reset_game(2)
                else:
                    app.stop_playback()

                self.assertIsNone(app.retry_hint)
                self.assertEqual({}, app.retry_continuations)
                self.assertEqual(gui.tk.DISABLED, app.retry_button.kwargs["state"])
                self.assertEqual(gui.tk.DISABLED, app.alternate_retry_button.kwargs["state"])
                with patch("gui.threading.Thread") as thread:
                    app.retry_search()
                    app.retry_search(search_priority=gui.GUI_ALTERNATE_RETRY_PRIORITY)
                thread.assert_not_called()

    def test_failing_retry_leaves_the_other_order_and_solution_uses_its_priority(self):
        app = make_app(one_move_game())
        limit = SolveResult(False, [], 5000, 4999, 20, "max_nodes_exceeded")
        move = Move(MoveType.COL_TO_HOME, 0)
        win = SolveResult(True, [move], 6, 5, 2, "won")
        with patch("gui.threading.Thread") as thread:
            app.solve_and_play()
            thread.call_args.kwargs["args"][2].put((limit, object(), None))
            app.root.run(app.solve_poll_id)
            app.retry_search()
            thread.call_args.kwargs["args"][2].put((limit, None, None))
            app.root.run(app.solve_poll_id)
            self.assertEqual(gui.tk.DISABLED, app.retry_button.kwargs["state"])
            self.assertEqual(gui.tk.NORMAL, app.alternate_retry_button.kwargs["state"])
            app.retry_search_with_alternate_priority(FakeEvent())
            worker = thread.call_args.kwargs

        with patch("gui.solve_with_continuation", return_value=(win, None)) as solve:
            app._solve_worker(*worker["args"], **worker["kwargs"])
        with patch.object(app, "verify_result_from_seed", return_value=True):
            app.root.run(app.solve_poll_id)
        self.assertEqual(gui.GUI_ALTERNATE_RETRY_PRIORITY, solve.call_args.kwargs["search_priority"])
        self.assertEqual(gui.GUI_ALTERNATE_RETRY_PRIORITY, app.last_solve_search_priority)
        self.assertTrue(app.playback_running)
        self.assertEqual((), app.retry_priorities)

    def test_failed_alternate_retry_preserves_default_continuation(self):
        app = make_app(one_move_game())
        continuation = object()
        limit = SolveResult(False, [], 5000, 4999, 20, "max_nodes_exceeded")
        with patch("gui.threading.Thread") as thread:
            app.request_hint()
            thread.call_args.kwargs["args"][2].put((limit, continuation, None))
            app.root.run(app.solve_poll_id)
            app.retry_search(search_priority=gui.GUI_ALTERNATE_RETRY_PRIORITY)
            self.assertIsNone(thread.call_args.kwargs["kwargs"]["continuation"])
            thread.call_args.kwargs["args"][2].put((limit, None, None))
            app.root.run(app.solve_poll_id)
            self.assertEqual((gui.DEFAULT_SEARCH_PRIORITY,), app.retry_priorities)
            app.request_hint(FakeEvent())
            self.assertEqual(2, thread.call_count)
            self.assertEqual((gui.DEFAULT_SEARCH_PRIORITY,), app.retry_priorities)
            app.retry_search()
            self.assertIs(continuation, thread.call_args.kwargs["kwargs"]["continuation"])

    def test_stopped_two_stage_result_cannot_start_an_automatic_extension(self):
        app = make_app(FreeCellGame(seed=1))
        app.fusion_routing = Mock()
        app.original_queue_auto_var.set(True)
        first = SolveResult(False, [], 3750, 3749, 20, "max_nodes_exceeded", expanded_nodes=2300)
        limit = SolveResult(False, [], 5000, 4999, 20, "max_nodes_exceeded", expanded_nodes=2600)
        queue = Mock()
        routed = FoundationRoutedResult(first, 24, "continuation", limit, continuation=queue)
        progress = gui.OriginalQueueProgress(24, 40, True, False)
        with patch("gui.threading.Thread") as worker:
            app.solve_fusion_two_stage_and_play()
            token = app.playback_generation
            results = worker.call_args.kwargs["args"][2]
            results.put((gui.RoutedOriginalQueueProgress(routed, progress), None, None))
            app.stop_playback()
            app._poll_solve_result(results, token, False, 3750, gui.DEFAULT_SEARCH_PRIORITY, (), {},
                                   initial_mode="fusion_two_stage")

        worker.assert_called_once()
        queue.resume.assert_not_called()
        self.assertFalse(app.is_autoplay_active())
        self.assertEqual({}, app.retry_continuations)

    def test_original_queue_retry_keeps_the_other_priority_at_its_current_budget(self):
        app = make_app(FreeCellGame(seed=1))
        first = SolveResult(False, [], 3750, 3749, 20, "max_nodes_exceeded", expanded_nodes=2300)
        limit = SolveResult(False, [], 5000, 4999, 20, "max_nodes_exceeded", expanded_nodes=2600)
        default_queue, alternate_queue = Mock(), Mock()
        routed = FoundationRoutedResult(first, 24, "continuation", limit, continuation=default_queue)
        app.on_tail_progress_solve_finished(routed, app.playback_generation, allow_opening_retry=True)
        self.assertTrue(app._can_retry_original_queue())

        with patch("gui.threading.Thread") as thread:
            app.retry_search_with_alternate_priority()
            thread.call_args.kwargs["args"][2].put((limit, alternate_queue, None))
            app.root.run(app.solve_poll_id)
            self.assertTrue(app._can_retry_original_queue())
            app.retry_original_queue()
            args, options = thread.call_args.kwargs["args"], thread.call_args.kwargs["kwargs"]
            self.assertEqual(6250, args[3])
            self.assertIs(default_queue, options["continuation"])
            exhausted = SolveResult(False, [], 6250, 6249, 22, "max_nodes_exceeded", expanded_nodes=2800)
            args[2].put((exhausted, default_queue, None))
            app.root.run(app.solve_poll_id)

        self.assertFalse(app._can_retry_original_queue())
        self.assertEqual(10000, app._retry_node_limit(gui.DEFAULT_SEARCH_PRIORITY))
        self.assertEqual(12500, app._retry_node_limit(gui.GUI_ALTERNATE_RETRY_PRIORITY))
        self.assertIs(default_queue, app.retry_continuations[gui.DEFAULT_SEARCH_PRIORITY])
        self.assertIs(alternate_queue, app.retry_continuations[gui.GUI_ALTERNATE_RETRY_PRIORITY])

    def test_tail_retry_requires_a_current_search_that_exhausted_its_node_budget(self):
        for reason, stale, retained, expected in (
            ("max_nodes_exceeded", False, False, gui.tk.NORMAL),
            ("max_nodes_exceeded", False, True, gui.tk.NORMAL),
            ("max_nodes_exceeded", True, True, gui.tk.DISABLED),
            ("max_depth_exceeded", False, False, gui.tk.DISABLED),
            ("cancelled", False, False, gui.tk.DISABLED),
        ):
            with self.subTest(reason=reason, stale=stale, retained=retained):
                app = make_app(FreeCellGame(seed=4005))
                app.update_playback_controls()
                first = SolveResult(False, [], 3750, 3749, 20, "max_nodes_exceeded", expanded_nodes=2300)
                final = SolveResult(False, [], 5000, 4999, 20, reason, expanded_nodes=2600)
                continuation = Mock() if retained else None
                routed = FoundationRoutedResult(first, 24, "continuation", final, continuation=continuation)
                app.on_tail_progress_solve_finished(routed, app.playback_generation - int(stale))

                self.assertEqual(expected, app.retry_button.kwargs["state"])
                self.assertEqual(expected, app.alternate_retry_button.kwargs["state"])
                queued = {gui.DEFAULT_SEARCH_PRIORITY: continuation} if retained and not stale else {}
                self.assertEqual(queued, app.retry_continuations)

    def test_two_stage_button_uses_the_selected_probe_budget_in_playback(self):
        app = make_app(two_move_game())
        app.fusion_routing = Mock()
        app.fusion_tail_button = FakeButton()
        app.fusion_two_stage_button = FakeButton()
        move = Move(MoveType.COL_TO_HOME, 0)
        first = SolveResult(False, [], 3750, 3749, 20, "max_nodes_exceeded", expanded_nodes=2300)
        final = SolveResult(True, [move], 7, 12, 5, "won", expanded_nodes=7)
        branch = OpeningBranchResult(final, move, "continuation", 1250, 1080, 23)
        routed = FoundationRoutedResult(first, 24, "model_branch", final, move, opening_branch=branch)
        with patch("gui.threading.Thread") as worker:
            app.solve_fusion_two_stage_and_play()
        self.assertEqual(gui.tk.DISABLED, app.fusion_two_stage_button.kwargs["state"])
        self.assertEqual(gui.tk.DISABLED, app.fusion_tail_button.kwargs["state"])
        call = worker.call_args.kwargs
        with patch("gui.solve_tail_progress_initial", return_value=routed) as search:
            app._solve_worker(*call["args"], **call["kwargs"])
        opening_search = search.call_args.kwargs["opening_search"]
        opening_search(app.game, cancel_requested=None)
        app.fusion_routing.search_opening.assert_called_once_with(
            app.game, cancel_requested=None, retain_continuation=True,
        )
        self.assertTrue(search.call_args.kwargs["retain_continuation"])
        with patch.object(app, "verify_result_from_seed", return_value=True):
            app.root.run(app.solve_poll_id)
        self.assertEqual([move, move], app.playback_moves)
        self.assertEqual((1080, 199, 1),
                         (app.last_solve_max_nodes, app.last_solve_max_depth, app.last_solve_search_start_step))
        self.assertIn("共分配 1,250 节点", app.status_var.get())
        self.assertIn("共展开 2,323 节点", app.status_var.get())

    def test_selected_opening_retry_requires_the_two_stage_budget_limited_queue(self):
        for allow, reason, limit, retained, enabled in (
            (True, "max_nodes_exceeded", 1080, True, True),
            (False, "max_nodes_exceeded", 1080, True, False),
            (True, "max_nodes_exceeded", 1080, False, False),
            (True, "max_nodes_exceeded", None, True, False),
            (True, "max_depth_exceeded", 1080, True, False),
        ):
            with self.subTest(allow=allow, reason=reason, limit=limit, retained=retained):
                app = make_app(FreeCellGame(seed=1))
                move = app.game.generate_legal_moves()[0]
                first = SolveResult(False, [], 3750, 3749, 20, "max_nodes_exceeded", expanded_nodes=2300)
                final = SolveResult(False, [], 1080, 1079, 20, reason, expanded_nodes=800)
                continuation = Mock() if retained else None
                branch = OpeningBranchResult(final, move, "continuation", 1250, limit, 920, continuation)
                routed = FoundationRoutedResult(first, 24, "model_branch", final, move, opening_branch=branch)

                app.on_tail_progress_solve_finished(routed, app.playback_generation, allow_opening_retry=allow)

                self.assertEqual(enabled, app._can_retry_selected_opening())
                retry = app.selected_opening_retry
                if enabled:
                    self.assertIs(continuation, retry.continuation)
                    self.assertEqual((move, 2330, 2420), (retry.move, retry.max_nodes, retry.other_expanded))
                    app.current_seed += 1
                    self.assertFalse(app._can_retry_selected_opening())
                else:
                    self.assertIsNone(retry)

    def test_stopped_two_stage_result_cannot_start_short_opening_retry(self):
        app = make_app(FreeCellGame(seed=1))
        app.fusion_routing = Mock()
        app.opening_retry_var.set(gui.SHORT_OPENING_MODE)
        move = app.game.generate_legal_moves()[0]
        first = SolveResult(False, [], 3750, 3749, 20, "max_nodes_exceeded")
        limit = SolveResult(False, [], 1080, 1079, 20, "max_nodes_exceeded")
        queue = Mock()
        branch = OpeningBranchResult(limit, move, "continuation", 1250, 1080, 920, queue)
        routed = FoundationRoutedResult(first, 24, "model_branch", limit, move, opening_branch=branch)
        with patch("gui.threading.Thread") as worker:
            app.solve_fusion_two_stage_and_play()
            token = app.playback_generation
            results = worker.call_args.kwargs["args"][2]
            results.put((routed, None, None))
            app.stop_playback()
            app._poll_solve_result(results, token, False, 3750, gui.DEFAULT_SEARCH_PRIORITY, (), {},
                                   initial_mode="fusion_two_stage")

        worker.assert_called_once()
        queue.resume.assert_not_called()
        self.assertIsNone(app.selected_opening_retry)
        self.assertFalse(app.is_autoplay_active())

    def test_split_retry_fusion_win_uses_the_fused_move_and_budget(self):
        app = make_app(FreeCellGame(seed=1))
        selected, fused = app.game.generate_legal_moves()[:2]
        paused = SolveResult(False, [], 1080, 1079, 20, "max_nodes_exceeded", expanded_nodes=20)
        resumed = SolveResult(False, [], 1780, 1779, 20, "max_nodes_exceeded", expanded_nodes=30)
        won = SolveResult(True, [], 7, 12, 5, "won", expanded_nodes=7)
        branch = OpeningBranchResult(paused, selected, "continuation", 1250, 1080, 30, Mock())
        retry = gui.SelectedOpeningRetry(1, app.game.state_key(), branch, 100)
        stages = (
            OpeningRetryStage(RESUME_SELECTED, selected, 1780, 700, 10, resumed),
            OpeningRetryStage(RESTART_FUSION, fused, 550, 550, 7, won),
        )
        results = SimpleQueue()
        results.put((stages, None, None))

        with patch.object(app, "on_solve_finished") as finish:
            app._poll_solve_result(
                results, app.playback_generation, False, 2330, gui.DEFAULT_SEARCH_PRIORITY, (), {},
                opening_retry=retry, opening_retry_mode=gui.SPLIT_OPENING_MODE,
            )

        args, kwargs = finish.call_args
        self.assertEqual((won, app.playback_generation, 550), args)
        self.assertEqual((fused,), kwargs["search_prefix"])
        self.assertEqual(199, kwargs["max_depth"])
        self.assertEqual(137, kwargs["total_expanded"])

    def test_retry_is_not_offered_after_deeper_search_or_depth_limit(self):
        for max_nodes, reason in (
            (gui.GUI_RETRY_MAX_NODES, "max_nodes_exceeded"),
            (gui.GUI_SOLVE_MAX_NODES, "max_depth_exceeded"),
        ):
            with self.subTest(reason=reason):
                app = make_app(one_move_game())
                with patch("gui.threading.Thread") as thread:
                    app._start_solve(max_nodes=max_nodes)
                _, _, results, _ = thread.call_args.kwargs["args"]
                results.put((SolveResult(False, [], 1, 1, 1, reason), None, None))
                app.root.run(app.solve_poll_id)
                self.assertEqual(gui.tk.DISABLED, app.retry_button.kwargs["state"])

    def test_escape_stops_search_and_ignores_stale_hint_result(self):
        app = make_app(one_move_game())
        with patch("gui.threading.Thread"):
            app.request_hint()
        token = app.playback_generation
        cancel_event = app.solve_cancel_event
        poll = app.solve_poll_id

        app.cancel_current_action(FakeEvent())
        app.root.run(poll)
        app.on_hint_finished(SolveResult(True, [Move(MoveType.COL_TO_HOME, 0)], 1, 1, 1, "won"), token)

        self.assertTrue(cancel_event.is_set())
        self.assertIn(poll, app.root.cancelled)
        self.assertEqual("空闲", app.status_var.get())
        self.assertIsNone(app.hint_move)

    def test_cancelled_extended_retry_does_not_publish_a_late_result(self):
        app = make_app(one_move_game())
        initial = app.game.state_key()
        app.retry_hint = True
        app.retry_continuations = {gui.GUI_ALTERNATE_RETRY_PRIORITY: Mock()}
        with patch("gui.threading.Thread") as thread:
            app.retry_search_with_alternate_priority()
            _, cancel_event, results, max_nodes = thread.call_args.kwargs["args"]
        self.assertEqual(gui.GUI_EXTENDED_MAX_NODES, max_nodes)
        poll = app.solve_poll_id
        app.cancel_current_action(FakeEvent())
        results.put((SolveResult(True, [Move(MoveType.COL_TO_HOME, 0)], 1, 1, 1, "won"), None, None))
        app.root.callbacks[poll]()
        self.assertTrue(cancel_event.is_set())
        self.assertEqual({}, app.retry_continuations)
        self.assertEqual(initial, app.game.state_key())
        self.assertIsNone(app.hint_move)
        self.assertFalse(app.playback_running)

    def test_close_window_cancels_pending_search(self):
        app = make_app(one_move_game())
        with patch("gui.threading.Thread"):
            app.solve_and_play()
        cancel_event = app.solve_cancel_event
        poll = app.solve_poll_id

        app.close_window()

        self.assertTrue(cancel_event.is_set())
        self.assertIn(poll, app.root.cancelled)
        self.assertTrue(app.root.destroyed)

    def test_close_window_distinguishes_an_edited_branch_from_the_saved_history(self):
        app = make_app(FreeCellGame(seed=56))
        app._reset_game(56)
        first, alternative = app.game.generate_legal_moves()[:2]
        self.assertTrue(app.apply_gui_move(first))

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "game.json"
            with patch("gui.filedialog.asksaveasfilename", return_value=str(path)):
                self.assertTrue(app.save_current_session())
            original = path.read_bytes()
            app.undo()
            self.assertTrue(app.apply_gui_move(alternative))

            with patch("gui.messagebox.askyesnocancel", side_effect=[None, False]) as confirm:
                app.close_window()
                self.assertFalse(app.root.destroyed)
                self.assertEqual([(alternative,)], [turn.moves for turn in app.history])
                self.assertTrue(app.load_session_file(path))
                app.close_window()

            self.assertEqual(original, path.read_bytes())

        self.assertEqual(2, confirm.call_count)
        self.assertEqual([(first,)], [turn.moves for turn in app.history])
        self.assertTrue(app.root.destroyed)

    def test_close_window_detects_undoing_all_saved_turns(self):
        seed = 56
        original = make_app(FreeCellGame(seed=seed))
        original._reset_game(seed)
        original.auto_move_to_home()
        app = make_app(FreeCellGame(seed=seed))
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "saved.json"
            gui.save_session(path, seed, original.history)
            self.assertTrue(app.load_session_file(path))
            app.undo()

            self.assertEqual([], app.history)
            with patch("gui.messagebox.askyesnocancel", return_value=None) as confirm:
                app.close_window()
                self.assertFalse(app.root.destroyed)
                confirm.assert_called_once()
                app.redo()
                app.close_window()
                self.assertTrue(app.root.destroyed)
                confirm.assert_called_once()

        self.assertEqual(original.game.state_key(), app.game.state_key())

    def test_save_on_close_keeps_the_window_open_until_the_save_succeeds(self):
        app = make_app(FreeCellGame(seed=56))
        app._reset_game(56)
        app.auto_move_to_home()
        app.start_playback(app.game.generate_legal_moves()[:1])
        after_id = app.playback_after_id
        expected = app.game.state_key()

        with TemporaryDirectory() as tmpdir:
            blocked = Path(tmpdir) / "existing_directory"
            blocked.mkdir()
            path = Path(tmpdir) / "game.json"
            with patch("gui.messagebox.askyesnocancel", return_value=True), patch(
                "gui.filedialog.asksaveasfilename", side_effect=["", str(blocked), str(path)],
            ), patch("gui.messagebox.showerror") as error:
                app.close_window()
                self.assertFalse(app.root.destroyed)
                self.assertFalse(app.playback_running)
                self.assertIn(after_id, app.root.cancelled)
                app.close_window()
                self.assertFalse(app.root.destroyed)
                self.assertEqual(expected, app.game.state_key())
                error.assert_called_once()
                app.close_window()

            seed, saved, history = gui.load_session(path)

        self.assertTrue(app.root.destroyed)
        self.assertEqual(56, seed)
        self.assertEqual(expected, saved.state_key())
        self.assertEqual([app.history[0].moves], [turn.moves for turn in history])

    def test_manual_input_allowed_after_stop_or_finish(self):
        stopped = make_app(one_move_game())
        stopped.playback_running = True
        stopped.stop_playback()
        stopped.on_right_click(FakeEvent())

        self.assertEqual([card(Suit.SPADES, 1)], stopped.game.home_cells[Suit.SPADES])

        finished = make_app(one_move_game())
        finished.playback_running = True
        finished.finish_playback()
        finished.on_right_click(FakeEvent())

        self.assertEqual([card(Suit.SPADES, 1)], finished.game.home_cells[Suit.SPADES])

    def test_save_before_open_preserves_the_source_through_a_hard_link(self):
        app = make_app(two_move_game())
        self.assertTrue(app.apply_gui_move(Move(MoveType.COL_TO_HOME, 0)))
        before, history = app.game.state_key(), app.history.copy()
        with TemporaryDirectory() as tmpdir:
            source, alias = Path(tmpdir) / "game.json", Path(tmpdir) / "linked.json"
            gui.save_session(source, 56, [])
            try:
                alias.hardlink_to(source)
            except OSError as exc:
                self.skipTest(f"hard links unavailable: {exc}")
            original = source.read_bytes()

            with patch("gui.messagebox.askyesnocancel", return_value=True), patch(
                "gui.filedialog.asksaveasfilename", return_value=str(alias),
            ), patch("gui.messagebox.showerror") as error:
                self.assertFalse(app.load_session_file(source))

            self.assertIn("请另选存档路径", error.call_args.args[1])
            self.assertTrue(alias.samefile(source))
            self.assertEqual(original, source.read_bytes())
        self.assertEqual(before, app.game.state_key())
        self.assertEqual(history, app.history)

    def test_save_trace_without_reproducible_result_does_not_save(self):
        app = make_app(one_move_game())

        with patch("gui.filedialog.asksaveasfilename") as ask_path, patch("gui.save_trace") as save:
            self.assertFalse(app.save_current_trace())

        ask_path.assert_not_called()
        save.assert_not_called()
        self.assertIn("无法保存", app.status_var.get())

    def test_save_trace_with_verified_result_calls_save_trace(self):
        app = make_app(one_move_game())
        result = SolveResult(True, [Move(MoveType.COL_TO_HOME, 0)], 3, 4, 5, "won")
        app.last_solve_result = result
        app.last_solve_seed = 123
        app.last_solve_max_nodes = 5000
        app.last_solve_max_depth = 200
        app.last_solve_search_priority = gui.GUI_ALTERNATE_RETRY_PRIORITY
        app.last_solve_trace_verified = True

        with patch("gui.filedialog.asksaveasfilename", return_value="trace.json"), patch(
            "gui.save_trace"
        ) as save:
            self.assertTrue(app.save_current_trace())

        save.assert_called_once_with(
            "trace.json", 123, 5000, 200, result, collapse_symmetries=True,
            search_priority=gui.GUI_ALTERNATE_RETRY_PRIORITY, search_start_step=None,
        )
        self.assertEqual(Path("trace.json").absolute().parent, app.trace_directory)

    def test_load_invalid_trace_does_not_change_game(self):
        app = make_app(one_move_game())
        app.trace_directory = Path("previous-solutions").absolute()
        before = app.game.state_key()
        started = []
        app.start_playback = lambda moves: started.append(moves)

        with patch("gui.Path.read_bytes", return_value=b'{"seed": 1}'), patch(
            "gui.verify_trace", return_value=False
        ), patch("gui.messagebox.showerror"):
            self.assertFalse(app.load_trace_file("bad.json"))

        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], started)
        self.assertIn("验证失败", app.status_var.get())
        self.assertEqual(Path("previous-solutions").absolute(), app.trace_directory)

    def test_load_valid_trace_rebuilds_seed_game_and_starts_playback(self):
        app = make_app(one_move_game())
        trace = {"seed": 123, "moves": [{"move_type": "COL_TO_HOME", "from_idx": 0, "count": 1}]}
        moves = [Move(MoveType.COL_TO_HOME, 0)]
        rebuilt = FreeCellGame(seed=123)
        started = []
        original_start_playback = app.start_playback

        def spy_start_playback(path, **options):
            started.append(list(path))
            original_start_playback(path, **options)

        app.start_playback = spy_start_playback

        with patch("gui.Path.read_bytes", return_value=json.dumps(trace).encode("utf-8")), patch(
            "gui.verify_trace", return_value=True
        ), patch("gui.moves_from_trace", return_value=moves), patch(
            "gui.FreeCellGame", return_value=rebuilt
        ) as game_class:
            self.assertTrue(app.load_trace_file("good.json"))

        game_class.assert_called_once_with(seed=123)
        self.assertIs(app.game, rebuilt)
        self.assertEqual(123, app.current_seed)
        self.assertEqual("123", app.seed_var.get())
        self.assertEqual([moves], started)
        self.assertEqual(gui.tk.DISABLED, app.search_start_button.kwargs["state"])
        self.assertEqual(gui.tk.DISABLED, app.intervention_button.kwargs["state"])
        self.assertIn("seed=123", app.status_var.get())
        self.assertIn("path length=1", app.status_var.get())

    def test_valid_path_remains_playable_with_a_mismatched_intervention_marker(self):
        move = {"move_type": "COL_TO_HOME", "from_idx": 0}
        trace = {
            "seed": 123, "moves": [move],
            "policy_play": {"intervention": {"step": 1, "move": {**move, "from_idx": 1}}},
        }
        with patch("gui.Path.read_bytes", return_value=json.dumps(trace).encode("utf-8")), patch(
            "gui.verify_trace", return_value=True,
        ):
            playable = gui.load_playable_trace("recorded.json")

        self.assertEqual(123, playable.seed)
        self.assertEqual([Move(MoveType.COL_TO_HOME, 0)], playable.moves)
        self.assertEqual(0, playable.search_start_step)
        self.assertIsNone(playable.intervention_step)
        self.assertEqual("策略解法未记录游玩参数", playable.details)

    def test_trace_search_details_show_recorded_fields_without_guessing_legacy_limits(self):
        for trace, expected in (
            ({}, "解法未记录搜索参数"),
            ({"max_nodes": 1250}, "解法搜索 · 上限 1,250 节点"),
            ({"max_nodes": 1250, "max_depth": 199, "collapse_symmetries": True},
             "解法搜索 · 上限 1,250 节点 · 深度 199 · 默认排序"),
            ({"max_nodes": 10000, "max_depth": 200, "search_priority": gui.GUI_ALTERNATE_RETRY_PRIORITY},
             "解法搜索 · 上限 10,000 节点 · 深度 200 · 低牌压埋优先"),
            ({"max_nodes": True, "max_depth": -1, "search_priority": "unknown"}, "解法未记录搜索参数"),
        ):
            with self.subTest(trace=trace):
                self.assertEqual(expected, gui.format_trace_search_details(trace))

    def test_trace_policy_details_use_recorded_budgets_scoring_and_valid_intervention(self):
        for play, step, expected in (
            (None, None, "策略解法未记录游玩参数"),
            ({"max_steps": 500}, None, "策略游玩 · 上限 500 步"),
            ({"max_steps": 500, "max_backtracks": 0, "visited_identity": "exact"}, 4,
             "策略游玩 · 上限 500 步 · 回退上限 0 步 · 组合评分 · 第 4 步干预"),
            ({"max_backtracks": 64, "scoring": "model",
              "backtrack_extension": {"initial_max_backtracks": 32, "min_home_cards": 8}}, None,
             "策略游玩 · 回退上限 32→64 步（归堆至少 8 张时扩展） · 仅模型评分"),
            ({"max_steps": True, "max_backtracks": -1, "scoring": []}, None, "策略解法未记录游玩参数"),
            ({"scoring": "heuristic"}, None, "策略游玩 · 仅启发式评分"),
        ):
            with self.subTest(play=play, step=step):
                self.assertEqual(expected, gui.format_trace_policy_details(play, step))

    def test_declining_a_valid_trace_keeps_the_played_position(self):
        app = make_app(two_move_game())
        move = Move(MoveType.COL_TO_HOME, 0)
        self.assertTrue(app.apply_gui_move(move))
        before = app.game.state_key()
        trace = {"seed": 123, "moves": [{"move_type": "COL_TO_HOME", "from_idx": 0}]}

        with patch("gui.Path.read_bytes", return_value=json.dumps(trace).encode("utf-8")), patch(
            "gui.verify_trace", return_value=True,
        ), patch(
            "gui.messagebox.askyesnocancel", return_value=None,
        ) as confirm:
            self.assertFalse(app.load_trace_file("good.json"))

        confirm.assert_called_once()
        self.assertEqual(1, app.current_seed)
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([(move,)], [turn.moves for turn in app.history])
        self.assertFalse(app.playback_running)

    def test_open_seed_zero_resets_deal_and_cancels_scheduled_playback(self):
        app = make_app(one_move_game())
        app.history.append(gui.Turn(app.game.clone(), (Move(MoveType.COL_TO_HOME, 0),)))
        app.start_playback([Move(MoveType.COL_TO_HOME, 0)])
        old_callback = app.playback_after_id

        with patch("gui.simpledialog.askinteger", return_value=0), patch(
            "gui.messagebox.askyesnocancel", return_value=False,
        ) as confirm:
            app.start_seeded_game()
        app.root.run(old_callback)

        confirm.assert_called_once()
        self.assertEqual(0, app.current_seed)
        self.assertEqual("0", app.seed_var.get())
        self.assertEqual(FreeCellGame(seed=0).state_key(), app.game.state_key())
        self.assertEqual([], app.history)
        self.assertFalse(app.playback_running)

    def test_canceling_seed_dialog_keeps_the_current_deal(self):
        app = make_app(one_move_game())
        game = app.game

        with patch("gui.simpledialog.askinteger", return_value=None):
            app.start_seeded_game()

        self.assertIs(game, app.game)
        self.assertEqual("1", app.seed_var.get())

    def test_undoing_victory_restores_restart_confirmation(self):
        game = FreeCellGame(deal=[[card(Suit.SPADES, 13)]] + [[] for _ in range(7)])
        for suit in Suit:
            top = 12 if suit == Suit.SPADES else 13
            game.home_cells[suit] = [card(suit, rank) for rank in range(1, top + 1)]
        app = make_app(game)
        before = game.state_key()

        app.on_right_click(FakeEvent())
        self.assertTrue(app.game.is_won())

        app.undo()
        with patch("gui.messagebox.askyesno", return_value=False) as confirm:
            app.restart_game()

        confirm.assert_called_once()
        self.assertEqual(before, app.game.state_key())
        self.assertFalse(app.game.is_won())
        app.on_right_click(FakeEvent())
        self.assertTrue(app.game.is_won())

    def test_save_and_resume_preserves_undo_groups_from_manual_play(self):
        app = make_app(FreeCellGame(seed=56))
        app._reset_game(56)
        initial = app.game.state_key()
        app.on_right_click(FakeEvent())
        self.assertEqual(2, len(app.history[0].moves))
        after_home = app.game.state_key()
        self.assertTrue(app.apply_gui_move(app.game.generate_legal_moves()[0]))
        saved = app.game.state_key()

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "game.json"
            with patch("gui.filedialog.asksaveasfilename", return_value=str(path)):
                self.assertTrue(app.save_current_session())
            app._reset_game(0)
            prior_move = app.game.generate_legal_moves()[0]
            self.assertTrue(app.apply_gui_move(prior_move))
            prior_state = app.game.state_key()
            with patch("gui.filedialog.askopenfilename", return_value=str(path)), patch(
                "gui.messagebox.askyesnocancel", side_effect=[None, False],
            ) as confirm:
                self.assertFalse(app.open_session())
                self.assertEqual(0, app.current_seed)
                self.assertEqual(prior_state, app.game.state_key())
                self.assertEqual([(prior_move,)], [turn.moves for turn in app.history])
                self.assertTrue(app.open_session())
            self.assertEqual(2, confirm.call_count)

        self.assertEqual("56", app.seed_var.get())
        self.assertEqual(saved, app.game.state_key())
        app.undo()
        self.assertEqual(after_home, app.game.state_key())
        app.undo()
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual([], app.history)

    def test_illegal_turn_in_session_leaves_open_game_and_history_untouched(self):
        app = make_app(FreeCellGame(seed=1))
        self.assertTrue(app.apply_gui_move(app.game.generate_legal_moves()[0]))
        open_game = app.game
        open_history = app.history[:]
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            data = {
                "format": "freecell_session",
                "version": 1,
                "seed": 56,
                "turns": [[{"move_type": "COL_TO_HOME", "from_idx": 2}],
                          [{"move_type": "COL_TO_HOME", "from_idx": 8}]],
            }
            path.write_text(json.dumps(data), encoding="utf-8")
            with patch("gui.messagebox.showerror") as error:
                self.assertFalse(app.load_session_file(path))

        self.assertIn("第 2 次操作包含非法动作", error.call_args.args[1])
        self.assertIs(open_game, app.game)
        self.assertEqual(open_history, app.history)
        self.assertEqual("1", app.seed_var.get())

    def test_loading_trace_does_not_apply_moves_directly(self):
        app = make_app(one_move_game())
        trace = {"seed": 123, "moves": [{"move_type": "COL_TO_HOME", "from_idx": 0, "count": 1}]}
        moves = [Move(MoveType.COL_TO_HOME, 0)]
        rebuilt = FreeCellGame(seed=123)
        before_loaded_playback = rebuilt.state_key()

        with patch("gui.Path.read_bytes", return_value=json.dumps(trace).encode("utf-8")), patch(
            "gui.verify_trace", return_value=True
        ), patch("gui.moves_from_trace", return_value=moves), patch(
            "gui.FreeCellGame", return_value=rebuilt
        ):
            self.assertTrue(app.load_trace_file("good.json"))

        self.assertEqual(before_loaded_playback, app.game.state_key())
        self.assertEqual(0, app.playback_index)
        self.assertTrue(app.playback_running)


if __name__ == "__main__":
    unittest.main()
