import gc
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

try:
    import tkinter as tk
except ImportError as exc:
    raise unittest.SkipTest(f"Tkinter unavailable: {exc}") from exc

import gui
from game_model import Card, FreeCellGame, Move, MoveType, Suit
from replay import reproduce_search
from session_io import save_session_moves, session_moves
from solver import SolveResult, solve
from trace_io import load_trace


class GuiWindowTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk window unavailable: {exc}")

        self.addCleanup(self.destroy_window)
        self.root.overrideredirect(True)
        self.root.geometry("+20000+20000")
        self.app = gui.GameGUI(self.root)
        self.app._reset_game(56)
        self.root.update()

    def destroy_window(self):
        if hasattr(self, "app"):
            self.app.stop_playback()
            del self.app
        self.root.destroy()
        del self.root
        # Dispose of Tk objects before another test starts a solver thread.
        gc.collect()

    def set_board_height(self, height, width=840):
        min_width, _ = self.root.minsize()
        controls_height = self.root.winfo_reqheight() - gui.CANVAS_HEIGHT
        self.root.geometry(f"{max(min_width, width)}x{controls_height + height}+20000+20000")
        self.root.update()
        self.assertEqual(height, self.app.canvas.winfo_height())

    def wait_until(self, complete):
        deadline = time.monotonic() + 5
        while not complete() and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.005)
        self.assertTrue(complete(), "Tk callback did not finish")

    def test_staged_search_plays_and_saves_the_exact_fallback_route_from_the_initial_deal(self):
        app = self.app
        app._reset_game(3618)
        initial = app.game.state_key()
        self.assertEqual(tk.NORMAL, app.staged_solve_button.cget("state"))
        app.staged_solve_button.invoke()
        self.assertEqual(tk.DISABLED, app.staged_solve_button.cget("state"))
        self.wait_until(lambda: app.playback_running)
        app.pause_button.invoke()
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual(1, app.playback_search_start_step)
        self.assertIn("分支", app.trace_details_var.get())

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "staged.json"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                self.assertTrue(app.save_current_trace())
            trace = load_trace(path)

        self.assertEqual((1250, 199, 1), (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
        self.assertEqual(app.playback_moves, reproduce_search(trace).moves)
        app.search_start_button.invoke()
        self.assertEqual(1, app.playback_index)
        app.stop_button.invoke()
        self.assertEqual(tk.DISABLED, app.staged_solve_button.cget("state"))
        app.undo()
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual(tk.NORMAL, app.staged_solve_button.cget("state"))

    def test_tail_progress_continuation_preserves_the_original_trace_start_and_total_budget(self):
        app = self.app
        app._reset_game(4088)
        initial = app.game.state_key()
        self.assertEqual(tk.NORMAL, app.tail_progress_button.cget("state"))
        app.tail_progress_button.invoke()
        self.assertEqual(tk.DISABLED, app.tail_progress_button.cget("state"))
        self.wait_until(lambda: app.playback_running)
        app.pause_button.invoke()
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual(0, app.playback_search_start_step)
        self.assertEqual(tk.DISABLED, app.search_start_button.cget("state"))
        self.assertIn("续搜", app.trace_details_var.get())

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "continued.json"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                self.assertTrue(app.save_current_trace())
            trace = load_trace(path)

        self.assertEqual((5000, 200, 0), (trace["max_nodes"], trace["max_depth"], trace["search_start_step"]))
        self.assertEqual(app.playback_moves, reproduce_search(trace).moves)
        app.step_button.invoke()
        app.stop_button.invoke()
        self.assertEqual(tk.DISABLED, app.tail_progress_button.cget("state"))
        app.undo_button.invoke()
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual(tk.NORMAL, app.tail_progress_button.cget("state"))

    def test_tail_progress_retries_from_the_initial_deal_after_an_alternate_order_miss(self):
        app = self.app
        app._reset_game(4138)
        initial = app.game.state_key()
        app.tail_progress_button.invoke()
        self.wait_until(lambda: not app.solve_running)
        self.assertEqual(initial, app.game.state_key())
        self.assertFalse(app.playback_running)
        self.assertIn("可用 10,000 节点重试", app.status_var.get())
        self.assertEqual(tk.NORMAL, app.retry_button.cget("state"))
        self.assertEqual(tk.NORMAL, app.alternate_retry_button.cget("state"))
        self.assertEqual("默认重搜 10,000 节点", app.retry_button.cget("text"))
        self.assertEqual("低牌重搜 10,000 节点", app.alternate_retry_button.cget("text"))

        app.alternate_retry_button.invoke()
        self.assertIn("从当前牌面重搜（上限 10,000 节点）", app.status_var.get())
        self.wait_until(lambda: not app.solve_running)
        self.assertEqual(initial, app.game.state_key())
        self.assertFalse(app.playback_running)
        self.assertEqual(tk.NORMAL, app.alternate_retry_button.cget("state"))
        self.assertEqual("低牌续搜 12,500 节点", app.alternate_retry_button.cget("text"))
        self.assertEqual(tk.NORMAL, app.retry_button.cget("state"))
        self.assertEqual("默认重搜 10,000 节点", app.retry_button.cget("text"))
        app.retry_button.invoke()
        self.wait_until(lambda: app.playback_running)
        app.pause_button.invoke()
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual([], app.history)

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "retry.json"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                self.assertTrue(app.save_current_trace())
            trace = load_trace(path)

        self.assertEqual((10000, 200, 0), (trace["max_nodes"], trace["max_depth"], trace.get("search_start_step", 0)))
        self.assertEqual(gui.DEFAULT_SEARCH_PRIORITY, trace.get("search_priority", gui.DEFAULT_SEARCH_PRIORITY))
        self.assertEqual(app.playback_moves, reproduce_search(trace).moves)

    def test_extended_retry_reuses_the_selected_priority_for_playback_and_hint(self):
        app = self.app
        for seed, priority, hint in ((4252, gui.DEFAULT_SEARCH_PRIORITY, False),
                                     (4291, gui.GUI_ALTERNATE_RETRY_PRIORITY, True)):
            with self.subTest(seed=seed):
                app._reset_game(seed)
                initial = app.game.state_key()
                request = app.hint_button if hint else app.solve_button
                request.invoke()
                self.wait_until(lambda: not app.solve_running)
                retry = app.alternate_retry_button if hint else app.retry_button
                other = app.retry_button if hint else app.alternate_retry_button
                retry.invoke()
                self.wait_until(lambda: not app.solve_running)
                self.assertEqual(tk.NORMAL, retry.cget("state"))
                self.assertEqual(tk.NORMAL, other.cget("state"))
                self.assertIn("12,500", app.status_var.get())
                self.assertIn(priority, app.retry_continuations)
                retry.invoke()
                self.wait_until(lambda: not app.solve_running)
                if hint:
                    self.assertFalse(app.playback_running)
                    self.assertIsNotNone(app.hint_move)
                    self.assertEqual(initial, app.game.state_key())
                    app.solve_button.invoke()
                self.assertTrue(app.playback_running)
                app.pause_button.invoke()
                self.assertEqual(initial, app.game.state_key())
                self.assertEqual({}, app.retry_continuations)

                with TemporaryDirectory() as tmpdir:
                    path = Path(tmpdir) / "extended.json"
                    with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                        self.assertTrue(app.save_current_trace())
                    trace = load_trace(path)
                self.assertEqual((12500, 200, 0), (trace["max_nodes"], trace["max_depth"], trace.get("search_start_step", 0)))
                self.assertEqual(priority, trace.get("search_priority", gui.DEFAULT_SEARCH_PRIORITY))
                self.assertEqual(app.last_solve_result, reproduce_search(trace))

    def test_extended_retry_after_restoring_grouped_turns_records_the_absolute_search_start(self):
        app = self.app
        prefix = [Move(MoveType.COL_TO_HOME, 4), Move(MoveType.COL_TO_HOME, 1),
                  Move(MoveType.COL_TO_FREE, 2, 0), Move(MoveType.COL_TO_HOME, 2),
                  Move(MoveType.COL_TO_FREE, 2, 1), Move(MoveType.COL_TO_HOME, 2), Move(MoveType.COL_TO_HOME, 2)]

        def exhaust_retries():
            for button in (app.solve_button, app.retry_button, app.alternate_retry_button):
                button.invoke()
                self.wait_until(lambda: not app.solve_running)
            self.assertEqual(set(gui.GUI_RETRY_PRIORITIES), set(app.retry_continuations))
            self.assertEqual("默认续搜 12,500 节点", app.retry_button.cget("text"))
            self.assertEqual("低牌续搜 12,500 节点", app.alternate_retry_button.cget("text"))

        with TemporaryDirectory() as tmpdir:
            session = Path(tmpdir) / "midgame.json"
            save_session_moves(session, 4291, [*((move,) for move in prefix[:5]), tuple(prefix[5:])])
            self.assertTrue(app.load_session_file(session))
            restored = app.game.state_key()
            self.assertEqual(6, len(app.history))
            self.assertEqual(prefix, session_moves(app.history))
            expected = solve(app.game, 12500, collapse_symmetries=True, search_priority=gui.GUI_ALTERNATE_RETRY_PRIORITY)
            self.assertTrue(expected.solved)

            exhaust_retries()
            app.undo_button.invoke()
            self.assertEqual({}, app.retry_continuations)
            self.assertEqual("加大预算重试", app.retry_button.cget("text"))
            self.assertEqual("换排序重试", app.alternate_retry_button.cget("text"))
            self.assertEqual(prefix[:5], session_moves(app.history))
            exhaust_retries()
            app.redo_button.invoke()
            self.assertEqual({}, app.retry_continuations)
            self.assertEqual(restored, app.game.state_key())
            exhaust_retries()
            app.alternate_retry_button.invoke()
            self.assertIn("继续暂停队列（累计上限 12,500 节点）", app.status_var.get())
            self.wait_until(lambda: app.playback_running)
            app.pause_button.invoke()
            self.assertEqual(expected.moves, app.playback_moves)

            path = Path(tmpdir) / "extended.json"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                self.assertTrue(app.save_current_trace())
            trace = load_trace(path)
            self.assertEqual((7, 12500, gui.GUI_ALTERNATE_RETRY_PRIORITY),
                             (trace["search_start_step"], trace["max_nodes"], trace["search_priority"]))
            self.assertEqual(app.last_solve_result, reproduce_search(trace))
            app._reset_game(56)
            app.pause_loaded_trace_var.set(True)
            self.assertTrue(app.load_trace_file(path))
            app.search_start_button.invoke()
            self.assertEqual(7, app.playback_index)
            self.assertEqual(restored, app.game.state_key())

    def test_small_window_preserves_controls_and_scrolls_only_when_needed(self):
        app = self.app
        min_width, _ = self.root.minsize()
        self.set_board_height(240, width=min_width)
        for widget in (
            app.staged_solve_button, app.tail_progress_button, app.hint_button, app.seek_step_button,
            app.stop_button, app.save_trace_button,
            app.load_trace_button, app.save_session_button, app.load_session_button,
            app.status_label, app.playback_progress_scale, app.speed_scale,
        ):
            self.assertTrue(widget.winfo_ismapped())
            self.assertEqual(widget.winfo_reqheight(), widget.winfo_height())
            self.assertGreaterEqual(widget.winfo_width(), widget.winfo_reqwidth())
        self.assertGreater(app.load_session_button.winfo_rooty(), app.hint_button.winfo_rooty())

        self.assertLess(app.canvas.yview()[1], 1)
        app.canvas.yview_moveto(1)
        self.assertGreater(app.canvas.canvasy(0), 0)

        self.set_board_height(600)
        self.assertEqual((0.0, 1.0), app.canvas.yview())
        self.assertEqual(0.0, app.canvas.canvasy(0))

    def test_long_status_wraps_within_the_window(self):
        app = self.app
        width, height = self.root.minsize()
        self.root.geometry(f"{width}x{height + 100}+20000+20000")
        self.root.update()
        single_line_height = app.status_label.winfo_height()
        result = SolveResult(False, [], 5000, 4999, 1600, "max_nodes_exceeded")
        status = app.format_solve_result_status(result) + "。可用 10,000 节点重试"

        app.set_status(status)
        self.root.update()

        self.assertEqual(status, app.status_var.get())
        self.assertGreater(app.status_label.winfo_height(), single_line_height)
        self.assertLessEqual(app.status_label.winfo_reqwidth(), app.status_label.winfo_width())
        self.assertTrue(app.speed_scale.winfo_ismapped())

    def test_hint_and_drag_scroll_finish_a_move_across_the_small_window(self):
        app = self.app
        canvas = app.canvas
        self.set_board_height(240)
        before = app.game.state_key()
        self.assertIn("request_hint", self.root.bind("<F1>"))
        app.request_hint(SimpleNamespace(widget=canvas))
        self.wait_until(lambda: not app.solve_running)

        move = Move(MoveType.COL_TO_HOME, 2)
        self.assertEqual(move, app.hint_move)
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)
        viewport_top = canvas.canvasy(0)
        self.assertGreater(viewport_top, 0)
        source_left, source_top, _, source_bottom = canvas.bbox("hint_source")
        self.assertLessEqual(viewport_top, source_top)
        self.assertGreaterEqual(viewport_top + canvas.winfo_height(), source_bottom)

        app.on_click(SimpleNamespace(x=source_left + 20, y=source_top - viewport_top + 20))
        target_x = gui.HOME_LEFT + 20
        app.on_drag(SimpleNamespace(x=target_x, y=20))
        self.assertIsNotNone(app.drag_scroll_after_id)
        targets = canvas.find_withtag("selection_target")
        self.assertEqual(5, len(targets))
        moving_rect = app.card_widgets[app.pressed_selection.cards[0]][0]
        stacking = canvas.find_all()
        self.assertTrue(all(stacking.index(target) < stacking.index(moving_rect) for target in targets))
        self.wait_until(lambda: app.drag_scroll_after_id is None)
        self.assertEqual(0, canvas.canvasy(0))

        app.on_drag(SimpleNamespace(x=target_x, y=55))
        self.assertEqual(targets, canvas.find_withtag("selection_target"))
        app.on_release(SimpleNamespace(x=target_x, y=55))
        self.assertEqual((move,), app.history[-1].moves)
        self.assertEqual((), canvas.find_withtag("move_hint"))
        self.assertEqual((), canvas.find_withtag("selection_target"))
        app.undo()
        self.assertEqual(before, app.game.state_key())

    def test_drag_target_markers_clear_when_dragging_outside_or_cancelling(self):
        app = self.app
        before = app.game.state_key()
        self.set_board_height(600)
        source = app.game.columns[2][-1]
        rect, _ = app.card_widgets[source]
        x, y, _, _ = app.canvas.coords(rect)
        start = SimpleNamespace(x=x + 16, y=y + 16)
        outside = SimpleNamespace(x=-20, y=120)
        for finish in (lambda: app.on_release(outside), app.cancel_selection):
            app.on_click(start)
            app.on_drag(outside)
            self.assertEqual(5, len(app.canvas.find_withtag("selection_target")))
            finish()
            self.assertEqual((), app.canvas.find_withtag("selection_target"))
            self.assertEqual(before, app.game.state_key())
            self.assertEqual([], app.history)

    def test_click_selects_cards_then_moves_to_the_next_clicked_target(self):
        app = self.app
        self.set_board_height(600)
        before = app.game.state_key()
        source = app.game.columns[2][-1]
        rect, _ = app.card_widgets[source]
        x, y, _, _ = app.canvas.coords(rect)
        source_point = SimpleNamespace(x=x + 16, y=y + 16)
        target_point = SimpleNamespace(x=gui.HOME_LEFT + 20, y=gui.SLOT_TOP + 20)

        app.on_click(source_point)
        app.on_release(source_point)
        self.assertEqual(before, app.game.state_key())
        self.assertEqual(1, len(app.canvas.find_withtag("click_selection")))
        targets = [app.canvas.coords(item)[:2] for item in app.canvas.find_withtag("selection_target")]
        self.assertEqual(
            [[gui.BOARD_LEFT + index * gui.SPACING_X - 4, gui.SLOT_TOP - 4] for index in range(4)]
            + [[gui.HOME_LEFT - 4, gui.SLOT_TOP - 4]],
            targets,
        )
        self.assertIn("cancel_current_action", self.root.bind("<Escape>"))
        app.cancel_current_action(SimpleNamespace(widget=app.canvas))
        self.assertEqual((), app.canvas.find_withtag("click_selection"))
        self.assertEqual((), app.canvas.find_withtag("selection_target"))

        app.on_click(source_point)
        app.on_release(source_point)
        app.on_click(target_point)
        app.on_release(target_point)

        self.assertEqual((Move(MoveType.COL_TO_HOME, 2),), app.history[-1].moves)
        self.assertEqual((), app.canvas.find_withtag("click_selection"))
        self.assertEqual((), app.canvas.find_withtag("selection_target"))
        app.undo()
        self.assertEqual(before, app.game.state_key())

    def test_double_click_moves_one_eligible_card_from_column_and_free_cell(self):
        app = self.app
        self.set_board_height(600)
        original = app.game.state_key()
        source = app.game.columns[2][-1]

        def click(card, when):
            rect, _ = app.card_widgets[card]
            x, y, _, _ = app.canvas.coords(rect)
            app.canvas.event_generate("<ButtonPress-1>", x=int(x) + 16, y=int(y) + 16, time=when)
            app.canvas.event_generate("<ButtonRelease-1>", x=int(x) + 16, y=int(y) + 16, time=when + 5)

        click(source, 1000)
        self.assertEqual(original, app.game.state_key())
        click(source, 1050)
        self.assertEqual([(Move(MoveType.COL_TO_HOME, 2),)], [turn.moves for turn in app.history])
        self.assertIsNone(app.click_selection)
        app.undo()
        self.assertEqual(original, app.game.state_key())

        self.assertTrue(app.apply_gui_move(Move(MoveType.COL_TO_FREE, 2, 0)))
        app.render()
        click(source, 2000)
        click(source, 2050)
        self.assertEqual((Move(MoveType.FREE_TO_HOME, 0),), app.history[-1].moves)
        self.assertEqual(2, len(app.history))

    def test_click_targets_respect_multi_card_capacity_for_an_empty_column(self):
        app = self.app
        app.game = FreeCellGame(deal=[
            [Card(Suit.CLUBS, 6), Card(Suit.HEARTS, 5)], [Card(Suit.DIAMONDS, 7)], [],
            [Card(Suit.SPADES, 2)], [Card(Suit.CLUBS, 3)], [Card(Suit.DIAMONDS, 4)],
            [Card(Suit.HEARTS, 9)], [Card(Suit.SPADES, 10)],
        ])
        app.game.free_cells = [Card(suit, 1) for suit in Suit]
        app.render()
        before = app.game.state_key()
        source = SimpleNamespace(x=gui.BOARD_LEFT + 16, y=gui.START_Y + 16)
        target = SimpleNamespace(x=gui.BOARD_LEFT + gui.SPACING_X + 16, y=gui.START_Y + 16)
        empty = SimpleNamespace(x=gui.BOARD_LEFT + 2 * gui.SPACING_X + 16, y=gui.START_Y + 16)
        app.on_click(source)
        app.on_release(source)
        marked = app.canvas.find_withtag("selection_target")
        self.assertEqual(1, len(marked))
        self.assertEqual([target.x - 20, target.y - 20], app.canvas.coords(marked[0])[:2])

        app.on_click(empty)
        app.on_release(empty)
        self.assertEqual("第 3 列当前最多可接收 1 张连续牌。", app.status_var.get())
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)
        app.on_click(source)
        app.on_drag(empty)
        app.on_release(empty)
        self.assertEqual("第 3 列当前最多可接收 1 张连续牌。", app.status_var.get())
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)

        app.on_click(source)
        app.on_release(source)
        app.on_click(target)
        app.on_release(target)
        self.assertEqual((Move(MoveType.COL_TO_COL, 0, 1, count=2),), app.history[-1].moves)
        self.assertEqual((), app.canvas.find_withtag("selection_target"))
        self.assertEqual("空闲", app.status_var.get())

    def test_replay_current_deal_restores_the_same_initial_position(self):
        app = self.app
        initial = app.game.state_key()
        self.assertTrue(app.apply_gui_move(Move(MoveType.COL_TO_HOME, 2)))
        after_move = app.game.state_key()

        with patch.object(gui.messagebox, "askyesnocancel", side_effect=[None, False]):
            app.replay_deal_button.invoke()
            self.assertEqual(after_move, app.game.state_key())
            self.assertEqual(1, len(app.history))
            app.replay_deal_button.invoke()

        self.assertEqual(56, app.current_seed)
        self.assertEqual("56", app.seed_var.get())
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual([], app.history)

        app.hint_button.invoke()
        self.assertTrue(app.solve_running)
        with patch.object(gui.messagebox, "askyesnocancel") as confirm:
            app.replay_deal_button.invoke()
        confirm.assert_not_called()
        self.assertFalse(app.solve_running)
        self.assertIsNone(app.hint_move)
        self.assertEqual(initial, app.game.state_key())

    def test_seed_change_waits_for_confirmation_when_moves_have_been_played(self):
        app = self.app
        move = Move(MoveType.COL_TO_HOME, 2)
        self.assertTrue(app.apply_gui_move(move))
        after_move = app.game.state_key()

        with patch.object(gui.simpledialog, "askinteger", return_value=0), patch.object(
            gui.messagebox, "askyesnocancel", side_effect=[None, False],
        ) as confirm:
            app.start_seeded_game()
            self.assertEqual(56, app.current_seed)
            self.assertEqual(after_move, app.game.state_key())
            self.assertEqual([(move,)], [turn.moves for turn in app.history])
            app.start_seeded_game()

        self.assertEqual(2, confirm.call_count)
        self.assertEqual("0", app.seed_var.get())
        self.assertEqual(gui.FreeCellGame(seed=0).state_key(), app.game.state_key())
        self.assertEqual([], app.history)

    def test_changing_seed_after_undoing_all_saved_turns_still_asks(self):
        app = self.app
        initial = app.game.state_key()
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "saved.json"
            before = app.game.clone()
            moves = before.clone().move_available_home_cards()
            gui.save_session(path, app.current_seed, [gui.Turn(before, moves)])
            self.assertTrue(app.load_session_file(path))
            recorded = path.read_bytes()
            app.undo_button.invoke()
            self.assertEqual([], app.history)
            with patch.object(gui.simpledialog, "askinteger", return_value=0), patch.object(
                gui.messagebox, "askyesnocancel", side_effect=[None, False],
            ) as confirm:
                app.start_seeded_game()
                self.assertEqual(56, app.current_seed)
                self.assertEqual(initial, app.game.state_key())
                self.assertEqual(tk.NORMAL, app.redo_button.cget("state"))
                app.start_seeded_game()
            self.assertEqual(2, confirm.call_count)
            self.assertEqual(recorded, path.read_bytes())

        self.assertEqual(0, app.current_seed)
        self.assertEqual(tk.DISABLED, app.redo_button.cget("state"))

    def test_random_deal_saves_the_current_game_before_switching(self):
        app = self.app
        app.on_right_click(None)
        original = app.game.state_key()
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = root / "backup.json"
            with patch.object(gui.messagebox, "askyesnocancel", return_value=True), patch.object(
                gui.filedialog, "asksaveasfilename", side_effect=["", str(root), str(path)],
            ), patch.object(gui.messagebox, "showerror") as error, patch.object(app, "new_game_seed", return_value=0):
                for _ in range(2):
                    app.restart_button.invoke()
                    self.assertEqual(56, app.current_seed)
                    self.assertEqual(original, app.game.state_key())
                error.assert_called_once()
                app.restart_button.invoke()

            saved_seed, saved, history = gui.load_session(path)

        self.assertEqual(0, app.current_seed)
        self.assertEqual([], app.history)
        self.assertEqual(56, saved_seed)
        self.assertEqual(original, saved.state_key())
        self.assertEqual([2], [len(turn.moves) for turn in history])

    def test_opening_a_session_preserves_the_incoming_file_while_saving_current_game(self):
        app = self.app
        app.on_right_click(None)
        current = app.game.state_key()
        incoming_game = FreeCellGame(seed=15)
        incoming_before = incoming_game.clone()
        incoming_moves = incoming_game.move_available_home_cards(safe_only=True)

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "incoming.json"
            backup = root / "backup.json"
            gui.save_session(source, 15, [gui.Turn(incoming_before, incoming_moves)])
            incoming_bytes = source.read_bytes()
            with patch.object(gui.messagebox, "askyesnocancel", return_value=True), patch.object(
                gui.filedialog, "asksaveasfilename", side_effect=[str(source), str(backup)],
            ), patch.object(gui.messagebox, "showerror") as error:
                self.assertFalse(app.load_session_file(source))
                self.assertEqual(56, app.current_seed)
                self.assertEqual(current, app.game.state_key())
                error.assert_called_once()
                self.assertTrue(app.load_session_file(source))

            self.assertEqual(incoming_bytes, source.read_bytes())
            saved_seed, saved, history = gui.load_session(backup)

        self.assertEqual(15, app.current_seed)
        self.assertEqual(incoming_game.state_key(), app.game.state_key())
        self.assertEqual(56, saved_seed)
        self.assertEqual(current, saved.state_key())
        self.assertEqual([2], [len(turn.moves) for turn in history])

    def test_undo_button_restores_a_grouped_turn_and_stops_playback(self):
        app = self.app
        before = app.game.state_key()
        self.assertEqual(tk.DISABLED, app.undo_button.cget("state"))
        self.assertEqual("归堆 0/52", app.home_progress_var.get())

        app.on_right_click(None)
        self.assertEqual(2, len(app.history[0].moves))
        self.assertEqual("归堆 2/52", app.home_progress_var.get())
        self.assertEqual(tk.NORMAL, app.undo_button.cget("state"))
        app.start_playback(app.game.generate_legal_moves()[:1])
        self.assertTrue(app.playback_running)
        app.undo_button.invoke()

        self.assertFalse(app.playback_running)
        self.assertIsNone(app.playback_after_id)
        self.assertEqual(before, app.game.state_key())
        self.assertEqual([], app.history)
        self.assertEqual(tk.DISABLED, app.undo_button.cget("state"))
        self.assertEqual("归堆 0/52", app.home_progress_var.get())
        self.assertEqual("已撤销，播放已停止", app.status_var.get())

    def test_victory_stays_in_the_visible_board_until_undo(self):
        app = self.app
        canvas = app.canvas
        self.set_board_height(240)
        result = gui.solve(app.game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(result.solved)
        for move in result.moves[:-1]:
            self.assertTrue(app.apply_gui_move(move))
        self.assertFalse(app.game.is_won())
        app.on_right_click(None)
        self.assertTrue(app.game.is_won())
        self.assertEqual("归堆 52/52", app.home_progress_var.get())

        for height in (240, 600):
            self.set_board_height(height)
            self.assertEqual(1, len(canvas.find_withtag("victory_text")))
            self.assertEqual([canvas.winfo_width() / 2, height / 2], canvas.coords("victory_text"))
            x1, y1, x2, y2 = canvas.bbox("victory_text")
            self.assertTrue(0 <= x1 < x2 <= canvas.winfo_width())
            self.assertTrue(0 <= y1 < y2 <= height)

        app.undo_button.invoke()
        self.assertFalse(app.game.is_won())
        self.assertEqual("归堆 51/52", app.home_progress_var.get())
        self.assertFalse(canvas.find_withtag("victory_text"))
        app.redo_button.invoke()
        self.assertTrue(app.game.is_won())
        self.assertEqual("归堆 52/52", app.home_progress_var.get())
        self.assertEqual(1, len(canvas.find_withtag("victory_text")))

    def test_safe_home_button_and_shortcut_group_moves_and_respect_playback(self):
        app = self.app
        self.assertIn("move_safe_cards_home", self.root.bind("<Control-h>"))
        event = SimpleNamespace(widget=app.canvas)
        app._reset_game(15)
        original = app.game.state_key()
        safe_moves = app.game.clone().move_available_home_cards(safe_only=True)
        app.start_playback(app.game.generate_legal_moves()[:1])
        self.assertEqual(tk.DISABLED, app.safe_home_button.cget("state"))
        app.safe_home_button.invoke()
        app.move_safe_cards_home(event)
        self.assertEqual(original, app.game.state_key())
        self.assertEqual([], app.history)
        app.stop_playback()

        self.assertEqual(tk.NORMAL, app.safe_home_button.cget("state"))
        app.move_safe_cards_home(event)
        self.assertEqual([safe_moves], [turn.moves for turn in app.history])
        self.assertEqual("归堆 2/52", app.home_progress_var.get())
        self.assertEqual("已安全归堆 2 张牌", app.status_var.get())
        app.safe_home_button.invoke()
        self.assertEqual("当前没有可安全归堆的牌", app.status_var.get())
        self.assertEqual(1, len(app.history))

        app.undo_button.invoke()
        self.assertEqual(original, app.game.state_key())
        app.redo_button.invoke()
        self.assertEqual([safe_moves], [turn.moves for turn in app.history])
        app.undo_button.invoke()
        app.on_right_click(None)
        self.assertEqual("归堆 5/52", app.home_progress_var.get())

    def test_redo_restores_saved_group_and_stops_scheduled_playback(self):
        app = self.app
        app.on_right_click(None)
        after_group = app.game.state_key()

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "grouped.json"
            gui.save_session(path, app.current_seed, app.history)
            app._reset_game(56)
            self.assertTrue(app.load_session_file(path))

        saved = app.history[-1]
        self.assertEqual(tk.DISABLED, app.redo_button.cget("state"))
        app.undo_button.invoke()
        self.assertEqual("归堆 0/52", app.home_progress_var.get())
        self.assertEqual(tk.NORMAL, app.redo_button.cget("state"))
        app.start_playback(app.game.generate_legal_moves()[:1])
        token = app.playback_generation
        app.redo_button.invoke()
        app.playback_step(token)

        self.assertFalse(app.playback_running)
        self.assertEqual(after_group, app.game.state_key())
        self.assertIs(saved, app.history[-1])
        self.assertEqual("归堆 2/52", app.home_progress_var.get())
        self.assertEqual("已重做，播放已停止", app.status_var.get())
        self.assertEqual(tk.DISABLED, app.redo_button.cget("state"))

        app.undo_button.invoke()
        branch = next(move for move in app.game.generate_legal_moves() if move.move_type == MoveType.COL_TO_FREE)
        self.assertTrue(app.apply_gui_move(branch))
        app.render()
        self.assertEqual(tk.DISABLED, app.redo_button.cget("state"))
        self.assertEqual([(branch,)], [turn.moves for turn in app.history])

    def test_save_trace_after_a_manual_turn_reproduces_the_suffix(self):
        app = self.app
        app.on_right_click(None)
        prefix = list(app.history[0].moves)
        self.assertEqual(2, len(prefix))
        app.solve_button.invoke()
        self.wait_until(lambda: not app.solve_running)
        self.assertTrue(app.playback_running)
        suffix = app.playback_moves.copy()
        self.assertEqual(tk.NORMAL, app.save_trace_button.cget("state"))

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "solution.json"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                app.save_trace_button.invoke()
            trace = load_trace(path)

        self.assertEqual(56, trace["seed"])
        self.assertEqual(2, trace["search_start_step"])
        self.assertEqual(prefix + suffix, gui.moves_from_trace(trace))
        self.assertTrue(gui.verify_trace(trace))
        self.assertEqual(prefix + suffix, reproduce_search(trace).moves)

    def test_paused_playback_can_save_the_current_position(self):
        app = self.app
        moves = app.game.clone().move_available_home_cards()
        self.assertEqual(2, len(moves))
        app.start_playback(moves)
        self.assertEqual(tk.DISABLED, app.save_session_button.cget("state"))
        self.assertTrue(self.root.bind("<Control-s>"))
        event = SimpleNamespace(widget=app.canvas)
        with patch.object(gui.filedialog, "asksaveasfilename") as dialog:
            self.assertFalse(app.save_current_session(event))
        dialog.assert_not_called()

        app.pause_button.invoke()
        app.step_button.invoke()
        expected = app.game.state_key()
        self.assertEqual("步号 1/2", app.playback_position_var.get())
        self.assertEqual(tk.NORMAL, app.save_session_button.cget("state"))
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "paused.json"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(path)):
                self.assertTrue(app.save_current_session(event))
            seed, game, history = gui.load_session(path)

        self.assertEqual("牌局已保存", app.status_var.get())
        self.assertEqual("步号 1/2", app.playback_position_var.get())

        self.assertEqual(56, seed)
        self.assertEqual(expected, game.state_key())
        self.assertEqual([(moves[0],)], [turn.moves for turn in history])
        self.assertTrue(app.playback_running and app.playback_paused)
        self.assertIsNone(app.playback_after_id)
        self.assertEqual(1, app.playback_index)

        app.back_step_button.invoke()
        app.step_button.invoke()
        self.assertEqual(expected, app.game.state_key())
        with patch.object(gui.messagebox, "askyesnocancel") as confirm, patch.object(self.root, "destroy") as destroy:
            app.close_window()
        confirm.assert_not_called()
        destroy.assert_called_once()

    def test_open_file_shortcuts_follow_their_buttons_and_playback_guard(self):
        app = self.app
        self.assertIn("open_session", self.root.bind("<Control-o>"))
        self.assertIn("load_trace_and_play", self.root.bind("<Control-Shift-O>"))
        event = SimpleNamespace(widget=app.canvas)
        with patch.object(gui.filedialog, "askopenfilename", side_effect=["saved.json", "trace.json"]) as dialog, patch.object(
            app, "load_session_file", return_value=True,
        ) as load_session, patch.object(app, "load_trace_file", return_value=True) as load_trace:
            self.assertTrue(app.open_session(event))
            self.assertTrue(app.load_trace_and_play(event))
            load_session.assert_called_once_with("saved.json")
            load_trace.assert_called_once_with("trace.json")

            app.start_playback(app.game.clone().move_available_home_cards(), paused=True)
            self.assertEqual(tk.DISABLED, app.load_session_button.cget("state"))
            self.assertEqual(tk.DISABLED, app.load_trace_button.cget("state"))
            self.assertFalse(app.open_session(event))
            self.assertFalse(app.load_trace_and_play(event))
            self.assertEqual(2, dialog.call_count)

    def test_seek_dialog_can_target_the_end_and_keeps_playback_paused(self):
        app = self.app
        for shortcut in ("<Control-g>", "<Control-p>", "<Control-Left>", "<Control-Right>"):
            self.assertTrue(self.root.bind(shortcut))
        for scale in (app.playback_progress_scale, app.speed_scale):
            self.assertTrue(scale.bind("<Control-Left>"))
            self.assertTrue(scale.bind("<Control-Right>"))
        self.assertIn(str(self.root), app.canvas.bindtags())
        popup = tk.Toplevel(self.root)
        popup.withdraw()
        try:
            self.assertNotIn(str(self.root), tk.Entry(popup).bindtags())
        finally:
            popup.destroy()
        original = app.game.state_key()
        moves = app.game.clone().move_available_home_cards()
        app.start_playback(moves)
        self.assertEqual(tk.NORMAL, app.seek_step_button.cget("state"))
        app.pause_button.invoke()
        self.assertEqual(tk.NORMAL, app.seek_step_button.cget("state"))

        with patch.object(gui.simpledialog, "askinteger", side_effect=[len(moves), None, 0]) as dialog:
            app.choose_playback_step(SimpleNamespace(widget=app.canvas))
            self.assertEqual(len(moves), app.playback_index)
            self.assertTrue(app.playback_paused)
            self.assertIsNone(app.playback_after_id)
            app.seek_step_button.invoke()
            self.assertEqual(len(moves), app.playback_index)
            app.seek_step_button.invoke()

        self.assertEqual(0, dialog.call_args_list[0].kwargs["initialvalue"])
        self.assertEqual(len(moves), dialog.call_args_list[1].kwargs["initialvalue"])
        self.assertEqual(len(moves), dialog.call_args.kwargs["maxvalue"])
        self.assertEqual(original, app.game.state_key())
        self.assertEqual([], app.history)
        self.assertTrue(app.playback_paused)

        event = SimpleNamespace(widget=app.canvas)
        self.assertEqual("break", app.step_playback_once(event))
        self.assertEqual(1, app.playback_index)
        self.assertEqual("break", app.step_playback_back(event))
        self.assertEqual(original, app.game.state_key())
        app.toggle_playback_pause(event)
        self.assertIsNotNone(app.playback_after_id)
        app.step_playback_once(event)
        self.assertEqual(0, app.playback_index)

    def test_playback_progress_scale_follows_automatic_play_and_can_pause_and_seek(self):
        app = self.app
        scale = app.playback_progress_scale
        self.assertEqual(tk.DISABLED, scale.cget("state"))
        initial = app.game.state_key()
        moves = app.game.clone().move_available_home_cards()
        app.start_playback(moves)
        self.wait_until(lambda: app.playback_index == 1)
        self.assertEqual(1, scale.get())
        self.assertFalse(app.playback_paused)
        self.assertIsNotNone(app.playback_after_id)

        x, y = scale.coords(0)
        self.assertEqual("trough1", scale.identify(x, y))
        scale.event_generate("<ButtonPress-1>", x=x, y=y)
        scale.event_generate("<ButtonRelease-1>", x=x, y=y)
        self.root.update()
        self.assertTrue(app.playback_paused)
        self.assertIsNone(app.playback_after_id)
        self.assertEqual(initial, app.game.state_key())
        self.assertEqual("步号 0/2", app.playback_position_var.get())

        scale.set(2)
        self.root.update()
        self.assertEqual(2, app.playback_index)
        self.assertEqual([(move,) for move in moves], [turn.moves for turn in app.history])
        self.assertTrue(app.playback_paused)

    def test_finished_playback_can_be_reviewed_after_redoing_its_final_turn(self):
        app = self.app
        moves = app.game.clone().move_available_home_cards()
        app.start_playback(moves)
        self.wait_until(lambda: not app.playback_running)
        self.assertEqual("播放完成", app.status_var.get())
        self.assertEqual(tk.NORMAL, app.seek_step_button.cget("state"))
        self.assertEqual("步号 2/2", app.playback_position_var.get())

        app.undo_button.invoke()
        self.assertEqual(tk.DISABLED, app.seek_step_button.cget("state"))
        self.assertEqual("", app.playback_position_var.get())
        app.redo_button.invoke()
        self.assertEqual(tk.NORMAL, app.seek_step_button.cget("state"))
        self.assertEqual("步号 2/2", app.playback_position_var.get())
        with patch.object(gui.simpledialog, "askinteger", side_effect=[None, 1]):
            app.seek_step_button.invoke()
            self.assertFalse(app.playback_running)
            self.assertEqual(2, app.playback_index)
            app.seek_step_button.invoke()

        self.assertTrue(app.playback_running and app.playback_paused)
        self.assertEqual(1, app.playback_index)
        self.assertEqual([(moves[0],)], [turn.moves for turn in app.history])
        self.assertEqual("归堆 1/52", app.home_progress_var.get())

    def test_file_loading_can_start_paused_or_play_automatically(self):
        app = self.app
        initial = app.game.state_key()
        solution = gui.solve(app.game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(solution.solved)
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "solution.json"
            gui.save_trace(path, app.current_seed, 5000, 200, solution, collapse_symmetries=True)
            app.pause_loaded_trace_checkbox.invoke()
            self.assertTrue(app.load_trace_file(path))
            self.assertTrue(app.playback_paused)
            self.assertEqual(0, app.playback_index)
            self.assertIsNone(app.playback_after_id)
            self.assertEqual(initial, app.game.state_key())
            self.assertEqual(f"步号 0/{len(solution.moves)}", app.playback_position_var.get())

            app.stop_button.invoke()
            app.pause_loaded_trace_checkbox.invoke()
            self.assertTrue(app.load_trace_file(path))

        self.assertTrue(app.playback_running)
        self.assertFalse(app.playback_paused)
        self.assertIsNotNone(app.playback_after_id)

    def test_saving_a_loaded_trace_copies_the_validated_bytes_and_protects_the_source(self):
        app = self.app
        solution = gui.solve(app.game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(solution.solved)
        with TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            source, alias, destination = (directory / name for name in ("source.json", "alias.json", "copy.json"))
            gui.save_trace(source, 56, 5000, 200, solution, collapse_symmetries=True)
            contents = source.read_bytes() + b"\r\n\t\r\n"
            source.write_bytes(contents)
            os.link(source, alias)
            app.pause_loaded_trace_checkbox.invoke()
            self.assertTrue(app.load_trace_file(source))
            self.assertEqual("另存 trace", app.save_trace_button.cget("text"))

            for conflicting in (source, alias):
                with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(conflicting)), patch.object(
                    gui.messagebox, "showerror",
                ) as error:
                    app.save_trace_button.invoke()
                error.assert_called_once()
                self.assertTrue(source.samefile(alias))
                self.assertEqual(contents, source.read_bytes())

            source.write_bytes(b"{}")
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(destination)):
                app.save_trace_button.invoke()
            self.assertEqual(contents, destination.read_bytes())
            self.assertEqual(b"{}", source.read_bytes())
            self.assertTrue(gui.verify_trace(load_trace(destination)))
            self.assertEqual(0, app.playback_index)

        app.stop_button.invoke()
        self.assertEqual("保存 trace", app.save_trace_button.cget("text"))
        self.assertEqual(tk.DISABLED, app.save_trace_button.cget("state"))

    def test_save_dialog_suggests_the_last_successful_destination_for_this_deal(self):
        app = self.app
        app.on_right_click(None)
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "folder" / "checkpoint.json"
            with patch.object(gui.filedialog, "asksaveasfilename", side_effect=[str(path), "", ""]) as dialog:
                self.assertTrue(app.save_current_session())
                saved = path.read_bytes()
                self.assertFalse(app.save_current_session())
                app._reset_game(15)
                self.assertFalse(app.save_current_session())

            suggestions = [call.kwargs for call in dialog.call_args_list]
            self.assertEqual("freecell-56.json", suggestions[0]["initialfile"])
            self.assertEqual(path.name, suggestions[1]["initialfile"])
            self.assertEqual(str(path.parent), suggestions[1]["initialdir"])
            self.assertEqual("freecell-15.json", suggestions[2]["initialfile"])
            self.assertEqual(str(path.parent), suggestions[2]["initialdir"])
            with patch.object(gui.filedialog, "askopenfilename", return_value="") as open_dialog:
                self.assertFalse(app.open_session())
            self.assertEqual(str(path.parent), open_dialog.call_args.kwargs["initialdir"])
            self.assertEqual(saved, path.read_bytes())

    def test_restoring_a_session_suggests_its_file_name_and_directory(self):
        app = self.app
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "restored" / "original.json"
            gui.save_session(path, 15, [])
            self.assertTrue(app.load_session_file(path))
            with patch.object(gui.filedialog, "asksaveasfilename", return_value="") as dialog:
                self.assertFalse(app.save_current_session())

        self.assertEqual(15, app.current_seed)
        self.assertEqual(path.name, dialog.call_args.kwargs["initialfile"])
        self.assertEqual(str(path.parent), dialog.call_args.kwargs["initialdir"])

    def test_switching_wrong_file_types_guides_the_player_and_keeps_the_current_game(self):
        app = self.app
        app.on_right_click(None)
        state, history = app.game.state_key(), tuple(app.history)
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            session = root / "session.json"
            trace = root / "trace.json"
            gui.save_session(session, 15, [])
            solved = gui.solve(FreeCellGame(seed=56), 5000, collapse_symmetries=True)
            gui.save_trace(trace, 56, 5000, 200, solved, collapse_symmetries=True)
            with patch.object(gui.messagebox, "showerror") as error, patch.object(
                gui.messagebox, "askyesnocancel",
            ) as confirm:
                self.assertFalse(app.load_trace_file(session))
                self.assertFalse(app.load_session_file(trace))
            confirm.assert_not_called()
            self.assertIn("恢复牌局", error.call_args_list[0].args[1])
            self.assertIn("加载 trace", error.call_args_list[1].args[1])

        self.assertEqual(56, app.current_seed)
        self.assertEqual(state, app.game.state_key())
        self.assertEqual(history, tuple(app.history))

    def test_opening_at_the_end_of_a_trace_pauses_and_allows_rewind(self):
        app = self.app
        solution = gui.solve(app.game, max_nodes=5000, collapse_symmetries=True)
        self.assertTrue(solution.solved)
        length = len(solution.moves)
        trace = gui.PlayableTrace(Path("solution.json").absolute(), b"", 56, solution.moves, 0, None, "")
        app.play_loaded_trace(trace, at_step=length)

        self.assertTrue(app.game.is_won())
        self.assertTrue(app.playback_running and app.playback_paused)
        self.assertIsNone(app.playback_after_id)
        self.assertEqual(length, app.playback_index)
        self.assertEqual(tk.DISABLED, app.step_button.cget("state"))
        app.back_step_button.invoke()

        self.assertFalse(app.game.is_won())
        self.assertEqual(length - 1, app.playback_index)
        self.assertTrue(app.playback_paused)
        self.assertEqual(tk.NORMAL, app.step_button.cget("state"))
        self.assertEqual(tk.DISABLED, app.redo_button.cget("state"))
