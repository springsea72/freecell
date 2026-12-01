"""Verify the fusion route in a real Tk window against terminal traces."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import tkinter as tk
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from gui import GameGUI, filedialog, messagebox, simpledialog
from initial_branch_search import solve_tail_progress_initial
from session_io import session_moves
from solver import solve
from trace_io import moves_from_trace


def _start(app, seed):
    app._reset_game(seed)
    app.root.update()
    _require(app.fusion_tail_button.cget("state") == tk.NORMAL, "fusion solve unavailable on a fresh deal")
    app.fusion_tail_button.invoke()
    _require(app.solve_running and app.fusion_tail_button.cget("state") == tk.DISABLED, "fusion worker did not start")


def _verify_win(app, terminal_receipt, case, output):
    seed = case["seed"]
    _start(app, seed)
    _wait_for_solve(app)
    finished_status = app.status_var.get()
    app.pause_button.invoke()
    phase = "续搜" if case["route"] == "continuation" else "分支"
    source, data = read_file_reference(terminal_receipt, case["trace"])
    trace = json.loads(data)
    moves = moves_from_trace(trace)
    step = case["search_start_step"]
    details = f"融合分流求解 · {phase} · 上限 {trace['max_nodes']:,} 节点 · 深度 {trace['max_depth']}"
    _require(app.playback_running and app.playback_paused and app.playback_index == 0,
             f"could not pause at the initial deal for {seed}")
    _require(app.playback_moves == moves and app.playback_search_start_step == step, f"wrong path or start step for {seed}")
    _require(app.trace_details_var.get() == details, f"wrong search details for {seed}")
    _require(f"共展开 {case['expanded_nodes']:,} 节点" in finished_status, f"wrong expanded nodes for {seed}")
    path = output / "traces" / source.name
    with patch.object(filedialog, "asksaveasfilename", return_value=str(path)) as dialog:
        app.save_trace_button.invoke()
        dialog.assert_called_once()
    saved = path.read_bytes()
    _require(saved == data, f"desktop trace differs from terminal trace for {seed}")
    _require(app.search_start_button.cget("state") == (tk.NORMAL if step else tk.DISABLED), "wrong jump control state")
    app.search_start_button.invoke()
    expected = FreeCellGame(seed=seed)
    if step:
        _require(expected.apply_move(moves[0]), "the terminal opening is illegal")
    _require(app.playback_index == step and app.game.state_key() == expected.state_key(), "jump reached a different board")
    with patch.object(simpledialog, "askinteger", return_value=len(moves) - 1):
        app.seek_step_button.invoke()
    app.step_button.invoke()
    _require(app.game.is_won() and not app.playback_running and session_moves(app.history) == moves, "playback did not win")
    return {"seed": seed, "route": case["route"], "search_start_step": step, "playback_completed": True,
            "trace": _reference(path, saved, output / "verification.json")}


def _verify_retry(app):
    seed = 4992
    _start(app, seed)
    _wait_for_solve(app)
    board = FreeCellGame(seed=seed)
    status = app.status_var.get()
    _require("融合分流求解 · 续搜" in status and "max_nodes_exceeded" in status, "missing budget exhaustion status")
    _require(app.game.state_key() == board.state_key() and not app.history, "failed solve changed the board")
    _require(app.save_trace_button.cget("state") == tk.DISABLED and app.retry_button.cget("state") == tk.NORMAL
             and app.alternate_retry_button.cget("state") == tk.NORMAL, "unexpected controls after failed fusion search")
    app.retry_button.invoke()
    status_before_poll = app.status_var.get()
    _require(app.solve_running and "10,000" in status_before_poll, "retry did not start with the standard budget")
    _wait_for_solve(app)
    expected = solve(board, 10000, 200, collapse_symmetries=True)
    _require(app.playback_running == expected.solved and app.game.state_key() == board.state_key(), "retry differs from direct search")
    _require(app.format_solve_result_status(expected) in app.status_var.get(), "retry search counts differ from direct search")
    if expected.solved:
        _require(app.playback_moves == expected.moves, "retry playback differs from the direct winning path")
    else:
        _require(app.alternate_retry_button.cget("state") == tk.NORMAL, "alternate retry is unavailable after the default retry")
    app.stop_playback()
    return {"seed": seed, "retry_max_nodes": 10000, "retry_solved": expected.solved}


def _verify_cancel(app):
    entered, release, finished = Event(), Event(), Event()
    results = []

    def wait_for_stop(board, **options):
        entered.set()
        try:
            _require(release.wait(10), "desktop did not release the paused test worker")
            result = solve_tail_progress_initial(board, **options)
            results.append(result)
            return result
        finally:
            finished.set()

    try:
        with patch("gui.solve_tail_progress_initial", side_effect=wait_for_stop):
            _start(app, 4809)
            _require(entered.wait(10), "fusion worker did not start")
            flag = app.solve_cancel_event
            token = app.playback_generation
            app.stop_button.invoke()
            _require(flag.is_set() and app.playback_generation != token, "stop did not invalidate the worker")
            release.set()
            _require(finished.wait(10), "cancelled worker did not finish")
            app.root.update()
    finally:
        release.set()
    _require(len(results) == 1 and results[0].result.reason == "cancelled", "worker did not return cancellation")
    _require(not app.is_autoplay_active() and not app.can_save_current_trace()
             and app.game.state_key() == FreeCellGame(seed=4809).state_key(), "cancelled worker published a result")
    return {"seed": 4809, "worker_cancelled": True, "stale_result_ignored": True}


def _verify_output_protection(app, scratch):
    source = app.fusion_routing.input_paths[0]
    original = source.read_bytes()
    alias = scratch / "linked_verification.json"
    alias.hardlink_to(source)
    _start(app, 4965)
    _wait_for_solve(app)
    app.pause_button.invoke()
    for path in (source, alias):
        with patch.object(filedialog, "asksaveasfilename", return_value=str(path)), patch.object(messagebox, "showerror") as error:
            _require(not app.save_current_trace() and not app.save_current_session(), "desktop overwrote a fusion input")
            _require(error.call_count == 2, "protected writes did not display errors")
    _require(source.read_bytes() == original and alias.samefile(source), "input file was changed")
    app.stop_playback()
    return 4


def run(terminal_receipt, output):
    payload = terminal_receipt.read_bytes()
    terminal = json.loads(payload)
    verification, _ = read_file_reference(terminal_receipt, terminal["paired_100_deal_proof"])
    routing = load_fusion_routing(verification)
    _require([case["seed"] for case in terminal["winning_routes"]] == [4965, 4809], "unexpected terminal evidence")
    output.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    app = None
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = GameGUI(root, seed=4965, fusion_routing=routing)
        app.playback_speed_var.set(1000)
        root.update()
        _require(app.fusion_tail_button.winfo_ismapped(), "the fusion button is not mapped")
        with TemporaryDirectory(dir=output.resolve()) as temporary:
            scratch = Path(temporary).resolve()
            _require(scratch.parent == output.resolve(), "temporary directory is outside the output directory")
            cancel = _verify_cancel(app)
            retry = _verify_retry(app)
            wins = [_verify_win(app, terminal_receipt, case, output) for case in terminal["winning_routes"]]
            protected = _verify_output_protection(app, scratch)
        return {"terminal": _reference(terminal_receipt, payload, output / "verification.json"),
                "tk_version": root.tk.call("package", "provide", "Tk"), "wins": wins, "cancel": cancel,
                "retry": retry, "protected_output_rejections": protected}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.terminal_verification, args.output_dir))
    except (AssertionError, KeyError, OSError, ValueError, RuntimeError, tk.TclError) as exc:
        print(f"fusion desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
