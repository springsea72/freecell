"""Exercise the selected opening retry in a real Tk game window."""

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
from gui import GameGUI, filedialog, simpledialog
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from replay import reproduce_search
from session_io import session_moves
from trace_io import move_to_dict, moves_from_trace


WIN_SEED = 6131
LOSS_SEED = 6101
REPLACEMENT_SEED = 6102


def _hidden(app):
    button = app.selected_opening_retry_button
    return button.cget("state") == tk.DISABLED and not button.winfo_manager()


def _run_primary(app, row):
    seed = row["seed"]
    app._reset_game(seed)
    app.root.update()
    board = app.game.state_key()
    _require(_hidden(app), "fresh board exposes the retry")
    app.fusion_two_stage_button.invoke()
    _require(app.solve_running and _hidden(app) and f"{FIRST_STAGE_NODES:,} 节点" in app.status_var.get(),
             "wrong first-stage controls or budget")
    _wait_for_solve(app)
    _require(app.game.state_key() == board and not app.history, "the primary search changed the board")
    return board


def _offer(app, row):
    board = _run_primary(app, row)
    primary = row["primary"]
    retry = app.selected_opening_retry
    button = app.selected_opening_retry_button
    status = app.status_var.get()
    toolbar = app.playback_controls_frame
    _require(button.winfo_ismapped() and button.winfo_width() >= button.winfo_reqwidth()
             and button.cget("state") == tk.NORMAL and button.cget("text") == "续搜已选首步",
             "selected opening retry is not fully available")
    width, _ = app.root.minsize()
    _require(app.root.winfo_width() == width and toolbar.winfo_width() == toolbar.winfo_reqwidth()
             and toolbar.winfo_x() + toolbar.winfo_width() <= width, "retry toolbar overflowed at minimum width")
    _require(retry.seed == row["seed"] and retry.state_key == board and move_to_dict(retry.move) == primary["opening"]
             and retry.max_nodes == primary["node_limit"] + FALLBACK_NODES
             and app.retry_button.cget("text") == "默认重搜 10,000 节点"
             and app.alternate_retry_button.cget("text") == "低牌重搜 10,000 节点"
             and "共分配 1,250 节点" in status and f"所选队列上限 {primary['node_limit']:,} 节点" in status
             and f"共展开 {primary['total_expanded_nodes']:,} 节点" in status
             and not app.can_save_current_trace(), "wrong retry context, prior counts or ordinary actions")
    return board, retry


def _retry(app, row):
    board, retry = _offer(app, row)
    expected = row["retries"]["resume_selected"]
    with patch.object(app, "_solve_worker", wraps=app._solve_worker) as worker:
        app.selected_opening_retry_button.invoke()
        status = app.status_var.get()
        _require(app.solve_running and _hidden(app) and app.stop_button.cget("state") == tk.NORMAL
                 and f"追加 {FALLBACK_NODES:,} 节点" in status and f"累计上限 {expected['limit']:,} 节点" in status,
                 "active retry did not display the cumulative limit or cancellation control")
        _wait_for_solve(app)
        worker.assert_called_once()
        args, options = worker.call_args
        _require(options["continuation"] is retry.continuation and args[-1] == expected["limit"],
                 "worker did not resume the selected queue with the archived limit")
    _require(_hidden(app) and app.selected_opening_retry is None and app.game.state_key() == board
             and not app.history and f"共展开 {expected['total_expanded_nodes']:,} 节点" in app.status_var.get(),
             "retry was not consumed or changed the initial board or cumulative counts")
    return expected


def _verify_win(app, row, report, target, scratch):
    expected = _retry(app, row)
    phase = "两级筛选 · 续搜已选首步"
    _require(app.status_var.get().startswith(phase)
             and app.trace_details_var.get() == f"{phase} · 上限 {expected['limit']:,} 节点 · 深度 {INITIAL_DEPTH - 1}",
             "winning retry did not show its search settings")
    app.pause_button.invoke()
    source, data = read_file_reference(report, expected["outcome"]["trace"])
    trace = json.loads(data)
    moves = moves_from_trace(trace)
    _require(app.playback_paused and app.playback_index == 0 and app.playback_moves == moves
             and app.playback_search_start_step == trace["search_start_step"] == 1
             and trace["seed"] == WIN_SEED and move_to_dict(moves[0]) == expected["opening"],
             "winning retry did not preserve the complete path and opening offset")
    path = scratch / "desktop_trace.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(path)) as dialog:
        app.save_trace_button.invoke()
        dialog.assert_called_once()
    saved = path.read_bytes()
    _require(saved == data and reproduce_search(json.loads(saved)) == app.last_solve_result,
             "desktop trace differs from the independent trace or cannot reproduce the exact search")
    app.search_start_button.invoke()
    child = FreeCellGame(seed=WIN_SEED)
    _require(child.apply_move(moves[0]) and app.playback_index == 1 and app.game.state_key() == child.state_key(),
             "search start did not jump to the selected successor")
    with patch.object(simpledialog, "askinteger", return_value=len(moves) - 1):
        app.seek_step_button.invoke()
    app.step_button.invoke()
    _require(app.game.is_won() and session_moves(app.history) == moves and _hidden(app), "playback did not win")
    return {"seed": WIN_SEED, "search_start_step": 1, "path_length": len(moves), "limit": expected["limit"],
            "extra_expanded_nodes": expected["extra_expanded_nodes"], "total_expanded_nodes": expected["total_expanded_nodes"],
            "trace": _reference(source, data, target), "byte_identical_trace": True, "exact_search_and_playback": True}


def _verify_loss(app, row):
    expected = _retry(app, row)
    status = app.status_var.get()
    reason = expected["outcome"]["reason"]
    _require(f"reason={reason}" in status and f"所选队列上限 {expected['limit']:,} 节点" in status
             and not app.playback_running and not app.can_save_current_trace()
             and all(button.cget("state") == tk.NORMAL for button in (app.retry_button, app.alternate_retry_button)),
             "the exhausted retry changed the board, enabled trace saving or lost the ordinary retries")
    return {"seed": LOSS_SEED, "reason": reason, "limit": expected["limit"], "ordinary_retries_available": True}


def _verify_retirement(app, row, action):
    board, retry = _offer(app, row)
    if action == "manual_move":
        _require(app.apply_gui_move(retry.move) and app.game.state_key() != board and _hidden(app)
                 and app.selected_opening_retry is None, "manual move did not clear the retry")
        app.undo()
        _require(app.game.state_key() == board and _hidden(app), "undo resurrected a retired queue")
        return {"action": action, "current_seed": WIN_SEED, "queue_removed_after_undo": True}

    entered, release, finished = Event(), Event(), Event()
    queue = retry.continuation
    resume, worker = queue.resume, app._solve_worker
    deliver_late_win = action == "new_deal_after_result"

    def gated_resume(*args, **options):
        result = resume(*args, **options) if deliver_late_win else None
        entered.set()
        _require(release.wait(12), "GUI did not release the retry worker")
        return result if deliver_late_win else resume(*args, **options)

    def track_worker(*args, **options):
        try:
            worker(*args, **options)
        finally:
            finished.set()

    with (patch.object(queue, "resume", side_effect=gated_resume),
          patch.object(app, "_solve_worker", side_effect=track_worker) as tracked):
        app.selected_opening_retry_button.invoke()
        try:
            _require(entered.wait(12), "retry worker did not reach its queue")
            token, flag = app.playback_generation, app.solve_cancel_event
            if action == "stop":
                app.stop_button.invoke()
            else:
                with patch.object(simpledialog, "askinteger", return_value=REPLACEMENT_SEED):
                    app.start_seeded_game()
            _require(flag.is_set() and app.playback_generation != token, "GUI did not invalidate the worker")
        finally:
            release.set()
        _require(finished.wait(12), "retry worker did not exit")

    results = tracked.call_args.args[2]
    outcome = results.get_nowait()
    result, continuation, error = outcome
    reason = "won" if deliver_late_win else "cancelled"
    _require(error is None and continuation is None and result.reason == reason, "unexpected stale worker result")
    results.put(outcome)
    app._poll_solve_result(results, token, False, retry.max_nodes, app.last_solve_search_priority, (), {}, opening_retry=retry)
    app.root.update()
    seed = WIN_SEED if action == "stop" else REPLACEMENT_SEED
    _require(not app.is_autoplay_active() and app.current_seed == seed and _hidden(app) and not app.history
             and app.game.state_key() == FreeCellGame(seed=seed).state_key() and app.selected_opening_retry is None
             and not app.retry_priorities and not app.can_save_current_trace() and app.status_var.get() == "空闲",
             "a stale retry changed the current window")
    return {"action": action, "current_seed": seed, "ignored_worker_result": reason}


def run(verification, output):
    proof = verification.read_bytes()
    receipt = json.loads(proof)
    report, data = read_file_reference(verification, receipt["report"])
    comparison = json.loads(data)
    _require(receipt["byte_identical_reproduction"] and receipt["summary_independently_recounted"]
             and comparison["deals"] == list(range(6101, 6151)), "expected the verified 6101–6150 comparison")
    window, _ = read_file_reference(report, comparison["inputs"]["window_verification"])
    routing = load_fusion_routing(window)
    rows = {row["seed"]: row for row in comparison["cases"]}
    output.mkdir(parents=True, exist_ok=False)
    target = output / "verification.json"
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    app = None
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = GameGUI(root, seed=WIN_SEED, fusion_routing=routing)
        app.playback_speed_var.set(1000)
        width, height = root.minsize()
        root.geometry(f"{width}x{height + 85}+20000+20000")
        root.update()
        with TemporaryDirectory(dir=output.resolve()) as temporary:
            win = _verify_win(app, rows[WIN_SEED], report, target, Path(temporary))
        loss = _verify_loss(app, rows[LOSS_SEED])
        retirements = [_verify_retirement(app, rows[WIN_SEED], action)
                       for action in ("manual_move", "stop", "new_deal", "new_deal_after_result")]
        other_routes = []
        for seed in (REPLACEMENT_SEED, 6112, 6130):
            row = rows[seed]
            _run_primary(app, row)
            _require(_hidden(app) and app.selected_opening_retry is None
                     and app.playback_running == row["primary"]["solved"], "wrong availability on another primary route")
            other_routes.append({"seed": seed, "route": row["route"], "solved": row["primary"]["solved"]})
        return {"comparison": _reference(verification, proof, target), "win": win, "loss": loss,
                "queue_retirements": retirements, "other_routes_without_retry": other_routes,
                "verified_at_minimum_width": True, "tk_version": root.tk.call("package", "provide", "Tk")}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.comparison_verification, args.output_dir))
    except (AssertionError, KeyError, OSError, ValueError, RuntimeError, tk.TclError) as exc:
        print(f"selected opening desktop retry verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
