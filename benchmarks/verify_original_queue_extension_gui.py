"""Verify the desktop original-queue extension against the released terminal."""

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
from replay import reproduce_search
from session_io import session_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import moves_from_trace


WINNERS = (6530, 6541)
LOSS = 6503
REPLACEMENT = 6451
BUTTON_TEXT = "原队列续搜 6,250 节点"


def _hidden(app):
    button = app.original_queue_retry_button
    return not button.winfo_manager() and button.cget("state") == tk.DISABLED


def _primary(app, seed, *, two_stage=True):
    app._reset_game(seed)
    app.root.update()
    _require(_hidden(app), "a fresh deal exposed the extension")
    button = app.fusion_two_stage_button if two_stage else app.fusion_tail_button
    button.invoke()
    _require(app.solve_running and _hidden(app), "extension was offered during the original search")
    _wait_for_solve(app)


def _offer(app, seed):
    _primary(app, seed)
    queue = app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY)
    button = app.original_queue_retry_button
    _require(queue is not None and app.original_queue_retry.routed.continuation is queue
             and "两级筛选 · 续搜" in app.status_var.get() and "max_nodes_exceeded" in app.status_var.get(),
             "the original queue did not pause at 5,000 nodes")
    _require(button.cget("text") == BUTTON_TEXT and button.cget("state") == tk.NORMAL and button.winfo_ismapped()
             and button.winfo_width() >= button.winfo_reqwidth()
             and app.retry_button.cget("text") == "默认续搜 10,000 节点" and app.retry_button.cget("state") == tk.NORMAL
             and not app.split_opening_retry_button.winfo_manager(), "the original retry options do not fit the window")
    return queue


def _start_extension(app):
    app.original_queue_retry_button.invoke()
    _require(app.solve_running and _hidden(app) and app.stop_button.cget("state") == tk.NORMAL
             and "追加 1,250 节点，累计上限 6,250 节点" in app.status_var.get(),
             "extension did not expose its running budget and stop control")


def _verify_case(app, seed, evidence, source, target, scratch):
    queue = _offer(app, seed)
    initial = app.game.state_key()
    with patch.object(queue, "resume", wraps=queue.resume) as resume:
        _start_extension(app)
        _wait_for_solve(app)
        resume.assert_called_once()
        _require(resume.call_args.args == (6250,), "extension did not use the retained queue at 6,250 nodes")
    status = app.status_var.get()
    total, extra = (evidence[key] for key in ("total_expanded_nodes", "extra_expanded_nodes"))
    _require(BUTTON_TEXT in status and f"新展开 {extra:,} 节点" in status and f"共展开 {total:,} 节点" in status
             and _hidden(app) and app.original_queue_retry is None and app.game.state_key() == initial and not app.history,
             "completed extension did not report the budget and search counts or changed the board")
    record = {"seed": seed, "total_expanded_nodes": total, "extra_expanded_nodes": extra, "solved": evidence["solved"]}
    if not evidence["solved"]:
        _require(app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY) is queue and not app.can_save_current_trace()
                 and app.retry_button.cget("text") == "默认续搜 10,000 节点", "the extended queue was not retained")
        with patch.object(queue, "resume", wraps=queue.resume) as resume:
            app.retry_button.invoke()
            _wait_for_solve(app)
            resume.assert_called_once()
            _require(resume.call_args.args == (10000,), "the 10,000-node retry did not keep the same queue")
        expected = solve(FreeCellGame(seed=seed), 10000, 200, collapse_symmetries=True)
        _require(app.status_var.get().startswith(app.format_solve_result_status(expected)) and _hidden(app)
                 and (app.last_solve_result == expected if expected.solved else app.last_solve_result is None),
                 "the deeper retry differed from a fresh 10,000-node search")
        return {**record, "continued_to_10000": True, "deeper_solved": expected.solved}

    return {**record, **_verify_winning_playback(app, seed, evidence, source, target, scratch)}


def _verify_winning_playback(app, seed, evidence, source, target, scratch, *, search_start_step=0):
    app.pause_button.invoke()
    archive, raw = read_file_reference(source, evidence["trace"])
    trace = json.loads(raw)
    moves = moves_from_trace(trace)
    _require(app.playback_running and app.playback_paused and app.playback_index == 0 and app.playback_moves == moves
             and app.last_solve_search_start_step == app.playback_search_start_step == search_start_step
             and f"上限 {trace['max_nodes']:,} 节点" in app.trace_details_var.get(),
             "playback did not use the archived search settings")
    destination = scratch / f"seed_{seed:06d}.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(destination)):
        app.save_trace_button.invoke()
    _require(destination.read_bytes() == raw and reproduce_search(trace) == app.last_solve_result,
             "saved extension trace did not exactly match and reproduce the terminal win")
    child = FreeCellGame(seed=seed)
    if search_start_step == 1:
        app.search_start_button.invoke()
    else:
        app.step_button.invoke()
    _require(child.apply_move(moves[0]) and app.playback_index == 1 and app.game.state_key() == child.state_key(),
             "the first step of playback diverged")
    with patch.object(simpledialog, "askinteger", return_value=len(moves) - 1):
        app.seek_step_button.invoke()
    app.step_button.invoke()
    _require(app.game.is_won() and session_moves(app.history) == moves, "the full desktop playback did not win")
    return {"search_start_step": search_start_step, "exact_search_and_playback": True, "trace": _reference(archive, raw, target)}


def _verify_cancel(app, *, replace_deal):
    queue = _offer(app, WINNERS[0])
    entered, release, finished = Event(), Event(), Event()
    resume, worker = queue.resume, app._solve_worker

    def gated(limit, **options):
        result = resume(limit, **options) if replace_deal else None
        entered.set()
        _require(release.wait(12), "the cancellation check did not release the queue")
        return result if result is not None else resume(limit, **options)

    def track(*args, **options):
        try:
            worker(*args, **options)
        finally:
            finished.set()

    with patch.object(queue, "resume", side_effect=gated), patch.object(app, "_solve_worker", side_effect=track) as tracked:
        _start_extension(app)
        try:
            _require(entered.wait(12), "the extension worker did not reach the cancellation gate")
            token, event = app.playback_generation, app.solve_cancel_event
            if replace_deal:
                with patch.object(simpledialog, "askinteger", return_value=REPLACEMENT):
                    app.start_seeded_game()
            else:
                app.stop_button.invoke()
            _require(event.is_set() and app.playback_generation != token, "the UI did not invalidate the worker")
        finally:
            release.set()
        _require(finished.wait(12), "the invalidated worker did not finish")
    results = tracked.call_args.args[2]
    payload = results.get_nowait()
    result, _, error = payload
    _require(error is None and result.reason == ("won" if replace_deal else "cancelled"), "unexpected worker result")
    results.put(payload)
    app._poll_solve_result(results, token, False, 6250, DEFAULT_SEARCH_PRIORITY, (), {}, original_queue_expanded=0)
    app.root.update()
    seed = REPLACEMENT if replace_deal else WINNERS[0]
    _require(app.current_seed == seed and app.game.state_key() == FreeCellGame(seed=seed).state_key()
             and not app.is_autoplay_active() and not app.history and not app.can_save_current_trace()
             and _hidden(app) and not app.retry_continuations and app.status_var.get() == "空闲",
             "the cancelled or late result modified the board")
    return {"action": "new_deal" if replace_deal else "stop", "current_seed": seed, "worker_result": result.reason}


def run(verification, output):
    raw = verification.read_bytes()
    terminal = json.loads(raw)
    window, _ = read_file_reference(verification, terminal["inputs"]["window"])
    evidence = {row["seed"]: row for row in terminal["combined_retry_cases"]}
    _require(terminal["combined_deals_checked"] == 100 and all(evidence[seed]["original_queue_extended"] for seed in (*WINNERS, LOSS)),
             "terminal receipt does not cover original queue wins and losses")
    target = output / "verification.json"
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    app = None
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = GameGUI(root, seed=WINNERS[0], fusion_routing=routing)
        app.playback_speed_var.set(1000)
        width, height = root.minsize()
        root.geometry(f"{width}x{height + 85}+20000+20000")
        with TemporaryDirectory(dir=output.resolve()) as scratch:
            cases = [_verify_case(app, seed, evidence[seed], verification, target, Path(scratch)) for seed in (*WINNERS, LOSS)]
        cancellations = [_verify_cancel(app, replace_deal=replace) for replace in (False, True)]
        for seed, two_stage in ((6451, True), (6471, True), (6503, False)):
            _primary(app, seed, two_stage=two_stage)
            _require(_hidden(app), "a different search route exposed the original queue extension")
        return {"terminal": _reference(verification, raw, target), "cases": cases, "cancellations": cancellations,
                "guard_cases": [{"seed": 6451, "mode": "two_stage_win"}, {"seed": 6471, "mode": "two_stage_branch"},
                                {"seed": 6503, "mode": "fusion_tail"}], "verified_at_minimum_width": True}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="the original queue terminal verification")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError, tk.TclError) as exc:
        print(f"original queue extension desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
