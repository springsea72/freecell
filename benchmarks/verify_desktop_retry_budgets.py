"""Check retry budget labels against real search calls in a Tk window."""

import argparse
import json
from pathlib import Path
from threading import Event
import tkinter as tk
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.verify_fusion_retry_gui import _check_archive_counts, _paused_queue
from benchmarks.verify_fusion_tail_gui import _start
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from gui import GameGUI
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, solve


DEFAULT = DEFAULT_SEARCH_PRIORITY
BURIED = BURIED_FIRST_SEARCH_PRIORITY
IDLE_LABELS = ("加大预算重试", "换排序重试")


def _controls(app, expected):
    app.root.update_idletasks()
    for button, text, idle in zip((app.retry_button, app.alternate_retry_button), expected, IDLE_LABELS):
        enabled = text is not None
        _require(button.cget("text") == (text if enabled else idle)
                 and button.cget("state") == (tk.NORMAL if enabled else tk.DISABLED), "wrong retry control")
        _require(button.winfo_ismapped() and button.winfo_width() >= button.winfo_reqwidth(), "retry control clipped")
    stop = app.stop_button
    _require(stop.winfo_ismapped() and stop.winfo_width() >= stop.winfo_reqwidth(), "stop control clipped")


def _exercise(app, priority, limit, continuation, *, keyboard, expected=None):
    button, name, key = (
        (app.retry_button, "默认排序", "<Shift-F1>") if priority == DEFAULT
        else (app.alternate_retry_button, "低牌压埋优先", "<Control-F1>")
    )
    action = "从当前牌面重搜（上限" if continuation is None else "继续暂停队列（累计上限"
    ready = button.cget("text")
    with patch.object(app, "_solve_worker", wraps=app._solve_worker) as worker:
        if keyboard:
            app.root.event_generate(key, when="now")
        else:
            button.invoke()
        status = app.status_var.get()
        _require(app.solve_running and status == f"求解中 · {name} · {action} {limit:,} 节点）…",
                 f"wrong start status for {ready}: {status}")
        _controls(app, (None, None))
        _wait_for_solve(app)
        worker.assert_called_once()
        board, _, _, budget = worker.call_args.args
        options = worker.call_args.kwargs
        _require(budget == limit and options["search_priority"] == priority
                 and options["continuation"] is continuation and options["initial_mode"] is None,
                 "displayed retry disagrees with the actual worker call")
        _require(board.state_key() == FreeCellGame(seed=app.current_seed).state_key(), "retry started on the wrong board")
    if expected is not None:
        _require(app.last_solve_result == expected and app.playback_running, "retry win differs from independent result")
        app.pause_button.invoke()
        _require(app.playback_index == 0 and app.last_solve_max_nodes == limit
                 and app.last_solve_search_priority == priority, "saved solve metadata differs from the retry")
        reason = expected.reason
    else:
        _require(not app.playback_running and "max_nodes_exceeded" in app.status_var.get(), "expected a budget miss")
        reason = "max_nodes_exceeded"
    return {"input": key if keyboard else "button", "label": ready, "status": status,
            "limit": limit, "priority": priority, "resumed_queue": continuation is not None, "result": reason}


def _reset_while_retrying(app, queue, *, switch_deal):
    entered, release, finished = Event(), Event(), Event()
    worker = app._solve_worker

    def delayed_worker(*args, **kwargs):
        try:
            _require(kwargs["continuation"] is queue and args[-1] == 12500, "wrong queued retry before reset")
            entered.set()
            _require(release.wait(10), "worker did not receive reset")
            worker(*args, **kwargs)
        finally:
            finished.set()

    with patch.object(app, "_solve_worker", side_effect=delayed_worker):
        try:
            app.alternate_retry_button.invoke()
            _require(entered.wait(10) and "累计上限 12,500 节点" in app.status_var.get(), "retry did not start")
            cancel = app.solve_cancel_event
            if switch_deal:
                app._reset_game(56)
            else:
                app.stop_button.invoke()
            _require(cancel.is_set(), "reset did not cancel its worker")
        finally:
            release.set()
        _require(finished.wait(10), "worker did not exit after reset")
    app.root.update()
    _controls(app, (None, None))
    token = app.playback_generation
    app.root.event_generate("<Shift-F1>", when="now")
    app.root.event_generate("<Control-F1>", when="now")
    _require(app.playback_generation == token and not app.retry_continuations and not app.is_autoplay_active()
             and app.status_var.get() == "空闲" and app.current_seed == (56 if switch_deal else 5229),
             "a reset left stale budget labels, queues or shortcuts")


def _verify(root, routing, winner, extended, branch):
    app = GameGUI(root, seed=5220, fusion_routing=routing)
    width, height = root.minsize()
    root.geometry(f"{width}x{height + 85}+20000+20000")
    root.update()
    root.focus_force()
    root.update()
    _require(root.focus_get() is not None, "Tk focus is required to exercise keyboard shortcuts")
    start_labels = ("默认续搜 10,000 节点", "低牌重搜 10,000 节点")
    mixed_labels = ("默认续搜 12,500 节点", "低牌重搜 10,000 节点")
    win = solve(FreeCellGame(seed=5220), 10000, collapse_symmetries=True, search_priority=BURIED)
    _check_archive_counts(win, winner["orders"]["10000"]["stages"][0]["outcome"])
    long_win = solve(FreeCellGame(seed=5156), 12500, collapse_symmetries=True)
    _check_archive_counts(long_win, extended["retries"]["default_12500"]["outcome"])
    cases = []
    try:
        for keyboard in (False, True):
            queue = _paused_queue(app, 5220)
            _controls(app, start_labels)
            first = _exercise(app, DEFAULT, 10000, queue, keyboard=keyboard)
            _controls(app, mixed_labels)
            _require(app.retry_continuations[DEFAULT] is queue, "default queue was replaced")
            second = _exercise(app, BURIED, 10000, None, keyboard=keyboard, expected=win)
            cases.append({"seed": 5220, "calls": [first, second]})
        for before, after in zip(cases[0]["calls"], cases[1]["calls"]):
            _require({k: v for k, v in before.items() if k != "input"}
                     == {k: v for k, v in after.items() if k != "input"}, "button and keyboard retries differ")

        queue = _paused_queue(app, 5156)
        first = _exercise(app, DEFAULT, 10000, queue, keyboard=False)
        _controls(app, mixed_labels)
        second = _exercise(app, DEFAULT, 12500, queue, keyboard=True, expected=long_win)
        cases.append({"seed": 5156, "calls": [first, second]})

        for switch_deal in (False, True):
            queue = _paused_queue(app, 5229)
            first = _exercise(app, DEFAULT, 10000, queue, keyboard=False)
            second = _exercise(app, BURIED, 10000, None, keyboard=True)
            dual_labels = ("默认续搜 12,500 节点", "低牌续搜 12,500 节点")
            _controls(app, dual_labels)
            _reset_while_retrying(app, app.retry_continuations[BURIED], switch_deal=switch_deal)
            cases.append({"seed": 5229, "calls": [first, second], "labels_before_reset": dual_labels,
                          "reset": "new_deal" if switch_deal else "stop"})

        _require(branch["primary"]["route"] == "model_branch"
                 and branch["primary"]["outcome"]["reason"] == "max_nodes_exceeded", "invalid archived branch sample")
        for priority, keyboard in ((DEFAULT, True), (BURIED, False)):
            _start(app, 5102)
            _wait_for_solve(app)
            _require("融合分流求解 · 分支" in app.status_var.get() and not app.retry_continuations,
                     "fusion branch kept a queue on the opening board")
            _controls(app, ("默认重搜 10,000 节点", "低牌重搜 10,000 节点"))
            expected = solve(FreeCellGame(seed=5102), 10000, collapse_symmetries=True, search_priority=priority)
            call = _exercise(app, priority, 10000, None, keyboard=keyboard, expected=expected if expected.solved else None)
            cases.append({"seed": 5102, "calls": [call]})
        return {"cases": cases, "tk_version": root.tk.call("package", "provide", "Tk"),
                "both_budgets_fit_at_minimum_width": True, "button_keyboard_parity": True,
                "stale_controls_and_shortcuts_cleared": True}
    finally:
        app.stop_playback()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    proof = args.holdout_verification
    raw = proof.read_bytes()
    comparison, data = read_file_reference(proof, json.loads(raw)["report"])
    report = json.loads(data)
    inputs = report["inputs"]
    window, _ = read_file_reference(comparison, inputs["second_comparison"]["verification"])
    _, prior = read_file_reference(comparison, inputs["queue_holdout"]["report"])
    _, original = read_file_reference(comparison, inputs["retry_comparison"]["report"])
    winner = next(row for row in report["cases"] if row["seed"] == 5220)
    extended = next(row for row in json.loads(prior)["cases"] if row["seed"] == 5156)
    branch = next(row for row in json.loads(original)["cases"] if row["seed"] == 5102)
    routing = load_fusion_routing(window)
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    root.overrideredirect(True)
    root.geometry("+20000+20000")
    try:
        report = _verify(root, routing, winner, extended, branch)
    finally:
        root.destroy()
    output = args.output_dir / "verification.json"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output, {"holdout": _reference(proof, raw, output), **report})
    print(output)


if __name__ == "__main__":
    main()
