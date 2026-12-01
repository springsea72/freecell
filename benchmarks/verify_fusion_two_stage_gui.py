"""Exercise both fusion buttons in Tk using the independent terminal holdout."""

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
import opening_probe_search
from replay import reproduce_search
from session_io import session_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import moves_from_trace


BASELINE = "fusion_first"
CANDIDATE = "frozen_both"


def _start(app, seed, method):
    app._reset_game(seed)
    app.root.update()
    board = app.game.state_key()
    buttons = (app.fusion_tail_button, app.fusion_two_stage_button)
    for button in buttons:
        _require(button.winfo_ismapped() and button.winfo_width() >= button.winfo_reqwidth()
                 and button.cget("state") == tk.NORMAL, "fusion button unavailable on the fresh deal")
    buttons[0 if method == BASELINE else 1].invoke()
    _require(app.solve_running and all(button.cget("state") == tk.DISABLED for button in buttons),
             "fusion controls did not enter the busy state")
    return board


def _verify_win(app, row, method, report, target, scratch):
    seed, route = row["seed"], row["route"]
    outcome = row["methods"][method]
    source, data = read_file_reference(report, outcome["trace"])
    trace = json.loads(data)
    moves = moves_from_trace(trace)
    board = _start(app, seed, method)
    _wait_for_solve(app)
    status = app.status_var.get()
    app.pause_button.invoke()
    stage = {"first_stage": "首轮", "continuation": "续搜", "model_branch": "分支"}[route]
    label = "融合分流求解" if method == BASELINE else "两级筛选"
    if "opening_nodes_allocated" in outcome:
        stage += f"（共分配 {outcome['opening_nodes_allocated']:,} 节点）"
    phase = f"{label} · {stage}"
    total, budget, depth = outcome["total_expanded_nodes"], trace["max_nodes"], trace["max_depth"]
    step = trace["search_start_step"]
    _require(status.startswith(f"{phase} · 共展开 {total:,} 节点")
             and app.trace_details_var.get() == f"{phase} · 上限 {budget:,} 节点 · 深度 {depth}",
             f"unexpected search status or budget for {seed}")
    _require(app.game.state_key() == board and app.playback_running and app.playback_paused
             and app.playback_index == 0 and app.playback_moves == moves and app.playback_search_start_step == step,
             f"unexpected playback for {seed}")
    path = scratch / f"seed_{seed:06d}.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(path)) as dialog:
        app.save_trace_button.invoke()
        dialog.assert_called_once()
    _require(path.read_bytes() == data, f"desktop bytes differ from the terminal trace for {seed}")
    reproduced = reproduce_search(json.loads(path.read_bytes()))
    _require(reproduced == app.last_solve_result and reproduced.expanded_nodes == outcome["expanded_nodes"],
             f"saved trace does not replay with the original search counts for {seed}")
    _require(app.search_start_button.cget("state") == (tk.NORMAL if step else tk.DISABLED), "unexpected jump control")
    app.search_start_button.invoke()
    expected = FreeCellGame(seed=seed)
    if step:
        _require(expected.apply_move(moves[0]), "the saved opening cannot be replayed")
    _require(app.playback_index == step and app.game.state_key() == expected.state_key(), "jump did not restore the search board")
    with patch.object(simpledialog, "askinteger", return_value=len(moves) - 1):
        app.seek_step_button.invoke()
    app.step_button.invoke()
    _require(app.game.is_won() and not app.playback_running and session_moves(app.history) == moves,
             "the desktop did not finish the archived winning path")
    _require(all(button.cget("state") == tk.DISABLED for button in
                 (app.fusion_tail_button, app.fusion_two_stage_button)), "initial controls are enabled after playing moves")
    return {"seed": seed, "method": method, "status": phase, "total_expanded_nodes": total, "route": route,
            "max_nodes": budget, "search_start_step": step, "trace": _reference(source, data, target)}


def _verify_retry(app, row):
    seed, route = row["seed"], row["route"]
    board = _start(app, seed, CANDIDATE)
    _wait_for_solve(app)
    outcome = row["methods"][CANDIDATE]
    continued = route == "continuation"
    queue = app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY)
    status = app.status_var.get()
    action = "续搜" if continued else "重搜"
    _require((queue is not None) == continued and app.game.state_key() == board and not app.history,
             "failed fusion search left incorrect board or continuation")
    _require("max_nodes_exceeded" in status and f"共展开 {outcome['total_expanded_nodes']:,} 节点" in status
             and (continued or "所选队列上限 1,080 节点" in status), "unexpected exhaustion status")
    for button, text in ((app.retry_button, f"默认{action} 10,000 节点"),
                         (app.alternate_retry_button, "低牌重搜 10,000 节点")):
        _require(button.cget("state") == tk.NORMAL and button.cget("text") == text, "wrong retry button or label")
    _require(app.save_trace_button.cget("state") == tk.DISABLED, "an exhausted search enabled trace saving")
    label = app.retry_button.cget("text")
    with patch.object(app, "_solve_worker", wraps=app._solve_worker) as worker:
        app.retry_button.invoke()
        _require(app.solve_running and "10,000 节点" in app.status_var.get(), "retry did not start")
        _wait_for_solve(app)
        worker.assert_called_once()
        args, options = worker.call_args
        _require(args[-1] == 10000 and args[0].state_key() == board and options["continuation"] is queue,
                 "retry worker did not use the expected queue or new board")
    expected = solve(FreeCellGame(seed=seed), 10000, collapse_symmetries=True)
    _require(app.format_solve_result_status(expected) in app.status_var.get()
             and app.playback_running == expected.solved and app.game.state_key() == board,
             "retried result differed from an independent 10,000-node search")
    if expected.solved:
        _require(app.playback_moves == expected.moves, "retry playback differs from its independent result")
    return {"seed": seed, "route": route, "button": label, "used_original_queue": continued,
            "retry_solved": expected.solved}


def _verify_cancel(app, *, switch_deal):
    entered, release, finished = Event(), Event(), Event()
    base_probe = opening_probe_search.solve_with_continuation
    base_worker = app._solve_worker

    def delay_probe(*args, **options):
        entered.set()
        _require(release.wait(12), "the window did not release the probe")
        return base_probe(*args, **options)

    def track_worker(*args, **options):
        try:
            base_worker(*args, **options)
        finally:
            finished.set()

    seed, replacement = 5764, 5751
    with (patch.object(opening_probe_search, "solve_with_continuation", side_effect=delay_probe),
          patch.object(app, "_solve_worker", side_effect=track_worker) as worker):
        _start(app, seed, CANDIDATE)
        try:
            _require(entered.wait(12), "two-stage worker did not reach the first probe")
            token, flag = app.playback_generation, app.solve_cancel_event
            if switch_deal:
                with patch.object(simpledialog, "askinteger", return_value=replacement):
                    app.start_seeded_game()
            else:
                app.stop_button.invoke()
            _require(flag.is_set() and app.playback_generation != token, "window did not cancel the running probe")
        finally:
            release.set()
        _require(finished.wait(12), "cancelled probe worker did not exit")
    results = worker.call_args.args[2]
    result, continuation, error = results.get_nowait()
    _require(error is None and continuation is None and result.result.reason == "cancelled"
             and result.opening_branch.phase == "cancelled", "worker did not report probe cancellation")
    results.put((result, None, None))
    app._poll_solve_result(results, token, False, 3750, DEFAULT_SEARCH_PRIORITY, (), None, initial_mode="fusion_two_stage")
    app.root.update()
    expected = replacement if switch_deal else seed
    _require(not app.is_autoplay_active() and app.status_var.get() == "空闲" and app.current_seed == expected
             and app.game.state_key() == FreeCellGame(seed=expected).state_key() and not app.history
             and not app.retry_priorities and not app.can_save_current_trace(), "a cancelled result changed the current window")
    return {"action": "new_deal" if switch_deal else "stop", "result": "cancelled", "current_seed": expected}


def run(terminal_receipt, output):
    payload = terminal_receipt.read_bytes()
    proof = json.loads(payload)
    report, raw = read_file_reference(terminal_receipt, proof["report"])
    terminal = json.loads(raw)
    _require(proof["deals"] == 50 and proof["confirmed_cli_runs"] == 100 and proof["byte_identical_reproduction"]
             and terminal["deals"] == list(range(5751, 5801)), "terminal evidence is not the verified independent holdout")
    source, _ = read_file_reference(report, terminal["inputs"]["window_verification"])
    routing = load_fusion_routing(source)
    by_seed = {row["seed"]: row for row in terminal["cases"]}
    app = None
    output.mkdir(parents=True, exist_ok=False)
    target = output / "verification.json"
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = GameGUI(root, seed=5751, fusion_routing=routing)
        app.playback_speed_var.set(1000)
        width, height = root.minsize()
        root.geometry(f"{width}x{height + 85}+20000+20000")
        root.update()
        with TemporaryDirectory(dir=output.resolve()) as temporary:
            scratch = Path(temporary)
            wins = [_verify_win(app, by_seed[seed], method, report, target, scratch)
                    for seed, method in ((5751, CANDIDATE), (5771, CANDIDATE), (5763, BASELINE), (5764, CANDIDATE))]
        retries = [_verify_retry(app, by_seed[seed]) for seed in (5763, 5772)]
        cancellations = [_verify_cancel(app, switch_deal=change) for change in (False, True)]
        return {"terminal": _reference(terminal_receipt, payload, target), "wins": wins, "retries": retries,
                "cancellations": cancellations, "tk_version": root.tk.call("package", "provide", "Tk")}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.terminal_verification, args.output_dir))
    except (AssertionError, KeyError, OSError, ValueError, RuntimeError, tk.TclError) as exc:
        print(f"two-stage desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
