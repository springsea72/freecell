"""Exercise the fixed 700/550 opening retry in a real Tk game window."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import tkinter as tk
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import _inputs as _cli_inputs
from benchmarks.verify_selected_opening_retry_gui import _offer, _run_primary
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from gui import SPLIT_OPENING_MODE, GameGUI, OpeningRetryProgress, filedialog, simpledialog
import opening_retry
from replay import reproduce_search
from session_io import session_moves
from trace_io import moves_from_trace


SEEDS = (6347, 6399, 6365, 6382)
REPLACEMENT_SEED = 6301
BUTTON_LABEL = "拆分补搜 700/550"


def _hidden(app):
    return all(button.cget("state") == tk.DISABLED and not button.winfo_manager()
               for button in (app.selected_opening_retry_button, app.split_opening_retry_button))


def _two_actions(app, row):
    board, retry = _offer(app, row)
    button = app.split_opening_retry_button
    _require(button.winfo_ismapped() and button.winfo_width() >= button.winfo_reqwidth()
             and button.cget("state") == tk.NORMAL and button.cget("text") == BUTTON_LABEL,
             "split retry is not fully available next to the full retry")
    return board, retry


def _verify_case(app, report, row, evidence, target, scratch):
    seed, trial = row["seed"], row["split"]
    initial, retry = _two_actions(app, row)
    with patch.object(app, "_solve_worker", wraps=app._solve_worker) as worker:
        app.split_opening_retry_button.invoke()
        _require(_hidden(app) and app.solve_running and app.stop_button.cget("state") == tk.NORMAL,
                 "split retry did not enter the cancellable busy state")
        _wait_for_solve(app)
        worker.assert_called_once()
        _require(worker.call_args.kwargs["retry_branch"].continuation is retry.continuation,
                 "split retry did not use the actual retained queue")
    status = app.status_var.get()
    _require(_hidden(app) and app.selected_opening_retry is None and not app.history and app.game.state_key() == initial,
             "split retry changed the original board or left a consumed queue available")
    _require(f"共展开 {evidence['total_expanded_nodes']:,} 节点" in status and BUTTON_LABEL in status,
             "split retry did not display the complete search counts")
    for stage in evidence["stages"]:
        allocated = stage["nodes_allocated"]
        label = "已选续搜" if stage["method"] == "resume_selected" else "融合重搜"
        _require(f"{label} {allocated:,} 节点" in status, "the completed status omitted an executed stage budget")
        if stage["method"] == "resume_selected":
            _require(f"累计 {stage['node_limit']:,}" in status, "the selected cumulative limit was omitted")
    final = evidence["stages"][-1]
    record = {"seed": seed, "stages": evidence["stages"], "total_expanded_nodes": evidence["total_expanded_nodes"],
              "same_opening": trial["same_opening"], "solved": trial["solved"]}
    if not trial["solved"]:
        _require(not app.playback_running and not app.can_save_current_trace()
                 and f"最终队列上限 {final['node_limit']:,} 节点" in status
                 and all(button.cget("state") == tk.NORMAL for button in (app.retry_button, app.alternate_retry_button)),
                 "a failed split did not leave the normal whole-deal retries available")
        return record

    app.pause_button.invoke()
    trace_path, raw = read_file_reference(report, trial["stages"][final["method"]]["outcome"]["trace"])
    trace = json.loads(raw)
    moves = moves_from_trace(trace)
    _require(app.playback_paused and app.playback_index == 0 and app.playback_moves == moves
             and app.playback_search_start_step == 1 and f"上限 {final['node_limit']:,} 节点" in app.trace_details_var.get(),
             "split retry playback did not use the winning search settings")
    exported = scratch / "desktop_trace.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(exported)):
        app.save_trace_button.invoke()
    payload = exported.read_bytes()
    _require(payload == raw and reproduce_search(json.loads(payload)) == app.last_solve_result,
             "the saved split retry trace did not exactly reproduce")
    child = FreeCellGame(seed=seed)
    app.search_start_button.invoke()
    _require(child.apply_move(moves[0]) and app.playback_index == 1 and app.game.state_key() == child.state_key(),
             "search-start jump did not apply the winning opening")
    with patch.object(simpledialog, "askinteger", return_value=len(moves) - 1):
        app.seek_step_button.invoke()
    app.step_button.invoke()
    _require(app.game.is_won() and session_moves(app.history) == moves, "the complete split path did not win")
    return {**record, "search_start_step": 1, "exact_search_and_playback": True, "trace": _reference(trace_path, raw, target)}


def _wait_for_phase(app, text):
    until = monotonic() + 5
    while monotonic() < until:
        app.root.update()
        if text in app.status_var.get():
            return
        sleep(0.01)
    raise ValueError(f"the window did not display the live stage budget: {text}")


def _verify_cancel(app, row, *, replace_deal):
    initial, retry = _two_actions(app, row)
    entered, release, finished = Event(), Event(), Event()
    original = opening_retry.solve if replace_deal else retry.continuation.resume
    owner, method = (opening_retry, "solve") if replace_deal else (retry.continuation, "resume")
    worker = app._solve_worker

    def wait_at_stage(*args, **kwargs):
        entered.set()
        _require(release.wait(12), "the GUI did not release the split stage")
        return original(*args, **kwargs)

    def track(*args, **kwargs):
        try:
            worker(*args, **kwargs)
        finally:
            finished.set()

    with patch.object(owner, method, side_effect=wait_at_stage), patch.object(app, "_solve_worker", side_effect=track) as tracked:
        app.split_opening_retry_button.invoke()
        try:
            _require(entered.wait(12), "the retry worker did not reach the expected stage")
            expected = "融合重搜（追加 550 节点，累计上限 550 节点）" if replace_deal else "已选续搜（追加 700 节点，累计上限 1,780 节点）"
            _wait_for_phase(app, expected)
            token, flag = app.playback_generation, app.solve_cancel_event
            if replace_deal:
                with patch.object(simpledialog, "askinteger", return_value=REPLACEMENT_SEED):
                    app.start_seeded_game()
            else:
                app.stop_button.invoke()
            _require(flag.is_set() and app.playback_generation != token, "the GUI did not invalidate the in-flight split")
        finally:
            release.set()
        _require(finished.wait(12), "the split retry worker did not exit")
    results = tracked.call_args.args[2]
    payload = results.get_nowait()
    while isinstance(payload, OpeningRetryProgress):
        payload = results.get_nowait()
    stages, continuation, error = payload
    expected_methods = ["resume_selected", "restart_fusion"] if replace_deal else ["resume_selected"]
    _require(error is None and continuation is None and [stage.method for stage in stages] == expected_methods
             and stages[-1].result.reason == "cancelled", "split cancellation ran the wrong stages")
    results.put(payload)
    app._poll_solve_result(results, token, False, retry.max_nodes, app.last_solve_search_priority, (), {},
                           opening_retry=retry, opening_retry_mode=SPLIT_OPENING_MODE)
    app.root.update()
    seed = REPLACEMENT_SEED if replace_deal else row["seed"]
    expected_board = FreeCellGame(seed=seed).state_key() if replace_deal else initial
    _require(not app.is_autoplay_active() and _hidden(app) and app.current_seed == seed and app.game.state_key() == expected_board
             and not app.history and not app.can_save_current_trace() and app.status_var.get() == "空闲",
             "a late worker result changed the window after cancellation")
    return {"action": "new_deal" if replace_deal else "stop", "stage": stages[-1].method, "current_seed": seed,
            "worker_result": "cancelled", "live_budget_displayed": True}


def run(verification, output):
    raw = verification.read_bytes()
    terminal = json.loads(raw)
    reference, _ = read_file_reference(verification, terminal["holdout"]["verification"])
    target = output / "verification.json"
    window, rows, _ = _cli_inputs(reference, target)
    by_seed = {row["seed"]: (report, row) for report, row in rows}
    results = {row["seed"]: row for row in terminal["opt_in_cases"]}
    _require(terminal["default_deals_checked"] == 100 and all(seed in results for seed in SEEDS),
             "expected the verified terminal split cases")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    app = None
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = GameGUI(root, seed=SEEDS[0], fusion_routing=routing)
        app.playback_speed_var.set(1000)
        width, height = root.minsize()
        root.geometry(f"{width}x{height + 85}+20000+20000")
        root.update()
        _require(_hidden(app), "the fresh deal should not offer either retry")
        with TemporaryDirectory(dir=output.resolve()) as scratch:
            cases = [_verify_case(app, *by_seed[seed], results[seed], target, Path(scratch)) for seed in SEEDS]
        cancellations = [_verify_cancel(app, by_seed[6399][1], replace_deal=replace) for replace in (False, True)]
        for seed in (6301, 6316):
            _run_primary(app, by_seed[seed][1])
            _require(_hidden(app), "another primary route exposed the split action")
        return {"terminal": _reference(verification, raw, target), "cases": cases, "cancellations": cancellations,
                "hidden_on_other_routes": [6301, 6316], "verified_at_minimum_width": True}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, tk.TclError) as exc:
        print(f"desktop split retry verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
