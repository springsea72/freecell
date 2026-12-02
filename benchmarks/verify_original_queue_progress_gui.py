"""Verify optional automatic original-queue extension in a real Tk window."""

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
from benchmarks.verify_original_queue_extension_gui import _hidden, _offer, _verify_winning_playback
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from gui import GameGUI, simpledialog
from solver import DEFAULT_SEARCH_PRIORITY, SearchContinuation, solve


WINNERS = (6564, 6637, 6640)
SKIPPED = 6557
EXTENDED_LOSS = 6554
REPLACEMENT = 6551
RECENT = "近期达到归堆峰值"
PENDING = "待展开位置有近峰归堆机会"


def _begin(app, seed):
    app._reset_game(seed)
    app.root.update()
    _require(app.original_queue_auto_var.get() and app.original_queue_auto_check.cget("state") == tk.NORMAL,
             "the enabled auto option was not available at the initial deal")
    app.fusion_two_stage_button.invoke()
    _require(app.solve_running and _hidden(app) and app.original_queue_auto_check.cget("state") == tk.DISABLED,
             "the original search did not enter the expected busy state")


def _verified_resume(app, seed, limits):
    with patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume:
        _begin(app, seed)
        _wait_for_solve(app)
    calls = [call.args for call in resume.call_args_list]
    queue = calls[0][0]
    _require(calls == [(queue, limit) for limit in limits], "unexpected search limits or a replaced queue")
    return queue


def _verify_auto(app, evidence, source, target, scratch):
    seed = evidence["seed"]
    queue = _verified_resume(app, seed, (5000, 6250))
    status = app.status_var.get()
    extra, total = evidence["extra_expanded_nodes"], evidence["total_expanded_nodes"]
    signals = evidence["progress"]
    _require("自动续搜" in status and "6,250 节点" in status and f"新展开 {extra:,} 节点" in status
             and f"共展开 {total:,} 节点" in status and _hidden(app) and not app.history
             and app.game.state_key() == FreeCellGame(seed=seed).state_key(), "automatic extension changed the board or its accounting")
    _require((RECENT in status) == signals["recent_peak"] and (PENDING in status) == signals["pending_near_peak_home"],
             "the window reported different pause signals from the terminal")
    record = {"seed": seed, "recent_peak": signals["recent_peak"], "pending_near_peak_home": signals["pending_near_peak_home"],
              "solved": evidence["solved"], "extra_expanded_nodes": extra, "total_expanded_nodes": total}
    if evidence["solved"]:
        return {**record, **_verify_winning_playback(app, seed, evidence, source, target, scratch)}
    _require(app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY) is queue and app.retry_button.cget("state") == tk.NORMAL
             and app.retry_button.cget("text") == "默认续搜 10,000 节点", "automatic failure did not preserve the deeper retry")
    return {**record, "deeper_retry_available": True}


def _verify_skipped(app, evidence):
    seed = evidence["seed"]
    queue = _verified_resume(app, seed, (5000,))
    status = app.status_var.get()
    _require("5,000 节点处未触发自动续搜" in status and f"共展开 {evidence['total_expanded_nodes']:,} 节点" in status
             and app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY) is queue and not app.can_save_current_trace()
             and app.original_queue_retry_button.winfo_ismapped()
             and app.original_queue_retry_button.cget("state") == tk.NORMAL, "skipping did not leave the paused queue available")
    with patch.object(queue, "resume", wraps=queue.resume) as resume:
        app.original_queue_retry_button.invoke()
        _wait_for_solve(app)
    resume.assert_called_once()
    direct = solve(FreeCellGame(seed=seed), 6250, 200, collapse_symmetries=True)
    _require(resume.call_args.args == (6250,) and not direct.solved and _hidden(app)
             and app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY) is queue
             and f"共展开 {direct.expanded_nodes:,} 节点" in app.status_var.get(), "manual extension did not match the fresh search")
    return {"seed": seed, "stopped_at_5000": True, "manual_extension_at_6250": True, "manual_expanded_nodes": direct.expanded_nodes}


def _wait_gate(app, entered):
    deadline = monotonic() + 12
    while not entered.is_set() and monotonic() < deadline:
        app.root.update()
        sleep(0.005)
    _require(entered.is_set(), "the auto extension did not reach the cancellation gate")


def _verify_cancel(app, *, replace_deal):
    seed = WINNERS[0]
    entered, release, finished = Event(), Event(), Event()
    resume, worker = SearchContinuation.resume, app._solve_worker
    pending = []

    def gated(queue, limit, **options):
        if limit != 6250:
            return resume(queue, limit, **options)
        early = resume(queue, limit, **options) if replace_deal else None
        entered.set()
        _require(release.wait(12), "the extension worker did not leave its gate")
        return early if early is not None else resume(queue, limit, **options)

    def track(*args, **options):
        if args[3] != 6250:
            return worker(*args, **options)
        pending.append(args[2])
        try:
            worker(*args, **options)
        finally:
            finished.set()

    with (patch.object(SearchContinuation, "resume", autospec=True, side_effect=gated),
          patch.object(app, "_solve_worker", side_effect=track)):
        _begin(app, seed)
        try:
            _wait_gate(app, entered)
            token, event = app.playback_generation, app.solve_cancel_event
            _require("自动续搜" in app.status_var.get() and "累计上限 6,250 节点" in app.status_var.get(),
                     "the running extension status did not show its budget")
            if replace_deal:
                with patch.object(simpledialog, "askinteger", return_value=REPLACEMENT):
                    app.start_seeded_game()
            else:
                app.stop_button.invoke()
            _require(event.is_set() and app.playback_generation != token, "the interface did not cancel the auto extension")
        finally:
            release.set()
        _require(finished.wait(12), "cancelled auto extension did not finish")
    results = pending[0]
    payload = results.get_nowait()
    result, _, error = payload
    _require(error is None and result.reason == ("won" if replace_deal else "cancelled"), "unexpected late worker result")
    results.put(payload)
    app._poll_solve_result(results, token, False, 6250, DEFAULT_SEARCH_PRIORITY, (), {}, original_queue_expanded=0)
    app.root.update()
    current = REPLACEMENT if replace_deal else seed
    _require(app.current_seed == current and app.game.state_key() == FreeCellGame(seed=current).state_key()
             and not app.is_autoplay_active() and not app.history and not app.can_save_current_trace()
             and not app.retry_continuations and app.status_var.get() == "空闲", "a late automatic result changed the active deal")
    return {"action": "new_deal" if replace_deal else "stop", "current_seed": current, "worker_result": result.reason}


def run(verification, output):
    raw = verification.read_bytes()
    terminal = json.loads(raw)
    window, _ = read_file_reference(verification, terminal["inputs"]["window"])
    evidence = {row["seed"]: row for row in terminal["original_queue_pauses"]}
    _require(terminal["deals_checked"] == 100 and [seed for seed in WINNERS if evidence[seed]["solved"]] == list(WINNERS)
             and not evidence[EXTENDED_LOSS]["solved"] and evidence[EXTENDED_LOSS]["original_queue_extended"]
             and not evidence[SKIPPED]["original_queue_extended"], "terminal receipt does not cover the required cases")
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
        root.update()
        checkbox = app.original_queue_auto_check
        _require(not app.original_queue_auto_var.get() and checkbox.winfo_ismapped()
                 and checkbox.winfo_width() >= checkbox.winfo_reqwidth(), "the default-off checkbox does not fit the window")
        _offer(app, WINNERS[0])
        checkbox.invoke()
        with TemporaryDirectory(dir=output.resolve()) as folder:
            cases = [_verify_auto(app, evidence[seed], verification, target, Path(folder)) for seed in (*WINNERS, EXTENDED_LOSS)]
        skipped = _verify_skipped(app, evidence[SKIPPED])
        cancellations = [_verify_cancel(app, replace_deal=replace) for replace in (False, True)]
        _begin(app, 6471)
        _wait_for_solve(app)
        _require(_hidden(app) and app.split_opening_retry_button.cget("state") == tk.NORMAL
                 and "自动续搜" not in app.status_var.get(), "the model branch lost its existing split retry")
        return {"terminal": _reference(verification, raw, target), "default_off": True, "verified_at_minimum_width": True,
                "cases": cases, "skipped": skipped, "cancellations": cancellations, "model_branch_manual_split_seed": 6471}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="the terminal progress verification")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError, tk.TclError) as exc:
        print(f"original queue progress desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
