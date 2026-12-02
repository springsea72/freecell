"""Exercise both optional retries in a real Tk window against the terminal holdouts."""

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
from benchmarks.verify_original_queue_extension_gui import _verify_winning_playback
from benchmarks.verify_original_queue_progress_gui import _wait_gate
from benchmarks.verify_split_opening_retry_gui import _wait_for_phase
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
import gui
from solver import DEFAULT_SEARCH_PRIORITY, SearchContinuation
from trace_io import move_to_dict


def _check_options(app):
    for widget in (app.original_queue_auto_check, app.opening_retry_menu):
        _require(widget.winfo_ismapped() and widget.winfo_width() >= widget.winfo_reqwidth(),
                 "the retry controls were not fully visible at the minimum width")
    _require(not app.original_queue_auto_var.get() and app.opening_retry_var.get() == gui.MANUAL_OPENING_MODE,
             "automatic retries were enabled by default")


def _start_with_mode(app, seed, *, original, opening_mode):
    app._reset_game(seed)
    app.root.update()
    controls = (app.original_queue_auto_check, app.opening_retry_menu)
    _require(all(widget.cget("state") == tk.NORMAL for widget in controls), "retry settings were unavailable before search")
    if app.original_queue_auto_var.get() != original:
        app.original_queue_auto_check.invoke()
    menu = app.opening_retry_menu["menu"]
    choices = [menu.entrycget(index, "label") for index in range(menu.index("end") + 1)]
    _require(choices == [gui.MANUAL_OPENING_MODE, gui.SHORT_OPENING_MODE, gui.SPLIT_OPENING_MODE],
             "the menu did not offer the three opening retry modes")
    menu.invoke(choices.index(opening_mode))
    _require(app.original_queue_auto_var.get() == original and app.opening_retry_var.get() == opening_mode,
             "the retry settings did not change independently")
    app.fusion_two_stage_button.invoke()
    _require(app.solve_running and all(widget.cget("state") == tk.DISABLED for widget in controls),
             "search did not lock the automatic retry settings")


def _start(app, seed, *, original, split):
    _start_with_mode(app, seed, original=original, opening_mode=gui.SPLIT_OPENING_MODE if split else gui.MANUAL_OPENING_MODE)


def _check_idle_board(app, seed, outcome):
    _require(not app.solve_running and not app.history and app.current_seed == seed
             and app.game.state_key() == FreeCellGame(seed=seed).state_key()
             and app.can_save_current_trace() == outcome["solved"]
             and outcome["reason"] in app.status_var.get()
             and f"共展开 {outcome['total_expanded_nodes']:,} 节点" in app.status_var.get(),
             "the desktop outcome or expansion count differed from the terminal")


def _stage_fields(stage):
    return {"method": stage.method, "opening": move_to_dict(stage.move), "node_limit": stage.node_limit,
            "nodes_allocated": stage.additional_nodes, "expanded_nodes": stage.expanded_nodes, "reason": stage.result.reason}


def _primary_only(app, row, *, original, split, offered):
    seed = row["seed"]
    with patch.object(app, "_solve_worker", wraps=app._solve_worker) as worker:
        _start(app, seed, original=original, split=split)
        _wait_for_solve(app)
    worker.assert_called_once()
    _check_idle_board(app, seed, row["primary"])
    opening = app.split_opening_retry_button
    queue = app.original_queue_retry_button
    _require(bool(opening.winfo_manager()) == (offered == "opening")
             and bool(queue.winfo_manager()) == (offered == "original"),
             "the window offered the wrong manual retry")
    if original and offered == "original":
        _require("5,000 节点处未触发自动续搜" in app.status_var.get(), "the skipped original queue was not reported")
    return {"seed": seed, "options": [original, split], "manual_offer": offered}


def _original_win(app, source, row, target, scratch, *, opening_mode=gui.SPLIT_OPENING_MODE):
    seed = row["seed"]
    outcome = row["progress_and_split"]
    with patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume:
        _start_with_mode(app, seed, original=True, opening_mode=opening_mode)
        _wait_for_solve(app)
    calls = [call.args for call in resume.call_args_list]
    _require(len(calls) == 2 and calls == [(calls[0][0], 5000), (calls[0][0], 6250)],
             "original retries did not use the same retained queue and budgets")
    _check_idle_board(app, seed, outcome)
    status = app.status_var.get()
    extra = outcome["total_expanded_nodes"] - row["primary"]["total_expanded_nodes"]
    _require("自动续搜" in status and "拆分补搜" not in status and f"新展开 {extra:,} 节点" in status
             and "近期达到归堆峰值" in status and "待展开位置有近峰归堆机会" in status,
             "original queue trigger and cost did not match the terminal")
    return {"seed": seed, "options": [True, True], "limits": [5000, 6250], "extra_expanded_nodes": extra,
            **_verify_winning_playback(app, seed, outcome, source, target, scratch)}


def _split_case(app, source, row, target, scratch, *, original, automatic):
    seed = row["seed"]
    outcome = row["progress_and_split"]
    manual_queue = None
    calls = []

    split = gui.split_opening_retry

    def track_split(branch, fused, **options):
        stages = split(branch, fused, **options)
        calls.append((branch.continuation, stages))
        return stages

    with patch.object(gui, "split_opening_retry", side_effect=track_split):
        if automatic:
            _start(app, seed, original=original, split=True)
        else:
            _primary_only(app, row, original=original, split=False, offered="opening")
            button = app.split_opening_retry_button
            _require(button.cget("state") == tk.NORMAL and button.winfo_width() >= button.winfo_reqwidth(),
                     "the manual split button was not usable")
            manual_queue = app.selected_opening_retry.continuation
            button.invoke()
        _wait_for_solve(app)
    _require(len(calls) == 1 and (automatic or calls[0][0] is manual_queue), "the split retry did not use its retained queue")
    _check_idle_board(app, seed, outcome)
    stages = [_stage_fields(stage) for stage in calls[0][1]]
    expected = [{key: value for key, value in stage.items() if key != "trace"} for stage in row["split"]["stages"]]
    status = app.status_var.get()
    _require(stages == expected and gui.SPLIT_RETRY_LABEL in status
             and app.selected_opening_retry is None and not app.split_opening_retry_button.winfo_manager(),
             "split stages differed from the terminal or left a consumed queue available")
    for stage in stages:
        title = gui.OPENING_RETRY_STAGES[stage["method"]]
        _require(f"{title} {stage['nodes_allocated']:,} 节点" in status, "completion omitted an executed split stage")
    record = {"seed": seed, "options": [original, automatic], "solved": outcome["solved"],
              "total_expanded_nodes": outcome["total_expanded_nodes"], "stages": stages}
    if outcome["solved"]:
        return {**record, **_verify_winning_playback(app, seed, outcome, source, target, scratch, search_start_step=1)}
    _require(f"最终队列上限 {stages[-1]['node_limit']:,} 节点" in status
             and all(button.cget("state") == tk.NORMAL for button in (app.retry_button, app.alternate_retry_button)),
             "an exhausted split did not leave whole-deal manual retries available")
    return {**record, "whole_deal_retries_available": True}


def _cancel(app, *, replace_deal, seed=6730, opening_mode=gui.SPLIT_OPENING_MODE):
    replacement = 6701
    entered, release, finished = Event(), Event(), Event()
    resume, worker = SearchContinuation.resume, app._solve_worker
    pending = []

    def gated(queue, limit, **options):
        if limit != 1780:
            return resume(queue, limit, **options)
        win = resume(queue, limit, **options) if replace_deal else None
        entered.set()
        _require(release.wait(12), "the split worker did not leave its cancellation gate")
        return win if win is not None else resume(queue, limit, **options)

    def track(*args, **options):
        branch = options.get("retry_branch")
        if branch is None:
            return worker(*args, **options)
        retry = gui.SelectedOpeningRetry(seed, args[0].state_key(), branch, 0)
        pending.append((args[2], retry))
        try:
            worker(*args, **options)
        finally:
            finished.set()

    with (patch.object(SearchContinuation, "resume", autospec=True, side_effect=gated),
          patch.object(app, "_solve_worker", side_effect=track)):
        _start_with_mode(app, seed, original=True, opening_mode=opening_mode)
        try:
            _wait_gate(app, entered)
            _wait_for_phase(app, f"{gui.OPENING_RETRY_LABELS[opening_mode]} · 已选续搜（追加 700 节点，累计上限 1,780 节点）")
            token, event = app.playback_generation, app.solve_cancel_event
            if replace_deal:
                with patch.object(gui.simpledialog, "askinteger", return_value=replacement):
                    app.start_seeded_game()
            else:
                app.stop_button.invoke()
            _require(event.is_set() and app.playback_generation != token, "cancellation did not invalidate the worker")
        finally:
            release.set()
        _require(finished.wait(12), "the cancelled split worker did not finish")
    results, retry = pending[0]
    payload = results.get_nowait()
    while isinstance(payload, gui.OpeningRetryProgress):
        payload = results.get_nowait()
    stages, _, error = payload
    reason = "won" if replace_deal else "cancelled"
    _require(error is None and len(stages) == 1 and stages[0].result.reason == reason, "unexpected late split result")
    results.put(payload)
    app._poll_solve_result(results, token, False, retry.max_nodes, DEFAULT_SEARCH_PRIORITY, (), {},
                           opening_retry=retry, opening_retry_mode=opening_mode)
    app.root.update()
    current = replacement if replace_deal else seed
    _require(not app.is_autoplay_active() and app.current_seed == current and not app.history and not app.can_save_current_trace()
             and app.game.state_key() == FreeCellGame(seed=current).state_key() and app.status_var.get() == "空闲",
             "a late split result changed the active deal")
    return {"action": "new_deal" if replace_deal else "stop", "current_seed": current, "worker_result": reason}


def run(verification, output):
    raw = verification.read_bytes()
    second = json.loads(raw)
    first_path, first_raw = read_file_reference(verification, second["inputs"]["first_holdout"])
    window, _ = read_file_reference(verification, second["inputs"]["window"])
    first = json.loads(first_raw)
    _require(second["pooled_deals"] == list(range(6651, 6751))
             and first["terminal_trials_checked"] == second["terminal_trials_checked"] == 150
             and second["pooled_summary"]["methods"]["progress_and_split"]["additional_wins"] == [6696, 6723, 6730],
             "expected the verified two-cohort retry comparison")
    rows = {row["seed"]: row for row in first["cases"] + second["cases"]}
    target = output / "verification.json"
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    app = None
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = gui.GameGUI(root, seed=6723, fusion_routing=routing)
        app.playback_speed_var.set(1000)
        width, height = root.minsize()
        root.geometry(f"{width}x{height + 85}+20000+20000")
        root.update()
        _check_options(app)
        offers = [_primary_only(app, rows[seed], original=original, split=split, offered=offer) for seed, original, split, offer in (
            (6723, True, False, "opening"), (6696, False, True, "original"),
            (6733, True, True, "original"), (6701, True, True, None),
        )]
        with TemporaryDirectory(dir=output.resolve()) as folder:
            scratch = Path(folder)
            original = _original_win(app, first_path, rows[6696], target, scratch)
            splits = [_split_case(app, verification, rows[seed], target, scratch, original=original_on, automatic=automatic)
                      for seed, original_on, automatic in ((6723, False, False), (6723, True, True),
                                                           (6730, False, True), (6739, True, True))]
        cancellations = [_cancel(app, replace_deal=replace) for replace in (False, True)]
        return {"terminal_holdout": _reference(verification, raw, target), "defaults_off": True,
                "verified_at_minimum_width": True, "primary_only": offers, "original_queue": original,
                "opening_splits": splits, "cancellations": cancellations}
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
    except (AssertionError, KeyError, TypeError, ValueError, OSError, RuntimeError, tk.TclError) as exc:
        print(f"desktop combined retries verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
