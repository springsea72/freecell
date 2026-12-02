"""Exercise the desktop 700-node opening retry in a real Tk window."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tkinter as tk
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.calibrate_selected_retry_budget import SHORT, SPLIT
from benchmarks.verify_combined_retry_gui import (
    _cancel, _check_idle_board, _check_options, _original_win, _primary_only, _split_case, _stage_fields, _start_with_mode,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_extension_gui import _verify_winning_playback
from benchmarks.verify_selected_opening_700_cli import _same_opening
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
import gui


def _read(source, reference):
    path, payload = read_file_reference(source, reference)
    return path, json.loads(payload)


def _inputs(verification, target):
    raw = verification.read_bytes()
    terminal = json.loads(raw)
    first, older = _read(verification, terminal["inputs"]["first_holdout"])
    second, latest = _read(verification, terminal["inputs"]["second_holdout"])
    calibration, frozen = _read(verification, terminal["inputs"]["calibration"])
    window, _ = read_file_reference(verification, terminal["inputs"]["window"])
    original_second, original = _read(calibration, frozen["inputs"]["last_combined"])
    original_source, original_first = _read(original_second, original["inputs"]["first_holdout"])
    original_win = next(row for row in original_first["cases"] if row["seed"] == 6696)
    rows = {row["seed"]: (source, row) for source, doc in ((first, older), (second, latest)) for row in doc["cases"]}
    _require(list(rows) == list(range(6751, 6851)) and terminal["deals_checked"] == 100
             and terminal["same_opening"]["seed"] == 6365 and terminal["same_opening"]["node_limit"] == 2330
             and terminal["standalone_opening"]["seed"] == 6828 and terminal["standalone_opening"]["solved"]
             and terminal["total_expanded_nodes"] == latest["pooled_summary"]["methods"][SHORT]["total_expanded_nodes"],
             "expected the released 700-node terminal verification")
    same_source, same, same_ref = _same_opening(calibration, target)
    return window, rows, (same_source, same), (original_source, original_win), {
        "terminal": _reference(verification, raw, target), "same_opening_archive": same_ref,
        "original_queue_archive": _reference(original_source, original_source.read_bytes(), target),
    }


def _short_case(app, source, row, target, scratch, *, original):
    seed = row["seed"]
    trial = row["opening_trials"][SHORT]
    calls = []
    resume = gui.resume_selected_opening_retry

    def record(branch, fused, **options):
        stages = resume(branch, fused, **options)
        calls.append([_stage_fields(stage) for stage in stages])
        return stages

    with (patch.object(gui, "resume_selected_opening_retry", side_effect=record),
          patch.object(gui, "split_opening_retry", wraps=gui.split_opening_retry) as split):
        _start_with_mode(app, seed, original=original, opening_mode=gui.SHORT_OPENING_MODE)
        _wait_for_solve(app)
        split.assert_not_called()
    outcome = trial["outcome"]
    _check_idle_board(app, seed, outcome)
    expected = [{key: value for key, value in stage.items() if key != "trace"} for stage in trial["stages"]]
    _require(calls == [expected] and len(expected) == 1, f"seed {seed}: desktop retry differed from the frozen terminal stage")
    stage = calls[0][0]
    _require(stage["method"] == gui.RESUME_SELECTED and app.selected_opening_retry is None
             and not app.split_opening_retry_button.winfo_manager(), "the desktop exposed a consumed opening queue")
    status = app.status_var.get()
    _require(gui.OPENING_RETRY_LABELS[gui.SHORT_OPENING_MODE] in status and f"已选续搜 {stage['nodes_allocated']:,} 节点" in status
             and f"累计 {stage['node_limit']:,}" in status, "the retry status omitted the actual queue allocation")
    record = {"seed": seed, "original_auto": original, "stage": stage, "total_expanded_nodes": outcome["total_expanded_nodes"]}
    if outcome["solved"]:
        return {**record, **_verify_winning_playback(app, seed, outcome, source, target, scratch, search_start_step=1)}
    _require(f"最终队列上限 {stage['node_limit']:,} 节点" in status
             and all(button.cget("state") == tk.NORMAL for button in (app.retry_button, app.alternate_retry_button)),
             "an exhausted selected queue did not leave normal manual retries available")
    return {**record, "whole_deal_retries_available": True}


def run(verification, output):
    target = output / "verification.json"
    window, rows, same, original, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    app = None
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = gui.GameGUI(root, seed=6828, fusion_routing=routing)
        app.playback_speed_var.set(1000)
        width, height = root.minsize()
        root.geometry(f"{width}x{height + 85}+20000+20000")
        root.update()
        _check_options(app)
        source, winner = rows[6828]
        manual = _primary_only(app, winner, original=False, split=False, offered="opening")
        _require(all(button.cget("state") == tk.NORMAL and button.winfo_width() >= button.winfo_reqwidth()
                     for button in (app.selected_opening_retry_button, app.split_opening_retry_button)),
                 "manual mode did not keep both existing opening actions")
        with TemporaryDirectory(dir=output.resolve()) as folder:
            scratch = Path(folder)
            cases = [_short_case(app, *rows[seed], target, scratch, original=enabled) for seed, enabled in ((6828, False), (6751, True))]
            cases.append(_short_case(app, *same, target, scratch, original=False))
            original_record = _original_win(app, *original, target, scratch, opening_mode=gui.SHORT_OPENING_MODE)
            original_record.pop("options")
            original_record["opening_mode"] = gui.SHORT_OPENING_MODE
            split_trial = winner["opening_trials"][SPLIT]
            split_row = {**winner, "split": split_trial, "progress_and_split": split_trial["outcome"]}
            split = _split_case(app, source, split_row, target, scratch, original=True, automatic=True)
        cancellations = [_cancel(app, replace_deal=replace, seed=6828, opening_mode=gui.SHORT_OPENING_MODE) for replace in (False, True)]
        return {"inputs": refs, "default": gui.MANUAL_OPENING_MODE, "verified_at_minimum_width": True,
                "short_cases": cases, "manual": manual, "original_queue": original_record, "stock_split": split,
                "cancellations": cancellations}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 700-node terminal entry")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (AssertionError, ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, tk.TclError) as exc:
        print(f"selected-opening 700 desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
