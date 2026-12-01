"""Verify that the fusion desktop retry resumes the original queue."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import tkinter as tk
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.verify_fusion_tail_gui import _start
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FusionRouting, load_fusion_routing
from game_model import FreeCellGame
from gui import GameGUI, filedialog, simpledialog
from session_io import session_moves
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, SearchContinuation, solve, solve_with_continuation
from trace_io import load_trace, move_to_dict, save_trace


WINNERS = (5104, 5127, 5132)


def _paused_queue(app, seed):
    _start(app, seed)
    _wait_for_solve(app)
    status = app.status_var.get()
    _require("融合分流求解 · 续搜" in status and "max_nodes_exceeded" in status, "original queue did not hit its limit")
    _require(app.current_seed == seed and app.game.state_key() == FreeCellGame(seed=seed).state_key()
             and not app.history and not app.playback_running, "failed solve changed the board")
    _require(app.retry_button.cget("state") == tk.NORMAL and app.alternate_retry_button.cget("state") == tk.NORMAL
             and app.save_trace_button.cget("state") == tk.DISABLED, "retry controls do not match the paused search")
    queue = app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY)
    _require(isinstance(queue, SearchContinuation) and len(app.retry_continuations) == 1, "default retry has no retained queue")
    return queue


def _check_archive_counts(result, outcome):
    measured = {**asdict(result), "moves": [move_to_dict(move) for move in result.moves]}
    _require(measured == {key: value for key, value in outcome.items() if key != "trace"}, "direct restart differs from archive")


def _winning_retry(app, comparison, row, output, temporary):
    seed = row["seed"]
    archived = row["retries"]["default_restart"]["outcome"]
    _, bytes_from_benchmark = read_file_reference(comparison, archived["trace"])
    board = FreeCellGame(seed=seed)
    expected = solve(board, 10000, 200, collapse_symmetries=True)
    _check_archive_counts(expected, archived)
    queue = _paused_queue(app, seed)
    with (
        patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume,
        patch("gui.solve_with_continuation") as start_search,
        patch("gui.solve") as restart,
    ):
        app.retry_button.invoke()
        _require(app.solve_running and "10,000" in app.status_var.get(), "default retry did not start")
        _wait_for_solve(app)
        resume.assert_called_once()
        _require(resume.call_args.args == (queue, 10000), "retry did not use the original queue")
        start_search.assert_not_called()
        restart.assert_not_called()
    status = app.status_var.get()
    app.pause_button.invoke()
    _require(app.playback_running and app.playback_paused and app.playback_index == 0, "unable to pause the retry win")
    _require(app.last_solve_result == expected and app.playback_moves == expected.moves, "different retry path or counts")
    _require(app.format_solve_result_status(expected) == status and not app.retry_continuations, "retry status or queue differs")
    trace_path = output / "traces" / f"seed_{seed:06d}.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(trace_path)) as dialog:
        app.save_trace_button.invoke()
        dialog.assert_called_once()
    normalized = temporary / "fresh_restart.json"
    save_trace(normalized, seed, 10000, 200, expected, collapse_symmetries=True, search_priority=DEFAULT_SEARCH_PRIORITY)
    saved = trace_path.read_bytes()
    _require(saved == normalized.read_bytes(), "desktop trace differs from fresh restart in the desktop format")
    desktop = load_trace(trace_path)
    desktop.setdefault("search_start_step", 0)
    _require(desktop == json.loads(bytes_from_benchmark), "desktop trace differs from the archived restart")
    with patch.object(simpledialog, "askinteger", return_value=len(expected.moves) - 1):
        app.seek_step_button.invoke()
    app.step_button.invoke()
    _require(app.game.is_won() and session_moves(app.history) == expected.moves, "retry playback did not win")
    avoided = row["primary"]["total_expanded_nodes"]
    return {"seed": seed, "cumulative_expanded_nodes": expected.expanded_nodes, "avoided_reexpanded_nodes": avoided,
            "additional_expanded_nodes": expected.expanded_nodes - avoided, "playback_completed": True,
            "trace": _reference(trace_path, saved, output / "verification.json")}


def _stale_retry(app, *, switch_deal):
    seed = 5104
    queue = _paused_queue(app, seed)
    entered, release, finished = Event(), Event(), Event()
    result = []
    resume = SearchContinuation.resume
    worker = app._solve_worker

    def blocked(current, budget, **options):
        _require((current, budget) == (queue, 10000), "a different queue began retrying")
        if switch_deal:
            result.append(resume(current, budget, **options))
        entered.set()
        _require(release.wait(10), "the stale-result test did not release its worker")
        if not switch_deal:
            result.append(resume(current, budget, **options))
        return result[0]

    def observed_worker(*args, **options):
        try:
            return worker(*args, **options)
        finally:
            finished.set()

    try:
        with (
            patch.object(SearchContinuation, "resume", autospec=True, side_effect=blocked),
            patch.object(app, "_solve_worker", side_effect=observed_worker),
        ):
            app.retry_button.invoke()
            _require(entered.wait(10), "retry worker did not reach its gate")
            token, flag = app.playback_generation, app.solve_cancel_event
            if switch_deal:
                app._reset_game(56)
            else:
                app.stop_button.invoke()
            expected_seed = 56 if switch_deal else seed
            _require(flag.is_set() and app.playback_generation != token, "stopping the active retry did not invalidate it")
            release.set()
            _require(finished.wait(10), "retry worker did not finish")
            app.root.update()
    finally:
        release.set()
    _require(len(result) == 1 and (result[0].solved if switch_deal else result[0].reason == "cancelled"), "unexpected worker result")
    _require(app.current_seed == expected_seed and app.game.state_key() == FreeCellGame(seed=expected_seed).state_key()
             and not app.is_autoplay_active() and not app.history and not app.can_save_current_trace()
             and not app.retry_continuations and app.retry_button.cget("state") == tk.DISABLED,
             "a stopped or old retry changed the new board or controls")
    return {"seed": seed, "current_seed": expected_seed, "worker_solved": result[0].solved, "stale_result_ignored": True}


def _verify_other_retries(app, branch_seed):
    queue = _paused_queue(app, 5104)
    with patch("gui.solve_with_continuation", wraps=solve_with_continuation) as start_search:
        app.alternate_retry_button.invoke()
        _wait_for_solve(app)
    start_search.assert_called_once()
    _require(start_search.call_args.kwargs["search_priority"] == BURIED_FIRST_SEARCH_PRIORITY
             and app.retry_continuations.get(DEFAULT_SEARCH_PRIORITY) is queue, "alternate retry did not preserve the original queue")
    app._reset_game(56)
    _require(not app.retry_continuations and app.retry_button.cget("state") == tk.DISABLED, "switching idle deals kept the prior queue")

    _start(app, branch_seed)
    _wait_for_solve(app)
    _require("融合分流求解 · 分支" in app.status_var.get() and "max_nodes_exceeded" in app.status_var.get()
             and not app.retry_continuations and app.retry_button.cget("state") == tk.NORMAL
             and app.alternate_retry_button.cget("state") == tk.NORMAL, "failed opening branch changed retry options")
    with patch("gui.solve_with_continuation", wraps=solve_with_continuation) as start_search:
        app.retry_button.invoke()
        _wait_for_solve(app)
    start_search.assert_called_once()
    _require(start_search.call_args.args[1] == 10000 and start_search.call_args.kwargs["search_priority"] == DEFAULT_SEARCH_PRIORITY,
             "opening-branch default retry did not start a clean search")
    expected = solve(FreeCellGame(seed=branch_seed), 10000, 200, collapse_symmetries=True)
    _require(app.status_var.get().startswith(app.format_solve_result_status(expected)), "branch retry differs from a fresh search")
    app.stop_playback()
    return {"alternate_kept_default_queue": True, "idle_deal_change_cleared_queue": True,
            "branch_failure_seed": branch_seed, "branch_retry_restarted": True, "branch_retry_solved": expected.solved}


def run(retry_verification, output):
    proof_bytes = retry_verification.read_bytes()
    proof = json.loads(proof_bytes)
    comparison, raw = read_file_reference(retry_verification, proof["report"])
    report = json.loads(raw)
    wins = report["summary"]["retries"]["default_restart"]["additional_wins"]
    _require(tuple(wins) == WINNERS and proof["queue_reuse_comparison"]["matched_restarts"] == 11,
             "the retry archive does not contain the expected independently verified wins")
    cases = {row["seed"]: row for row in report["cases"]}
    window, _ = read_file_reference(comparison, report["inputs"]["second_comparison"]["verification"])
    routing = load_fusion_routing(window)
    branch = cases[5102]["primary"]
    _require(branch["route"] == "model_branch" and branch["outcome"]["reason"] == "max_nodes_exceeded",
             "the archive lacks the branch-exhaustion regression case")
    output.mkdir(parents=True, exist_ok=False)
    (output / "traces").mkdir()
    root = tk.Tk()
    root.report_callback_exception = _raise_tk_error
    app = None
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = GameGUI(root, seed=WINNERS[0], fusion_routing=routing)
        app.playback_speed_var.set(1000)
        root.update()
        _require(app.fusion_tail_button.winfo_ismapped(), "the fusion solve control is not mapped")
        with TemporaryDirectory(dir=output.resolve()) as temporary:
            with patch.object(FusionRouting, "select_opening", side_effect=AssertionError("original queue invoked fusion scoring")) as selector:
                measured = [_winning_retry(app, comparison, cases[seed], output, Path(temporary)) for seed in wins]
                stopped = _stale_retry(app, switch_deal=False)
                changed = _stale_retry(app, switch_deal=True)
                selector.assert_not_called()
        other = _verify_other_retries(app, 5102)
        return {"retry_holdout": _reference(retry_verification, proof_bytes, output / "verification.json"),
                "tk_version": root.tk.call("package", "provide", "Tk"), "wins": measured, "cancel": stopped,
                "changed_deal": changed, "other_retries": other, "root_retries_skipped_fusion_scoring": True}
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.retry_verification, args.output_dir))
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError, tk.TclError) as exc:
        print(f"fusion retry desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
