"""Verify staged search, playback, and saving in a real Tk game window."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import tkinter as tk
from unittest.mock import patch

from artifact_integrity import manifest_file_reference
from benchmarks.rank_divergent_successors import _fingerprint
from benchmarks.search_all_divergent_successors import _read_reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from gui import GameGUI, filedialog, messagebox, simpledialog
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from session_io import load_session, session_moves
from trace_io import moves_from_trace


def _require(check, message):
    if not check:
        raise ValueError(message)


def _raise_tk_error(_type, error, traceback):
    raise error.with_traceback(traceback)


def _wait_for_solve(app):
    deadline = time.monotonic() + 15
    while app.solve_running:
        app.root.update()
        if time.monotonic() >= deadline and app.solve_running:
            raise ValueError("Tk did not receive the background search result")
        time.sleep(0.005)


def _verify_win(app, case, cli_report, target, scratch, initial):
    app.pause_button.invoke()
    _require(app.playback_paused and app.playback_index == 0, "could not pause playback at the initial deal")
    archived, contents = _read_reference(cli_report, case["trace"])
    trace = json.loads(contents)
    moves = moves_from_trace(trace)
    branch = case["phase"] == "fallback"
    start = int(branch)
    budget, depth = (FALLBACK_NODES, INITIAL_DEPTH - 1) if branch else (FIRST_STAGE_NODES, INITIAL_DEPTH)
    phase = "分支" if branch else "首轮"
    _require(trace["seed"] == case["seed"] and len(moves) == case["path_length"]
             and trace["search_start_step"] == start, "archived trace does not match the terminal report")
    _require(app.playback_moves == moves and app.playback_search_start_step == start,
             "desktop playback path or starting step differs from the terminal report")
    _require(app.trace_details_var.get() == f"两阶段求解 · {phase} · 上限 {budget:,} 节点 · 深度 {depth}",
             "desktop playback displays different search settings")
    _require(app.save_trace_button.cget("state") == tk.NORMAL, "desktop save button is disabled for a win")
    destination = scratch / f"trace-{case['seed']}.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(destination)) as dialog:
        app.save_trace_button.invoke()
        dialog.assert_called_once()
    _require(destination.read_bytes() == contents, "desktop saved trace bytes differ from the terminal report")

    _require(app.search_start_button.cget("state") == (tk.NORMAL if branch else tk.DISABLED),
             "search start control has the wrong state")
    app.search_start_button.invoke()
    if branch:
        _require(initial.apply_move(moves[0]), "archived first move is illegal")
    _require(app.playback_index == start and app.game.state_key() == initial.state_key()
             and session_moves(app.history) == moves[:start], "search start control reached the wrong board")

    # Seek through the earlier moves and use the single-step control for the last move.
    with patch.object(simpledialog, "askinteger", return_value=len(moves) - 1) as dialog:
        app.seek_step_button.invoke()
        dialog.assert_called_once()
    app.step_button.invoke()
    _require(app.playback_index == len(moves) and app.game.is_won() and not app.playback_running
             and app.status_var.get() == "播放完成" and session_moves(app.history) == moves,
             "desktop did not finish playback with the archived winning moves")
    return {"search_start_step": start, "playback_completed": True,
            "trace": {**case["trace"], "path": manifest_file_reference(archived, target)}}


def _verify_failure(app, case, scratch, initial):
    _require(app.staged_solve_button.cget("state") == tk.NORMAL, "staged solve could not be started again")
    _require(app.search_start_button.cget("state") == tk.DISABLED
             and app.save_trace_button.cget("state") == tk.DISABLED, "an unsolved deal offered a solution control")
    destination = scratch / f"session-{case['seed']}.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(destination)) as dialog:
        app.save_trace_button.invoke()
        dialog.assert_not_called()
        _require(not destination.exists(), "unsolved deal saved a trace")
        _require(app.save_session_button.cget("state") == tk.NORMAL, "unsolved deal could not save the board")
        app.save_session_button.invoke()
        dialog.assert_called_once()
    saved_seed, saved_game, history = load_session(destination)
    _require(saved_seed == case["seed"] and saved_game.state_key() == initial.state_key() and not history,
             "saved board differs from the initial deal")
    return {"trace_available": False, "initial_session_saved": True}


def _verify_case(app, case, cli_report, target, scratch):
    seed = case["seed"]
    initial = FreeCellGame(seed=seed)
    app._reset_game(seed)
    app.root.update()
    _require(app.staged_solve_button.cget("state") == tk.NORMAL, "staged solve unavailable at the initial deal")
    app.staged_solve_button.invoke()
    _require(app.solve_running and app.staged_solve_button.cget("state") == tk.DISABLED,
             "staged button did not start a background search")
    _wait_for_solve(app)
    phase = {"first_stage": "首轮", "fallback": "分支"}[case["phase"]]
    outcome = "solved" if case["solved"] else "failed"
    status = app.status_var.get()
    prefix = f"两阶段求解 · {phase} · 共展开 {case['total_expanded_nodes']:,} 节点 · {outcome}: "
    _require(status.startswith(prefix) and status.endswith(f"path length={case['path_length']}"),
             f"desktop status differs from the terminal report: {status}")
    _require(app.playback_running == case["solved"] and app.game.state_key() == initial.state_key()
             and not app.history, "search completion left an unexpected board or playback state")

    if case["solved"]:
        evidence = _verify_win(app, case, cli_report, target, scratch, initial)
    else:
        evidence = _verify_failure(app, case, scratch, initial)
    app.root.update()
    return {"seed": seed, "phase": case["phase"], "solved": case["solved"], "status": status, **evidence}


def run(cli_report, output_dir):
    payload = cli_report.read_bytes()
    report = json.loads(payload)
    _read_reference(cli_report, report["confirmation"])
    cases = report["cases"]
    _require(cases and len({case["seed"] for case in cases}) == len(cases), "missing or duplicate terminal deals")
    target = output_dir / "verification.json"
    output_dir.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    app = None
    root.report_callback_exception = _raise_tk_error
    results = []
    try:
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = GameGUI(root)
        app.playback_speed_var.set(1000)
        root.update()
        _require(app.staged_solve_button.winfo_ismapped(), "staged solve button was not mapped in the Tk window")
        tk_version = root.tk.call("package", "provide", "Tk")
        with TemporaryDirectory(dir=output_dir.resolve()) as temporary, patch.object(
            messagebox, "showerror", side_effect=ValueError("unexpected Tk error dialog"),
        ):
            scratch = Path(temporary).resolve()
            _require(scratch.parent == output_dir.resolve(), "temporary directory is outside the output directory")
            for index, case in enumerate(cases, 1):
                try:
                    results.append(_verify_case(app, case, cli_report, target, scratch))
                except (AssertionError, OSError, ValueError, tk.TclError) as exc:
                    raise ValueError(f"seed {case['seed']}: {exc}") from exc
                if index % 50 == 0:
                    print(f"verified {index} Tk deals through seed {case['seed']}", file=sys.stderr, flush=True)
    finally:
        if app is not None:
            app.stop_playback()
        root.destroy()

    return {"terminal_verification": {"path": manifest_file_reference(cli_report, target), **_fingerprint(payload)},
            "tk_version": tk_version,
            "summary": {"deals": len(results), "solved": sum(row["solved"] for row in results),
                        "fallback_jumps": sum(row.get("search_start_step") == 1 for row in results),
                        "completed_playbacks": sum(row.get("playback_completed", False) for row in results),
                        "unsolved_sessions": sum(row.get("initial_session_saved", False) for row in results),
                        "total_expanded_nodes": sum(case["total_expanded_nodes"] for case in cases)},
            "cases": results}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new verification directory")
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.terminal_verification, args.output_dir))
    except (OSError, KeyError, TypeError, ValueError, tk.TclError) as exc:
        print(f"desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
