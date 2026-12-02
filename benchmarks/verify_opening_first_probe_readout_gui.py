"""Verify the opt-in first-probe readout through the real Tk launcher and buttons."""

import argparse
from contextlib import redirect_stderr
import gc
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_first_probe_readout_cli import FLAG, _copy_fit
from benchmarks.verify_original_queue_extension_gui import _verify_winning_playback
from benchmarks.verify_staged_initial_gui import _raise_tk_error, _require, _wait_for_solve
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
import gui


ROUTING_FLAG = "--fusion-tail-routed"


def _check_window(flags, exercise):
    window_class = gui.GameGUI

    def check(root, **options):
        root.report_callback_exception = _raise_tk_error
        root.overrideredirect(True)
        root.geometry("+20000+20000")
        app = window_class(root, **options)
        app.playback_speed_var.set(1000)
        width, height = root.minsize()
        root.geometry(f"{width}x{height + 85}+20000+20000")
        root.update()
        try:
            exercise(app)
        finally:
            app.stop_playback()
            root.destroy()
        return app

    with patch.object(gui, "GameGUI", new=check), patch.object(gui.tk.Tk, "mainloop", new=lambda root: None):
        _require(gui.main(["--seed", "7297", *flags]) == 0, "desktop launch failed")
    # Release the destroyed Tk interpreter on its owning thread before another solver thread starts.
    gc.collect()


def _solve(app, outcome, *, label, opening_mode=gui.MANUAL_OPENING_MODE, original_auto=False):
    seed = outcome["seed"]
    app._reset_game(seed)
    app.opening_retry_var.set(opening_mode)
    app.original_queue_auto_var.set(original_auto)
    app.root.update()
    button = app.fusion_two_stage_button
    _require(button.cget("text") == label and button.cget("state") == gui.tk.NORMAL
             and button.winfo_ismapped() and button.winfo_width() >= button.winfo_reqwidth(), "two-stage control is not available")
    button.invoke()
    _require(app.solve_running and button.cget("state") == gui.tk.DISABLED and label in app.status_var.get(),
             "the two-stage control did not start the expected background search")
    _wait_for_solve(app)
    status = app.status_var.get()
    _require(app.game.state_key() == FreeCellGame(seed=seed).state_key() and not app.history
             and app.can_save_current_trace() == outcome["solved"] and label in status
             and f"共展开 {outcome['total_expanded_nodes']:,} 节点" in status,
             f"desktop result differed from the terminal for {seed}")
    if not outcome["solved"]:
        _require(f"上限 {outcome['node_limit']:,} 节点" in status and not app.playback_running
                 and app.save_trace_button.cget("state") == gui.tk.DISABLED
                 and app.retry_button.cget("state") == gui.tk.NORMAL,
                 "exhaustion did not keep the correct output and retry controls")
    return {"seed": seed, "solved": outcome["solved"], "total_expanded_nodes": outcome["total_expanded_nodes"],
            "node_limit": outcome["node_limit"]}


def _tail_control(app):
    app._reset_game(7297)
    _require(app.fusion_tail_button.cget("text") == "融合分流求解", "the original fusion button label changed")
    app.fusion_tail_button.invoke()
    _wait_for_solve(app)
    status = app.status_var.get()
    _require(status.startswith("融合分流求解 · ") and "共展开 " in status, "one-step fusion did not complete its search")
    return status, app.last_solve_result


def _protected_outputs(app, sources):
    checks = []
    for source in sources:
        contents = source.read_bytes()
        alias = source.with_suffix(".hardlink")
        alias.hardlink_to(source)
        for destination in (source, alias):
            for save in (app.save_current_trace, app.save_current_session):
                with (patch.object(gui.filedialog, "asksaveasfilename", return_value=str(destination)),
                      patch.object(gui.messagebox, "showerror") as error):
                    _require(not save() and "different path" in error.call_args.args[1], "a readout input was writable")
                _require(alias.samefile(source) and alias.read_bytes() == contents, "a readout input or alias was replaced")
                checks.append(f"{save.__name__}:{destination.name}")
    return checks


def _invalid_launches(flags, copied_weight, scratch):
    error_file = scratch / "malformed.json"
    error_file.write_bytes(b"not json")
    checks = [("missing-routing", (FLAG, flags[-1]), 2, f"{FLAG} requires {ROUTING_FLAG}"),
              ("missing-fit", (*flags[:2], FLAG, scratch / "missing.json"), 1, "加载首档成对读出失败"),
              ("malformed-fit", (*flags[:2], FLAG, error_file), 1, "加载首档成对读出失败"),
              ("raw-weights", (*flags[:2], FLAG, copied_weight), 1, "加载首档成对读出失败")]
    copied_weight.write_bytes(copied_weight.read_bytes() + b" ")
    checks.append(("modified-weights", flags, 1, "archive fingerprint"))
    for name, args, code, expected in checks:
        with patch.object(gui.tk, "Tk") as window, redirect_stderr(StringIO()) as error:
            try:
                result = gui.main([str(arg) for arg in args])
            except SystemExit as exc:
                result = exc.code
            _require(result == code and expected in error.getvalue(), f"invalid input was accepted: {name}")
            window.assert_not_called()
    return [check[0] for check in checks]


def run(terminal, target):
    raw = terminal.read_bytes()
    release = json.loads(raw)
    window, window_raw = read_file_reference(terminal, release["inputs"]["window"])
    proof, proof_raw = read_file_reference(terminal, release["inputs"]["fit_74"]["verification"])
    weight, weight_raw = read_file_reference(terminal, release["inputs"]["readout_74"])
    cases = {row["seed"]: row for row in release["cases"]}
    defaults = {row["seed"]: row for row in release["default_controls"]}
    retries = {row["opening_retry"]: row for row in release["retry_combinations"]["opening"] if row["seed"] == 7257}
    extension = release["retry_combinations"]["original_queue"]
    _require(list(cases) == list(range(7201, 7351)) and release["readout_sha256"] == MATCHED_OPENING_READOUT_SHA256
             == release["inputs"]["readout_74"]["sha256"] and not defaults[7297]["solved"] and cases[7297]["solved"],
             "expected the released terminal comparison and unique readout win")

    records = {}
    target.parent.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=target.parent.resolve()) as folder:
        scratch = Path(folder)
        readout_files = _copy_fit(proof, scratch)
        base_flags = (ROUTING_FLAG, str(window))
        trial_flags = (*base_flags, FLAG, str(readout_files[0]))

        def win(app, row):
            return _verify_winning_playback(app, row["seed"], row, terminal, target, scratch,
                                            search_start_step=row["search_start_step"])

        tail = []

        def frozen(app):
            _require(app.fusion_routing.first_probe_readout is None, "the default enabled the trial readout")
            tail.append(_tail_control(app))
            records["frozen_7297"] = _solve(app, defaults[7297], label="两级筛选")

        def pairwise(app):
            label = "两级筛选（成对读出）"
            _require(_tail_control(app) == tail[0], "one-step fusion changed when the readout was enabled")
            records["one_step_fusion_unchanged"] = True
            records["readout_7297"] = {**_solve(app, cases[7297], label=label), **win(app, cases[7297]),
                                       "moves": len(app.last_solve_result.moves)}
            records["protected_output_rejections"] = _protected_outputs(app, readout_files)
            records["first_stage_7201"] = {**_solve(app, cases[7201], label=label), **win(app, cases[7201])}
            records["manual_7257"] = _solve(app, cases[7257], label=label)
            _require(all(button.cget("state") == gui.tk.NORMAL and button.winfo_ismapped() for button in
                         (app.selected_opening_retry_button, app.split_opening_retry_button)), "manual opening retries were unavailable")
            with patch.object(gui.filedialog, "asksaveasfilename") as dialog:
                _require(not app.save_current_trace(), "an exhausted search could save a trace")
                dialog.assert_not_called()
            records["manual_7257"]["save_dialog_blocked"] = True
            records["opening_retries"] = {}
            for policy, option in (("selected_700", gui.SHORT_OPENING_MODE), ("split_700_550", gui.SPLIT_OPENING_MODE)):
                records["opening_retries"][policy] = _solve(app, retries[policy], label=label, opening_mode=option)
                _require(app.selected_opening_retry is None and gui.OPENING_RETRY_LABELS[option] in app.status_var.get(),
                         "automatic opening retry did not consume the selected queue")
            records["original_queue_7114"] = {**_solve(app, extension, label=label, opening_mode=gui.SHORT_OPENING_MODE,
                                                        original_auto=True), **win(app, extension)}

        _check_window(base_flags, frozen)
        _check_window(trial_flags, pairwise)
        records["invalid_startups_rejected"] = _invalid_launches(trial_flags, readout_files[-1], scratch)

    return {"inputs": {"terminal": _reference(terminal, raw, target), "window": _reference(window, window_raw, target),
                       "fit": _reference(proof, proof_raw, target), "readout": _reference(weight, weight_raw, target)},
            **records}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.terminal_verification, target))
    except (AssertionError, KeyError, OSError, TypeError, ValueError, RuntimeError, gui.tk.TclError) as exc:
        print(f"opening readout desktop verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
