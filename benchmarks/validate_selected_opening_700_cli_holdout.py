"""Pair the released 700-node terminal option with the baseline and split on 6901–6950."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_original_queue_gate import _rules
from benchmarks.calibrate_selected_retry_budget import SHORT, SPLIT, _stage_record
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure, _replay_winner
from benchmarks.validate_combined_retries_cli import _inputs as _reserve
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_original_queue_gate import FROZEN_RULE, _extension
from benchmarks.validate_original_queue_gate_widening import _inputs as _previous_inputs, _summary as _previous_summary
from benchmarks.validate_selected_opening_continuation import _reproduce_primary
from benchmarks.validate_selected_retry_budget import _method_outcomes, _opening_outcome, _winning_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import FLAG as SPLIT_FLAG, SENTINEL
from benchmarks.verify_original_queue_progress_cli import PROGRESS, _check_progress
from benchmarks.verify_selected_opening_700_cli import FLAG as SHORT_FLAG, _selected
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_retry import RESTART_FUSION, RESUME_SELECTED, SPLIT_RETRY_SHARES, resume_selected_opening_retry, split_opening_retry


DEALS = list(range(6901, 6951))
METHODS = ("primary", SPLIT, SHORT)
SETTINGS = {"command": "--fusion-two-stage", "original_queue_rule": FROZEN_RULE,
            "options": {"primary": [], SPLIT: [PROGRESS, SPLIT_FLAG], SHORT: [PROGRESS, SHORT_FLAG]},
            "split_shares": list(SPLIT_RETRY_SHARES), "same_opening_budget": FALLBACK_NODES}


def _read(source, reference):
    path, payload = read_file_reference(source, reference)
    return path, json.loads(payload)


def _inputs(verification, terminal, target):
    raw = verification.read_bytes()
    previous = json.loads(raw)
    calibration, widening = _read(verification, previous["inputs"]["calibration"])
    window, refs, plan = _previous_inputs(calibration, verification)
    rows = previous["cases"]
    if (previous["settings"] != widening["settings"] or previous["holdout_plan"] != plan or previous["inputs"] != refs
            or [row["seed"] for row in rows] != plan["deals"] or previous["summary"] != _previous_summary(rows)
            or previous["terminal_trials_checked"] != 3 * len(rows)):
        raise ValueError("expected the verified previous 50-deal holdout")
    anchor, combined = _read(calibration, widening["inputs"]["combined_second"])
    terminal_anchor, _ = read_file_reference(anchor, combined["inputs"]["terminal_verification"])
    checked, count, _ = _reserve(terminal_anchor, target, DEALS, earlier_holdout=[*range(6651, 6851), *plan["deals"]])
    if checked.resolve() != window.resolve() or count != plan["historical_deals_isolated"] + len(rows):
        raise ValueError("the new deals overlap earlier evidence or used different routing")
    terminal_raw = terminal.read_bytes()
    released = json.loads(terminal_raw)
    release_window, window_raw = read_file_reference(terminal, released["inputs"]["window"])
    _, budget = _read(terminal, released["inputs"]["second_holdout"])
    expected = budget["pooled_summary"]["methods"][SHORT]
    if (release_window.resolve() != window.resolve() or released["deals_checked"] != 100
            or [row["seed"] for row in released["cases"]] != budget["pooled_deals"]
            or released["winning_seeds"] != expected["winning_seeds"]
            or released["total_expanded_nodes"] != expected["total_expanded_nodes"]):
        raise ValueError("expected the released 700-node terminal comparison under this routing")
    return window, count, {"previous_holdout": _reference(verification, raw, target),
                           "terminal": _reference(terminal, terminal_raw, target), "window": _reference(window, window_raw, target)}


def _opening_trials(row, routing, output):
    seed, base = row["seed"], row["primary"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, row["first_stage"], base)
    fused = routing.select_opening(board)
    same = fused is not None and branch.opening_move == fused[0]
    had_queue = branch.continuation is not None
    split = split_opening_retry(branch, fused)
    short_branch = _reproduce_primary(board, routing, row["first_stage"], base)
    short = resume_selected_opening_retry(short_branch, fused)
    if short != split[:1]:
        raise ValueError("the 700-node policy did not reproduce the first split stage")
    if not short:
        return same, {}
    expected = FALLBACK_NODES if same or fused is None or not had_queue else SPLIT_RETRY_SHARES[0]
    if (short[0].additional_nodes != expected or short[0].method != (RESUME_SELECTED if had_queue else RESTART_FUSION)
            or len(split) == 2 and (split[0].result.solved or split[1].additional_nodes != SPLIT_RETRY_SHARES[1])):
        raise ValueError("the retained opening stages did not use the frozen budget")
    traces = {}
    return same, {name: _opening_outcome(base, stages[-1], [_stage_record(board, stage, seed, output, traces) for stage in stages])
                  for name, stages in ((SPLIT, split), (SHORT, short))}


def _case(seed, window, routing, output, scratch):
    target = output / "verification.json"
    directory = output / "traces" / f"seed_{seed:06d}"
    scratch.write_bytes(SENTINEL)
    route, first_stage, base = _measure(seed, CANDIDATE, window, scratch, existing_output=SENTINEL)
    if base["solved"]:
        archive = directory / "primary.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        payload = scratch.read_bytes()
        archive.write_bytes(payload)
        base["trace"] = _reference(archive, payload, target)
    row = {"seed": seed, "route": route, "first_stage": first_stage, "primary": base}
    pause, extension, same, trials = None, None, False, {}
    if route == "continuation" and base["reason"] == "max_nodes_exceeded":
        pause, extension = _extension(row, directory, target)
        outcome = extension["outcome"]
        if outcome["solved"]:
            archive, _ = read_file_reference(target, outcome["trace"])
            _replay_winner(archive, seed, outcome["node_limit"], 0, outcome)
    elif route == "model_branch" and not base["solved"]:
        same, trials = _opening_trials(row, routing, output)
    decision = pause is not None and _rules(pause)[FROZEN_RULE]
    shared = extension["outcome"] if decision else base
    outcomes = {method: trials[method]["outcome"] if trials else shared for method in (SPLIT, SHORT)}
    row.update(pause=pause, gate_passed=decision, original_queue_extension=extension,
               same_opening=same, opening_trials=trials, outcomes=outcomes)
    stock = {**row, "original_queue_extension": extension if decision else None, "combined": outcomes[SPLIT], "stages": []}
    if trials:
        stock.update(trials[SPLIT])
    _check_progress(window, target, stock, outcomes[SPLIT], scratch, target, combined=True)
    selected = _selected(window, target, row, scratch, target)
    if (selected["total_expanded_nodes"], selected["solved"]) != (outcomes[SHORT]["total_expanded_nodes"], outcomes[SHORT]["solved"]):
        raise ValueError("the released 700-node CLI did not reproduce its outcome")
    return row


def _summary(rows):
    methods = {method: _method_outcomes(rows, method) for method in METHODS}
    baseline, split, short = (methods[method] for method in METHODS)
    if any(data["total_expanded_nodes"] != baseline["total_expanded_nodes"] + data["extra_expanded_nodes"]
           for data in methods.values()) or split["original_queue"] != short["original_queue"]:
        raise ValueError("the independent route costs did not add up or changed with the opening policy")
    branch_stages = {}
    for method in (SPLIT, SHORT):
        stage_totals = {}
        for kind in (RESUME_SELECTED, RESTART_FUSION):
            stages = [(row["seed"], stage) for row in rows if row["opening_trials"]
                      for stage in row["opening_trials"][method]["stages"] if stage["method"] == kind]
            stage_totals[kind] = {"attempted_seeds": [seed for seed, _ in stages],
                                  "winning_seeds": [seed for seed, stage in stages if stage["reason"] == "won"],
                                  "expanded_nodes": sum(stage["expanded_nodes"] for _, stage in stages)}
        if sum(stage["expanded_nodes"] for stage in stage_totals.values()) != methods[method]["model_branch"]["extra_expanded_nodes"]:
            raise ValueError("model branch costs did not match the recorded search stages")
        branch_stages[method] = stage_totals
    eligible = [row for row in rows if row["pause"] is not None]
    skipped = [row for row in eligible if not row["gate_passed"]]
    return {"routes": dict(Counter(row["route"] for row in rows)), "methods": methods, "opening_stages": branch_stages,
            "paired_against_split": _paired(set(short["winning_seeds"]), set(split["winning_seeds"])),
            "same_opening_seeds": [row["seed"] for row in rows if row["same_opening"]],
            "failed_outputs_preserved": {method: len(rows) - value["solved"] for method, value in methods.items()},
            "original_queue": {"eligible_seeds": [row["seed"] for row in eligible], "skipped_seeds": [row["seed"] for row in skipped],
                               "skipped_wins": [row["seed"] for row in skipped if row["original_queue_extension"]["outcome"]["solved"]],
                               "avoided_expanded_nodes": sum(row["original_queue_extension"]["extra_expanded_nodes"] for row in skipped)}}


def run(verification, terminal, output):
    target = output / "verification.json"
    window, count, refs = _inputs(verification, terminal, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as directory:
        scratch = Path(directory) / "terminal.json"
        for seed in DEALS:
            try:
                rows.append(_case(seed, window, routing, output, scratch))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"checked all three released commands on {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "historical_deals_isolated": count, "cases": rows,
            "summary": _summary(rows), "terminal_trials_checked": len(rows) * len(METHODS),
            "exact_replayed_winning_traces": len(_winning_traces(rows))}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified previous 6851–6900 holdout")
    parser.add_argument("--terminal", required=True, type=Path, help="verified release of the 700-node CLI option")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.terminal, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"selected-opening 700 terminal holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
