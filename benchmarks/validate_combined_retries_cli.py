"""Run both combined terminal retries and their baseline on reserved deals 6651–6700."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_original_queue_gate import _rules
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure
from benchmarks.validate_original_queue_gate import FROZEN_RULE, SETTINGS as PAUSE_SETTINGS, _extension, _inputs as _check_isolation
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_extension_cli import _check_case
from benchmarks.verify_original_queue_progress_cli import _check_progress, _inputs as _prior_holdouts
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH, solve_tail_progress_initial
from opening_retry import RESUME_SELECTED, SPLIT_RETRY_SHARES, split_opening_retry
from replay import SEARCH_COUNT_FIELDS
from solver import solve
from trace_io import move_to_dict, save_trace


DEALS = list(range(6651, 6701))
METHODS = ("primary", "always_and_split", "progress_and_split")
SETTINGS = {**PAUSE_SETTINGS, "frozen_rule": FROZEN_RULE, "split_shares": list(SPLIT_RETRY_SHARES)}


def _inputs(verification, target):
    raw = verification.read_bytes()
    terminal = json.loads(raw)
    second, report_bytes = read_file_reference(verification, terminal["inputs"]["second_holdout"])
    prior_window, prior, _, refs = _prior_holdouts(second, target)
    earlier = [row["seed"] for _, row in prior]
    if (earlier != list(range(6551, 6651)) or terminal["deals_checked"] != len(prior)
            or terminal["exact_replayed_traces"] != sum(row["conditional_extend"]["solved"] for _, row in prior)
            or terminal["total_expanded_nodes"] != sum(row["conditional_extend"]["total_expanded_nodes"] for _, row in prior)
            or read_file_reference(verification, terminal["inputs"]["window"])[0].resolve() != prior_window.resolve()):
        raise ValueError("the terminal receipt did not verify the prior two holdouts")
    calibration, _ = read_file_reference(second, json.loads(report_bytes)["inputs"]["calibration"])
    window, count, frozen = _check_isolation(calibration, target, DEALS, earlier_holdout=earlier)
    if count != 2900 or window.resolve() != prior_window.resolve():
        raise ValueError("the combined holdout must follow the isolated evaluation deals and frozen rules")
    return window, count, {"terminal_verification": _reference(verification, raw, target), "prior_holdouts": refs, **frozen}


def _split_trial(row, routing, output):
    seed, base = row["seed"], row["primary"]
    board = FreeCellGame(seed=seed)
    routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS,
                                         opening_search=partial(routing.search_opening, retain_continuation=True))
    _check_primary(routed, "model_branch", row["first_stage"], base)
    if routed.opening_branch is None:
        raise ValueError("the failed model branch had no probe result")
    retry = split_opening_retry(routed.opening_branch, routing.select_opening(board))
    if not retry:
        return None
    stages = []
    for attempt in retry:
        child = board.clone()
        carried = routed.result.expanded_nodes if attempt.method == RESUME_SELECTED else 0
        if (not child.apply_move(attempt.move) or attempt.expanded_nodes != attempt.result.expanded_nodes - carried
                or solve(child, attempt.node_limit, INITIAL_DEPTH - 1, collapse_symmetries=True) != attempt.result):
            raise ValueError("a split stage did not reproduce at its legal opening and node limit")
        stages.append({"method": attempt.method, "opening": move_to_dict(attempt.move), "node_limit": attempt.node_limit,
                       "nodes_allocated": attempt.additional_nodes, "expanded_nodes": attempt.expanded_nodes,
                       "reason": attempt.result.reason})
    extra = sum(s["expanded_nodes"] for s in stages)
    allocated = sum(s["nodes_allocated"] for s in stages)
    if not 0 < allocated <= FALLBACK_NODES or extra < 0:
        raise ValueError("split stage totals exceeded or invalidated the original budget")
    final, result = retry[-1], retry[-1].result
    outcome = {key: getattr(result, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "solved", "reason")}
    outcome.update(opening=stages[-1]["opening"], node_limit=final.node_limit, search_start_step=1,
                   total_expanded_nodes=base["total_expanded_nodes"] + extra, path_length=len(result.moves) + 1 if result.solved else 0)
    if result.solved:
        path = output / "traces" / f"seed_{seed:06d}" / "split.json"
        save_trace(path, seed, final.node_limit, INITIAL_DEPTH - 1, replace(result, moves=[final.move, *result.moves]),
                   collapse_symmetries=True, search_start_step=1)
        outcome["trace"] = _reference(path, path.read_bytes(), output / "verification.json")
    return {"stages": stages, "extra_expanded_nodes": extra, "additional_nodes_allocated": allocated, "outcome": outcome}


def _case(seed, window, routing, output, scratch):
    target = output / "verification.json"
    directory = output / "traces" / f"seed_{seed:06d}"
    path = directory / "primary.json"
    route, progress, base = _measure(seed, CANDIDATE, window, path)
    if base["solved"]:
        base["trace"] = _reference(path, path.read_bytes(), target)
    row = {"seed": seed, "route": route, "first_stage": progress, "primary": base}
    pause, extension, split = None, None, None
    if route == "continuation" and base["reason"] == "max_nodes_exceeded":
        pause, extension = _extension(row, directory, target)
    elif route == "model_branch" and not base["solved"]:
        split = _split_trial(row, routing, output)

    decision = pause is not None and _rules(pause)[FROZEN_RULE]
    branch = split["outcome"] if split is not None else base
    always = extension["outcome"] if extension is not None else branch
    conditional = always if decision else branch
    both = {**row, "pause": pause, "gate_passed": decision, "stages": split["stages"] if split else []}
    if split:
        both.update(extra_expanded_nodes=split["extra_expanded_nodes"], additional_nodes_allocated=split["additional_nodes_allocated"])
    _check_case(window, target, {**both, "original_queue_extension": extension, "combined": always}, "combined", scratch, target)
    _check_progress(window, target, {**both, "original_queue_extension": extension if decision else None, "combined": conditional},
                    conditional, scratch, target, combined=True)
    return {**row, "pause": pause, "gate_passed": decision, "split": split,
            "always_and_split": always, "progress_and_split": conditional}


def _summary(rows):
    baseline = [r["seed"] for r in rows if r["primary"]["solved"]]
    base_expanded = sum(r["primary"]["total_expanded_nodes"] for r in rows)
    methods = {}
    for method in METHODS:
        wins = [r["seed"] for r in rows if r[method]["solved"]]
        expanded = sum(r[method]["total_expanded_nodes"] for r in rows)
        methods[method] = {"winning_seeds": wins, "solved": len(wins), "total_expanded_nodes": expanded,
                           "additional_wins": sorted(set(wins) - set(baseline)), "extra_expanded_nodes": expanded - base_expanded}
        if set(baseline) - set(wins):
            raise ValueError("a retry discarded a baseline win")
    eligible = [row for row in rows if row["pause"] is not None]
    skipped = [row for row in eligible if not row["gate_passed"]]
    split = [row for row in rows if row["split"] is not None]
    if {r["seed"] for r in eligible}.intersection(r["seed"] for r in split):
        raise ValueError("original and opening retries overlapped")
    difference = methods["always_and_split"]["total_expanded_nodes"] - methods["progress_and_split"]["total_expanded_nodes"]
    if difference != sum(r["always_and_split"]["total_expanded_nodes"] - r["primary"]["total_expanded_nodes"] for r in skipped):
        raise ValueError("the combined savings did not match skipped original queues")
    return {"routes": dict(Counter(row["route"] for row in rows)), "methods": methods,
            "original_queue_attempts": [r["seed"] for r in eligible], "split_attempts": [r["seed"] for r in split],
            "split_wins": [r["seed"] for r in split if r["always_and_split"]["solved"]],
            "skipped_original_queues": [r["seed"] for r in skipped],
            "skipped_wins": [r["seed"] for r in skipped if r["always_and_split"]["solved"]],
            "avoided_expanded_nodes": difference}


def run(verification, output):
    target = output / "verification.json"
    window, count, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "terminal.json"
        for seed in DEALS:
            try:
                rows.append(_case(seed, window, routing, output, scratch))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"verified all three terminal runs on {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    traces = {r[m]["trace"]["path"] for r in rows for m in METHODS if r[m]["solved"]}
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "historical_deals_verified": count,
            "cases": rows, "summary": _summary(rows), "terminal_trials_checked": len(rows) * len(METHODS),
            "exact_replayed_winning_traces": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified conditional extension CLI receipt")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output_dir / "verification.json", run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"combined terminal holdout failed: {exc}", file=sys.stderr)
        return 1
    print(args.output_dir / "verification.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
