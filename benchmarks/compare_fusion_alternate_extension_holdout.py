"""Measure the last desktop retry on the reserved deals 5251–5300."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_fusion_queue_retry_order import BASE, END
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_opening_retry_holdout import _record_primary
from benchmarks.compare_fusion_retry_order_holdout import (
    DEALS as PREVIOUS_DEALS, SETTINGS as PREVIOUS_SETTINGS, _load_inputs as _load_previous,
    _stage, _summary as _previous_summary,
)
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW, _routed
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import INITIAL_DEPTH
from learned_policy import _import_torch
from opening_fusion import first_fused_opening
from solver import (
    BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, INTERACTIVE_SOLVE_MAX_NODES, solve, solve_with_continuation,
)


DEALS = list(range(5251, 5301))
STAGES = {
    "default_10000": (DEFAULT_SEARCH_PRIORITY, BASE),
    "buried_first_10000": (BURIED_FIRST_SEARCH_PRIORITY, BASE),
    "default_12500": (DEFAULT_SEARCH_PRIORITY, END),
    "buried_first_12500": (BURIED_FIRST_SEARCH_PRIORITY, END),
}
SETTINGS = {
    "tail_expansions": CANDIDATE_WINDOW, "primary_limit": INTERACTIVE_SOLVE_MAX_NODES,
    "depth": INITIAL_DEPTH, "collapse_symmetries": True,
    "baseline_stages": list(STAGES)[:-1], "candidate_stage": "buried_first_12500",
    "retry_settings": {name: {"priority": priority, "limit": cap} for name, (priority, cap) in STAGES.items()},
    "trigger": "original_queue_node_limit_then_alternate_on_default_node_limit",
}


def _load_inputs(verification, target, torch):
    path, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    previous = report["deals"]
    rows = [{**row, "orders": {int(cut): order for cut, order in row["orders"].items()}} for row in report["cases"]]
    summary = _previous_summary(rows)
    summary["orders"] = {str(cut): order for cut, order in summary["orders"].items()}
    if (previous != PREVIOUS_DEALS or [row["seed"] for row in rows] != previous
            or report["settings"] != PREVIOUS_SETTINGS or report["summary"] != summary
            or len(previous) != proof["deals"] or len(previous) != proof["primary_searches_independently_replayed"]):
        raise ValueError("the previous retry-order archive does not match the frozen search or cohort")

    earlier_count = report["prior_archived_deals_verified"]
    historical = set(range(3751, 3751 + earlier_count)) | set(previous)
    evaluation = set(DEALS)
    if (earlier_count != proof["prior_archived_deals_verified"] or historical != set(range(3751, 5251))
            or len(DEALS) != 50 or len(evaluation) != 50 or historical & evaluation):
        raise ValueError("new deals overlap previous evaluations or the archive is incomplete")
    frozen, raw = read_file_reference(path, report["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    readouts, _ = read_file_reference(path, report["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(readouts, target, evaluation, _reference(frozen, raw, target))
    if DEALS != list(range(5251, 5301)):
        raise ValueError("expected the reserved deals 5251–5300 in increasing seed order")

    calibration, _ = read_file_reference(path, report["inputs"]["order_calibration"]["verification"])
    value, scorer, checked_count, model_refs = _load_previous(calibration, target, torch)
    if checked_count != earlier_count:
        raise ValueError("the earlier search archives changed")
    for key, ref in report["inputs"].items():
        rebased = (_reference(*read_file_reference(path, ref), target) if key in ("frozen_manifest", "desktop") else
                   {name: _reference(*read_file_reference(path, link), target) for name, link in ref.items()})
        if rebased != model_refs[key]:
            raise ValueError("the previous holdout uses different frozen inputs")
    return value, scorer, len(historical), {**model_refs, "previous_holdout": refs}


def _measure(seed, select, output):
    board = FreeCellGame(seed=seed)
    primary, calls = _routed(board, select, CANDIDATE_WINDOW, retain_continuation=True)
    row = _record_primary(seed, primary, calls, output)
    default_queue = primary.continuation
    if (default_queue is not None) != (primary.route == "continuation" and primary.result.reason == "max_nodes_exceeded"):
        raise ValueError("the retained queue disagrees with the primary route")
    stages = {}
    storage = output / "traces" / f"seed_{seed:06d}"

    def record(name, result, prior_expanded):
        priority, budget = STAGES[name]
        if result != solve(board, budget, INITIAL_DEPTH, collapse_symmetries=True, search_priority=priority):
            raise ValueError(f"{name} does not match an independent fresh search")
        stages[name] = _stage(result, budget, priority, prior_expanded, storage / f"{name}.json", output, seed)

    if default_queue is not None:
        default = default_queue.resume(BASE)
        record("default_10000", default, primary.result.expanded_nodes)
        if default.reason == "max_nodes_exceeded":
            alternate, alternate_queue = solve_with_continuation(
                board, BASE, INITIAL_DEPTH, collapse_symmetries=True, search_priority=BURIED_FIRST_SEARCH_PRIORITY,
            )
            if (alternate_queue is not None) != (alternate.reason == "max_nodes_exceeded"):
                raise ValueError("the alternate queue disagrees with its search result")
            record("buried_first_10000", alternate, 0)
            if not alternate.solved:
                extended = default_queue.resume(END)
                record("default_12500", extended, default.expanded_nodes)
                if not extended.solved and alternate_queue is not None:
                    record("buried_first_12500", alternate_queue.resume(END), alternate.expanded_nodes)
    return {**row, "retries": stages}


def _summary(rows):
    primary_wins = [row["seed"] for row in rows if row["primary"]["outcome"]["solved"]]
    primary_expanded = sum(row["primary"]["total_expanded_nodes"] for row in rows)
    solved, expanded = len(primary_wins), primary_expanded
    results = {}
    for name in STAGES:
        attempted = [(row["seed"], row["retries"][name]) for row in rows if name in row["retries"]]
        added = [seed for seed, stage in attempted if stage["outcome"]["solved"]]
        extra = sum(stage["additional_expanded_nodes"] for _, stage in attempted)
        solved += len(added)
        expanded += extra
        results[name] = {"attempted_seeds": [seed for seed, _ in attempted], "added_wins": added,
                         "additional_expanded_nodes": extra, "total_solved": solved, "total_expanded_nodes": expanded}
    return {"primary_wins": primary_wins, "primary_expanded_nodes": primary_expanded, "stages": results}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, earlier, inputs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)

    def select(board):
        return first_fused_opening(board, value, scorer, torch)

    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, select, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": earlier,
            "summary": _summary(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5201–5250 retry holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"fusion alternate extension holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
