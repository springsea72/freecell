"""Execute three frozen retry orders on reserved FreeCell deals 5201–5250."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_fusion_queue_retry_order import (
    BASE, CUTS, END, SETTINGS as CALIBRATION_SETTINGS, _load_cases as _load_calibration_cases,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_opening_retry_holdout import _record_primary
from benchmarks.compare_fusion_queue_retry_holdout import DEALS as PREVIOUS_DEALS, _load_inputs as _load_models
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW, _routed
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from opening_fusion import first_fused_opening
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, INTERACTIVE_SOLVE_MAX_NODES, solve, solve_with_continuation


DEALS = list(range(5201, 5251))
ORDER_CUTS = (BASE, 10250, END)
SETTINGS = {"tail_expansions": CANDIDATE_WINDOW, "primary_limit": INTERACTIVE_SOLVE_MAX_NODES, "default_start": BASE,
            "default_cuts": list(ORDER_CUTS), "default_end": END, "alternate_limit": BASE, "depth": INITIAL_DEPTH,
            "collapse_symmetries": True, "alternate_priority": BURIED_FIRST_SEARCH_PRIORITY,
            "selection_order": CALIBRATION_SETTINGS["selection_order"]}


def _load_inputs(verification, target, torch):
    source, ordered, order_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    prior_path, prior, prior_refs = _linked_archive(source, ordered["inputs"]["review"], target, summary_key=SUMMARY_KEY)
    prior_proof, _ = read_file_reference(target, prior_refs["verification"])
    first_cases, second_cases, checked_refs = _load_calibration_cases(prior_proof, target)
    for name, (_, cases, _) in (("calibration", first_cases), ("review", second_cases)):
        if (ordered[name]["deals"] != [row["seed"] for row in cases]
                or [row["seed"] for row in ordered[name]["cases"]] != ordered[name]["deals"]
                or set(ordered[name]["schedules"]) != {str(cut) for cut in CUTS}):
            raise ValueError("the recorded orders do not cover the verified calibration and review deals")
    if (ordered["settings"] != CALIBRATION_SETTINGS or prior["deals"] != PREVIOUS_DEALS
            or checked_refs["review"] != prior_refs or proof["live_schedule_executions_matched"] != 32
            or not (ordered["selected_cut"] == proof["selected_cut"] == BASE)):
        raise ValueError("the order calibration does not match the frozen choices")

    gui_path, _ = read_file_reference(prior_path, prior["inputs"]["desktop"])
    value, scorer, earlier, model_refs = _load_models(gui_path, target, torch)
    for key, ref in prior["inputs"].items():
        rebased = (_reference(*read_file_reference(prior_path, ref), target) if key in ("frozen_manifest", "desktop") else
                   {name: _reference(*read_file_reference(prior_path, link), target) for name, link in ref.items()})
        if rebased != model_refs[key]:
            raise ValueError("the prior queue comparison uses different verified inputs")
    historical = set(range(3751, 3751 + earlier)) | set(PREVIOUS_DEALS)
    evaluation = set(DEALS)
    if (earlier != prior["prior_archived_deals_verified"] or historical != set(range(3751, 5201))
            or len(DEALS) != 50 or len(evaluation) != 50 or historical & evaluation):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    frozen, raw = read_file_reference(prior_path, prior["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    value_proof, _ = read_file_reference(prior_path, prior["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(value_proof, target, evaluation, model_refs["frozen_manifest"])
    if DEALS != list(range(5201, 5251)):
        raise ValueError("expected the reserved retry-order deals in increasing seed order")
    return value, scorer, len(historical), {**model_refs, "queue_holdout": prior_refs, "order_calibration": order_refs}


def _stage(result, budget, priority, previous, storage, output, seed):
    expanded = result.expanded_nodes - previous
    if expanded < 0 or result.generated_nodes + 1 > budget:
        raise ValueError("retry expansion counts or budget are invalid")
    return {"limit": budget, "priority": priority, "additional_expanded_nodes": expanded,
            "outcome": _result(result, storage, output, seed, budget, INITIAL_DEPTH, priority=priority)}


def _execute(board, queue, default, cut, output, seed):
    stages = []
    current = default
    storage = output / "traces" / f"seed_{seed:06d}" / f"cut_{cut}"

    def resume(budget):
        result = queue.resume(budget)
        stages.append(_stage(result, budget, DEFAULT_SEARCH_PRIORITY, current.expanded_nodes,
                             storage / f"default_{budget}.json", output, seed))
        return result

    if cut > BASE and current.reason == "max_nodes_exceeded":
        current = resume(cut)
    solved = current.solved
    if not solved:
        alternate = solve(board, BASE, INITIAL_DEPTH, collapse_symmetries=True, search_priority=BURIED_FIRST_SEARCH_PRIORITY)
        stages.append(_stage(alternate, BASE, BURIED_FIRST_SEARCH_PRIORITY, 0, storage / "buried_first.json", output, seed))
        solved = alternate.solved
    if not solved and cut < END and current.reason == "max_nodes_exceeded":
        solved = resume(END).solved
    return {"stages": stages, "solved": solved, "additional_expanded_nodes": sum(s["additional_expanded_nodes"] for s in stages)}


def _restore_queue(board, primary, default):
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    if (queue is None or first != primary.first or queue.resume(INTERACTIVE_SOLVE_MAX_NODES) != primary.result
            or queue.resume(BASE) != default):
        raise ValueError("rebuilding the controlled retry did not reproduce the paused queue")
    return queue


def _measure(seed, select, output):
    board = FreeCellGame(seed=seed)
    primary, calls = _routed(board, select, CANDIDATE_WINDOW, retain_continuation=True)
    row = _record_primary(seed, primary, calls, output)
    queue = primary.continuation
    eligible = primary.route == "continuation" and primary.result.reason == "max_nodes_exceeded"
    if eligible != (queue is not None):
        raise ValueError("the initial retry queue does not match the desktop rule")
    default_stage, orders = None, {}
    if eligible:
        default = queue.resume(BASE)
        if default != solve(board, BASE, INITIAL_DEPTH, collapse_symmetries=True):
            raise ValueError("the initial default retry differs from a fresh search")
        trace = output / "traces" / f"seed_{seed:06d}" / "default_10000.json"
        default_stage = _stage(default, BASE, DEFAULT_SEARCH_PRIORITY, primary.result.expanded_nodes, trace, output, seed)
        if not default.solved:
            for cut in ORDER_CUTS:
                trial = queue if cut == ORDER_CUTS[0] else _restore_queue(board, primary, default)
                orders[cut] = _execute(board, trial, default, cut, output, seed)
    return {**row, "default_retry": default_stage, "orders": orders}


def _summary(rows):
    primary_wins = [row["seed"] for row in rows if row["primary"]["outcome"]["solved"]]
    retried = [row for row in rows if row["default_retry"] is not None]
    default_wins = [row["seed"] for row in retried if row["default_retry"]["outcome"]["solved"]]
    remaining = [row for row in retried if row["orders"]]
    base = len(primary_wins) + len(default_wins)
    orders = {}
    for cut in ORDER_CUTS:
        won = [row["seed"] for row in remaining if row["orders"][cut]["solved"]]
        extra = sum(row["orders"][cut]["additional_expanded_nodes"] for row in remaining)
        orders[cut] = {"added_wins": won, "total_solved": base + len(won), "additional_expanded_nodes": extra}
    selected = min(ORDER_CUTS, key=lambda cut: (-orders[cut]["total_solved"], orders[cut]["additional_expanded_nodes"], cut))
    return {"primary_wins": primary_wins, "primary_expanded_nodes": sum(row["primary"]["total_expanded_nodes"] for row in rows),
            "retained_queue_seeds": [row["seed"] for row in retried], "default_added_wins": default_wins,
            "default_additional_expanded_nodes": sum(row["default_retry"]["additional_expanded_nodes"] for row in retried),
            "remaining_after_default_10000": [row["seed"] for row in remaining], "orders": orders, "selected_cut": selected}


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
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": earlier,
            "summary": _summary(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the retry-order calibration")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"fusion retry order holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
