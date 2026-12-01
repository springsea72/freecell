"""Verify the reused default queue and compare the next retry on new deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_opening_retry_holdout import (
    DEALS as PREVIOUS_DEALS, SETTINGS as PREVIOUS_SETTINGS,
    _load_inputs as _load_models, _record_primary, _summary as _previous_summary,
)
from benchmarks.compare_initial_fallback_budget import _result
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
    BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, INTERACTIVE_EXTENDED_MAX_NODES,
    INTERACTIVE_RETRY_MAX_NODES, INTERACTIVE_SOLVE_MAX_NODES, solve,
)


DEALS = list(range(5151, 5201))
DEFAULT, EXTENDED, ALTERNATE = "default_10000", "default_12500", "buried_first_10000"
SETTINGS = {"tail_expansions": CANDIDATE_WINDOW, "primary_limit": INTERACTIVE_SOLVE_MAX_NODES, "root_depth": INITIAL_DEPTH,
            "collapse_symmetries": True, "retry_trigger": ["continuation", "max_nodes_exceeded"],
            "retry_budgets": {DEFAULT: INTERACTIVE_RETRY_MAX_NODES, EXTENDED: INTERACTIVE_EXTENDED_MAX_NODES,
                              ALTERNATE: INTERACTIVE_RETRY_MAX_NODES}}


def _load_inputs(gui_verification, target, torch):
    gui_raw = gui_verification.read_bytes()
    gui = json.loads(gui_raw)
    verification, raw = read_file_reference(gui_verification, gui["retry_holdout"])
    source, prior, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(raw)
    baseline = prior["summary"]["retries"]["default_restart"]["additional_wins"]
    if (prior["deals"] != PREVIOUS_DEALS or [row["seed"] for row in prior["cases"]] != PREVIOUS_DEALS
            or prior["settings"] != PREVIOUS_SETTINGS or prior["summary"] != _previous_summary(prior["cases"])
            or proof["queue_reuse_comparison"]["matched_restarts"] != len(prior["summary"]["eligible_seeds"])
            or [case["seed"] for case in gui["wins"]] != baseline
            or not all(case["playback_completed"] for case in gui["wins"])):
        raise ValueError("the retry archive does not match the verified desktop input")
    previous_rows = {row["seed"]: row for row in prior["cases"]}
    for case in gui["wins"]:
        _, desktop = read_file_reference(gui_verification, case["trace"])
        _, expected = read_file_reference(source, previous_rows[case["seed"]]["retries"]["default_restart"]["outcome"]["trace"])
        normalized = json.loads(desktop)
        normalized.setdefault("search_start_step", 0)
        if normalized != json.loads(expected):
            raise ValueError("a desktop trace differs from its verified restart")

    archived_proof, _ = read_file_reference(source, prior["inputs"]["second_probe_comparison"]["verification"])
    value, scorer, earlier, _, model_refs = _load_models(archived_proof, target, torch)
    for key, ref in prior["inputs"].items():
        rebased = (_reference(*read_file_reference(source, ref), target) if key == "frozen_manifest" else
                   {name: _reference(*read_file_reference(source, link), target) for name, link in ref.items()})
        if rebased != model_refs[key]:
            raise ValueError("the prior retry comparison uses different verified inputs")
    historical = set(range(3751, 3751 + earlier)) | set(PREVIOUS_DEALS)
    evaluation = set(DEALS)
    if (earlier != prior["prior_archived_deals_verified"] or earlier != proof["prior_archived_deals_verified"]
            or historical != set(range(3751, 5151)) or len(DEALS) != 50 or len(evaluation) != 50 or historical & evaluation):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    frozen, raw = read_file_reference(source, prior["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    value_proof, _ = read_file_reference(source, prior["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(value_proof, target, evaluation, model_refs["frozen_manifest"])
    if DEALS != list(range(5151, 5201)):
        raise ValueError("expected the reserved queue retry deals in increasing seed order")
    return value, scorer, len(historical), {"desktop": _reference(gui_verification, gui_raw, target),
                                           "retry_comparison": refs, **model_refs}


def _record_retry(seed, name, result, output, previous_expanded=0, *, priority=DEFAULT_SEARCH_PRIORITY):
    limit = SETTINGS["retry_budgets"][name]
    storage = output / "traces" / f"seed_{seed:06d}" / f"{name}.json"
    expanded = result.expanded_nodes - previous_expanded
    if expanded < 0 or result.generated_nodes + 1 > limit:
        raise ValueError("a retry produced invalid expansion counts or exceeded its budget")
    return {"limit": limit, "priority": priority, "extra_expanded_nodes": expanded,
            "outcome": _result(result, storage, output, seed, limit, INITIAL_DEPTH, priority=priority)}


def _measure(seed, select, output):
    board = FreeCellGame(seed=seed)
    primary, calls = _routed(board, select, CANDIDATE_WINDOW, retain_continuation=True)
    row = _record_primary(seed, primary, calls, output)
    queue = primary.continuation
    eligible = primary.route == "continuation" and primary.result.reason == "max_nodes_exceeded"
    if eligible != (queue is not None):
        raise ValueError("the desktop queue was retained outside the expected trigger")
    retries = {}
    if eligible:
        default = queue.resume(INTERACTIVE_RETRY_MAX_NODES)
        restart = solve(board, INTERACTIVE_RETRY_MAX_NODES, INITIAL_DEPTH, collapse_symmetries=True)
        if default != restart:
            raise ValueError("the retained queue did not match a fresh default search")
        retries[DEFAULT] = _record_retry(seed, DEFAULT, default, output, primary.result.expanded_nodes)
        if not default.solved:
            paused = default.reason == "max_nodes_exceeded"
            extended = queue.resume(INTERACTIVE_EXTENDED_MAX_NODES) if paused else default
            if extended != solve(board, INTERACTIVE_EXTENDED_MAX_NODES, INITIAL_DEPTH, collapse_symmetries=True):
                raise ValueError("the extended retained queue did not match a fresh default search")
            retries[EXTENDED] = _record_retry(seed, EXTENDED, extended, output, default.expanded_nodes)
            alternate = solve(board, INTERACTIVE_RETRY_MAX_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                              search_priority=BURIED_FIRST_SEARCH_PRIORITY)
            retries[ALTERNATE] = _record_retry(seed, ALTERNATE, alternate, output, priority=BURIED_FIRST_SEARCH_PRIORITY)
    return {**row, "retries": retries}


def _summarize(rows):
    primary = [row["seed"] for row in rows if row["primary"]["outcome"]["solved"]]
    initial_expanded = sum(row["primary"]["total_expanded_nodes"] for row in rows)
    eligible = [row for row in rows if DEFAULT in row["retries"]]
    remaining = [row for row in eligible if EXTENDED in row["retries"]]
    arms = {}
    for name, cases in ((DEFAULT, eligible), (EXTENDED, remaining), (ALTERNATE, remaining)):
        arms[name] = {"added_wins": [row["seed"] for row in cases if row["retries"][name]["outcome"]["solved"]],
                      "additional_expanded_nodes": sum(row["retries"][name]["extra_expanded_nodes"] for row in cases)}
    avoided = sum(row["primary"]["total_expanded_nodes"] for row in eligible)
    default_wins = len(primary) + len(arms[DEFAULT]["added_wins"])
    extended, alternate = (set(arms[name]["added_wins"]) for name in (EXTENDED, ALTERNATE))
    orders = {}
    for first, second in ((EXTENDED, ALTERNATE), (ALTERNATE, EXTENDED)):
        extra = arms[first]["additional_expanded_nodes"] + sum(row["retries"][second]["extra_expanded_nodes"]
                    for row in remaining if not row["retries"][first]["outcome"]["solved"])
        orders[f"{first}_then_{second}"] = {"solved": default_wins + len(extended | alternate), "additional_expanded_nodes": extra}
    return {"deals": len(rows), "primary_solved_seeds": primary, "primary_expanded_nodes": initial_expanded,
            "retained_queue_seeds": [row["seed"] for row in eligible],
            "default_10000_solved_deals": default_wins, "default_restart_expanded_nodes": avoided + arms[DEFAULT]["additional_expanded_nodes"],
            "avoided_reexpanded_nodes": avoided, "remaining_after_default_10000": [row["seed"] for row in remaining],
            "retries": arms, "head_to_head": {"extended_only": sorted(extended - alternate), "alternate_only": sorted(alternate - extended),
                                               "both": sorted(extended & alternate), "neither": len(remaining) - len(extended | alternate)},
            "next_retry_orders": orders}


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
            "summary": _summarize(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui-verification", type=Path, required=True, help="verification of the desktop fusion retry")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.gui_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"fusion queue retry comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
