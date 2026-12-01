"""Validate equal-budget retries after failed two-stage branches on deals 6051–6100."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import BASELINE, CANDIDATE, SETTINGS as CLI_SETTINGS, _measure as _measure_cli
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_selected_opening_search_priorities import (
    PRIORITIES, RESERVED, SETTINGS as CALIBRATION_SETTINGS, _inputs as _calibration_inputs, _summary as _calibration_summary,
)
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import PROBE_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


DEALS = RESERVED.copy()
SETTINGS = {"primary_command": CLI_SETTINGS["commands"][CANDIDATE], "primary_max_nodes": CLI_SETTINGS["total_nodes"],
            "retry_trigger": "unsolved_model_branch", "retry_opening": "fixed_fusion_first", "retry_limit": FALLBACK_NODES,
            "retry_depth": PROBE_DEPTH, "retry_priorities": list(PRIORITIES), "collapse_symmetries": True}


def _pilot(rows):
    failed = [row for row in rows if not row["methods"][CANDIDATE]["priorities"][DEFAULT_SEARCH_PRIORITY]["outcome"]["solved"]]
    modes = {}
    for priority in PRIORITIES:
        retries = [(row["seed"], row["methods"][BASELINE]["priorities"][priority]["outcome"]) for row in failed]
        modes[priority] = {"additional_wins": [seed for seed, outcome in retries if outcome["solved"]],
                           "extra_expanded_nodes": sum(outcome["expanded_nodes"] for _, outcome in retries)}
    return {"deals": len(rows), "eligible_seeds": [row["seed"] for row in failed], "retries": modes}


def _inputs(verification, target):
    source, calibration, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    promotion_proof, _ = read_file_reference(source, calibration["inputs"]["promotion"]["verification"])
    window, _, accepted, _, expected = _calibration_inputs(promotion_proof, target)
    rows = calibration["cases"]
    if (_rebase_inputs(source, calibration["inputs"], target) != expected or calibration["settings"] != CALIBRATION_SETTINGS
            or calibration["summary"] != _calibration_summary(rows) or calibration["reserved_validation_deals"] != RESERVED
            or calibration["deals"] != [row["seed"] for row in rows] or calibration["deals"] != [row["seed"] for row, _ in accepted]
            or len(rows) != 60 or proof["byte_identical_reproduction"] is not True or proof["reserved_validation_deals_used"] is not False
            or proof["counts"]["fixed_opening_searches_independently_replayed"] != len(rows) * 4):
        raise ValueError("the selected opening calibration does not match the verified baseline")

    cli_path, cli, _ = _linked_archive(source, calibration["inputs"]["cli_confirmation"], target, summary_key=SUMMARY_KEY)
    _, extension, _ = _linked_archive(cli_path, cli["inputs"]["extension_fit"], target, summary_key=SUMMARY_KEY)
    _, finalist, _ = _linked_archive(cli_path, cli["inputs"]["finalist_readouts"], target, summary_key=SUMMARY_KEY)
    _, holdout, holdout_refs = _linked_archive(source, calibration["inputs"]["holdout"], target, summary_key=SUMMARY_KEY)
    evaluation = set(DEALS)
    if evaluation.intersection(extension["training_seeds"] + extension["review_seeds"]):
        raise ValueError("the new deals overlap the extension readout's training or review")
    if evaluation.intersection(finalist["deals"]):
        raise ValueError("the new deals overlap the finalist readout fit")

    terminal_path, terminal, _ = _linked_archive(cli_path, cli["inputs"]["previous_cli_replication"], target, summary_key=SUMMARY_KEY)
    first_path, first, _ = _linked_archive(terminal_path, terminal["inputs"]["previous_cli_holdout"], target, summary_key=SUMMARY_KEY)
    confirmed_path, confirmed, _ = _linked_archive(first_path, first["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    count = holdout["prior_archived_deals_verified"] + len(holdout["cases"])
    if count != 2300 or holdout["deals"] != list(range(6001, 6051)):
        raise ValueError("the historical holdout does not account for all deals through 6050")
    _check_evaluation(confirmed_path, confirmed, target, DEALS, set(range(3751, 3751 + count)))
    if DEALS != RESERVED:
        raise ValueError("expected the reserved 6051–6100 deals in increasing order")
    return window, count, _pilot(rows), {"fixed_opening_calibration": refs, "prior_holdout": holdout_refs,
                                       "window_verification": expected["window_verification"], "frozen_manifest": expected["frozen_manifest"]}


def _measure(seed, window, routing, output):
    target = output / "comparison.json"
    storage = output / "traces" / f"seed_{seed:06d}"
    trace = storage / "primary.json"
    route, stage, primary = _measure_cli(seed, CANDIDATE, window, trace)
    if primary["solved"]:
        primary["trace"] = _reference(trace, trace.read_bytes(), target)
    retries = {}
    retry_opening = None
    if route == "model_branch" and not primary["solved"]:
        board = FreeCellGame(seed=seed)
        move, child = routing.select_opening(board)
        retry_opening = move_to_dict(move)
        for priority in PRIORITIES:
            result = solve(child, FALLBACK_NODES, PROBE_DEPTH, collapse_symmetries=True, search_priority=priority)
            if result.generated_nodes + 1 > FALLBACK_NODES:
                raise ValueError("retry exceeded its budget")
            outcome = _result(result, storage / f"retry_{priority}.json", output, seed, FALLBACK_NODES,
                              PROBE_DEPTH, priority=priority, prefix=(move,))
            retries[priority] = {"limit": FALLBACK_NODES, "outcome": outcome, "extra_expanded_nodes": result.expanded_nodes,
                                 "total_expanded_nodes": primary["total_expanded_nodes"] + result.expanded_nodes}
    return {"seed": seed, "route": route, "first_stage": stage, "primary": primary,
            "retry_opening": retry_opening, "retries": retries}


def _summary(rows):
    primary_wins = [row["seed"] for row in rows if row["primary"]["solved"]]
    primary_expanded = sum(row["primary"]["total_expanded_nodes"] for row in rows)
    eligible = [row for row in rows if row["retries"]]
    methods = {}
    for priority in PRIORITIES:
        outcomes = [(row["seed"], row["retries"][priority]) for row in eligible]
        wins = [seed for seed, entry in outcomes if entry["outcome"]["solved"]]
        extra = sum(entry["extra_expanded_nodes"] for _, entry in outcomes)
        methods[priority] = {"additional_wins": wins, "solved": len(primary_wins) + len(wins),
                             "extra_expanded_nodes": extra, "total_expanded_nodes": primary_expanded + extra}
    default, buried = [set(methods[priority]["additional_wins"]) for priority in PRIORITIES]
    return {"deals": len(rows), "primary_solved_seeds": primary_wins, "primary_expanded_nodes": primary_expanded,
            "eligible_seeds": [row["seed"] for row in eligible], "retries": methods,
            "head_to_head": {"default_only": sorted(default - buried), "buried_only": sorted(buried - default),
                             "both_solved": sorted(default & buried), "neither_solved": len(eligible) - len(default | buried)}}


def run(verification, output):
    window, history, pilot, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, window, routing, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": history,
            "historical_pilot": pilot, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the fixed opening priority comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening retry priority holdout failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
