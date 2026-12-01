"""Validate retained opening queues against equal-budget fusion restarts on 6101–6150."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.analyze_selected_opening_retry_successors import (
    RESERVED, SETTINGS as SCAN_SETTINGS, _inputs as _scan_inputs, _summary as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, SETTINGS as CLI_SETTINGS, _measure as _measure_cli
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, solve_tail_progress_initial
from opening_probe_search import PROBE_DEPTH
from replay import SEARCH_COUNT_FIELDS
from solver import solve
from trace_io import move_to_dict


DEALS = RESERVED.copy()
RESUME, RESTART = METHODS = ("resume_selected", "restart_fusion")
SETTINGS = {"primary_command": CLI_SETTINGS["commands"][CANDIDATE], "primary_max_nodes": CLI_SETTINGS["total_nodes"],
            "retry_trigger": "unsolved_model_branch", "additional_nodes": FALLBACK_NODES, "retry_depth": PROBE_DEPTH,
            "collapse_symmetries": True, "methods": list(METHODS)}


def _inputs(verification, target, *, deals=None, earlier_holdout=()):
    deals = DEALS if deals is None else deals
    source, scan, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    holdout_proof, _ = read_file_reference(source, scan["inputs"]["holdout"]["verification"])
    window, holdout_path, retry_cases, expected = _scan_inputs(holdout_proof, target)
    rows = scan["cases"]
    if (_rebase_inputs(source, scan["inputs"], target) != expected or scan["settings"] != SCAN_SETTINGS
            or scan["deals"] != [row["seed"] for row in rows] or scan["deals"] != [row["seed"] for row in retry_cases]
            or scan["summary"] != _scan_summary(rows) or scan["reserved_validation_deals"] != RESERVED
            or proof["reserved_validation_deals_used"] is not False or proof["byte_identical_reproduction"] is not True
            or proof["counts"]["archived_retry_searches_verified"] != 2 * len(rows) or proof["trigger_seeds"] != scan["deals"]):
        raise ValueError("the source scan does not match the verified selected-opening comparisons")

    holdout = json.loads(holdout_path.read_bytes())
    calibration_path, calibration, _ = _linked_archive(holdout_path, holdout["inputs"]["fixed_opening_calibration"], target, summary_key=SUMMARY_KEY)
    cli_path, cli, _ = _linked_archive(calibration_path, calibration["inputs"]["cli_confirmation"], target, summary_key=SUMMARY_KEY)
    _, extension, _ = _linked_archive(cli_path, cli["inputs"]["extension_fit"], target, summary_key=SUMMARY_KEY)
    _, finalist, _ = _linked_archive(cli_path, cli["inputs"]["finalist_readouts"], target, summary_key=SUMMARY_KEY)
    evaluation = set(deals)
    if evaluation.intersection(extension["training_seeds"] + extension["review_seeds"]):
        raise ValueError("the new deals overlap the extension readout's training or review")
    if evaluation.intersection(finalist["deals"]):
        raise ValueError("the new deals overlap the finalist readout fit")

    terminal_path, terminal, _ = _linked_archive(cli_path, cli["inputs"]["previous_cli_replication"], target, summary_key=SUMMARY_KEY)
    first_path, first, _ = _linked_archive(terminal_path, terminal["inputs"]["previous_cli_holdout"], target, summary_key=SUMMARY_KEY)
    confirmed_path, confirmed, _ = _linked_archive(first_path, first["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    count = holdout["prior_archived_deals_verified"] + len(holdout["cases"])
    if count != 2350 or holdout["deals"] != list(range(6051, 6101)):
        raise ValueError("the archived comparisons do not cover all deals through 6100")
    historical = set(range(3751, 3751 + count)) | set(earlier_holdout)
    _check_evaluation(confirmed_path, confirmed, target, deals, historical)
    first_seed = 3751 + len(historical)
    if deals != list(range(first_seed, first_seed + 50)):
        raise ValueError(f"expected the reserved {first_seed}–{first_seed + 49} deals in increasing order")

    boundary = proof["selected_opening_boundary"]
    if boundary["seed"] != 6074 or boundary["fresh_adjacent_limits_rechecked"] is not True:
        raise ValueError("the historical selected queue has no verified winning boundary")
    pilot = next(row for row in rows if row["seed"] == boundary["seed"])
    archived = next(row for row in retry_cases if row["seed"] == boundary["seed"])
    return window, len(historical), (boundary, pilot, archived), {"opening_scan": refs, **expected}


def _check_primary(live, route, stage, primary):
    branch = live.opening_branch
    progress = {"first_stage_reason": live.first.reason, "peak_foundation_cards": str(live.peak_foundation_cards),
                "first_peak_expansion": str(live.first_peak_expansion)}
    if live.route != route or progress != stage:
        raise ValueError("the route or root search differs from the CLI run")
    outcome, move = live.result, live.opening_move
    expected = {key: getattr(outcome, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved")}
    expected.update(opening=None if move is None else move_to_dict(move), search_start_step=int(move is not None),
                    path_length=len(outcome.moves) + int(move is not None) if outcome.solved else 0,
                    total_expanded_nodes=outcome.expanded_nodes,
                    node_limit=FIRST_STAGE_NODES + FALLBACK_NODES if route == "continuation" else FIRST_STAGE_NODES)
    if branch is not None:
        expected.update(total_expanded_nodes=live.first.expanded_nodes + branch.expanded_nodes,
                        opening_probe_phase=branch.phase, opening_nodes_allocated=branch.node_limit,
                        selected_opening_nodes=branch.selected_limit, node_limit=branch.selected_limit or branch.node_limit)
    if any(primary.get(key) != field for key, field in expected.items()):
        raise ValueError("the primary search differs from the CLI's selected move, counts or budget")


def _reproduce_primary(board, routing, stage, primary):
    live = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS,
                                       opening_search=partial(routing.search_opening, retain_continuation=True))
    _check_primary(live, "model_branch", stage, primary)
    branch = live.opening_branch
    if (branch.continuation is not None) != (branch.opening_move is not None and branch.result.reason == "max_nodes_exceeded"):
        raise ValueError("the retained queue disagrees with the original branch's termination")
    return branch


def _resume(board, branch, limit):
    child = board.clone()
    if not child.apply_move(branch.opening_move):
        raise ValueError("the preserved queue has an illegal opening")
    if solve(child, branch.selected_limit, PROBE_DEPTH, collapse_symmetries=True) != branch.result:
        raise ValueError("a fresh search did not reproduce the original pause")
    result = branch.continuation.resume(limit)
    if result != solve(child, limit, PROBE_DEPTH, collapse_symmetries=True):
        raise ValueError("the retained queue differs from a fresh cumulative search")
    return result


def _check_pilot(pilot, routing):
    boundary, scan, archived = pilot
    seed = scan["seed"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, archived["first_stage"], archived["primary"])
    index = boundary["index"]
    limit = boundary["minimum_winning_limit"]
    if (branch.continuation is None or branch.selected_limit != boundary["primary_limit"]
            or scan["primary_selected_index"] != index or board.generate_legal_moves()[index - 1] != branch.opening_move
            or not branch.selected_limit < limit <= branch.selected_limit + FALLBACK_NODES):
        raise ValueError("the historical opening pause differs from its boundary receipt")
    result = _resume(board, branch, limit)
    _check_result(result, scan["priorities"]["default"]["successors"][index - 1]["outcome"])
    return {"seed": seed, "selected_index": index, "initial_limit": branch.selected_limit,
            "checked_winning_limit": limit, "extra_expanded_nodes": result.expanded_nodes - branch.result.expanded_nodes,
            "outcome": _result_fields(result)}


def _record_retry(seed, method, move, result, limit, already_expanded, primary, output):
    extra = result.expanded_nodes - already_expanded
    if extra < 0 or result.generated_nodes + 1 > limit:
        raise ValueError("the retry exceeded its cumulative budget")
    trace = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
    return {"opening": move_to_dict(move), "limit": limit, "extra_expanded_nodes": extra,
            "total_expanded_nodes": primary["total_expanded_nodes"] + extra,
            "outcome": _result(result, trace, output, seed, limit, PROBE_DEPTH, prefix=(move,))}


def _measure(seed, window, routing, output):
    trace = output / "traces" / f"seed_{seed:06d}" / "primary.json"
    route, stage, primary = _measure_cli(seed, CANDIDATE, window, trace)
    if primary["solved"]:
        primary["trace"] = _reference(trace, trace.read_bytes(), output / "comparison.json")
    retries = {}
    if route == "model_branch" and not primary["solved"]:
        board = FreeCellGame(seed=seed)
        branch = _reproduce_primary(board, routing, stage, primary)
        retries[RESUME] = None
        if branch.continuation is not None:
            limit = branch.selected_limit + FALLBACK_NODES
            result = _resume(board, branch, limit)
            retries[RESUME] = _record_retry(seed, RESUME, branch.opening_move, result, limit, branch.result.expanded_nodes, primary, output)
        move, child = routing.select_opening(board)
        fresh = solve(child, FALLBACK_NODES, PROBE_DEPTH, collapse_symmetries=True)
        retries[RESTART] = _record_retry(seed, RESTART, move, fresh, FALLBACK_NODES, 0, primary, output)
    return {"seed": seed, "route": route, "first_stage": stage, "primary": primary, "retries": retries}


def _summary(rows):
    initial = [row["seed"] for row in rows if row["primary"]["solved"]]
    initial_expanded = sum(row["primary"]["total_expanded_nodes"] for row in rows)
    eligible = [row for row in rows if row["retries"]]
    methods = {}
    for method in METHODS:
        trials = [(row["seed"], row["retries"][method]) for row in eligible if row["retries"][method] is not None]
        wins = [seed for seed, entry in trials if entry["outcome"]["solved"]]
        extra = sum(entry["extra_expanded_nodes"] for _, entry in trials)
        methods[method] = {"attempted_seeds": [seed for seed, _ in trials], "additional_wins": wins, "solved": len(initial) + len(wins),
                           "extra_expanded_nodes": extra, "total_expanded_nodes": initial_expanded + extra}
    kept, restarted = (set(methods[method]["additional_wins"]) for method in METHODS)
    return {"deals": len(rows), "primary_solved_seeds": initial, "primary_expanded_nodes": initial_expanded,
            "eligible_seeds": [row["seed"] for row in eligible], "unavailable_resume_seeds": [row["seed"] for row in eligible if row["retries"][RESUME] is None],
            "retries": methods, "head_to_head": {"resume_only": sorted(kept - restarted), "restart_only": sorted(restarted - kept),
                                               "both_solved": sorted(kept & restarted), "neither_solved": len(eligible) - len(kept | restarted)}}


def _measure_deals(deals, window, routing, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_measure(seed, window, routing, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    return rows


def run(verification, output):
    window, history, pilot, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    historical = _check_pilot(pilot, routing)
    rows = _measure_deals(DEALS, window, routing, output)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": history,
            "historical_resume_check": historical, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the recent full opening scan")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"selected opening continuation holdout failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
