"""Compare equal additional budgets for both frozen finalist queues on 21 archived failures."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import REDUCED, _check_cli_outcome
from benchmarks.analyze_model_branch_successors import SETTINGS as SCAN_SETTINGS
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_finalist_value_holdout import DEALS, FROZEN, SETTINGS as HOLDOUT_SETTINGS, _summary as _holdout_summary
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_model_branch_rankings import SETTINGS as RANKING_SETTINGS, _summary as _rank_summary
from benchmarks.compare_opening_probe_queue_selectors import _pause_details
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_selected_opening_700_cli_holdout import SHORT
from benchmarks.validate_selected_opening_continuation import _reproduce_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES
from opening_retry import RESUME_SELECTED, SPLIT_RETRY_SHARES, resume_selected_opening_retry
from solver import solve, solve_with_continuation


SELECTED, OTHER = METHODS = (RESUME_SELECTED, "resume_other_finalist")
RESERVED = list(range(7101, 7151))
SETTINGS = {"selection": "released_700_or_same_opening_full_budget", "normal_additional_nodes": SPLIT_RETRY_SHARES[0],
            "same_opening_additional_nodes": FALLBACK_NODES, "selected_pause": REDUCED,
            "other_pause": SECOND_PROBE_NODES, "depth": PROBE_DEPTH, "collapse_symmetries": True}


def _inputs(verification, target):
    path, holdout, archive = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = holdout["cases"]
    if (holdout["settings"] != HOLDOUT_SETTINGS or holdout["deals"] != DEALS or [r["seed"] for r in rows] != DEALS
            or holdout["summary"] != _holdout_summary(rows) or proof["terminal_baselines_reproduced"] != len(rows)
            or proof["partition_seed_disjointness_verified"] is not True):
        raise ValueError("the source differs from the verified final-score holdout")
    rank_proof, _ = read_file_reference(path, holdout["inputs"]["ranking"]["verification"])
    ranking_path, ranking, ranking_refs = _archive(rank_proof, target, summary_key=SUMMARY_KEY)
    scan_proof, _ = read_file_reference(ranking_path, ranking["inputs"]["scan"]["verification"])
    scan_path, scan, scan_refs = _archive(scan_proof, target, summary_key=SUMMARY_KEY)
    scan_rows = scan["cases"]
    if (ranking["settings"] != RANKING_SETTINGS or ranking["summary"] != _rank_summary(ranking["cases"])
            or ranking["deals"] != scan["deals"] or scan["settings"] != SCAN_SETTINGS
            or [r["seed"] for r in scan_rows] != scan["deals"] or len(scan_rows) != 17):
        raise ValueError("the historical rank comparison and scan are inconsistent")
    for name, refs in (("ranking", ranking_refs), ("scan", scan_refs)):
        for label, ref in holdout["inputs"][name].items():
            if _reference(*read_file_reference(path, ref), target) != refs[label]:
                raise ValueError(f"the holdout links a different {name} archive")
    window, window_raw = read_file_reference(path, holdout["inputs"]["window"])
    if _reference(*read_file_reference(scan_path, scan["inputs"]["window"]), target) != _reference(window, window_raw, target):
        raise ValueError("the cohorts use different routing")

    terminal = []
    for name, reference in scan["inputs"].items():
        if name.startswith("terminal_"):
            source, raw = read_file_reference(scan_path, reference)
            terminal.extend((source, r) for r in json.loads(raw)["cases"])
    if [r["seed"] for _, r in terminal] + DEALS != list(range(6901, 7101)) or set(DEALS) & set(RESERVED):
        raise ValueError("expected the disjoint 200 source deals and reserved holdout")
    index = {r["seed"]: r for r in scan_rows}
    cases = [(source, r, index[r["seed"]]["two_stage"], index[r["seed"]]["shortlist"])
             for source, r in terminal if r["route"] == "model_branch" and not r["primary"]["solved"]]
    if [r["seed"] for _, r, _, _ in cases] != scan["deals"]:
        raise ValueError("the terminal route no longer reproduces the historical scan selection")
    cases.extend((path, {**r, "primary": r["methods"][FROZEN]}, r["trials"][FROZEN], r["shortlist"])
                 for r in rows if r["route"] == "model_branch" and not r["methods"][FROZEN]["solved"])
    if len(cases) != 21:
        raise ValueError("expected 21 failed model branches")
    pilot = next(r for r in ranking["cases"] if r["seed"] == 6932)
    label = next(r["outcome"] for r in pilot["shortlist"] if r["index"] == 7)
    return cases, window, (ranking_path, label), {"holdout": archive, "scan": scan_refs, "ranking": ranking_refs,
                                                  "window": _reference(window, window_raw, target)}


def _verify_pause(result, pauses, attempt):
    _check_result(result, attempt["probe"])
    _, snapshot = _pause_details(result, pauses)
    expected = {key: value for key, value in attempt["pending"].items() if key != "value"}
    if snapshot != expected:
        raise ValueError("a reconstructed finalist has a different paused state")
    return snapshot


def _other_queue(board, first, second):
    pauses = []
    before, queue = solve_with_continuation(board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True,
                                            on_pause=pauses.append, pause_frontier_limit=1)
    _verify_pause(before, pauses, first)
    pauses.clear()
    at_fifty = queue.resume(SECOND_PROBE_NODES, on_pause=pauses.append, pause_frontier_limit=1)
    snapshot = _verify_pause(at_fifty, pauses, second)
    fresh_pauses = []
    fresh, _ = solve_with_continuation(board, SECOND_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True,
                                      on_pause=fresh_pauses.append, pause_frontier_limit=1)
    if fresh != at_fifty or _verify_pause(fresh, fresh_pauses, second) != snapshot:
        raise ValueError("the 20-to-50 continuation differs from a direct 50-node pause")
    return queue, at_fifty, snapshot


def _record(seed, method, identity, move, board, result, start, limit, prior_result, primary, output):
    extra = result.expanded_nodes - prior_result.expanded_nodes
    if extra < 0 or result != solve(board, limit, PROBE_DEPTH, collapse_symmetries=True):
        raise ValueError("continuation differs from a fresh search under the same cumulative limit")
    trace = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
    return {"index": identity["index"], "move": identity["move"], "start_limit": start, "node_limit": limit,
            "additional_nodes": limit - start, "extra_expanded_nodes": extra,
            "total_expanded_nodes": primary["total_expanded_nodes"] + extra,
            "outcome": _result(result, trace, output, seed, limit, PROBE_DEPTH, prefix=(move,))}


def _boundary(seed, identity, move, board, queue, before, primary, historical, output):
    source, expected = historical
    result = queue.resume(REDUCED, on_pause=None)
    _check_result(result, expected)
    limit = result.generated_nodes + 1
    if (not result.solved or solve(board, limit - 1, PROBE_DEPTH, collapse_symmetries=True).solved
            or result != solve(board, limit, PROBE_DEPTH, collapse_symmetries=True)):
        raise ValueError("the historical other finalist did not reproduce its winning boundary")
    check = _record(seed, "other_finalist_control", identity, move, board, result, SECOND_PROBE_NODES, REDUCED, before, primary, output)
    trace, payload = read_file_reference(source, expected["trace"])
    reproduced = check["outcome"]["trace"]
    if (output / reproduced["path"]).read_bytes() != payload:
        raise ValueError("the historical other-finalist winning path changed")
    return {**check, "minimum_winning_limit": limit, "minimum_additional_nodes": limit - SECOND_PROBE_NODES,
            "archived_trace": _reference(trace, payload, output / "comparison.json")}


def _measure(source, row, archived_trial, archived_shortlist, routing, models, historical, output):
    seed, primary = row["seed"], row["primary"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, row["first_stage"], primary)
    value, scorer, torch = models
    choices = _shortlist(board, value, scorer, torch)
    trial, result, position = _search_two_stage(choices, value, torch)
    if (position is None or branch.continuation is None or branch.selected_limit != REDUCED
            or result != branch.result or trial != archived_trial or [c for c, _, _ in choices] != archived_shortlist
            or len(trial["second_attempts"]) != 2):
        raise ValueError("the selected pause and its two finalist records did not reproduce")
    selected = choices[position]
    if selected[1] != branch.opening_move or solve(selected[2], REDUCED, PROBE_DEPTH, collapse_symmetries=True) != branch.result:
        raise ValueError("the selected queue has a different opening or pause")
    other_second, = (entry for entry in trial["second_attempts"] if entry["index"] != trial["selected_index"])
    other_first = next(entry for entry in trial["first_attempts"] if entry["index"] == other_second["index"])
    other = next(choice for choice in choices if choice[0]["index"] == other_second["index"])
    queue, at_fifty, snapshot = _other_queue(other[2], other_first, other_second)
    fused = routing.select_opening(board)
    if fused is None or fused[0] != choices[0][1]:
        raise ValueError("the frozen fusion representative changed")
    same = fused[0] == branch.opening_move
    expected_allocation = FALLBACK_NODES if same else SPLIT_RETRY_SHARES[0]
    stage, = resume_selected_opening_retry(branch, fused)
    if ((stage.method, stage.move, stage.additional_nodes, stage.node_limit, stage.expanded_nodes)
            != (SELECTED, selected[1], expected_allocation, REDUCED + expected_allocation,
                stage.result.expanded_nodes - branch.result.expanded_nodes)):
        raise ValueError("the existing retry did not assign its published budget")
    current = _record(seed, SELECTED, *selected, stage.result, REDUCED, stage.node_limit, branch.result, primary, output)
    limit = SECOND_PROBE_NODES + expected_allocation
    retry = queue.resume(limit, on_pause=None)
    alternative = _record(seed, OTHER, *other, retry, SECOND_PROBE_NODES, limit, at_fifty, primary, output)

    if "opening_trials" in row:
        expected = row["opening_trials"][SHORT]
        if ((expected["additional_nodes_allocated"], expected["extra_expanded_nodes"], expected["outcome"]["node_limit"])
                != (expected_allocation, current["extra_expanded_nodes"], current["node_limit"])):
            raise ValueError("the retry budget or cost changed from the archived CLI")
        _check_cli_outcome(source, output, expected["outcome"], current, primary["total_expanded_nodes"],
                           total_expanded=current["extra_expanded_nodes"])
    control = None
    if seed == 6932:
        if other[0]["index"] != 7 or retry.solved or limit >= REDUCED:
            raise ValueError("the known other finalist did not reproduce its short-budget failure")
        control = _boundary(seed, *other, queue, at_fifty, primary, historical, output)
    return {"seed": seed, "selected_matches_fusion": same, "baseline_expanded_nodes": primary["total_expanded_nodes"],
            "other_first_probe": other_first, "other_second_probe": other_second, "reproduced_other_pause": snapshot,
            "selected_pause_result": _result_fields(branch.result), "methods": {SELECTED: current, OTHER: alternative},
            "archived_terminal_retry_checked": "opening_trials" in row, "historical_other_control": control}


def _summary(rows):
    selected_wins = {row["seed"] for row in rows if row["methods"][SELECTED]["outcome"]["solved"]}
    allocation = Counter(str(row["methods"][SELECTED]["additional_nodes"]) for row in rows)
    methods = {}
    for method in METHODS:
        trials = [row["methods"][method] for row in rows]
        wins = {row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]}
        if Counter(str(trial["additional_nodes"]) for trial in trials) != allocation:
            raise ValueError("the two retry routes did not receive the same allocation")
        methods[method] = {"winning_seeds": sorted(wins), "paired_vs_selected": _paired(wins, selected_wins),
                           "extra_expanded_nodes": sum(trial["extra_expanded_nodes"] for trial in trials)}
    return {"deals": len(rows), "allocations": dict(allocation), "methods": methods,
            "archived_terminal_retries_checked": sum(row["archived_terminal_retry_checked"] for row in rows)}


def run(verification, output):
    cases, window, history, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    models = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row, trial, shortlist in cases:
        try:
            rows.append(_measure(source, row, trial, shortlist, routing, models, history, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"checked {len(rows)}/{len(cases)} failed model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": list(range(6901, 7101)),
            "deals": [row["seed"] for row in rows], "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified reserved finalist comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"other finalist retry comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
