"""Compare three final-queue scores on the reserved deals 7051–7100."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import REDUCED
from benchmarks.analyze_model_branch_successors import RESERVED as DEALS
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure as _terminal
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_model_branch_rankings import SETTINGS as RANKING_SETTINGS, _inputs as _rank_inputs, _summary as _rank_summary
from benchmarks.compare_opening_first_probe_rankings import BASELINE, _fused_ranks
from benchmarks.compare_opening_pause_value_holdout import _score_nodes
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, solve_tail_progress_initial
from learned_policy import _import_torch
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES
from replay import SEARCH_COUNT_FIELDS
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict, moves_from_trace


FROZEN, LEARNED, FUSION = METHODS = ("frozen_50", "learned_50", "rank_fusion_50")
PILOT = 6932
SETTINGS = {
    "command": "--fusion-two-stage", "first_stage_nodes": FIRST_STAGE_NODES, "branch_nodes": FALLBACK_NODES,
    "initial_depth": INITIAL_DEPTH, "tail_expansions": FUSION_TAIL_EXPANSIONS, "collapse_symmetries": True,
    "search_priority": DEFAULT_SEARCH_PRIORITY, "candidate_limit": OPENING_CANDIDATE_LIMIT,
    "first_probe_nodes": FIRST_PROBE_NODES, "second_probe_nodes": SECOND_PROBE_NODES, "finalist_slots": ADVANCE,
    "first_probe_score": "frozen", "final_scores": list(METHODS), "rank_fusion_weights": [1, 1],
    "component_rank_tie": "second_probe_order", "final_score_tie": "original_shortlist_order", "retry_options": [],
}


def _inputs(verification, target, torch):
    path, prior, archive = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    scan_proof, _ = read_file_reference(path, prior["inputs"]["scan"]["verification"])
    fit_proof, _ = read_file_reference(path, prior["inputs"]["fit"]["verification"])
    scanned, models, splits, refs = _rank_inputs(scan_proof, fit_proof, target, torch)
    cases = prior["cases"]
    summary = _rank_summary(cases)
    if (prior["settings"] != RANKING_SETTINGS or prior["splits"] != splits or prior["summary"] != summary
            or prior["deals"] != [row["seed"] for row in cases] or prior["deals"] != [row["seed"] for row in scanned]
            or proof["reserved_validation_deals_used"] is not False or proof["partition_seed_disjointness_verified"] is not True
            or proof["fixed_budget_labels_reproduced"] != summary["fixed_budget_labels"]
            or proof["staged_searches_reproduced"] != summary["staged_searches"]
            or proof["exact_replayed_winning_traces"] != summary["winning_coordinates"]):
        raise ValueError("the input is not the independently reproduced first-probe comparison")
    for row in cases:
        for label in row["shortlist"]:
            if label["outcome"]["solved"]:
                read_file_reference(path, label["outcome"]["trace"])

    scan_path, payload = read_file_reference(target, refs["scan"]["report"])
    scan = json.loads(payload)
    window, window_raw = read_file_reference(scan_path, scan["inputs"]["window"])
    recent, recent_raw = read_file_reference(scan_path, scan["inputs"]["terminal_7001_7050"])
    held = set(DEALS)
    plan = json.loads(recent_raw)["holdout_plan"]
    historical = set(range(3751, 7001)) | set(plan["deals"])
    if (DEALS != list(range(7051, 7101)) or plan["deals"] != list(range(7001, 7051))
            or plan["historical_deals_isolated"] != 3250 or len(historical) != 3300
            or held != set(splits["reserved_validation_deals"]) or held & historical):
        raise ValueError("the new deals do not match the isolated 50-deal reservation")
    return path, next(row for row in cases if row["seed"] == PILOT), window, models, splits, {
        "ranking": archive, **refs, "window": _reference(window, window_raw, target),
        "previous_holdout": _reference(recent, recent_raw, target),
    }, len(historical)


def _scorer(method, value, heads, torch):
    def score(stage, nodes):
        frozen = _score_nodes("frozen", stage, nodes, value, heads, torch)
        if stage == FIRST_PROBE_NODES or method == FROZEN:
            return frozen
        learned = _score_nodes("learned", stage, nodes, value, heads, torch)
        return learned if method == LEARNED else _fused_ranks(frozen, learned)

    return score


def _probe_identity(trial):
    def without_value(attempt):
        pending = attempt["pending"]
        if pending is None:
            return attempt
        return {**attempt, "pending": {key: field for key, field in pending.items() if key != "value"}}

    return (trial["first_attempts"], list(map(without_value, trial["second_attempts"])),
            trial["phase"], trial["selected_limit"], trial["total_node_limit"])


def _selected_outcome(seed, method, entry, trial, result, first_cost, output):
    identity, move, board = entry
    limit = trial["selected_limit"]
    if limit is None or trial["selected_index"] != identity["index"] or result != solve(board, limit, PROBE_DEPTH, collapse_symmetries=True):
        raise ValueError("the newly selected queue differs from a fresh search at its fixed limit")
    path = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
    measured = _result(result, path, output, seed, limit, PROBE_DEPTH, prefix=(move,))
    outcome = {key: measured[key] for key in (*SEARCH_COUNT_FIELDS, "reason", "expanded_nodes", "solved")}
    outcome.update(node_limit=limit, opening=move_to_dict(move), search_start_step=1,
                   path_length=1 + len(result.moves) if result.solved else 0,
                   total_expanded_nodes=first_cost + trial["branch_expanded_nodes"],
                   opening_probe_phase=trial["phase"], opening_nodes_allocated=trial["total_node_limit"],
                   selected_opening_nodes=limit)
    if result.solved:
        outcome["trace"] = measured["trace"]
    return outcome


def _branch(seed, board, live, baseline, models, output):
    value, action, heads, torch = models
    choices = _shortlist(board, value, action, torch)
    trials, outcomes = {}, {}
    by_choice = {}
    for method in METHODS:
        trial, result, position = _search_two_stage(choices, value, torch, score_nodes=_scorer(method, value, heads, torch))
        if method == FROZEN:
            branch = live.opening_branch
            move = None if position is None else choices[position][1]
            if ((trial["phase"], trial["total_node_limit"], trial["selected_limit"], trial["branch_expanded_nodes"], move)
                    != (branch.phase, branch.node_limit, branch.selected_limit, branch.expanded_nodes, branch.opening_move)
                    or (position is not None and result != branch.result)):
                raise ValueError("the reference probes disagree with the released terminal baseline")
            outcome = baseline
        else:
            if _probe_identity(trial) != _probe_identity(trials[FROZEN]):
                raise ValueError("changing the final score changed earlier probes or allocation")
            if position in by_choice:
                recorded, outcome = by_choice[position]
                if result != recorded or trial["branch_expanded_nodes"] != outcome["total_expanded_nodes"] - live.first.expanded_nodes:
                    raise ValueError("the same finalist and budget changed the search outcome")
            else:
                outcome = _selected_outcome(seed, method, choices[position], trial, result, live.first.expanded_nodes, output)
        trial["solved"] = outcome["solved"]
        by_choice[position] = result, outcome
        trials[method], outcomes[method] = trial, outcome
    return [identity for identity, _, _ in choices], trials, outcomes


def _case(seed, window, routing, models, output):
    target = output / "comparison.json"
    path = output / "traces" / f"seed_{seed:06d}" / f"{FROZEN}.json"
    route, progress, baseline = _terminal(seed, CANDIDATE, window, path)
    board = FreeCellGame(seed=seed)
    live = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS, opening_search=routing.search_opening)
    _check_primary(live, route, progress, baseline)
    if baseline["solved"]:
        raw = path.read_bytes()
        prefix = [] if live.opening_move is None else [live.opening_move]
        if moves_from_trace(json.loads(raw)) != prefix + live.result.moves:
            raise ValueError("the terminal baseline followed a different path")
        baseline["trace"] = _reference(path, raw, target)
    if route == "model_branch":
        shortlist, trials, outcomes = _branch(seed, board, live, baseline, models, output)
    else:
        shortlist, trials, outcomes = [], {}, dict.fromkeys(METHODS, baseline)
    return {"seed": seed, "route": route, "first_stage": progress, "first_stage_expanded_nodes": live.first.expanded_nodes,
            "shortlist": shortlist, "trials": trials, "methods": outcomes}


def _pilot(source, archived, window, routing, models, output):
    row = _case(PILOT, window, routing, models, output)
    baseline = archived["methods"][BASELINE]
    measured = row["trials"][FROZEN]
    if (any(baseline[key] != field for key, field in measured.items())
            or [entry["index"] for entry in row["shortlist"]] != [entry["index"] for entry in archived["shortlist"]]
            or archived["shortlisted_winning_indices"] != [7] or measured["selected_index"] != 34
            or measured["selected_limit"] != REDUCED):
        raise ValueError("the historical final-choice control no longer matches its archived probes")
    labels = {entry["index"]: entry["outcome"] for entry in archived["shortlist"]}
    finalists = [entry["index"] for entry in measured["second_attempts"]]
    for index in finalists:
        board = FreeCellGame(seed=PILOT)
        if not board.apply_move(board.generate_legal_moves()[index - 1]):
            raise ValueError("the historical finalist is not a legal opening")
        _check_result(solve(board, REDUCED, PROBE_DEPTH, collapse_symmetries=True), labels[index])
    trace = _reference(*read_file_reference(source, labels[7]["trace"]), output / "comparison.json")
    for method, outcome in row["methods"].items():
        index = row["trials"][method]["selected_index"]
        if index not in finalists or outcome["solved"] != labels[index]["solved"]:
            raise ValueError("a historical scorer selected outside the fixed finalists or failed to reproduce a label")
        if outcome["solved"] and trace["sha256"] != outcome["trace"]["sha256"]:
            raise ValueError("the historical winner changed its exact path")
    return {**row, "fixed_budget_winning_finalists": [7], "archived_winning_trace": trace}


def _summary(rows):
    base_wins = {row["seed"] for row in rows if row["methods"][FROZEN]["solved"]}
    base_expanded = sum(row["methods"][FROZEN]["total_expanded_nodes"] for row in rows)
    branch = [row for row in rows if row["route"] == "model_branch"]
    methods = {}
    for method in METHODS:
        wins = {row["seed"] for row in rows if row["methods"][method]["solved"]}
        changed = [row["seed"] for row in branch if row["trials"][method]["selected_index"] != row["trials"][FROZEN]["selected_index"]]
        cost = sum(row["methods"][method]["total_expanded_nodes"] for row in rows)
        if not (wins ^ base_wins) <= set(changed) or cost - base_expanded != sum(
                row["methods"][method]["total_expanded_nodes"] - row["methods"][FROZEN]["total_expanded_nodes"]
                for row in rows if row["seed"] in changed):
            raise ValueError("a difference in result or cost did not come from a changed final selection")
        methods[method] = {"solved": len(wins), "winning_seeds": sorted(wins), "paired_vs_frozen": _paired(wins, base_wins),
                           "changed_selection_seeds": changed, "total_expanded_nodes": cost, "extra_expanded_nodes_vs_frozen": cost - base_expanded}
    return {"deals": len(rows), "routes": dict(Counter(row["route"] for row in rows)), "methods": methods,
            "model_branch_seeds": [row["seed"] for row in branch]}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, pilot, window, models, splits, refs, history = _inputs(verification, output / "comparison.json", torch)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    control = _pilot(source, pilot, window, routing, models, output)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_case(seed, window, routing, models, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"checked {len(rows)}/{len(DEALS)} independent deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "splits": splits, "historical_deals_isolated": history,
            "deals": DEALS, "historical_control": control, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified model-branch first-probe comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"finalist value holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
