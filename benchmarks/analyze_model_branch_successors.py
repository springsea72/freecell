"""Scan all legal openings in the 17 failed model branches from deals 6901–7050."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import REDUCED, _check_cli_outcome
from benchmarks.analyze_selected_opening_continuation_failures import BUDGETS, SETTINGS as SCAN_SETTINGS, _coverage, _summary
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_original_queue_short_retry import (
    REPLICATION_DEALS, SETTINGS as SHORT_SETTINGS, _check_pooled, _first_holdout, _inputs as _short_inputs,
    _replication_plan, _summary as _short_summary, _winning_traces as _short_traces,
)
from benchmarks.validate_selected_opening_700_cli_holdout import (
    DEALS as FIRST_DEALS, SETTINGS as CLI_SETTINGS, SHORT, SPLIT, _inputs as _terminal_inputs,
    _summary as _terminal_summary, _winning_traces as _terminal_traces,
)
from benchmarks.validate_selected_opening_continuation import _reproduce_primary, _resume
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, SECOND_PROBE_NODES
from trace_io import move_to_dict


CONTROL = 6934
RESERVED = list(range(7051, 7101))
SETTINGS = {**SCAN_SETTINGS, "shortlist_size": OPENING_CANDIDATE_LIMIT, "finalist_slots": ADVANCE,
            "first_probe_nodes": FIRST_PROBE_NODES, "second_probe_nodes": SECOND_PROBE_NODES}
CAUSES = ("no_win_at_cap", "outside_shortlist", "not_promoted", "not_selected", "selected_needs_more_budget")


def _inputs(terminal, replication, target):
    terminal_bytes = terminal.read_bytes()
    first = json.loads(terminal_bytes)
    previous, _ = read_file_reference(terminal, first["inputs"]["previous_holdout"])
    release, _ = read_file_reference(terminal, first["inputs"]["terminal"])
    window, count, refs = _terminal_inputs(previous, release, terminal)
    early = first["cases"]
    if (first["inputs"] != refs or first["settings"] != CLI_SETTINGS or first["historical_deals_isolated"] != count
            or first["deals"] != FIRST_DEALS or [row["seed"] for row in early] != FIRST_DEALS
            or first["summary"] != _terminal_summary(early) or first["terminal_trials_checked"] != 3 * len(early)
            or first["exact_replayed_winning_traces"] != len(_terminal_traces(early))):
        raise ValueError("the 6901–6950 terminal control archive is inconsistent")

    replication_bytes = replication.read_bytes()
    latest = json.loads(replication_bytes)
    calibration, _ = read_file_reference(replication, latest["inputs"]["calibration"])
    verified_window, refs, plan = _short_inputs(calibration, replication)
    source, _ = read_file_reference(replication, latest["inputs"]["first_holdout"])
    middle, refs["first_holdout"] = _first_holdout(source, replication, refs, plan)
    last = latest["cases"]
    traces = _short_traces(last)
    second_plan = _replication_plan(calibration, verified_window, plan, replication)
    pooled = middle + last
    previous_summary, current_summary, pooled_summary = map(_short_summary, (middle, last, pooled))
    _check_pooled(previous_summary, current_summary, pooled_summary)
    if (verified_window.resolve() != window.resolve() or latest["inputs"] != refs or latest["settings"] != SHORT_SETTINGS
            or latest["holdout_plan"] != second_plan or [row["seed"] for row in last] != REPLICATION_DEALS
            or latest["pooled_deals"] != [row["seed"] for row in pooled] or latest["first_summary"] != previous_summary
            or latest["summary"] != current_summary or latest["pooled_summary"] != pooled_summary
            or latest["terminal_trials_checked"] != 3 * len(last) or latest["exact_replayed_winning_traces"] != len(traces)
            or latest["short_trials_checked"] != len(current_summary["supplement"]["seeds"])):
        raise ValueError("the 6951–7050 terminal archives are inconsistent")
    for file, records in ((terminal, _terminal_traces(early)), (replication, traces)):
        for ref in records.values():
            read_file_reference(file, ref)

    cohorts = ((terminal, early), (source, middle), (replication, last))
    if [row["seed"] for _, rows in cohorts for row in rows] != list(range(6901, 7051)):
        raise ValueError("the source does not contain the expected disjoint 150 deals")
    selected = [(file, row) for file, rows in cohorts for row in rows
                if row["route"] == "model_branch" and not row["primary"]["solved"]]
    if len(selected) != 17 or CONTROL not in {row["seed"] for _, row in selected}:
        raise ValueError("the source does not contain the 17 verified failures and positive control")
    return window, selected, {
        "terminal_6901_6950": _reference(terminal, terminal_bytes, target),
        "terminal_6951_7000": _reference(source, source.read_bytes(), target),
        "terminal_7001_7050": _reference(replication, replication_bytes, target),
        "window": _reference(window, window.read_bytes(), target),
    }


def _cause(scan, coverage):
    if not scan["solving_indices"]:
        return "no_win_at_cap"
    if not coverage["shortlisted_winning_indices"]:
        return "outside_shortlist"
    if not coverage["promoted_winning_indices"]:
        return "not_promoted"
    if not coverage["selected_coordinate_wins"]:
        return "not_selected"
    return "selected_needs_more_budget"


def _control(source, archived, board, branch, selected, fused, scans, output):
    cap = BUDGETS[1]
    live = _resume(board, branch, cap)
    entry = scans[str(cap)]["successors"][selected - 1]
    _check_result(live, entry["outcome"])
    extra = live.expanded_nodes - branch.result.expanded_nodes
    expected = archived["outcomes"][SHORT]
    if (selected != fused or archived["same_opening"] is not True or archived["outcomes"][SPLIT] != expected
            or expected["node_limit"] != cap or not live.solved or extra <= 0
            or extra != archived["opening_trials"][SHORT]["extra_expanded_nodes"]):
        raise ValueError("the positive control no longer wins by extending the same selected queue")
    _check_cli_outcome(source, output, expected, entry, archived["primary"]["total_expanded_nodes"], total_expanded=extra)
    path, payload = read_file_reference(source, expected["trace"])
    return {"selected_index": selected, "initial_limit": branch.selected_limit, "winning_limit": cap,
            "extra_expanded_nodes": extra,
            "archived_trace": _reference(path, payload, output / "successors.json"),
            "reproduced_trace": entry["outcome"]["trace"]}


def _measure(source, row, routing, output):
    seed, primary = row["seed"], row["primary"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, row["first_stage"], primary)
    value, scorer, torch = routing._opening_models()
    choices = _shortlist(board, value, scorer, torch)
    trial, result, position = _search_two_stage(choices, value, torch)
    shortlist = [identity for identity, _, _ in choices]
    promoted = [item["index"] for item in trial["second_attempts"]]
    if (position is None or branch.continuation is None or trial["phase"] != "continuation"
            or trial["selected_limit"] != REDUCED or trial["total_node_limit"] != FALLBACK_NODES
            or len(shortlist) != OPENING_CANDIDATE_LIMIT or len(promoted) != ADVANCE
            or trial["branch_expanded_nodes"] != branch.expanded_nodes or result != branch.result):
        raise ValueError("the frozen probes did not reproduce the archived selected queue")
    selected, fused = trial["selected_index"], shortlist[0]["index"]
    if choices[position][1] != branch.opening_move or choices[0][1] != routing.select_opening(board)[0]:
        raise ValueError("the frozen shortlist does not reproduce the selected and fused openings")

    legal = board.generate_legal_moves()
    scans = {str(cap): _measure_successors(seed, board, legal, output, budget=cap, trace_suffix=f"_nodes_{cap}")
             for cap in BUDGETS}
    low, high = (scans[str(cap)]["successors"] for cap in BUDGETS)
    for earlier, later in zip(low, high, strict=True):
        if any(earlier[key] != later[key] for key in ("index", "move", "symmetry_class", "heuristic_rank")):
            raise ValueError("the budget arms used different legal coordinates")
        if earlier["outcome"]["solved"]:
            _check_branch(earlier["outcome"], later["outcome"])
    for identity in shortlist:
        if any(identity[key] != low[identity["index"] - 1][key] for key in ("index", "move", "symmetry_class")):
            raise ValueError("a shortlist representative was missing from the legal coordinates")
    if low[selected - 1]["move"] != move_to_dict(branch.opening_move):
        raise ValueError("the selected queue does not match the scanned coordinate")

    cover = {cap: _coverage(scan, shortlist, promoted, selected, fused) for cap, scan in scans.items()}
    control = _control(source, row, board, branch, selected, fused, scans, output) if seed == CONTROL else None
    return {"seed": seed, "first_stage_expanded_nodes": primary["total_expanded_nodes"] - branch.expanded_nodes,
            "shortlist": shortlist, "promoted_indices": promoted, "selected_index": selected, "fusion_index": fused,
            "two_stage": trial, "budgets": scans, "coverage": cover,
            "first_missed_stage_by_budget": {cap: _cause(scan, cover[cap]) for cap, scan in scans.items()},
            "positive_control": control}


def run(terminal, replication, output):
    target = output / "successors.json"
    window, cases, refs = _inputs(terminal, replication, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in cases:
        try:
            rows.append(_measure(source, row, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"scanned {len(rows)}/{len(cases)} model branches (seed {row['seed']})", file=sys.stderr, flush=True)
    summary = _summary(rows)
    summary["first_missed_stage_by_budget"] = {
        cap: {stage: [row["seed"] for row in rows if row["first_missed_stage_by_budget"][cap] == stage] for stage in CAUSES}
        for cap in map(str, BUDGETS)
    }
    summary["fixed_budget_searches"] = len(BUDGETS) * summary["legal_coordinates"]
    summary["exact_replayed_traces"] = sum(data["winning_coordinates"] for data in summary["by_budget"].values())
    return {"inputs": refs, "settings": SETTINGS, "source_deals": list(range(6901, 7051)),
            "deals": [row["seed"] for row in rows], "reserved_validation_deals": RESERVED, "cases": rows, "summary": summary}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal", required=True, type=Path, help="verified 6901–6950 terminal comparison")
    parser.add_argument("--replication", required=True, type=Path, help="verified 7001–7050 short-retry replication")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.terminal, args.replication, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"model-branch opening scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
