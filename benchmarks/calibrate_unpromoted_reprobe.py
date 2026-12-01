"""Calibrate 35- and 50-node re-probes of retained opening queues at equal budgets."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.analyze_unpromoted_opening_coverage import (
    RESERVED, SETTINGS as COVERAGE_SETTINGS, _inputs as _coverage_inputs, _summary as _coverage_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.calibrate_unpromoted_opening_retry import METHODS as CONTROL_METHODS, _describe_probes, _probe_retry, _unpromoted_choices
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.time_initial_branch_search import _result_fields
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, paused_opening_node
from solver import DEFAULT_SEARCH_PRIORITY, solve, solve_with_continuation
from trace_io import move_to_dict


PROBE_LIMITS = {"reprobe_35": 35, "reprobe_50": 50}
METHODS = (*CONTROL_METHODS, *PROBE_LIMITS)
SETTINGS = {"methods": list(METHODS), "reprobe_limits": PROBE_LIMITS, "initial_probe_limit": FIRST_PROBE_NODES,
            "additional_nodes": FALLBACK_NODES, "exclude": ["promoted", "fusion_first"],
            "ranking": "frozen_state_value", "value_tie_break": "candidate_order", "stop_on_first_win": True,
            "depth": PROBE_DEPTH, "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}


def _inputs(verification, target):
    source, report, coverage_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    holdout, _ = read_file_reference(source, report["inputs"]["holdout"]["verification"])
    window, paired, refs = _coverage_inputs(holdout, target)
    rows = report["cases"]
    if (report["settings"] != COVERAGE_SETTINGS or report["reserved_validation_deals"] != RESERVED
            or [row["seed"] for row in rows] != report["deals"] or report["deals"] != [row["seed"] for _, row, _, _, _ in paired]
            or set(report["deals"]) & set(RESERVED) or report["summary"] != _coverage_summary(rows)
            or _rebase_inputs(source, report["inputs"], target) != refs
            or proof["counts"]["triggered_deals"] != len(rows) or len(rows) != 16
            or proof["counts"]["eligible_queues_checked"] != report["summary"]["eligible_queues"]):
        raise ValueError("the source does not match the verified sixteen-deal coverage scan")
    cases = []
    for archived, (_, primary, expected, scan, _) in zip(rows, paired, strict=True):
        if any(archived[key] != expected[key] for key in ("primary_expanded_nodes", "first_probes", "promoted_indices",
                                                         "selected_index", "fusion_index", "eligible_indices")):
            raise ValueError("the coverage scan and archived retries used different probes")
        for method, entry in expected["methods"].items():
            if archived["archived_methods"][method] != {"index": entry["index"], "won": entry["outcome"]["solved"],
                                                        "extra_expanded_nodes": entry["extra_expanded_nodes"]}:
                raise ValueError("the coverage scan has different control outcomes")
        cases.append((primary, scan, archived))
    return window, cases, {"coverage": coverage_refs, **refs}


def _probe(short, queue, candidate, limit):
    pauses = []
    result = queue.resume(limit, on_pause=pauses.append)
    independent_pauses = []
    fresh, _ = solve_with_continuation(candidate.board, limit, PROBE_DEPTH, collapse_symmetries=True,
                                       on_pause=independent_pauses.append)
    if result != fresh or pauses != independent_pauses or result.generated_nodes >= limit:
        raise ValueError("the retained re-probe differs from a cold probe at the same cumulative limit")
    node, source = paused_opening_node(result, pauses)
    extra = result.expanded_nodes - short.result.expanded_nodes
    if extra < 0:
        raise ValueError("search expansion counts regressed between probes")
    return result, node, {"index": candidate.index, "prior_expanded_nodes": short.result.expanded_nodes,
                          "extra_expanded_nodes": extra, "paused": _pending_record(node, source),
                          "score": None, "outcome": _result_fields(result)}


def _reprobe(seed, primary, method, probe_limit, choices, eligible, search, score_nodes, output):
    increment = probe_limit - FIRST_PROBE_NODES
    if increment <= 0 or increment * len(eligible) >= FALLBACK_NODES:
        raise ValueError("the planned re-probes must leave room in the shared retry budget")
    final_plan = FALLBACK_NODES + probe_limit - increment * len(eligible) if eligible else None
    probes, paused = [], []
    chosen, result, limit = None, None, None
    allocated = expanded = 0
    phase = "no_resumable_queue"
    for short in eligible:
        position = short.position
        candidate = choices[position]
        queue = search.unpromoted_continuations[position]
        outcome, node, entry = _probe(short, queue, candidate, probe_limit)
        probes.append(entry)
        allocated += increment
        expanded += entry["extra_expanded_nodes"]
        if outcome.solved:
            chosen, result, limit, phase = candidate, outcome, probe_limit, "reprobe_win"
            break
        if node is not None:
            paused.append((position, outcome, node, entry))
    probe_allocated = allocated
    probe_expanded = expanded
    if chosen is None and paused:
        scores = score_nodes([node for _, _, node, _ in paused])
        for (_, _, _, entry), score in zip(paused, scores, strict=True):
            entry["score"] = score
        position, before, _, _ = max(paused, key=lambda item: item[3]["score"])
        queue = search.unpromoted_continuations[position]
        chosen = choices[position]
        limit = final_plan
        result = queue.resume(limit, on_pause=None)
        if result != solve(chosen.board, limit, PROBE_DEPTH, collapse_symmetries=True) or result.generated_nodes >= limit:
            raise ValueError("the selected re-probe queue differs from a fresh search at the residual budget")
        allocated += limit - probe_limit
        expanded += result.expanded_nodes - before.expanded_nodes
        if expanded < probe_expanded:
            raise ValueError("search expansion counts regressed in the final continuation")
        phase = "final_continuation"
    if allocated > FALLBACK_NODES or (phase == "final_continuation" and allocated != FALLBACK_NODES):
        raise ValueError("the re-probes and final continuation exceed the additional budget")
    outcome = None
    if chosen is not None:
        path = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
        outcome = _result(result, path, output, seed, limit, PROBE_DEPTH, prefix=(chosen.move,))
    return {"phase": phase, "probe_limit": probe_limit, "probes": probes, "probe_additional_nodes_allocated": probe_allocated,
            "probe_extra_expanded_nodes": probe_expanded, "additional_nodes_allocated": allocated,
            "planned_final_limit": final_plan, "selected_limit": limit, "selected_index": None if chosen is None else chosen.index,
            "selected_opening": None if chosen is None else move_to_dict(chosen.move), "outcome": outcome,
            "extra_expanded_nodes": expanded, "total_expanded_nodes": primary["total_expanded_nodes"] + expanded}


def _possible_wins(choices, eligible, limit):
    if limit is None:
        return []
    wins = []
    for attempt in eligible:
        candidate = choices[attempt.position]
        result, _ = solve_with_continuation(candidate.board, limit, PROBE_DEPTH, collapse_symmetries=True)
        if result.solved:
            wins.append(candidate.index)
    return wins


def _measure(row, scan, archived, routing, score_nodes, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    results = {}
    for method, limit in PROBE_LIMITS.items():
        _, choices, search = _probe_retry(board, row, routing)
        eligible, _ = _unpromoted_choices(search)
        observed = _describe_probes(row, choices, search, eligible, scan)
        if any(archived[key] != value for key, value in observed.items()):
            raise ValueError("the retained alternatives disagree with the verified first probes")
        retry = _reprobe(seed, row["primary"], method, limit, choices, eligible, search, score_nodes, output)
        possible = _possible_wins(choices, eligible, retry["planned_final_limit"])
        won = retry["outcome"] is not None and retry["outcome"]["solved"]
        if won and retry["selected_index"] not in possible:
            raise ValueError("the resulting win is missing from the covered alternatives")
        results[method] = {**retry, "wins_at_planned_final_limit": possible, "missed_available_win": bool(possible and not won)}
    return {"seed": seed, "eligible_indices": archived["eligible_indices"], "controls": archived["archived_methods"],
            "wins_at_full_queue_limit": archived["winning_eligible_indices"], "reprobes": results}


def _summary(rows):
    methods = {}
    for method in CONTROL_METHODS:
        cases = [(row["seed"], row["controls"][method]) for row in rows if row["controls"][method] is not None]
        methods[method] = {"won_seeds": [seed for seed, result in cases if result["won"]],
                           "extra_expanded_nodes": sum(r["extra_expanded_nodes"] for _, r in cases)}
    for method in PROBE_LIMITS:
        cases = [(row["seed"], row["reprobes"][method]) for row in rows]
        won_seeds = [seed for seed, r in cases if r["outcome"] is not None and r["outcome"]["solved"]]
        methods[method] = {"won_seeds": won_seeds, "extra_expanded_nodes": sum(r["extra_expanded_nodes"] for _, r in cases),
                           "probe_extra_expanded_nodes": sum(r["probe_extra_expanded_nodes"] for _, r in cases),
                           "missed_available_win_seeds": [seed for seed, r in cases if r["missed_available_win"]],
                           "covered_seeds_at_final_limit": [seed for seed, r in cases if r["wins_at_planned_final_limit"]]}
    fixed = min(PROBE_LIMITS, key=lambda name: (-len(methods[name]["won_seeds"]), methods[name]["extra_expanded_nodes"], PROBE_LIMITS[name]))
    return {"deals": len(rows), "methods": methods, "selected_reprobe": fixed,
            "reprobe_selection_order": ["wins_descending", "expanded_nodes_ascending", "probe_limit_ascending"]}


def run(verification, output):
    window, cases, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    value, _, torch = routing._opening_models()

    def score(nodes):
        return score_pending_openings(nodes, value, torch)

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row, scan, archived in cases:
        try:
            rows.append(_measure(row, scan, archived, routing, score, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"calibrated {len(rows)}/{len(cases)} failed model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 16-deal unpromoted queue coverage")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"unpromoted opening re-probe calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
