"""Compare queue signals for assigning the remaining budget on archived deals 4651–4800."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks import compare_opening_fusion_class_ranks_holdout as rank_holdout
from benchmarks import compare_opening_fusion_route_holdout as route_holdout
from benchmarks import compare_opening_fusion_tie_rules_holdout as tie_holdout
from benchmarks.analyze_paused_frontier import TOP_PENDING, _describe_node
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive, _read_opening
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TAIL_EXPANSIONS, tail_peak_improved
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve_with_continuation
from trace_io import verify_trace


TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
SIGNALS = ("new_pending_peak", "near_peak_with_home_move", "pending_within_one")
RULES = ("tail_peak", *(f"tail_or_{signal}" for signal in SIGNALS))
METHODS = ("continue", "fusion_first", *RULES)
SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL_NODES, "opening_nodes": FALLBACK_NODES,
            "direct_depth": INITIAL_DEPTH, "opening_depth": INITIAL_DEPTH - 1, "pending_head_limit": TOP_PENDING,
            "tail_expansions": TAIL_EXPANSIONS, "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY,
            "selection_deals": [4651, 4750], "review_deals": [4751, 4800], "rule_order_if_tied": list(RULES)}


def _load_inputs(verification, target):
    latest_scan = _archive(verification, target, summary_key="summary_independently_recounted")
    latest = _linked_archive(latest_scan[0], latest_scan[1]["inputs"], target)
    history = latest[1]["inputs"]["historical_sources"]
    batches = [_linked_archive(latest[0], ref, target) for ref in history["cohorts"][-2:]] + [latest]
    scans = [_linked_archive(latest[0], ref, target, summary_key="summary_independently_recounted")
             for ref in history["full_opening_scans"]] + [latest_scan]
    manifest, raw = read_file_reference(latest[0], latest[1]["inputs"]["frozen_manifest"])
    frozen = _reference(manifest, raw, target)
    cohorts = []
    for holdout, (path, batch, refs), (scan_path, scan, scan_refs), count in zip(
            (tie_holdout, rank_holdout, route_holdout), batches, scans, (11, 15, 12), strict=True):
        cases = batch["cases"]
        misses = [case["seed"] for case in cases if not case["first_stage"]["solved"]]
        source, payload = read_file_reference(scan_path, scan["inputs"]["report"])
        holdout_manifest, data = read_file_reference(path, batch["inputs"]["frozen_manifest"])
        summary = _summarize(cases, methods=holdout.METHODS, pairs=holdout.PAIRS)
        if (_reference(source, payload, target) != refs["report"] or _reference(holdout_manifest, data, target) != frozen
                or batch["deals"] != holdout.DEALS or [case["seed"] for case in cases] != holdout.DEALS
                or batch["settings"] != holdout.SETTINGS or any(batch["summary"][key] != val for key, val in summary.items())
                or len(misses) != count or scan["deals"] != misses or [row["seed"] for row in scan["cases"]] != misses
                or scan["settings"]["nodes_per_successor"] != FALLBACK_NODES
                or scan["settings"]["successor_depth"] != INITIAL_DEPTH - 1):
            raise ValueError("holdout and opening scan do not match the verified archive")
        cohorts.append((path, cases, scan_path, {row["seed"]: row for row in scan["cases"]}, refs, scan_refs))
    return cohorts, frozen


def _pause_signals(pause, stats):
    peak = stats.peak_cards
    peak_at = stats.first_peak_expansion
    active = _describe_node(pause.active)
    heap_head = [_describe_node(node) for node in pause.frontier[:TOP_PENDING]]
    ready = heap_head if pause.during_expansion else [active, *heap_head][:TOP_PENDING]
    pending_peak = max((node["foundation_cards"] for node in ready), default=None)
    signals = {"tail_peak": tail_peak_improved(peak, peak_at, pause.expanded_nodes),
               "new_pending_peak": pending_peak is not None and pending_peak > peak,
               "near_peak_with_home_move": any(node["foundation_cards"] >= peak - 1 and node["can_move_home"] for node in ready),
               "pending_within_one": pending_peak is not None and pending_peak >= peak - 1}
    return {"first_stage_peak": peak, "first_peak_expansion": peak_at,
            "expansions_since_first_peak": pause.expanded_nodes - peak_at,
            "active": {**active, "during_expansion": pause.during_expansion},
            "pending_heap_size": len(pause.frontier), "pending_head": ready, "pending_peak": pending_peak, "signals": signals}


def _continue_rules(signals):
    tail = signals["tail_peak"]
    return {"continue": True, "fusion_first": False, "tail_peak": tail,
            **{f"tail_or_{signal}": tail or signals[signal] for signal in SIGNALS}}


def _measure(source, case, scan_path, scans, target):
    seed = case["seed"]
    first = case["first_stage"]
    if first["solved"]:
        return {"seed": seed, "pause": None, "routes": {name: {"route": "first_stage", "solved": True,
                 "expanded_nodes": first["expanded_nodes"]} for name in METHODS}}

    board = FreeCellGame(seed=seed)
    pauses = []
    stats = FoundationStats()
    start, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats, on_pause=pauses.append)
    _check_result(start, first)
    if (queue is None or len(pauses) != 1 or pauses[0].expanded_nodes != start.expanded_nodes
            or stats.peak_cards is None or stats.first_peak_expansion is None):
        raise ValueError("first stage did not produce a resumable pause")
    snapshot = _pause_signals(pauses[0], stats)
    resumed = queue.resume(TOTAL_NODES)
    _check_result(resumed, case["direct"])
    direct = {"solved": resumed.solved, "expanded_nodes": resumed.expanded_nodes}
    if resumed.solved:
        path, raw = read_file_reference(source, case["direct"]["trace"])
        trace = json.loads(raw)
        if (trace["seed"] != seed or trace["max_nodes"] != TOTAL_NODES or trace["max_depth"] != INITIAL_DEPTH
                or trace.get("search_start_step", 0) != 0 or trace["moves"] != case["direct"]["moves"] or not verify_trace(trace)):
            raise ValueError("archived direct search trace differs from the resumed result")
        direct["trace"] = _reference(path, raw, target)

    top = case["fusion"]["fused_class_order"][0]
    index = top["action_representative_index"]
    archived = scans[seed]["successors"][index - 1]
    move = board.generate_legal_moves()[index - 1]
    if archived["index"] != index or archived["symmetry_class"] != top["symmetry_class"]:
        raise ValueError("the archived fusion representative is not in the first class")
    outcome, _ = _read_opening(seed, move, [(scan_path, archived)], target)
    opening = {"index": index, "symmetry_class": top["symmetry_class"], "outcome": outcome}
    routes = {}
    for name, keep_queue in _continue_rules(snapshot["signals"]).items():
        if keep_queue:
            routes[name] = {"route": "continue", "solved": resumed.solved, "expanded_nodes": resumed.expanded_nodes}
        else:
            routes[name] = {"route": "fusion_first", "solved": outcome["solved"],
                            "expanded_nodes": first["expanded_nodes"] + outcome["expanded_nodes"]}
    return {"seed": seed, "first_stage_expanded_nodes": first["expanded_nodes"], "pause": snapshot,
            "continuation": direct, "opening": opening, "routes": routes}


def _summary(rows):
    methods = {}
    for name in METHODS:
        solved = [row["seed"] for row in rows if row["routes"][name]["solved"]]
        queued = [row["seed"] for row in rows if row["routes"][name]["route"] == "continue"]
        opened = [row["seed"] for row in rows if row["routes"][name]["route"] == "fusion_first"]
        methods[name] = {"solved": len(solved), "solved_seeds": solved, "queue_seeds": queued, "opening_seeds": opened,
                         "expanded_nodes": sum(row["routes"][name]["expanded_nodes"] for row in rows)}
    paired = {}
    for baseline in METHODS[:2]:
        base = methods[baseline]
        base_wins = set(base["solved_seeds"])
        paired[baseline] = {}
        for name in RULES:
            current = methods[name]
            wins = set(current["solved_seeds"])
            paired[baseline][name] = {"baseline_only_seeds": sorted(base_wins - wins), "rule_only_seeds": sorted(wins - base_wins),
                                      "queue_changes": sorted(set(base["queue_seeds"]) ^ set(current["queue_seeds"])),
                                      "expanded_nodes_delta": current["expanded_nodes"] - base["expanded_nodes"]}
    return {"deals": len(rows), "first_stage_solved": sum(row["pause"] is None for row in rows),
            "methods": methods, "paired": paired,
            "available_queue_wins": [row["seed"] for row in rows if row["pause"] and row["continuation"]["solved"]],
            "available_opening_wins": [row["seed"] for row in rows if row["pause"] and row["opening"]["outcome"]["solved"]]}


def run(verification, output):
    target = output / "comparison.json"
    cohorts, frozen = _load_inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    batches = []
    for source, cases, scan_path, scans, archive, scan_refs in cohorts:
        rows = []
        for case in cases:
            try:
                rows.append(_measure(source, case, scan_path, scans, target))
            except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
        batches.append({"deals": [rows[0]["seed"], rows[-1]["seed"]], "cases": rows, "summary": _summary(rows),
                        "inputs": {"comparison": archive, "opening_scan": scan_refs}})
        print(f"checked queue snapshots for {rows[0]['seed']}–{rows[-1]['seed']}", file=sys.stderr, flush=True)
    selection = _summary([row for batch in batches[:2] for row in batch["cases"]])
    ranked = sorted(RULES, key=lambda name: (-selection["methods"][name]["solved"], selection["methods"][name]["expanded_nodes"]))
    return {"settings": SETTINGS, "frozen_manifest": frozen, "cohorts": batches, "candidate": ranked[0],
            "selection_order": ranked, "selection": selection, "review": batches[-1]["summary"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4751–4800 full opening scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening queue route calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
