"""Compare two bounded continuation probes with the frozen fusion opening."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import sys

from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_queue_routes import _pause_signals
from benchmarks.calibrate_opening_tail_peak_floor import SETTINGS as PEAK_SETTINGS, SUMMARY_KEY, WINDOW, _result
from benchmarks.compare_initial_branches import _search
from benchmarks.time_initial_branch_search import _check_result
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import FoundationStats, solve_with_continuation
from trace_io import move_to_dict


PROBES = (125, 250)
SIGNALS = ("always_switch", "peak_growth", "pending_above_original_peak", "near_peak_home", "window_or_peak_growth")
TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
SETTINGS = {**{key: PEAK_SETTINGS[key] for key in ("tail_expansions", "first_stage_nodes", "total_nodes", "opening_depth",
                                                 "direct_depth", "search_priority", "collapse_symmetries", "selection_deals", "review_deals")},
            "probe_nodes": list(PROBES), "when_switching_branch_nodes": [FALLBACK_NODES - nodes for nodes in PROBES],
            "signals": list(SIGNALS), "selection_order": ["wins_descending", "expanded_nodes_ascending",
                                                            "probe_nodes_ascending", "signal_order"]}


def _load_cases(verification, target):
    path, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    rows = report["cases"]
    if report["settings"] != PEAK_SETTINGS or [row["seed"] for row in rows] != list(range(4651, 5001)):
        raise ValueError("the verified probe cohort does not match the archived deals or budgets")

    linked = partial(_linked_archive, target=target, summary_key=SUMMARY_KEY)
    historic_path, historic, _ = linked(path, report["inputs"]["historical"])
    older_path, older, _ = linked(historic_path, historic["inputs"]["historical_calibration"])
    archives = [linked(older_path, batch["inputs"]["comparison"], summary_key="summary_recounted") for batch in older["cohorts"]]
    archives += [linked(historic_path, part["report"]) for part in historic["inputs"]["review"]]
    archives += [linked(path, report["inputs"][name]) for name in ("first_holdout", "second_holdout")]
    cases = [case for _, archive, _ in archives for case in archive["cases"]]
    _, initial_scan, initial_scan_refs = linked(older_path, older["cohorts"][0]["inputs"]["opening_scan"])
    first_openings = {row["seed"]: row["successors"] for row in initial_scan["cases"]}
    expected_scan = [case["seed"] for case in archives[0][1]["cases"] if not case["first_stage"]["solved"]]
    if list(first_openings) != expected_scan or len(first_openings) != len(initial_scan["cases"]):
        raise ValueError("the first opening scan does not cover all initial calibration misses")
    if [case["seed"] for case in cases] != [row["seed"] for row in rows]:
        raise ValueError("the seven original comparisons do not match the measured deal order")
    return list(zip(rows, cases, strict=True)), first_openings, {
        "peak_floor_calibration": refs, "original_comparisons": [ref for _, _, ref in archives], "first_opening_scan": initial_scan_refs}


def _result_data(result):
    return {**asdict(result), "moves": list(map(move_to_dict, result.moves))}


def _measure(row, case, output, scanned_openings):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    stats, pauses = FoundationStats(), []
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats, on_pause=pauses.append)
    _check_result(first, case["first_stage"])
    if queue is None or len(pauses) != 1 or pauses[0].expanded_nodes != first.expanded_nodes:
        raise ValueError("expected a resumable first-stage pause")
    first_snapshot = _pause_signals(pauses.pop(), stats)
    original_peak = first_snapshot["first_stage_peak"]
    if [original_peak, first_snapshot["expansions_since_first_peak"]] != row["peak_and_age"]:
        raise ValueError("the first-stage peak does not match the archived comparison")

    if scanned_openings is None:
        index = case["methods"]["fusion_first"]["fallback_index"]
        candidates = case["branches"]
    else:
        index = case["fusion"]["fused_class_order"][0]["action_representative_index"]
        candidates = scanned_openings
    legal = board.generate_legal_moves()
    archived = next(branch for branch in candidates if branch["index"] == index)
    if not 1 <= index <= len(legal) or move_to_dict(legal[index - 1]) != archived["move"]:
        raise ValueError("the archived fusion-first coordinates are not legal")
    opening = legal[index - 1]
    child = board.clone()
    if not child.apply_move(opening):
        raise ValueError("the verified first move could not be applied")
    expected_full = {"route": "fusion_first", "solved": archived["outcome"]["solved"],
                     "expanded_nodes": first.expanded_nodes + archived["outcome"]["expanded_nodes"]}
    if expected_full != row["routes"]["fusion_first"]:
        raise ValueError("archive disagrees on the full-budget fusion opening")

    probes = []
    current, peak = first, original_peak
    snapshot = first_snapshot
    for nodes in PROBES:
        queue_limit = FIRST_STAGE_NODES + nodes
        if current.reason == "max_nodes_exceeded":
            current = queue.resume(queue_limit)
            peak = stats.peak_cards
            snapshot = _pause_signals(pauses.pop(), stats) if pauses else None
        can_continue = current.reason == "max_nodes_exceeded"
        if can_continue and (snapshot is None or current.generated_nodes + 1 != queue_limit or pauses):
            raise ValueError("resumed queue did not pause at its retained-node budget")
        branch_limit = FALLBACK_NODES - nodes
        branch = None
        if not current.solved:
            trace = output / "traces" / f"seed_{seed:06d}" / f"probe_{nodes}_opening.json"
            branch = _search(seed, child, branch_limit, INITIAL_DEPTH - 1, trace, output, prefix=(opening,))
            if branch["solved"]:
                expected = {key: val for key, val in archived["outcome"].items() if key != "trace"}
                if {key: val for key, val in branch.items() if key != "trace"} != expected:
                    raise ValueError("a reduced-budget win differs from the full-budget opening")
            if current.generated_nodes + branch["generated_nodes"] + 2 > TOTAL_NODES:
                raise ValueError("actual queue and branch admissions exceeded the total budget")
        sample = {"queue_limit": queue_limit, "branch_limit": branch_limit, "queue_result": _result_data(current),
                  "added_expanded_nodes": current.expanded_nodes - first.expanded_nodes, "peak_growth": peak - original_peak,
                  "peak_after_probe": peak, "pause": snapshot, "branch": branch}
        probes.append(sample)
    resumed = queue.resume(TOTAL_NODES) if current.reason == "max_nodes_exceeded" else current
    _check_result(resumed, case["direct"])
    if row["routes"]["continue"] != {"route": "continue", "solved": resumed.solved, "expanded_nodes": resumed.expanded_nodes}:
        raise ValueError("full queue result differs from the archived baseline")
    return {"seed": seed, "first_stage": _result_data(first), "initial_pause": first_snapshot, "opening_index": index,
            "opening_move": archived["move"], "probes": probes, "direct": _result_data(resumed)}


def _decisions(row, measurement, probe):
    baseline = row["decisions"][WINDOW]
    if measurement is None:
        return dict.fromkeys(SIGNALS, baseline)
    sample = measurement["probes"][PROBES.index(probe)]
    queue, branch = sample["queue_result"], sample["branch"]
    if queue["solved"]:
        return dict.fromkeys(SIGNALS, {"route": "continue", "solved": True, "expanded_nodes": queue["expanded_nodes"]})
    switched = {"route": "fusion_first", "solved": branch["solved"],
                "expanded_nodes": queue["expanded_nodes"] + branch["expanded_nodes"]}
    pause = sample["pause"]
    if pause is None:
        return dict.fromkeys(SIGNALS, switched)
    growth = sample["peak_growth"] > 0
    pending = pause["pending_peak"]
    first_peak = measurement["initial_pause"]["first_stage_peak"]
    should_continue = (False, growth, pending is not None and pending > first_peak,
                       pause["signals"]["near_peak_with_home_move"], baseline["route"] == "continue" or growth)
    return {signal: row["routes"]["continue"] if keep else switched
            for signal, keep in zip(SIGNALS, should_continue, strict=True)}


def _summary(rows, measurements, pairs):
    baseline = _result(rows, (row["decisions"][WINDOW] for row in rows))
    base_wins = set(baseline["solved_seeds"])
    scores = []
    for nodes, signal in pairs:
        result = _result(rows, (_decisions(row, measurements.get(row["seed"]), nodes)[signal] for row in rows))
        wins = set(result["solved_seeds"])
        scores.append({"probe_nodes": nodes, "signal": signal, **result,
                       "baseline_only_seeds": sorted(base_wins - wins), "probe_only_seeds": sorted(wins - base_wins),
                       "expanded_nodes_delta": result["expanded_nodes"] - baseline["expanded_nodes"]})
    return {"deals": len(rows), "baseline": baseline, "probes": scores}


def run(verification, output):
    cases, first_openings, inputs = _load_cases(verification, output / "comparison.json")
    rows = [row for row, _ in cases]
    misses = [(row, case) for row, case in cases if not case["first_stage"]["solved"]]
    if len(misses) != 97 or any((row["peak_and_age"] is None) != case["first_stage"]["solved"] for row, case in cases):
        raise ValueError("the archived first-stage misses do not match the 97-deal cohort")
    output.mkdir(parents=True, exist_ok=False)
    measurements = {}
    for row, case in misses:
        seed = row["seed"]
        try:
            measurements[seed] = _measure(row, case, output, first_openings.get(seed))
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError, StopIteration) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(measurements) % 10 == 0 or len(measurements) == len(misses):
            print(f"measured {len(measurements)}/{len(misses)} paused deals", file=sys.stderr, flush=True)
    selection = _summary(rows[:150], measurements, [(nodes, signal) for nodes in PROBES for signal in SIGNALS])
    best = min(selection["probes"], key=lambda row: (-row["solved"], row["expanded_nodes"], row["probe_nodes"],
                                                      SIGNALS.index(row["signal"])))
    selected = (best["probe_nodes"], best["signal"])
    review = _summary(rows[150:], measurements, [selected])
    return {"inputs": inputs, "settings": SETTINGS, "selection": selection, "selected": list(selected), "review": review,
            "review_cohorts": [_summary(rows[start:start + 50], measurements, [selected]) for start in range(150, 350, 50)],
            "cases": [{"seed": row["seed"], "baseline": row["decisions"][WINDOW], "measurement": measurements.get(row["seed"]),
                       "selected_decision": _decisions(row, measurements.get(row["seed"]), selected[0])[selected[1]]}
                      for row in rows]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4651–5000 peak-floor calibration")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening fusion probe comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
