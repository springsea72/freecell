"""Compare observed retry searches against the two archived 10,000-node cohorts."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks.compare_tail_retry_allocations import DEPTH, PRIORITIES, TOTAL_NODES
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from solver import _state_score, solve
from trace_io import moves_from_trace


PROBE_EXPANSIONS = 250
BASELINE, ALTERNATE = PRIORITIES


class RetryObserver:
    def __init__(self, positions):
        self.expansions = []
        self.generated = 0
        self.exact = {key: {} for key in positions}
        self.symmetric = {symmetric_state_key(key): {} for key in positions}
        self.foundation_keys = {key[2] for key in positions}

    def _record(self, key, kind, event):
        if key[2] not in self.foundation_keys:
            return
        if key in self.exact:
            self.exact[key].setdefault(kind, event)
        canonical = symmetric_state_key(key)
        if canonical in self.symmetric:
            self.symmetric[canonical].setdefault(kind, event)

    def on_start(self, key, _max_nodes, _max_depth):
        self._record(key, "generated", {"index": 0, "during_expansion": 0, "depth": 0})

    def on_expand(self, _node, key, depth, _moves):
        self.expansions.append((key, depth))
        self._record(key, "expanded", {"index": len(self.expansions), "depth": depth})

    def on_child(self, _parent, _move, key, depth, duplicate, applied):
        if not applied:
            return
        if duplicate:
            if self.exact and key in self.exact:
                self.exact[key].setdefault("duplicate_probe", {"during_expansion": len(self.expansions), "depth": depth})
            return
        self.generated += 1
        self._record(key, "generated", {"index": self.generated, "during_expansion": len(self.expansions), "depth": depth})


def _load_cases(calibration_verification, holdout_verification, target):
    sources, batches = {}, []
    for name, verification, count, start, stop in (
        ("calibration", calibration_verification, 32, 4051, 4150),
        ("holdout", holdout_verification, 16, 4151, 4200),
    ):
        source, report, sources[name] = _verified_report(verification, target)
        cases = [row for row in report["cases"] if row["trials"]]
        seeds = [row["seed"] for row in cases]
        if (len(seeds) != count or seeds != sorted(set(seeds)) or not all(start <= seed <= stop for seed in seeds)
                or report["settings"]["retry_nodes"] != TOTAL_NODES):
            raise ValueError("the verified retry cohorts differ from the archived design")
        if name == "holdout" and report["summary"]["tail_missed_seeds"] != seeds:
            raise ValueError("the holdout rows do not match the missed deals")
        batches.append((name, source, cases))
    return batches, sources


def _winning_positions(source, target, board, seed, trials, winner):
    if winner is None:
        return None, []
    expected = trials[winner][str(TOTAL_NODES)]
    ref = expected["trace"]
    path, data = read_file_reference(source, ref)
    trace = json.loads(data)
    if (trace["seed"] != seed or trace["max_nodes"] != TOTAL_NODES or trace["max_depth"] != DEPTH
            or trace["collapse_symmetries"] is not True or trace.get("search_priority", "default") != winner
            or trace.get("search_start_step", 0) != 0 or trace["moves"] != expected["moves"]):
        raise ValueError("archived winning trace differs from the expected retry")
    board = board.clone()
    positions = [board.state_key()]
    for move in moves_from_trace(trace):
        if not board.apply_move(move):
            raise ValueError("archived winning move is illegal")
        positions.append(board.state_key())
    if not board.is_won():
        raise ValueError("archived winning path does not solve the deal")
    return {**ref, "path": manifest_file_reference(path, target)}, positions


def _position_features(position):
    if position is None:
        return None
    key, depth = position
    remaining, blockers, buried, free_used, minus_empty, *_ = _state_score(key, depth)
    return {"depth": depth, "foundation_cards": 52 - remaining, "next_home_blockers": blockers,
            "buried_low_card_penalty": buried, "occupied_free_cells": free_used, "empty_columns": -minus_empty}


def _first_difference(left, right, *, symmetric=False):
    for index, (a, b) in enumerate(zip(left, right)):
        if a[0] == b[0] or symmetric and symmetric_state_key(a[0]) == symmetric_state_key(b[0]):
            continue
        return {"expansion": index + 1, "default": _position_features(a), "buried-first": _position_features(b)}
    if len(left) == len(right):
        return None
    index = min(len(left), len(right))
    return {"expansion": index + 1, "default": _position_features(left[index] if index < len(left) else None),
            "buried-first": _position_features(right[index] if index < len(right) else None)}


def _progress(expansions):
    cards = [sum(map(len, key[2])) for key, _depth in expansions[:PROBE_EXPANSIONS]]
    peak = max(cards, default=0)
    return {"observed_expansions": len(cards), "peak_foundation_cards": peak,
            "first_peak_expansion": cards.index(peak) + 1 if cards else None}


def _choose(left, right, *, use_peak_time):
    def value(progress):
        peak = progress["peak_foundation_cards"]
        return (peak, -(progress["first_peak_expansion"] or 0)) if use_peak_time else (peak,)

    a, b = value(left), value(right)
    return BASELINE if a > b else ALTERNATE if b > a else None


def _path_evidence(positions, observers, winner, trace):
    details = {}
    for priority, observer in observers.items():
        steps = [{"step": step, "foundation_cards": sum(map(len, key[2])), "exact": observer.exact[key],
                  "symmetric": observer.symmetric[symmetric_state_key(key)]} for step, key in enumerate(positions)]
        reach = {}
        for identity in ("exact", "symmetric"):
            for event in ("generated", "expanded"):
                found = [row["step"] for row in steps if event in row[identity]]
                missing = next((row["step"] for row in steps if event not in row[identity]), None)
                reach[f"{identity}_{event}"] = {"deepest_step": max(found, default=None), "first_missing_step": missing}
        details[priority] = {"steps": steps, "reach": reach}
    length = len(positions) - 1
    exact = details[winner]["reach"]
    if exact["exact_generated"]["first_missing_step"] is not None or exact["exact_expanded"]["first_missing_step"] != length:
        raise ValueError("winning search observer did not capture the complete winning path")
    return {"winning_priority": winner, "trace": trace, "path_length": length, "observations": details}


def _measure(source, case, target):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    wins = [p for p in PRIORITIES if case["trials"][p][str(TOTAL_NODES)]["solved"]]
    winner = wins[0] if len(wins) == 1 else None
    trace, positions = _winning_positions(source, target, board, seed, case["trials"], winner)
    observers, outcomes = {}, {}
    for priority in PRIORITIES:
        observer = RetryObserver(positions)
        result = solve(board, TOTAL_NODES, DEPTH, observer=observer, collapse_symmetries=True, search_priority=priority)
        _check_result(result, case["trials"][priority][str(TOTAL_NODES)])
        if observer.generated != result.generated_nodes or len(observer.expansions) != result.expanded_nodes:
            raise ValueError("observer counts differ from the verified retry")
        observers[priority] = observer
        outcomes[priority] = {"solved": result.solved, "expanded_nodes": result.expanded_nodes,
                              "generated_nodes": result.generated_nodes, "probe": _progress(observer.expansions)}
    left, right = (observers[p].expansions for p in PRIORITIES)
    a, b = (outcomes[p]["probe"] for p in PRIORITIES)
    return {"seed": seed, "wins": wins, "orders": outcomes,
            "first_different_expansion": _first_difference(left, right),
            "first_different_symmetric_expansion": _first_difference(left, right, symmetric=True),
            "probe_choices": {"highest_peak": _choose(a, b, use_peak_time=False),
                              "highest_peak_then_earliest": _choose(a, b, use_peak_time=True)},
            "exclusive_win": _path_evidence(positions, observers, winner, trace) if winner is not None else None}


def _summarize(rows):
    wins = {p: [row["seed"] for row in rows if p in row["wins"]] for p in PRIORITIES}
    exclusive = {p: [row["seed"] for row in rows if row["wins"] == [p]] for p in PRIORITIES}
    first = [row["first_different_expansion"]["expansion"] for row in rows if row["first_different_expansion"]]
    signals = {}
    for name in ("highest_peak", "highest_peak_then_earliest"):
        decisions = [(row, row["probe_choices"][name]) for row in rows]
        signals[name] = {"decisive_deals": sum(priority is not None for _, priority in decisions),
                         "decisive_exclusive_hits": [row["seed"] for row, priority in decisions if priority and row["wins"] == [priority]],
                         "decisive_exclusive_misses": [row["seed"] for row, priority in decisions
                                                      if priority and len(row["wins"]) == 1 and priority not in row["wins"]],
                         "solved_with_default_on_ties": [row["seed"] for row, priority in decisions if (priority or BASELINE) in row["wins"]]}
    return {"deals": len(rows), "wins_by_order": wins, "exclusive_wins": exclusive,
            "both_won": [row["seed"] for row in rows if len(row["wins"]) == 2],
            "neither_won": [row["seed"] for row in rows if not row["wins"]],
            "different_expansion": {"min": min(first), "median": median(first), "max": max(first)} if first else None,
            "probe_signals": signals}


def run(calibration_verification, holdout_verification, output):
    target = output / "analysis.json"
    batches, sources = _load_cases(calibration_verification, holdout_verification, target)
    output.mkdir(parents=True, exist_ok=False)
    recorded = []
    for name, source, cases in batches:
        rows = []
        for case in cases:
            try:
                rows.append(_measure(source, case, target))
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
            if len(rows) % 8 == 0:
                print(f"{name}: verified {len(rows)}/{len(cases)} retry contrasts", file=sys.stderr, flush=True)
        recorded.append({"name": name, "cases": rows, "summary": _summarize(rows)})
    return {"sources": sources, "settings": {"retry_nodes": TOTAL_NODES, "max_depth": DEPTH,
            "collapse_symmetries": True, "probe_expansions_per_order": PROBE_EXPANSIONS,
            "probe_tie_order": BASELINE}, "batches": recorded,
            "summary": _summarize([row for batch in recorded for row in batch["cases"]])}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--holdout-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_json(args.output_dir / "analysis.json", run(args.calibration_verification, args.holdout_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"retry order divergence analysis failed: {exc}", file=sys.stderr)
        return 1
    print(args.output_dir / "analysis.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
