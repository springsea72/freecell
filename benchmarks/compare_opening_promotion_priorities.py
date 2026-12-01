"""Compare frozen scores and solver priorities for the two first-probe promotions."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_probe_holdout_successors import _compare_outcome
from benchmarks.analyze_opening_shorter_probe_successors import (
    CALIBRATION_CONTROL, CONTROL as HOLDOUT_CONTROL, RESERVED, SCHEDULES, SETTINGS as SCAN_SETTINGS, SELECTED_CAPS,
    _inputs as _scan_inputs, _rebase_inputs, _summary as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.time_initial_branch_search import _result_fields
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, PROBE_DEPTH
from solver import solve


CONTROL, PRIORITY, HYBRID = METHODS = ("frozen", "queue_priority", "frozen_then_priority")
CAP = SELECTED_CAPS[HOLDOUT_CONTROL]
SETTINGS = {"opening": {name: field for name, field in SCAN_SETTINGS["holdout"].items()
                        if name not in ("methods", "scores", "probe_schedules")},
            "methods": list(METHODS), "probe_nodes": list(SCHEDULES[HOLDOUT_CONTROL]),
            "final_cap": CAP, "first_probe_tie_break": "original_shortlist_order", "second_probe_score": "frozen",
            "priority_order": "ascending_solver_priority_tuple"}


def _inputs(verification, target):
    source, scan, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    holdout_proof, _ = read_file_reference(source, scan["inputs"]["holdout"]["verification"])
    window, scan_cases, expected = _scan_inputs(holdout_proof, target)
    rows = scan["cases"]
    if (_rebase_inputs(source, scan["inputs"], target) != expected or scan["settings"] != SCAN_SETTINGS
            or scan["deals"] != [row["seed"] for row in rows] or scan["deals"] != [row["seed"] for _, row, _, _ in scan_cases]
            or scan["summary"] != _scan_summary(rows) or proof["trigger_seeds"] != scan["deals"] or len(rows) != 10
            or scan["reserved_validation_deals"] != RESERVED or proof["reserved_validation_deals_used"] is not False
            or proof["byte_identical_reproduction"] is not True):
        raise ValueError("the full scan does not match the verified branch sample")

    earlier_path, earlier, earlier_refs = _linked_archive(source, scan["inputs"]["calibration"], target, summary_key=SUMMARY_KEY)
    late_cases = [(archive_source, case) for _, primary, archive_source, case in scan_cases if "route" not in primary]
    cases = [(earlier_path, row) for row in earlier["cases"]] + late_cases
    seeds = [row["seed"] for _, row in cases]
    if len(seeds) != 60 or sorted(set(seeds)) != seeds or set(seeds).intersection(RESERVED):
        raise ValueError("the cohort must have 60 distinct historical triggers")
    return window, cases, {"full_scan": refs, "calibration": earlier_refs, "holdout": expected["holdout"],
                           "window_verification": expected["window_verification"], "frozen_manifest": expected["frozen_manifest"]}


def _promotion_scores(method, frozen, priorities):
    if method == CONTROL:
        return frozen
    ordered = sorted(range(len(priorities)), key=priorities.__getitem__)
    if method == HYBRID and ordered:
        best = max(range(len(frozen)), key=frozen.__getitem__)
        ordered.remove(best)
        ordered.insert(0, best)
    scores = [0] * len(ordered)
    for rank, position in enumerate(ordered):
        scores[position] = -rank
    return scores


def _first_probe_fields(attempt):
    return {**attempt, "pending": {key: field for key, field in attempt["pending"].items() if key != "value"}}


def _measure(source, row, value, scorer, torch, output):
    seed = row["seed"]
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    shortlist = [identity for identity, _, _ in choices]
    calibrated = "shortlist" in row
    expected = row["methods"][CALIBRATION_CONTROL if calibrated else HOLDOUT_CONTROL]
    archived_coverage = (expected["finalist_coverage"] if calibrated else {
        str(entry["index"]): entry["outcome"] for entry in row["coverage"]["by_budget"][str(CAP)]})
    if len(choices) != 8 or (calibrated and shortlist != row["shortlist"]):
        raise ValueError("the live eight-candidate shortlist differs from the archive")
    by_index = {item["index"]: (position, move, child) for position, (item, move, child) in enumerate(choices)}
    tested = {i: solve(child, CAP, PROBE_DEPTH, collapse_symmetries=True) for i, (_, _, child) in by_index.items()}
    for index, recorded in archived_coverage.items():
        _check_branch(recorded, _result_fields(tested[int(index)]))
    winning = [i for i, result in tested.items() if result.solved]

    methods = {}
    first_probes = None
    signals = None
    for method in METHODS:
        first_signals = []

        def score(stage, nodes):
            frozen = score_pending_openings(nodes, value, torch)
            if stage != FIRST_PROBE_NODES:
                return frozen
            priorities = [node.priority for node in nodes]
            first_signals.append((frozen, priorities))
            return _promotion_scores(method, frozen, priorities)

        trial, result, chosen = _search_two_stage(choices, value, torch, score_nodes=score)
        if (trial["phase"] != "continuation" or trial["selected_limit"] != CAP or trial["total_node_limit"] != FALLBACK_NODES
                or len(trial["second_attempts"]) != ADVANCE or len(first_signals) != 1):
            raise ValueError("the promotion method did not use the verified fixed allocation")
        first = trial.pop("first_attempts")
        frozen, priorities = first_signals[0]
        observed = [{"index": entry["index"], "frozen_score": score, "priority": priority}
                    for entry, score, priority in zip(first, frozen, priorities, strict=True)]
        probe_fields = list(map(_first_probe_fields, first))
        if first_probes is None:
            first_probes, signals = probe_fields, observed
        if (probe_fields != first_probes or observed != signals or [entry["index"] for entry in first] != list(by_index)
                or (method == CONTROL and (first != expected["first_attempts"]
                                           or any(expected[key] != field for key, field in trial.items())))):
            raise ValueError("the promotion method changed the fixed probes or the frozen baseline")

        scores = {entry["index"]: entry["pending"]["value"] for entry in first}
        ordered = sorted(scores, key=lambda index: (-scores[index], by_index[index][0]))
        promoted = [entry["index"] for entry in trial["second_attempts"]]
        if promoted != ordered[:ADVANCE] or result != tested[trial["selected_index"]]:
            raise ValueError("the live promotions or selected bounded search did not match")
        location = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
        outcome = _result(result, location, output, seed, CAP, PROBE_DEPTH, prefix=(choices[chosen][1],))
        if method == CONTROL:
            _compare_outcome(source, expected["outcome"], output, outcome)
        methods[method] = {**trial, "first_probe_order": ordered, "promoted_wins": [i for i in promoted if i in winning],
                           "outcome": outcome}
    return {"seed": seed, "shortlist": shortlist, "first_probes": first_probes, "first_signals": signals,
            "shortlist_winning_indices": winning, "fixed_cap_searches": {i: _result_fields(result) for i, result in tested.items()},
            "methods": methods}


def _summary(rows):
    baseline = {row["seed"] for row in rows if row["methods"][CONTROL]["solved"]}
    covered = {row["seed"] for row in rows if row["methods"][CONTROL]["promoted_wins"]}
    methods = {}
    for method in METHODS:
        outcomes = [(row["seed"], row["methods"][method]) for row in rows]
        wins = {seed for seed, trial in outcomes if trial["solved"]}
        promoted = {seed for seed, trial in outcomes if trial["promoted_wins"]}
        methods[method] = {"winning_seeds": sorted(wins), "added_wins": sorted(wins - baseline), "lost_wins": sorted(baseline - wins),
                           "top_two_covered_seeds": sorted(promoted), "added_coverage": sorted(promoted - covered),
                           "lost_coverage": sorted(covered - promoted),
                           "branch_expanded_nodes": sum(trial["branch_expanded_nodes"] for _, trial in outcomes)}
    return {"deals": len(rows), "shortlist_covered_seeds": [row["seed"] for row in rows if row["shortlist_winning_indices"]], "methods": methods}


def run(verification, output):
    window, cases, refs = _inputs(verification, output / "comparison.json")
    value, scorer, torch = load_fusion_routing(window)._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in cases:
        try:
            rows.append(_measure(source, row, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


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
        print(f"opening promotion comparison failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
