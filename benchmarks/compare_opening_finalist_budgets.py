"""Continue the same two opening finalists to 50, 100, or 150 nodes before choosing."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_queue_mean import (
    RESERVED, SECOND_STAGE_SETTINGS, _inputs as _queue_inputs, _summary as _queue_summary,
)
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES
from solver import solve


PROBES = (SECOND_PROBE_NODES, 100, 150)
SETTINGS = {
    **{name: value for name, value in SECOND_STAGE_SETTINGS.items() if name not in ("sample_order", "unique_by")},
    "methods": [str(limit) for limit in PROBES],
    "scores": {"first": "frozen_single", "second": "frozen_single"},
    "two_stage": {**{name: value for name, value in SECOND_STAGE_SETTINGS["two_stage"].items() if name != "second_limit"},
                  "second_limits": list(PROBES)},
}
OUTCOMES = ("solved", "ranked_out_at_final_cap", "lost_to_smaller_final_cap", "no_1080_win_among_finalists")


def _inputs(verification, target):
    path, archive, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    holdout, _ = read_file_reference(path, archive["inputs"]["holdout"]["verification"])
    routing, cases, expected = _queue_inputs(holdout, target)
    rows = archive["cases"]
    if (archive["settings"] != SECOND_STAGE_SETTINGS or archive["reserved_validation_deals"] != RESERVED
            or archive["summary"] != _queue_summary(rows) or len(rows) != proof["deals"] or len(rows) != 35
            or archive["deals"] != [r["seed"] for r in rows] or archive["deals"] != [r["seed"] for _, r in cases]
            or proof["fixed_first_probe_rankings_verified"] != len(rows) * len(SECOND_STAGE_SETTINGS["methods"])
            or proof["reserved_validation_deals_used"] is not False or set(archive["deals"]).intersection(RESERVED)):
        raise ValueError("the previous second-stage comparison does not match the verified branch cohort")
    if archive["inputs"].keys() != expected.keys():
        raise ValueError("the previous second-stage comparison has different inputs")
    for name, ref in archive["inputs"].items():
        actual = (_reference(*read_file_reference(path, ref), target) if "path" in ref else
                  {key: _reference(*read_file_reference(path, item), target) for key, item in ref.items()})
        if actual != expected[name]:
            raise ValueError(f"the second-stage comparison used another archive: {name}")
    return path, rows, routing, {"second_stage": refs, **expected}


def _classify(solved, winners, reference_winners):
    if solved:
        return "solved"
    if winners:
        return "ranked_out_at_final_cap"
    return "lost_to_smaller_final_cap" if reference_winners else "no_1080_win_among_finalists"


def _measure(source, row, value, scorer, torch, output):
    seed = row["seed"]
    target = output / "comparison.json"
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    if [item for item, _, _ in choices] != row["shortlist"]:
        raise ValueError("the opening shortlist changed")
    archived = row["methods"]["single"]
    advanced = [attempt["index"] for attempt in archived["second_attempts"]]
    expected_winners = archived["advanced_winning_indices"]
    lookup = {item["index"]: (move, board) for item, move, board in choices}
    methods = {}
    for probe in PROBES:
        trial, result, _ = _search_two_stage(choices, value, torch, second_probe_nodes=probe)
        if trial["first_attempts"] != archived["first_attempts"]:
            raise ValueError("the first-stage probes changed")
        attempted = [entry["index"] for entry in trial["second_attempts"]]
        if attempted != advanced[:len(attempted)] or (attempted != advanced and trial["phase"] != "second_probe_win"):
            raise ValueError("the promoted queues or their order changed")
        if probe == SECOND_PROBE_NODES and any(archived[key] != value for key, value in trial.items()):
            raise ValueError("the 50-node baseline differs from the archive")

        spent_at_selection = FIRST_PROBE_NODES * len(choices) + (probe - FIRST_PROBE_NODES) * len(advanced)
        final_cap = probe + FALLBACK_NODES - spent_at_selection
        if trial["phase"] == "continuation" and (trial["selected_limit"], trial["total_node_limit"]) != (final_cap, FALLBACK_NODES):
            raise ValueError("the continuation did not use the remaining fixed budget")
        if trial["total_node_limit"] > FALLBACK_NODES or trial["phase"] not in ("continuation", "second_probe_win", "exhausted"):
            raise ValueError("unexpected finalist search phase or node allocation")

        finalists = {i: _result_fields(solve(lookup[i][1], final_cap, PROBE_DEPTH, collapse_symmetries=True)) for i in advanced}
        winners = sorted(i for i, outcome in finalists.items() if outcome["solved"])
        if not set(winners) <= set(expected_winners) or (probe == SECOND_PROBE_NODES and winners != expected_winners):
            raise ValueError("the finalist coverage is inconsistent with the archived 1,080-node results")
        chosen = trial["selected_index"]
        outcome = None
        if chosen is not None:
            limit = trial["selected_limit"]
            if limit == final_cap:
                _check_result(result, finalists[chosen])
            elif result != solve(lookup[chosen][1], limit, PROBE_DEPTH, collapse_symmetries=True):
                raise ValueError("an early result did not reproduce at its own limit")
            if probe == SECOND_PROBE_NODES:
                outcome = archived["outcome"]
                _check_result(result, outcome)
                if outcome["solved"]:
                    outcome = {**outcome, "trace": _reference(*read_file_reference(source, outcome["trace"]), target)}
            else:
                path = output / "traces" / f"seed_{seed:06}" / f"probe_{probe}.json"
                outcome = _result(result, path, output, seed, limit, PROBE_DEPTH, prefix=(lookup[chosen][0],))
        methods[str(probe)] = {**trial, "outcome": outcome, "final_cap_if_both_probed": final_cap,
                               "finalist_coverage": finalists, "winning_finalists_at_cap": winners,
                               "diagnosis": _classify(trial["solved"], winners, expected_winners)}
    return {"seed": seed, "shortlist": row["shortlist"], "promoted_indices": advanced,
            "winning_finalists_at_1080": expected_winners, "methods": methods}


def _summary(rows):
    baseline = {row["seed"] for row in rows if row["methods"][str(SECOND_PROBE_NODES)]["solved"]}
    results = {}
    for probe in map(str, PROBES):
        trials = [(row["seed"], row["methods"][probe]) for row in rows]
        won = {seed for seed, trial in trials if trial["solved"]}
        results[probe] = {
            "winning_seeds": sorted(won), "added_wins": sorted(won - baseline), "lost_wins": sorted(baseline - won),
            "final_caps": sorted({trial["final_cap_if_both_probed"] for _, trial in trials}),
            "coverage_seeds": [seed for seed, trial in trials if trial["winning_finalists_at_cap"]],
            "branch_expanded_nodes": sum(trial["branch_expanded_nodes"] for _, trial in trials),
            "by_diagnosis": {reason: [seed for seed, trial in trials if trial["diagnosis"] == reason] for reason in OUTCOMES},
        }
    return {"deals": len(rows), "methods": results}


def run(verification, output):
    target = output / "comparison.json"
    source, cases, routing, refs = _inputs(verification, target)
    value, scorer, torch = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in cases:
        try:
            rows.append(_measure(source, row, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
    return {"inputs": refs, "settings": SETTINGS, "cases": rows, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the second-stage queue-mean study")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening finalist budget comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
