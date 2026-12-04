"""Compare fixed search policies on 50 new deals without fitting or selection."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import measure_locked_root_first_search_priorities as prior
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import PROBE_DEPTH
from solver import solve_with_continuation


paired, holdout = prior.paired, prior.openings.misses.holdout
study = holdout.study
DEALS = list(range(12601, 12651))
INCUMBENT, BURIED = holdout.INCUMBENT, "buried_first_root"
FROZEN_METHODS = (study.FUSED, study.VALUE)
METHODS = (INCUMBENT, BURIED, *FROZEN_METHODS)
SMALL, LARGE, TOTAL = prior.SMALL, prior.LARGE, prior.TOTAL
SETTINGS = {
    "methods": list(METHODS), "first_stage_nodes": FIRST_STAGE_NODES, "whole_deal_nodes": TOTAL,
    "full_budget_opening_nodes": LARGE, "model_finalist_control_nodes": SMALL, "shortlist_width": paired.OPENING_CANDIDATE_LIMIT,
    "opening_replacement_scope": "incumbent_model_route_only", "scope": "fresh_observation_only", "collapse_symmetries": True,
}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="byte_identical_reproduction")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_all_opening_misses"]["verification"])
    all_path, inventory, all_refs = _archive(previous, source, summary_key="byte_identical_reproduction")
    misses_proof, _ = read_file_reference(all_path, inventory["inputs"]["verified_shortlist_misses"]["verification"])
    previous_rows, runtime, excluded, refs = prior.openings._inputs(misses_proof, all_path)
    rows = report["cases"]
    seeds = [row["seed"] for row in rows]
    if (report["settings"] != prior.SETTINGS or report["inputs"]["verified_all_opening_misses"] != all_refs
            or inventory["inputs"] != refs or inventory["settings"] != prior.openings.SETTINGS
            or [row["seed"] for row in previous_rows] != seeds or [row["seed"] for row in inventory["cases"]] != seeds
            or report["excluded_observation_deals"] != excluded or inventory["excluded_observation_deals"] != excluded
            or report["summary"] != prior._summary(rows) or report["summary"]["openings"] != 585
            or receipt["root_outcomes_reproduced"] != 34 or receipt["new_opening_results_reproduced"] != 1755
            or receipt["observation_deals_used_for_fitting"] is not False or set(DEALS).intersection(excluded + paired.DEALS)
            or DEALS[0] != max(excluded) + 1):
        raise ValueError("expected the isolated earlier diagnostic archive and a fresh consecutive block")
    route_window = runtime[0].input_paths[1]
    manifest, data = read_file_reference(route_window, json.loads(route_window.read_bytes())["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, data, set(DEALS))
    return runtime, excluded, {"verified_priority_diagnosis": reference, "frozen_manifest": _reference(manifest, data, target)}


def _buried(seed, output, *, audit):
    board = FreeCellGame(seed=seed)
    measured = prior._measure(board, INITIAL_DEPTH, (TOTAL,), prior.BURIED, seed, "root", output, audit=audit)
    outcome = measured["budgets"][str(TOTAL)]
    if audit:
        first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH,
                                               collapse_symmetries=True, search_priority=prior.BURIED)
        terminal = queue.resume(TOTAL, on_pause=None) if queue is not None else first
        if paired.collection._head(terminal) != outcome:
            raise ValueError("the buried-first root changed under staged and fixed-budget searches")
    return {"route": BURIED, "allocated": TOTAL, "expanded": outcome["expanded_nodes"], "outcome": outcome,
            "minimum_trace": measured["minimum_trace"], "minimum_nodes": measured["minimum_nodes"]}


def _model_choices(seed, incumbent, runtime, output, *, audit):
    choices, entries, _ = study._unprobed_features(seed, runtime)
    if len(choices) != paired.OPENING_CANDIDATE_LIMIT or len({entry["symmetry_class"] for entry in entries}) != len(choices):
        raise ValueError("the model route's standard shortlist did not contain eight distinct classes")
    results = {choice.index: prior._measure(choice.board, PROBE_DEPTH, (SMALL, LARGE), prior.DEFAULT, seed,
                                            f"opening_{choice.index}", output, audit=audit, prefix=(choice.move,))
               for choice in choices}
    current = incumbent["selected"]
    if current is not None:
        cap = incumbent["terminal_cap"]
        existing = incumbent["outcome"]
        measured = results[current]
        minimum = measured["minimum_nodes"]
        if not 0 < cap <= LARGE or existing["solved"] != (minimum is not None and minimum <= cap):
            raise ValueError("the incumbent-selected queue does not match the standalone winning boundary")
        comparable_cap = cap if cap in (SMALL, LARGE) else LARGE if existing["solved"] else None
        if comparable_cap is not None and measured["budgets"][str(comparable_cap)] != {key: value for key, value in existing.items() if key != "trace"}:
            raise ValueError("the incumbent result changed at the comparable standalone cap")
        if existing["solved"]:
            target = output / "comparison.json"
            first, last = (json.loads(read_file_reference(target, ref)[1]) for ref in (existing["trace"], measured["minimum_trace"]))
            last["max_nodes"] = first["max_nodes"]
            if first != last:
                raise ValueError("the incumbent-selected opening and standalone minimum traces differ")
    by_index = {entry["index"]: entry for entry in entries}
    if not set(incumbent["finalists"]) <= by_index.keys():
        raise ValueError("the incumbent finalists are outside the standard model shortlist")
    _, (_, torch, _), _ = runtime
    arms = {}
    for method in FROZEN_METHODS:
        selected = study._pick(seed, method, by_index, {}, None, torch)
        measured = results[selected]
        final = measured["budgets"][str(LARGE)]
        arms[method] = {"route": "single_opening", "selected": selected, "opening_budget": LARGE, "allocated": FIRST_STAGE_NODES + LARGE,
                        "expanded": incumbent["first_stage"]["outcome"]["expanded_nodes"] + final["expanded_nodes"], "outcome": final,
                        "minimum_trace": measured["minimum_trace"], "minimum_nodes": measured["minimum_nodes"]}
    entries = [{**entry, **results[entry["index"]]} for entry in entries]
    covered = {str(cap): [entry["index"] for entry in entries if entry["budgets"][str(cap)]["solved"]] for cap in (SMALL, LARGE)}
    return arms, {"shortlist": entries, "winning_openings": covered}


def _case(seed, runtime, output, *, audit):
    incumbent = holdout._trial(seed, holdout.INCUMBENT, runtime, None, output, audit=audit)
    buried = _buried(seed, output, audit=audit)
    if incumbent["initial_route"] == paired.MODEL:
        experiments, coverage = _model_choices(seed, incumbent, runtime, output, audit=audit)
    else:
        experiments, coverage = dict.fromkeys(FROZEN_METHODS, incumbent), None
    methods = {INCUMBENT: incumbent, BURIED: buried, **experiments}
    if any(not 0 <= trial["expanded"] <= trial["allocated"] <= TOTAL for trial in methods.values()):
        raise ValueError("a policy's real expansions or allocation exceeded the whole-deal budget")
    return {"seed": seed, "methods": methods, "model_coverage": coverage}


def _summary(rows):
    policies = {}
    baseline = {row["seed"] for row in rows if row["methods"][INCUMBENT]["outcome"]["solved"]}
    for name in METHODS:
        trials = [(row["seed"], row["methods"][name]) for row in rows]
        wins = {seed for seed, trial in trials if trial["outcome"]["solved"]}
        policies[name] = {"wins": sorted(wins), "added": sorted(wins - baseline), "lost": sorted(baseline - wins),
                          "expanded": sum(trial["expanded"] for _, trial in trials), "routes": dict(Counter(trial["route"] for _, trial in trials))}
    model = [row for row in rows if row["model_coverage"] is not None]
    small = [row["seed"] for row in model if row["model_coverage"]["winning_openings"][str(SMALL)]]
    large = [row["seed"] for row in model if row["model_coverage"]["winning_openings"][str(LARGE)]]
    opportunities = set(large).difference(baseline)
    missed = {name: [row["seed"] for row in model if row["seed"] in large and not row["methods"][name]["outcome"]["solved"]]
              for name in FROZEN_METHODS}
    return {"policies": policies, "model_deals": [row["seed"] for row in model], "model_with_any_opening_910": small,
            "model_with_any_opening_1250": large, "model_only_with_extra_budget": sorted(set(large).difference(small)),
            "incumbent_model_misses_with_winning_opening_1250": sorted(opportunities), "frozen_missed_winning_opening": missed}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    runtime, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    cases = []
    for seed in DEALS:
        try:
            cases.append(_case(seed, runtime, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        if len(cases) % 10 == 0:
            print(f"checked four fixed policies on {len(cases)}/{len(DEALS)} new deals", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "deals": DEALS, "excluded_observation_deals": sorted(set(excluded) | set(DEALS)),
            "summary": _summary(cases), "cases": cases}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical full-budget observation reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_priority_diagnosis"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (primary.parent, duplicate.parent):
            if traces != {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")}:
                raise ValueError("the reproduced winning trace inventories differ")
        for name in (Path(primary.name), *sorted(traces)):
            first = primary.parent / name
            second = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(first, second) or first.read_bytes() != second.read_bytes() or first.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independently capped result or trace differs for {name}")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "deals_reproduced": len(report["cases"]), "paired_policy_outcomes_reproduced": len(report["cases"]) * len(METHODS),
            "model_routes_reproduced": len(report["summary"]["model_deals"]), "candidate_cap_outcomes_reproduced": sum(
                len(candidate["budgets"]) for row in report["cases"] if row["model_coverage"] is not None for candidate in row["model_coverage"]["shortlist"]),
            "winning_traces_reproduced": len(traces), "observation_deals_used_for_fitting": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = primary, _run(args.verification.resolve(), output)
        else:
            duplicate = args.compare_to.resolve()
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, duplicate)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, duplicate, target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"full-budget opening transfer failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
