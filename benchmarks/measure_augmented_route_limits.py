"""Measure the minimum retained-node allocation for the verified exclusive route wins."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_augmented_queue_routes as fit
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_routed_initial_budget_splits import _describe_probes
from benchmarks.measure_winning_node_limits import _first_winning_limit
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


collection, prior, peak = fit.collection, fit.prior, fit.peak
FIRST, TOTAL, CAP, PROBE = collection.FIRST, collection.TOTAL, collection.CAP, 120
SETTINGS = {"route_labels": collection.SETTINGS, "minimum": "scan_retained_queue_one_node_at_a_time",
            "model_checks": "replay_current_staged_probes_at_full_and_adjacent_budgets",
            "shared_budget": FALLBACK_NODES, "observations_used_for_limits": False}


def _inputs(proof, target):
    source, study, fit_ref = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    label_path, labels, label_ref = _linked_archive(source, study["inputs"]["additional_labels"], target,
                                                   summary_key="training_reservation_disjointness_verified")
    queue_path, queue, _ = _linked_archive(source, study["inputs"]["previous_route_readouts"], target,
                                           summary_key="lock_reproduced_before_observation")
    peak_path, paired, peak_ref = _linked_archive(queue_path, queue["inputs"]["verified_routes"], target,
                                                 summary_key="lock_reproduced_before_observation")
    route_proof, _ = read_file_reference(peak_path, paired["inputs"]["new_routes"]["verification"])
    older, data, _ = peak._inputs(route_proof, target)
    groups = {**paired["held_out"]["cases"], fit.ADDED: [row for row in labels["cases"] if "root" in row]}
    reserved = study["reserved_validation_deals"]
    observed = {row["seed"] for group in older["observed"].values() for row in group["cases"]}
    actual = {str(row["seed"]) for group in groups.values() for row in group}
    recorded = study["out_of_fold"]["cases"][fit.AFTER]
    receipt = json.loads(proof.read_bytes())
    if (study["settings"] != fit.SETTINGS or labels["settings"] != collection.SETTINGS or paired["settings"] != peak.SETTINGS
            or receipt["matched_scope_predictions_reproduced"] != 700 or receipt["reserved_deals_used"] is not False
            or study["training_inventory"] != {name: fit._inventory(rows) for name, rows in groups.items()}
            or reserved != labels["reserved_validation_deals"] or reserved != data[6]
            or len(actual) != 350 or sum(map(len, groups.values())) != len(actual) or actual != recorded.keys()
            or set(map(int, actual)) & (observed | set(reserved)) or observed & set(reserved)):
        raise ValueError("expected the verified, disjoint 350 training pauses and original reservation")
    cases = []
    for name, rows in groups.items():
        for row in rows:
            route, won = peak._decision(row, peak.BASELINE)
            prediction = recorded[str(row["seed"])]
            truth = prior._truth(row)
            if prediction["truth"] != truth or prediction["decisions"][prior.INCUMBENT] != {"route": route, "solved": won}:
                raise ValueError(f"paired route disagrees with the fitted inventory for {row['seed']}")
            if truth is not None:
                cases.append((name, row, truth, won))
    if sum(route == peak.CONTINUE for _, _, route, _ in cases) != 49 or len(cases) != 53:
        raise ValueError("expected 49 original-queue and four model-only wins")
    runtimes = {**data[5], fit.ADDED: data[5][peak.NEW]}
    sources = {peak.OLD: peak_path, peak.NEW: peak_path, fit.ADDED: label_path}
    return sorted(cases, key=lambda entry: entry[1]["seed"]), runtimes, sources, reserved, {
        "verified_fit": fit_ref, "additional_labels": label_ref, "historical_route_labels": peak_ref,
    }


def _model_trial(runtime, choices, budget):
    _, models, readout = runtime
    value, torch, _ = models
    search = ranks._search(models, readout, {}, second_probe_nodes=PROBE)
    return search((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                  fallback_nodes=budget)


def _model_case(seed, control, runtime):
    choices = peak.promotion._choices(seed, runtime)
    full = _model_trial(runtime, choices, FALLBACK_NODES)
    probes = _describe_probes(choices, full)
    finalists = [row["opening_index"] for row in probes["second_attempts"]]
    if ((full.phase, full.limit, full.spent) != ("continuation", CAP, FALLBACK_NODES)
            or finalists != control["finalists"] or probes["selected_index"] != control["selected"]):
        raise ValueError(f"the full staged model route changed on {seed}")
    choice = choices[full.chosen]
    overhead = len(full.first) * FIRST_PROBE_NODES + len(full.second) * (PROBE - FIRST_PROBE_NODES) - PROBE
    if overhead != full.spent - full.limit:
        raise ValueError(f"the staged probe allocation does not match the residual budget on {seed}")
    return choices, choice, full, overhead


def _case(case, runtime, source, output, *, audit):
    name, row, route, current_solved = case
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    model = route == peak.MODEL
    if model:
        control = row["model"][peak.CURRENT]
        choices, choice, full, overhead = _model_case(seed, control, runtime)
        board, opening, depth, start, cap = choice.board, choice.move, PROBE_DEPTH, PROBE, CAP
        existing, first_expanded = control["outcome"], None
    else:
        opening, depth, start, cap, overhead = None, INITIAL_DEPTH, FIRST, TOTAL, 0
        existing, first_expanded = row["root"], row["first_stage_expanded"]
    limit, below, winner = _first_winning_limit(board, depth, start, cap, first_expanded)
    _check_result(winner, existing)
    if below.solved or winner.generated_nodes + 1 != limit:
        raise ValueError(f"the retained queue did not stop at its first winning limit on {seed}")
    if model:
        if winner != full.result:
            raise ValueError(f"the scanned route changed the staged model result on {seed}")
        for budget, expected in ((limit - 1, below), (limit, winner)):
            branch = _model_trial(runtime, choices, budget + overhead)
            if ((branch.phase, branch.chosen, branch.limit, branch.spent) != (full.phase, full.chosen, budget, budget + overhead)
                    or branch.first != full.first or branch.second != full.second or branch.result != expected):
                raise ValueError(f"actual staged probes did not reproduce the adjacent allocation on {seed}")
    if audit:
        fixed_below, _ = solve_with_continuation(board, limit - 1, depth, collapse_symmetries=True)
        caps = (limit, limit + 1, cap)
        if fixed_below != below or any(solve(board, budget, depth, collapse_symmetries=True) != winner for budget in caps):
            raise ValueError(f"fresh capped searches did not confirm the adjacent boundary on {seed}")
    target = output / "comparison.json"
    evidence = None
    if "trace" in existing:
        path, raw = read_file_reference(source, existing["trace"])
        trace = json.loads(raw)
        path_moves = [move_to_dict(opening), *existing["moves"]] if model else existing["moves"]
        if ((trace["seed"], trace["max_nodes"], trace["max_depth"], trace["search_start_step"]) != (seed, cap, depth, int(model))
                or trace["collapse_symmetries"] is not True or trace["moves"] != path_moves):
            raise ValueError(f"the source trace has different cap or provenance on {seed}")
        evidence = _reference(path, raw, target)
    minimum = limit + overhead if model else limit - FIRST
    return {"seed": seed, "training_group": name, "route": route, "incumbent_solved": current_solved,
            "selected_opening": control["selected"] if model else None, "full_limit": cap, "scan_start": start,
            "minimum_winning_limit": limit, "probe_overhead": overhead, "minimum_fallback_allocation": minimum,
            "maximum_other_route_allocation": FALLBACK_NODES - minimum, "below_limit_result": _result_fields(below),
            "source_trace": evidence, "winner": collection._arm(seed, winner, output, f"{route}.json", limit, depth, opening=opening)}


def _interval(rows):
    root = max((row["minimum_fallback_allocation"] for row in rows if row["route"] == peak.CONTINUE), default=0)
    model = max((row["minimum_fallback_allocation"] for row in rows if row["route"] == peak.MODEL), default=0)
    ceiling = FALLBACK_NODES - model
    return {"root_required": root, "model_required": model, "root_ceiling": ceiling,
            "root_allocation_interval": [root, ceiling] if root <= ceiling else None,
            "total_required": FIRST + root + model, "shortfall": max(0, root - ceiling)}


def _summary(rows):
    kept = [row for row in rows if row["incumbent_solved"]]
    return {"exclusive_wins": len(rows), "incumbent_exclusive_wins": len(kept),
            "all_wins": _interval(rows), "all_incumbent_wins": _interval(kept),
            "keep_incumbent_and_add_each_miss": {str(row["seed"]): _interval([*kept, row]) for row in rows if not row["incumbent_solved"]},
            "shorter_unsolved_allocations_scanned": sum(row["minimum_winning_limit"] - row["scan_start"] for row in rows)}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    cases, runtimes, sources, reserved, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for index, case in enumerate(cases, 1):
        name = case[0]
        rows.append(_case(case, runtimes[name], sources[name], output, audit=audit))
        if index % 10 == 0 or index == len(cases):
            print(f"measured {index}/{len(cases)} exclusive route limits", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "reserved_validation_deals": reserved, "summary": _summary(rows), "cases": rows}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected byte-identical independent route limit reports")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_fit"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as folder:
        output = Path(folder)
        rebuilt = _run(proof, output, audit=True)
        write_json(output / comparison.name, rebuilt)
        traces = {p.relative_to(output) for p in (output / "traces").rglob("*.json")}
        for directory in (comparison.parent, duplicate.parent):
            if {p.relative_to(directory) for p in (directory / "traces").rglob("*.json")} != traces:
                raise ValueError("the critical trace inventory changed")
        for name in {Path(comparison.name), *traces}:
            path = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent limit or trace changed at {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "training_reservation_disjointness_verified": True, "fresh_boundary_searches": 4 * len(traces),
            "staged_model_boundary_searches": 2 * sum(row["route"] == peak.MODEL for row in rebuilt["cases"]),
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"augmented route limit measurement failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
