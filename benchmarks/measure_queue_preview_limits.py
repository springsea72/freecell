"""Measure exact winning limits for the five exclusive pause-routing wins."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_paused_queue_preview as preview
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_matched_opening_finalist_holdout import _capture_opening_calls
from benchmarks.measure_winning_node_limits import _first_winning_limit
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes
from solver import solve
from trace_io import move_to_dict


CONTROL, SHORT = preview.CONTROL, preview.SHORT
SETTINGS = {**preview.SETTINGS, "measurement": "first_winning_retained_node_limit", "checks": ["below", "at", "above", "source"]}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    queue_proof, _ = read_file_reference(source, report["inputs"]["queue_signal_review"]["verification"])
    routing, controls, refs = preview._inputs(queue_proof, source)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != preview.SETTINGS or report["deals"] != preview.DEALS
            or [row["seed"] for row in rows] != preview.DEALS or report["reserved_validation_deals"] != preview.RESERVED
            or report["summary"] != preview._summaries(rows) or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["source_deals_checked"] != len(controls)
            or receipt["preview_trials_reproduced"] != len(preview.PREVIEWS) * sum("previews" in row for row in rows)):
        raise ValueError("expected the independently verified budget preview and unchanged reservation")
    queue_path, payload = read_file_reference(source, refs["queue_signal_review"]["report"])
    queued = {row["seed"]: row for row in json.loads(payload)["cases"]}
    cases = []
    for (seed, control, short), row in zip(controls, rows, strict=True):
        if row["seed"] != seed or row["windows"] != preview._window_controls(control, short):
            raise ValueError("the current window outcomes differ from their verified archive")
        if control["route"] == short["route"]:
            if "previews" in row:
                raise ValueError("a shared route entered the disagreement archive")
            continue
        if set(row["previews"]) != set(preview.PREVIEWS):
            raise ValueError("a disagreement is missing a preview budget")
        if control["outcome"]["solved"] == short["outcome"]["solved"]:
            if control["outcome"]["solved"]:
                raise ValueError("the interval calculation requires exclusive routes for its winning cases")
            continue
        winner = control if control["outcome"]["solved"] else short
        chosen = queued[seed]["route_trials"][winner["route"]]
        if {key: value for key, value in chosen.items() if key != "winning_path"} != {
                key: value for key, value in winner.items() if key != "winning_path"}:
            raise ValueError("the selected winning route differs from its source result")
        cases.append((seed, chosen, row["previews"]))
    return queue_path, routing, cases, {"budget_preview": evidence}


def _opening(board, trial):
    if trial["route"] == routes.CONTINUE:
        return board, None, INITIAL_DEPTH, FIRST_STAGE_NODES, 0
    if trial["route"] != routes.MODEL or trial["outcome"]["opening_probe_phase"] != "continuation":
        raise ValueError("expected a model winner from a fully probed continuation")
    probes, outcome = trial["probes"], trial["outcome"]
    selected = probes["selected_index"]
    opening = board.generate_legal_moves()[selected - 1]
    child = board.clone()
    if not child.apply_move(opening) or move_to_dict(opening) != outcome["opening"]:
        raise ValueError("the source model winner lost its original opening coordinate")
    spent = len(probes["first_attempts"]) * FIRST_PROBE_NODES + len(probes["second_attempts"]) * (SECOND_PROBE_NODES - FIRST_PROBE_NODES)
    overhead = spent - SECOND_PROBE_NODES
    if overhead != FALLBACK_NODES - outcome["selected_opening_nodes"] or outcome["opening_nodes_allocated"] != FALLBACK_NODES:
        raise ValueError("the original probe overhead disagrees with the selected queue limit")
    return child, opening, PROBE_DEPTH, SECOND_PROBE_NODES, overhead


def _source_path(source, target, seed, trial, result, opening, depth):
    path, payload = read_file_reference(source, trial["winning_path"])
    trace = json.loads(payload)
    outcome = trial["outcome"]
    selected = splits._outcome(result, outcome["node_limit"], outcome["total_expanded_nodes"], opening)
    if (any(outcome[key] != value for key, value in selected.items())
            or (trace["seed"], trace["max_nodes"], trace["max_depth"], trace["search_start_step"]) != (
                seed, outcome["node_limit"], depth, int(opening is not None))
            or trace["moves"] != splits._path_moves(result, opening)):
        raise ValueError("the fixed-limit solution differs from the archived winning path or outcome")
    return _reference(path, payload, target)


def _requirements(route, limit, overhead):
    if route == routes.CONTINUE:
        return {"minimum_root_preview_nodes": limit - FIRST_STAGE_NODES}
    required = limit + overhead
    return {"minimum_model_budget": required, "maximum_root_preview_nodes": FALLBACK_NODES - required}


def _preview_evidence(previews, route, requirements, source_trial):
    results = {}
    for method, extra in preview.PREVIEWS.items():
        observed = previews[method]
        if route == routes.CONTINUE:
            predicted = extra >= requirements["minimum_root_preview_nodes"]
        else:
            predicted = extra <= requirements["maximum_root_preview_nodes"]
            if observed["probes"] != source_trial["probes"]:
                raise ValueError("a shorter model budget selected a different queue")
        if observed["outcome"]["solved"] != predicted:
            raise ValueError("the measured threshold disagrees with the archived short continuation")
        results[method] = predicted
    return results


def _case(source, seed, trial, previews, output):
    board = FreeCellGame(seed=seed)
    search, opening, depth, start, overhead = _opening(board, trial)
    cap = trial["outcome"]["node_limit"]
    root_expanded = trial["first_stage_expanded_nodes"] if opening is None else None
    limit, below, winner = _first_winning_limit(search, depth, start, cap, root_expanded)
    archived = solve(search, cap, depth, collapse_symmetries=True)
    if (below.solved or winner.generated_nodes + 1 != limit or winner != archived
            or any(solve(search, budget, depth, collapse_symmetries=True) != expected
                   for budget, expected in ((limit - 1, below), (limit, winner), (limit + 1, winner)))):
        raise ValueError("the fresh searches do not confirm the first winning retained-node limit")
    target = output / "comparison.json"
    source_path = _source_path(source, target, seed, trial, archived, opening, depth)
    outcome = splits._outcome(winner, limit, trial["outcome"]["total_expanded_nodes"], opening)
    recorded = {"outcome": outcome}
    splits._record_path(output, seed, trial["route"], recorded, winner, opening, [])
    requirements = _requirements(trial["route"], limit, overhead)
    return {"seed": seed, "route": trial["route"], "selected_index": None if opening is None else trial["probes"]["selected_index"],
            "source_winning_path": source_path, "source_limit": cap, "scan_start": start,
            "minimum_winning_limit": limit, "below_limit_result": _result_fields(below), "probe_overhead": overhead,
            "outcome": outcome, "winning_path": recorded["winning_path"], "requirements": requirements,
            "preview_outcomes": _preview_evidence(previews, trial["route"], requirements, trial)}


def _summary(rows):
    root = [row["requirements"]["minimum_root_preview_nodes"] for row in rows if row["route"] == routes.CONTINUE]
    model = [row["requirements"]["minimum_model_budget"] for row in rows if row["route"] == routes.MODEL]
    minimum, minimum_model = max(root), max(model)
    maximum = FALLBACK_NODES - minimum_model
    return {"winning_paths": len(rows), "unsolved_limits_scanned": sum(row["minimum_winning_limit"] - row["scan_start"] for row in rows),
            "root_preview_required": minimum, "model_budget_required": minimum_model, "largest_compatible_root_preview": maximum,
            "preserve_all_preview_interval": [minimum, maximum] if minimum <= maximum else None,
            "minimum_total_nodes_for_fixed_split": FIRST_STAGE_NODES + minimum + minimum_model,
            "node_shortfall": max(0, minimum - maximum)}


def run(verification, output):
    output = output.resolve()
    source, _, cases, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = [_case(source, seed, trial, previews, output) for seed, trial, previews in cases]
    return {"inputs": refs, "settings": SETTINGS, "source_deals": preview.DEALS, "reserved_validation_deals": preview.RESERVED,
            "cases": rows, "summary": _summary(rows)}


def _audit_model(board, routing, source, winner, below, overhead, limit):
    for cap, expected in ((limit + overhead - 1, below), (limit + overhead, winner)):
        with _capture_opening_calls(partial(search_opening_probes, fallback_nodes=cap)) as (choice_records, searches):
            branch = routing.search_opening(board)
        choices, = choice_records
        search, = searches
        if (splits._describe_probes(choices, search) != source["probes"] or branch.result != expected
                or branch.node_limit != cap or branch.selected_limit != cap - overhead):
            raise ValueError("the actual staged model probes did not confirm the adjacent allocation boundary")


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical independent critical-limit comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["budget_preview"]["verification"])
    source, routing, cases, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != preview.DEALS
            or report["reserved_validation_deals"] != preview.RESERVED or report["summary"] != _summary(report["cases"])):
        raise ValueError("the verified inputs, limits or interval differ")
    traces, model_checked = set(), 0
    for (seed, trial, previews), row in zip(cases, report["cases"], strict=True):
        board = FreeCellGame(seed=seed)
        search, opening, depth, start, overhead = _opening(board, trial)
        limit = row["minimum_winning_limit"]
        below, winner, above, archived = (solve(search, cap, depth, collapse_symmetries=True)
                                         for cap in (limit - 1, limit, limit + 1, trial["outcome"]["node_limit"]))
        if (row["seed"] != seed or row["route"] != trial["route"] or row["probe_overhead"] != overhead or row["scan_start"] != start
                or row["source_limit"] != trial["outcome"]["node_limit"] or not start < limit <= row["source_limit"]
                or row["selected_index"] != (None if opening is None else trial["probes"]["selected_index"])
                or below.solved or row["below_limit_result"] != _result_fields(below) or not winner.solved
                or winner.generated_nodes + 1 != limit or winner != above or winner != archived
                or row["outcome"] != splits._outcome(winner, limit, trial["outcome"]["total_expanded_nodes"], opening)
                or row["source_winning_path"] != _source_path(source, comparison, seed, trial, archived, opening, depth)):
            raise ValueError("independent searches did not confirm the archived adjacent boundary")
        requirements = _requirements(trial["route"], limit, overhead)
        if row["requirements"] != requirements or row["preview_outcomes"] != _preview_evidence(previews, trial["route"], requirements, trial):
            raise ValueError("the recorded split requirements or preview predictions disagree")
        if opening is not None:
            _audit_model(board, routing, trial, winner, below, overhead, limit)
            model_checked += 2
        path, payload = read_file_reference(comparison, row["winning_path"])
        relative = Path("traces") / f"seed_{seed:06d}" / f"{trial['route']}.json"
        copy = reproduction.parent / relative
        if (path.resolve() != (comparison.parent / relative).resolve() or same_file_path(path, copy) or copy.read_bytes() != payload
                or json.loads(payload)["moves"] != splits._path_moves(winner, opening)):
            raise ValueError("the critical winning trace differs from the independent run")
        _replay_winner(path, seed, limit, int(opening is not None), row["outcome"])
        traces.add(relative)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the critical trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "fresh_boundary_searches": 4 * len(cases), "staged_model_boundary_searches": model_checked,
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8101–8300 short root continuation comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"queue preview limit measurement failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
