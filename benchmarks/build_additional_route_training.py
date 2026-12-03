"""Measure both unchanged search routes on new deals for route training only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_queue_state_routes as prior
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from opening_fusion import score_pending_openings
from opening_probe_search import PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation


peak, recent = prior.peak, prior.peak.recent
DEALS = list(range(9201, 9501))
FIRST, TOTAL, CAP = peak.FIRST, peak.TOTAL, recent.collection.CAP
DATASET = "queue_snapshots.jsonl"
SETTINGS = {"first_stage_nodes": FIRST, "total_nodes": TOTAL, "model_cap": CAP, "partners": peak.CURRENT,
            "terminal_probes": [40, 120], "frontier_prefix": prior.COUNT, "representative": "rightmost_free_cell",
            "partition": "route_training_only"}


def _inputs(proof, target):
    source, route_study, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    if (route_study["settings"] != prior.SETTINGS or receipt["training_pauses_reproduced"] != 261
            or receipt["observation_pauses_reproduced"] != 77 or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected current verified queue-state routes")
    peak_path, peak_raw = read_file_reference(source, route_study["inputs"]["verified_routes"]["report"])
    peak_report = json.loads(peak_raw)
    route_proof, _ = read_file_reference(peak_path, peak_report["inputs"]["new_routes"]["verification"])
    earlier, data, peak_ref = peak._inputs(route_proof, target)
    reserved = route_study["reserved_validation_deals"]
    training = set(map(int, route_study["out_of_fold"]["cases"]))
    observed = {int(seed) for group in route_study["observed"].values() for seed in group["cases"]}
    if (reserved != data[6] or set(DEALS) & (training | observed | set(reserved)) or max(training | observed) >= DEALS[0]):
        raise ValueError("the added training seeds overlap existing evidence or the holdout reservation")
    route_path, _ = read_file_reference(route_proof, json.loads(route_proof.read_bytes())["report"])
    path, raw = read_file_reference(route_path, earlier["inputs"]["new_deal_labels"])
    labels = json.loads(raw)
    manifest, manifest_raw = read_file_reference(path, labels["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, manifest_raw, set(DEALS) | set(reserved))
    fitting, raw = read_file_reference(path, labels["inputs"]["prior_fitting_splits"])
    histories = json.loads(raw)["splits"]
    if (set(DEALS) | set(reserved)) & set().union(*(set(values) for values in histories.values())):
        raise ValueError("additional training or reserved deals occur in frozen promotion or terminal readout splits")
    return data[5][peak.NEW], reserved, {"verified_queue_study": reference, "prior_route_labels": peak_ref,
                                         "frozen_manifest": _reference(manifest, manifest_raw, target),
                                         "opening_fit_splits": _reference(fitting, raw, target)}


def _arm(seed, result, output, filename, cap, depth, *, opening=None):
    if result.solved:
        path = output / "traces" / f"seed_{seed:06d}" / filename
        return _result(result, path, output, seed, cap, depth, prefix=() if opening is None else (opening,))
    return _result_fields(result)


def _case(seed, runtime, output, *, audit):
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    first, queue = solve_with_continuation(board, FIRST, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                           on_pause=pauses.append, pause_frontier_limit=None if audit else prior.COUNT)
    first_outcome = _result_fields(first)
    row = {"seed": seed, "first": {key: value for key, value in first_outcome.items() if key != "moves"}}
    if first.reason != "max_nodes_exceeded":
        if queue is not None or pauses:
            raise ValueError(f"finished first stage retained a pause on {seed}")
        if audit and solve(board, FIRST, INITIAL_DEPTH, collapse_symmetries=True) != first:
            raise ValueError(f"the finished first stage did not reproduce on {seed}")
        return row, None
    if queue is None or len(pauses) != 1:
        raise ValueError(f"the first search did not expose a single pause on {seed}")
    snap = prior._pause_record(seed, first, stats, pauses[0])
    row.update(peak_age=snap["peak_age"], peak_cards=snap["peak_cards"], first_stage_expanded=first.expanded_nodes)
    root = solve(board, TOTAL, INITIAL_DEPTH, collapse_symmetries=True) if audit else queue.resume(TOTAL, on_pause=None)
    row["root"] = _arm(seed, root, output, "root.json", TOTAL, INITIAL_DEPTH)
    choices = peak.promotion._choices(seed, runtime)
    _, (value, torch, _), readout = runtime
    run = ranks._search(runtime[1], readout, {}, second_probe_nodes=120)
    branch = run((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch))
    probes = recent.collection.splits._describe_probes(choices, branch)
    if branch.phase == "continuation" and (branch.limit, branch.spent, len(branch.second)) != (CAP, FALLBACK_NODES, peak.staged.WIDTH):
        raise ValueError(f"the fresh deal did not preserve the 910-node terminal allocation on {seed}")
    costs = {probe.position: probe.result.expanded_nodes for probe in (*branch.first, *branch.second)}
    if branch.chosen is not None:
        costs[branch.chosen] = branch.result.expanded_nodes
    if sum(costs.values()) != branch.expanded or branch.expanded > branch.spent or branch.spent > FALLBACK_NODES:
        raise ValueError(f"the fresh deal did not account for the shared fallback budget on {seed}")
    if branch.chosen is None:
        outcome = None
    else:
        chosen = choices[branch.chosen]
        if audit and solve(chosen.board, branch.limit, PROBE_DEPTH, collapse_symmetries=True) != branch.result:
            raise ValueError(f"the selected model queue changed on independent replay for {seed}")
        outcome = _arm(seed, branch.result, output, "model.json", branch.limit, PROBE_DEPTH, opening=chosen.move)
    row["model"] = {peak.CURRENT: {"selected": probes["selected_index"], "phase": branch.phase, "limit": branch.limit,
                                    "finalists": [p["opening_index"] for p in probes["second_attempts"]], "outcome": outcome,
                                    "expanded": branch.expanded, "allocated": branch.spent}}
    return row, snap


def _inventory(rows):
    paused = [row for row in rows if "root" in row]
    finished = [row["seed"] for row in rows if row["first"]["solved"]]
    routes = {row["seed"]: peak._decision(row, peak.BASELINE) for row in paused}
    summary = {"first_stage_wins": finished, "pause_seeds": [row["seed"] for row in paused],
               "controls": dict(Counter(route for route, _ in routes.values())),
               "routed_wins": sorted(seed for seed, (_, won) in routes.items() if won),
               "root_only": [row["seed"] for row in paused if prior._truth(row) == peak.CONTINUE],
               "model_only": [row["seed"] for row in paused if prior._truth(row) == peak.MODEL],
               "both": [row["seed"] for row in paused if row["root"]["solved"] and (row["model"][peak.CURRENT]["outcome"] or {}).get("solved")]}
    return summary


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    runtime, reserved, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows, samples = [], []
    for count, seed in enumerate(DEALS, 1):
        row, snap = _case(seed, runtime, output, audit=audit)
        rows.append(row)
        if snap is not None:
            samples.append(snap)
        if count % 50 == 0:
            print(f"recorded both routes at every pause for {count}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    dataset = output / DATASET
    write_jsonl(dataset, samples)
    return {"settings": SETTINGS, "inputs": refs, "training_deals": DEALS, "reserved_validation_deals": reserved,
            "snapshots": _reference(dataset, dataset.read_bytes(), target), "pending_positions": sum(len(row["positions"]) for row in samples),
            "summary": _inventory(rows), "cases": rows}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independent byte-identical additional route label reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_queue_study"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        folder = Path(location)
        rebuilt = _run(proof, folder, audit=True)
        write_json(folder / comparison.name, rebuilt)
        traces = {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")}
        for parent in (comparison.parent, duplicate.parent):
            if {path.relative_to(parent) for path in (parent / "traces").rglob("*.json")} != traces:
                raise ValueError("the winning route trace inventory changed")
        for relative in {Path(DATASET), Path(comparison.name), *traces}:
            actual = comparison.parent / relative
            copy = duplicate if relative == Path(comparison.name) else duplicate.parent / relative
            if same_file_path(actual, copy) or actual.read_bytes() != copy.read_bytes() or actual.read_bytes() != (folder / relative).read_bytes():
                raise ValueError(f"the independent full-queue and fixed-budget replay differs for {relative}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "training_reservation_disjointness_verified": True, "first_stages_reproduced": len(DEALS),
            "paired_route_trials_reproduced": 2 * len(report["summary"]["pause_seeds"]),
            "pending_positions_reproduced": report["pending_positions"], "winning_traces_exact_replayed": len(traces)}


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
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"additional route training collection failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
