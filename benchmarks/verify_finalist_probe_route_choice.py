"""Verify the two routes available after the three promoted opening queues reach 40 nodes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import verify_first_probe_route_choice as first_probe
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, paused_opening_node
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


limits, collection, backup = first_probe.limits, first_probe.collection, first_probe.backup
ranks = collection.previous.ranks
FINALIST_CAP, FINALIST_COUNT = ranks.EARLIER, ranks.three.COUNT
ALLOCATION = first_probe.FIRST_PROBE_ALLOCATION + FINALIST_COUNT * (FINALIST_CAP - FIRST_PROBE_NODES)
ROOT_CAP = limits.TOTAL - ALLOCATION
DATASET = "finalist_probe_signals.jsonl"
SETTINGS = {
    "source": first_probe.SETTINGS, "decision_point": "after_the_earlier_probe_on_all_original_finalists",
    "finalist_count": FINALIST_COUNT, "finalist_probe_nodes": FINALIST_CAP,
    "combined_probe_allocation": ALLOCATION, "root_cap_after_abandoning_openings": ROOT_CAP,
    "continue_model": "reuse_the_existing_earlier_samples_and_live_finalist_queues",
    "study": "both_routes_without_fitting_a_selector", "observation_usage": "none",
}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    progress_proof, _ = read_file_reference(source, report["inputs"]["verified_root_progress"]["verification"])
    archived, _, minima, runtime, reserved, _, refs = first_probe._inputs(progress_proof, target)
    signal_path, raw = read_file_reference(source, report["inputs"]["first_probe_signals"])
    signal_rows = [json.loads(line) for line in raw.splitlines()]
    cases = {row["seed"]: row for row in report["cases"]}
    if (report["settings"] != first_probe.SETTINGS or not receipt["byte_identical_reproduction"]
            or receipt["observation_deals_used"] is not False or report["excluded_observation_deals"] != reserved
            or len(cases) != len(report["cases"]) or list(cases) != list(archived)
            or list(cases) != [row["seed"] for row in signal_rows] or set(cases) & set(reserved)
            or receipt["model_continuations_reproduced"] != len(cases)
            or receipt["charged_root_continuations_reproduced"] != len(cases)
            or receipt["independent_first_probes_reproduced"] != OPENING_CANDIDATE_LIMIT * len(cases)
            or set(minima) != set(report["summary"]["root_only"])):
        raise ValueError("expected the verified first-probe routes with unchanged, disjoint deal scope")
    refs["verified_first_probe_routes"] = reference
    refs["verified_first_probe_signals"] = _reference(signal_path, raw, target)
    return archived, cases, {row["seed"]: row for row in signal_rows}, minima, runtime, reserved, source, refs


def _choose(choices, runtime, *, use_model, require_checkpoint=True):
    observed = []

    def decide(first, finalists, allocated, expanded):
        latest = {probe.position: probe.result.expanded_nodes for probe in (*first, *finalists)}
        if (len(first) != OPENING_CANDIDATE_LIMIT or len(finalists) != FINALIST_COUNT or allocated != ALLOCATION
                or expanded != sum(latest.values()) or expanded > allocated):
            raise ValueError("the route decision must see all fully accounted promoted queues")
        observed.append((first, finalists, allocated, expanded))
        return use_model

    result = first_probe._probe(choices, runtime, finalist_decision=decide)
    if not observed and not require_checkpoint:
        return result, None
    if len(observed) != 1:
        raise ValueError("every fixed-scope model branch must reach the finalist checkpoint once")
    return result, observed[0]


def _signals(seed, choices, record, runtime, *, audit=False):
    first, finalists, allocated, expanded = record
    _, (value, torch, _), readout = runtime
    pending = [probe for probe in finalists if probe.pending is not None]
    nodes = [probe.pending for probe in pending]
    frozen = dict(zip((p.position for p in pending), score_pending_openings(nodes, value, torch), strict=True))
    learned = dict(zip((p.position for p in pending), score_pending_openings_with_readout(nodes, value, torch, readout), strict=True))
    samples = []
    for probe in finalists:
        choice = choices[probe.position]
        earlier = first[probe.position]
        if audit:
            pauses = []
            direct, _ = solve_with_continuation(choice.board, FINALIST_CAP, PROBE_DEPTH, collapse_symmetries=True, on_pause=pauses.append)
            if direct != probe.result or paused_opening_node(direct, pauses) != (probe.pending, probe.source):
                raise ValueError(f"the independent finalist probe differs on {seed}/{choice.index}")
        saved = collection.snapshots._pending_record(probe.pending, probe.source)
        snapshot = collection.snapshots._snapshot(saved, probe.pending, probe.result)
        samples.append({"index": choice.index, "position": probe.position + 1, "move": move_to_dict(choice.move),
                        "symmetry_class": choice.symmetry_class, "result": collection._head(probe.result), "snapshot": snapshot,
                        "frozen_score": frozen.get(probe.position), "current_score": learned.get(probe.position),
                        "earlier_frozen_score": earlier.value,
                        "additional_expanded": probe.result.expanded_nodes - earlier.result.expanded_nodes,
                        "additional_generated": probe.result.generated_nodes - earlier.result.generated_nodes})
    return {"seed": seed, "allocated": allocated, "expanded": expanded, "finalists": samples}


def _case(archived, known, original_signal, minima, runtime, source, output, *, audit):
    seed = archived["seed"]
    target = output / "comparison.json"
    board = FreeCellGame(seed=seed)
    first, retained_root = limits._initial(board, archived)
    choices = collection.correction.promotion._choices(seed, runtime)
    model, record = _choose(choices, runtime, use_model=True)
    if replace(model, intermediate=[]) != first_probe._probe(choices, runtime):
        raise ValueError(f"staging the 40-node probes changed the ordinary model search on {seed}")
    prior_model = known["continue_model"]
    finalists = [choices[probe.position].index for probe in record[1]]
    choice = choices[model.chosen]
    totals = (FIRST_STAGE_NODES + model.spent, first.expanded_nodes + model.expanded)
    if (model.phase != "continuation" or finalists != prior_model["finalists"]
            or [choices[probe.position].index for probe in model.second] != finalists
            or choice.index != prior_model["selected"] or model.limit != prior_model["terminal_cap"]
            or totals != (prior_model["total_allocated"], prior_model["total_expanded"])
            or not totals[1] <= totals[0] == limits.TOTAL):
        raise ValueError(f"model routing, finalist selection or whole-deal budget changed on {seed}")
    if audit and solve(choice.board, model.limit, PROBE_DEPTH, collapse_symmetries=True) != model.result:
        raise ValueError(f"the completed finalist queue differs from its independent terminal cap on {seed}")
    model_trace = limits._compare_outcome(model.result, prior_model["outcome"], source, target, opening=choice.move)
    model_outcome = collection._head(model.result)
    if model_trace is not None:
        model_outcome["trace"] = model_trace
    early = (record[0], first_probe.FIRST_PROBE_ALLOCATION, sum(probe.result.expanded_nodes for probe in record[0]))
    if first_probe._signals(seed, choices, early, runtime, audit=False) != original_signal:
        raise ValueError(f"the unchanged first probes differ from the verified input on {seed}")

    stopped, captured = _choose(choices, runtime, use_model=False)
    if (captured != record or stopped.phase != "finalist_probe_stop" or stopped.second or stopped.result is not None
            or (stopped.spent, stopped.expanded) != record[2:]):
        raise ValueError(f"switching to the original queue did additional finalist work on {seed}")
    root_cap = limits.TOTAL - stopped.spent
    original = retained_root.resume(root_cap, on_pause=None)
    if audit and solve(board, root_cap, INITIAL_DEPTH, collapse_symmetries=True) != original:
        raise ValueError(f"the resumed original queue differs from its independent cap on {seed}")
    minimum = minima.get(seed)
    root_expanded = stopped.expanded + original.expanded_nodes
    if (root_cap != ROOT_CAP or not root_expanded <= limits.TOTAL
            or original.solved != (minimum is not None and minimum <= root_cap)):
        raise ValueError(f"the charged original queue disagreed with the verified boundary on {seed}")
    root_outcome = collection._head(original)
    if original.solved:
        limits._compare_outcome(original, known["switch_to_root"]["outcome"], source, target)
        capped = _arm(seed, original, output, "original_after_finalist_probes.json", root_cap, INITIAL_DEPTH)
        root_outcome["trace"] = capped["trace"]

    evidence = {"seed": seed, "first_stage": collection._head(first), "minimum_root_cap_if_winning": minimum,
                "finalist_checkpoint_allocated": stopped.spent, "finalist_checkpoint_expanded": stopped.expanded,
                "continue_model": {**prior_model, "outcome": model_outcome},
                "switch_to_root": {"root_cap": root_cap, "total_allocated": stopped.spent + root_cap,
                                   "total_expanded": root_expanded, "outcome": root_outcome}}
    return evidence, _signals(seed, choices, record, runtime, audit=audit)


def _summary(rows):
    summary = first_probe._summary(rows)
    summary["root_wins_after_charging_finalist_probes"] = summary.pop("root_wins_after_charging_first_probes")
    return summary


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    archived, prior, earlier, minima, runtime, reserved, source, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    cases, signals = [], []
    for seed, row in archived.items():
        case, signal = _case(row, prior[seed], earlier[seed], minima, runtime, source, output, audit=audit)
        cases.append(case)
        signals.append(signal)
        if len(cases) % 25 == 0 or len(cases) == len(archived):
            print(f"verified the finalist probe checkpoint on {len(cases)}/{len(archived)} model branches", file=sys.stderr, flush=True)
    dataset = output / DATASET
    write_jsonl(dataset, signals)
    refs["finalist_probe_signals"] = _reference(dataset, dataset.read_bytes(), target)
    blocks = [{"first_seed": block[0], "last_seed": block[-1], "summary": _summary([row for row in cases if row["seed"] in block])}
              for block in backup.BLOCKS]
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": blocks,
            "summary": _summary(cases), "cases": cases}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical finalist route comparisons")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_first_probe_routes"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (primary.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the new original-queue trace inventory changed")
        for name in {Path(primary.name), Path(DATASET), *traces}:
            main = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent finalist checkpoint evidence changed {name}")
    cases = len(report["cases"])
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "model_continuations_reproduced": cases, "charged_root_continuations_reproduced": cases,
            "independent_finalist_probes_reproduced": cases * FINALIST_COUNT, "new_root_traces_reproduced": len(traces),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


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
        print(f"finalist probe route verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
