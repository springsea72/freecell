"""Verify the budget and queue reuse of a route decision made after the first opening probes."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_model_to_root_progress as progress
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import solve
from trace_io import move_to_dict


limits, collection = progress.limits, progress.collection
inventory, backup, peak = limits.inventory, limits.backup, limits.peak
FIRST_PROBE_ALLOCATION = OPENING_CANDIDATE_LIMIT * FIRST_PROBE_NODES
ROOT_CAP = limits.TOTAL - FIRST_PROBE_ALLOCATION
DATASET = "first_probe_signals.jsonl"
SETTINGS = {"source": inventory.SETTINGS, "decision_point": "after_scoring_first_probes_before_promotion",
            "first_probe_allocation": FIRST_PROBE_ALLOCATION, "root_cap_after_abandoning_openings": ROOT_CAP,
            "continue_model": "reuse_the_original_live_opening_queues", "study": "both_routes_without_fitting_a_selector",
            "observation_usage": "none"}


def _inputs(proof, target):
    source, earlier, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    budget_path, budget, budget_ref = _linked_archive(source, earlier["inputs"]["verified_split_limits"], target,
                                                     summary_key="training_reservation_disjointness_verified")
    inventory_path, outcomes, outcome_ref = _linked_archive(budget_path, budget["inputs"]["verified_route_outcomes"], target,
                                                            summary_key="training_reservation_disjointness_verified")
    prior, _ = read_file_reference(inventory_path, outcomes["inputs"]["verified_backup_scores"]["verification"])
    routed, runtime, reserved, _ = inventory._inputs(prior, target)
    archived = {row["seed"]: row for _, row in routed}
    measured = {row["seed"]: row for row in outcomes["cases"]}
    root_limits = {row["seed"]: row["minimum_winning_cap"] for row in budget["cases"] if row["exclusive_winner"] == peak.CONTINUE}
    if (earlier["settings"] != progress.SETTINGS or budget["settings"] != limits.SETTINGS or outcomes["settings"] != inventory.SETTINGS
            or earlier["excluded_observation_deals"] != reserved or budget["excluded_observation_deals"] != reserved
            or outcomes["excluded_observation_deals"] != reserved or archived.keys() != measured.keys() or set(archived) & set(reserved)
            or receipt["observation_deals_used"] is not False or receipt["final_pause_controls_reproduced"] != len(archived)
            or receipt["direct_frontiers_matched"] != len(progress.CAPS) * len(archived)
            or set(root_limits) != set(outcomes["summary"]["original_queue_wins"])):
        raise ValueError("expected the verified root cap thresholds and the original disjoint model-branch scope")
    return archived, measured, root_limits, runtime, reserved, inventory_path, {
        "verified_root_progress": reference, "verified_split_limits": budget_ref, "verified_route_outcomes": outcome_ref}


def _probe(choices, runtime, decision=None, *, finalist_decision=None, pause_at_finalists=False,
           preview_nodes=(), preview_decision=None, select_after_first_probe=None):
    _, (value, torch, _), readout = runtime
    search = collection.previous.ranks._search(runtime[1], readout, {}, second_probe_nodes=backup.limits.PROBE)
    return search((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                  continue_after_first_probe=decision, continue_after_finalist_probe=finalist_decision,
                  pause_at_finalists=pause_at_finalists, preview_nodes=preview_nodes, continue_after_preview=preview_decision,
                  select_after_first_probe=select_after_first_probe)


def _choose(choices, runtime, *, use_model):
    observed = []

    def decide(first, spent, expanded):
        if (len(first) != OPENING_CANDIDATE_LIMIT or spent != FIRST_PROBE_ALLOCATION
                or expanded != sum(probe.result.expanded_nodes for probe in first) or expanded > spent):
            raise ValueError("the decision must start at the fully accounted eight-probe frontier")
        observed.append((first, spent, expanded))
        return use_model

    result = _probe(choices, runtime, decide)
    if len(observed) != 1:
        raise ValueError("every fixed-scope model branch must reach the first-probe decision exactly once")
    return result, observed[0]


def _signals(seed, choices, record, runtime, *, audit):
    first, spent, expanded = record
    _, (value, torch, heads), _ = runtime
    pending = [probe for probe in first if probe.pending is not None]
    values = score_pending_openings_with_readout([probe.pending for probe in pending], value, torch, heads[str(FIRST_PROBE_NODES)])
    learned = {probe.position: value for probe, value in zip(pending, values, strict=True)}
    measurements = []
    for choice, probe in zip(choices, first, strict=True):
        if audit and solve(choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True) != probe.result:
            raise ValueError(f"an independent first probe differs on {seed}/{choice.index}")
        saved = collection.snapshots._pending_record(probe.pending, probe.source)
        snapshot = collection.snapshots._snapshot(saved, probe.pending, probe.result)
        measurements.append({"index": choice.index, "position": probe.position + 1, "move": move_to_dict(choice.move),
                             "symmetry_class": choice.symmetry_class, "result": collection._head(probe.result),
                             "frozen_score": probe.value, "current_score": learned.get(probe.position), "snapshot": snapshot})
    return {"seed": seed, "allocated": spent, "expanded": expanded, "openings": measurements}


def _case(archived, known, root_limits, runtime, source, output, *, audit):
    seed = archived["seed"]
    target = output / "comparison.json"
    board = FreeCellGame(seed=seed)
    first, retained_root = limits._initial(board, archived)
    choices = collection.correction.promotion._choices(seed, runtime)
    if [choice.index for choice in choices] != archived["shortlist"]:
        raise ValueError(f"the live shortlist changed on {seed}")
    model, record = _choose(choices, runtime, use_model=True)
    if model != _probe(choices, runtime):
        raise ValueError(f"the continue decision changed the ordinary model branch on {seed}")
    finalists = [choices[probe.position].index for probe in model.second]
    choice = choices[model.chosen]
    if ((model.phase, model.spent, model.limit) != ("continuation", FALLBACK_NODES, backup.limits.CAP)
            or choice.index != archived["incumbent"] or finalists != [row["index"] for row in archived["finalists"]]):
        raise ValueError(f"the continued model branch changed its verified selection or budget on {seed}")
    known_model = next(candidate["outcome"] for candidate in known["candidates"] if candidate["index"] == choice.index)
    trace = limits._compare_outcome(model.result, known_model, source, target, opening=choice.move)
    model_outcome = collection._head(model.result)
    if trace is not None:
        model_outcome["trace"] = trace
    model_expanded = first.expanded_nodes + model.expanded
    if model.expanded > model.spent or model_expanded > limits.TOTAL:
        raise ValueError(f"the continued model path exceeded its combined budget on {seed}")

    stopped, captured = _choose(choices, runtime, use_model=False)
    if (captured != record or stopped.phase != "first_probe_stop" or stopped.second or stopped.result is not None
            or (stopped.spent, stopped.expanded) != record[1:]):
        raise ValueError(f"the root choice did additional opening work on {seed}")
    root_cap = limits.TOTAL - stopped.spent
    original = retained_root.resume(root_cap, on_pause=None)
    if audit and solve(board, root_cap, INITIAL_DEPTH, collapse_symmetries=True) != original:
        raise ValueError(f"the resumed original queue differs from the independent charged budget on {seed}")
    expected_root = seed in root_limits and root_limits[seed] <= root_cap
    if original.solved != expected_root or original.expanded_nodes + stopped.expanded > limits.TOTAL:
        raise ValueError(f"the shortened original queue disagreed with the verified threshold on {seed}")
    root_outcome = collection._head(original)
    if original.solved:
        limits._compare_outcome(original, known["original_queue"], source, target)
        capped = _arm(seed, original, output, "original_after_first_probes.json", root_cap, INITIAL_DEPTH)
        root_outcome["trace"] = capped["trace"]
    return {"seed": seed, "first_stage": collection._head(first), "first_probe_allocated": stopped.spent,
            "first_probe_expanded": stopped.expanded, "minimum_root_cap_if_winning": root_limits.get(seed),
            "continue_model": {"finalists": finalists, "selected": choice.index, "terminal_cap": model.limit,
                               "total_allocated": FIRST_STAGE_NODES + model.spent, "total_expanded": model_expanded, "outcome": model_outcome},
            "switch_to_root": {"root_cap": root_cap, "total_allocated": stopped.spent + root_cap,
                               "total_expanded": stopped.expanded + original.expanded_nodes, "outcome": root_outcome}}, _signals(seed, choices, record, runtime, audit=audit)


def _summary(rows):
    model = {row["seed"] for row in rows if row["continue_model"]["outcome"]["solved"]}
    root = {row["seed"] for row in rows if row["switch_to_root"]["outcome"]["solved"]}
    return {"model_branches": len(rows), "continued_model_wins": sorted(model), "root_wins_after_charging_first_probes": sorted(root),
            "root_only": sorted(root - model), "model_only": sorted(model - root), "both": sorted(model & root),
            "root_win_budget_slack": {str(row["seed"]): row["switch_to_root"]["root_cap"] - row["minimum_root_cap_if_winning"]
                                      for row in rows if row["seed"] in root}}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    archived, measured, root_limits, runtime, reserved, source, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    cases, signals = [], []
    for seed, row in archived.items():
        case, signal = _case(row, measured[seed], root_limits, runtime, source, output, audit=audit)
        cases.append(case)
        signals.append(signal)
        if len(cases) % 25 == 0 or len(cases) == len(archived):
            print(f"checked the charged first-probe decision on {len(cases)}/{len(archived)} model branches", file=sys.stderr, flush=True)
    dataset = output / DATASET
    write_jsonl(dataset, signals)
    refs["first_probe_signals"] = _reference(dataset, dataset.read_bytes(), target)
    blocks = [{"first_seed": block[0], "last_seed": block[-1], "summary": _summary([row for row in cases if row["seed"] in block])}
              for block in backup.BLOCKS]
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": blocks,
            "summary": _summary(cases), "cases": cases}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independent byte-identical first-probe route comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_root_progress"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        rebuilt = _run(proof, output, audit=True)
        write_json(output / comparison.name, rebuilt)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (comparison.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the charged root winning trace inventory changed")
        for name in {Path(comparison.name), Path(DATASET), *traces}:
            primary = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent route and charged first-probe evidence changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "model_continuations_reproduced": len(rebuilt["cases"]), "charged_root_continuations_reproduced": len(rebuilt["cases"]),
            "independent_first_probes_reproduced": len(rebuilt["cases"]) * OPENING_CANDIDATE_LIMIT,
            "new_root_traces_reproduced": len(traces), "training_reservation_disjointness_verified": True, "observation_deals_used": False}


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
        print(f"first-probe route choice verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
