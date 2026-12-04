"""Collect paired root and model route labels on the next isolated 500-deal block."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_probe_route_gates as prior_gates
from benchmarks import compare_queue_state_routes as queue_features
from benchmarks import verify_finalist_probe_route_choice as checkpoint
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation


first_probe, backup, collection = checkpoint.first_probe, checkpoint.backup, checkpoint.collection
limits, peak = checkpoint.limits, collection.peak
DEALS = list(range(11501, 12001))
DATASET = "paired_route_signals.jsonl"
FIRST = "first_stage"
SETTINGS = {
    "incumbent": peak.BASELINE,
    "paired_checkpoint": checkpoint.SETTINGS,
    "first_stage_nodes": FIRST_STAGE_NODES,
    "total_nodes": limits.TOTAL,
    "capture": "all_deals_with_paired_labels_at_the_full_model_checkpoint",
    "partition": "route_training_only",
    "observation_usage": "none",
}


def _inputs(proof, target):
    gate_path, gate, gate_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    gate_receipt = json.loads(proof.read_bytes())
    checkpoint_path, paired, paired_ref = _linked_archive(
        gate_path, gate["inputs"]["verified_finalist_probe_routes"], target, summary_key="training_reservation_disjointness_verified")
    paired_proof, _ = read_file_reference(gate_path, gate["inputs"]["verified_finalist_probe_routes"]["verification"])
    paired_receipt = json.loads(paired_proof.read_bytes())
    inventory_path, inventory, _ = _linked_archive(
        checkpoint_path, paired["inputs"]["verified_route_outcomes"], target, summary_key="training_reservation_disjointness_verified")
    backup_path, prior_budget, _ = _linked_archive(
        inventory_path, inventory["inputs"]["verified_backup_scores"], target, summary_key="training_reservation_disjointness_verified")
    extended_proof, _ = read_file_reference(backup_path, prior_budget["inputs"]["extended_collection"]["verification"])
    (_, earlier), (_, extended), original_budget, reserved, history_refs = backup._inputs(extended_proof, target)
    old = earlier["training_deals"] + extended["training_deals"]
    historic_models = [row["seed"] for archive in (earlier, extended) for row in archive["cases"] if row["route"] == peak.MODEL]
    gate_models = [row["seed"] for block in gate["blocks"] for row in block["cases"]]
    new = set(DEALS)
    if (gate["settings"] != prior_gates.SETTINGS or paired["settings"] != checkpoint.SETTINGS
            or gate["selected"] != prior_gates.BASELINE or gate["eligible_for_independent_evaluation"]
            or gate["excluded_observation_deals"] != reserved or paired["excluded_observation_deals"] != reserved
            or reserved != list(range(8951, 9001)) or new & (set(old) | set(reserved))
            or old != list(range(9501, 11501)) or historic_models != gate_models
            or historic_models != [row["seed"] for row in paired["cases"]]
            or not gate_receipt["byte_identical_reproduction"] or not paired_receipt["byte_identical_reproduction"]
            or gate_receipt["observation_deals_used"] is not False or paired_receipt["observation_deals_used"] is not False
            or gate_receipt["held_out_deals_reproduced"] != len(historic_models)
            or paired_receipt["independent_finalist_probes_reproduced"] != checkpoint.FINALIST_COUNT * len(historic_models)):
        raise ValueError("expected four verified historical cohorts, the unchanged model route and a disjoint extension")
    runtime, same_reserved, _, model_refs = collection._inputs(original_budget, target, DEALS)
    if same_reserved != reserved:
        raise ValueError("the frozen model inputs changed the independent reservation")
    return runtime, reserved, {"verified_finalist_gates": gate_ref, "verified_finalist_routes": paired_ref,
                               **history_refs, **model_refs}


def _model_result(seed, model, choices, first, output, *, audit):
    allocated, expanded = FIRST_STAGE_NODES + model.spent, first.expanded_nodes + model.expanded
    if not expanded <= allocated <= limits.TOTAL or model.spent > FALLBACK_NODES:
        raise ValueError(f"the whole-deal model budget changed on {seed}")
    selected, outcome = None, {"solved": False, "reason": model.phase, "expanded_nodes": 0, "generated_nodes": 0}
    if model.result is not None:
        choice = choices[model.chosen]
        selected, outcome = choice.index, collection._head(model.result)
        if audit and solve(choice.board, model.limit, PROBE_DEPTH, collapse_symmetries=True) != model.result:
            raise ValueError(f"the model arm differs from independent capped search on {seed}")
        if model.result.solved:
            saved = _arm(seed, model.result, output, "model_continuation.json", model.limit, PROBE_DEPTH, opening=choice.move)
            outcome["trace"] = saved["trace"]
    finalists = model.intermediate or model.second
    return {"phase": model.phase, "finalists": [choices[probe.position].index for probe in finalists],
            "selected": selected, "terminal_cap": model.limit, "total_allocated": allocated, "total_expanded": expanded,
            "outcome": outcome}


def _pair(row, board, first, root_queue, root_snapshot, runtime, output, *, audit):
    seed = row["seed"]
    choices = collection.correction.promotion._choices(seed, runtime)
    ordinary = first_probe._probe(choices, runtime)
    model, record = checkpoint._choose(choices, runtime, use_model=True, require_checkpoint=False)
    if record is None:
        model_arm = _model_result(seed, ordinary, choices, first, output, audit=audit)
        return {**row, "route": peak.MODEL, "won": model_arm["outcome"]["solved"], "checkpoint_reached": False,
                "checkpoint_exit": model.phase, "continue_model": model_arm}, None
    if replace(model, intermediate=[]) != ordinary:
        raise ValueError(f"the paired checkpoint changed the ordinary model continuation on {seed}")
    model_arm = _model_result(seed, model, choices, first, output, audit=audit)
    stopped, captured = checkpoint._choose(choices, runtime, use_model=False)
    if (captured != record or stopped.phase != "finalist_probe_stop" or stopped.second or stopped.result is not None
            or (stopped.spent, stopped.expanded) != record[2:]):
        raise ValueError(f"the original route received additional model work on {seed}")
    root_cap = limits.TOTAL - stopped.spent
    original = root_queue.resume(root_cap, on_pause=None)
    if audit and solve(board, root_cap, INITIAL_DEPTH, collapse_symmetries=True) != original:
        raise ValueError(f"charged original continuation differs from independent capped search on {seed}")
    root_expanded = stopped.expanded + original.expanded_nodes
    if root_cap != checkpoint.ROOT_CAP or not root_expanded <= limits.TOTAL:
        raise ValueError(f"the two routes did not respect the whole-deal budget on {seed}")
    root_outcome = collection._head(original)
    if original.solved:
        saved = _arm(seed, original, output, "original_after_finalist_probes.json", root_cap, INITIAL_DEPTH)
        root_outcome["trace"] = saved["trace"]
    observations = (record[0], first_probe.FIRST_PROBE_ALLOCATION, sum(probe.result.expanded_nodes for probe in record[0]))
    early = first_probe._signals(seed, choices, observations, runtime, audit=audit)
    finalists = checkpoint._signals(seed, choices, record, runtime, audit=audit)
    if ([sample["index"] for sample in finalists["finalists"]] != model_arm["finalists"]
            or len(early["openings"]) != OPENING_CANDIDATE_LIMIT):
        raise ValueError(f"the paired signal changed the model shortlist or promotion on {seed}")
    return {**row, "route": peak.MODEL, "won": model_arm["outcome"]["solved"], "checkpoint_reached": True,
            "finalist_checkpoint_allocated": stopped.spent, "finalist_checkpoint_expanded": stopped.expanded,
            "continue_model": model_arm, "switch_to_root": {"root_cap": root_cap, "total_allocated": stopped.spent + root_cap,
                                                          "total_expanded": root_expanded, "outcome": root_outcome}}, {
        "seed": seed, "root_pause": root_snapshot, "first_probe": early, "finalist_probe": finalists}


def _case(seed, runtime, output, *, audit):
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    first, root_queue = solve_with_continuation(
        board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
        on_pause=pauses.append, pause_frontier_limit=queue_features.COUNT,
    )
    if bool(pauses) != (root_queue is not None) or len(pauses) > 1:
        raise ValueError(f"the first-stage search and queue disagree on {seed}")
    snapshot = queue_features._pause_record(seed, first, stats, pauses[0]) if pauses else None
    if audit:
        fixed_stats, fixed_pauses = FoundationStats(), []
        fixed, _ = solve_with_continuation(
            board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=fixed_stats,
            on_pause=fixed_pauses.append,
        )
        fixed_snapshot = queue_features._pause_record(seed, fixed, fixed_stats, fixed_pauses[0]) if fixed_pauses else None
        if fixed != first or fixed_stats != stats or fixed_snapshot != snapshot:
            raise ValueError(f"the original route did not match independent root pause and progress on {seed}")
    row = {"seed": seed, "first": collection._head(first), "peak_cards": stats.peak_cards,
           "first_peak_expansion": stats.first_peak_expansion}
    if root_queue is None:
        return {**row, "route": FIRST, "won": first.solved}, None
    if tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=peak.WINDOW):
        original = root_queue.resume(limits.TOTAL, on_pause=None)
        if audit and solve(board, limits.TOTAL, INITIAL_DEPTH, collapse_symmetries=True) != original:
            raise ValueError(f"the unchanged original route differs from independent capped search on {seed}")
        return {**row, "route": peak.CONTINUE, "won": original.solved, "root": collection._head(original)}, None
    return _pair(row, board, first, root_queue, snapshot, runtime, output, audit=audit)


def _summary(rows):
    paired = [row for row in rows if row.get("checkpoint_reached")]
    unpaired = [row["seed"] for row in rows if row.get("checkpoint_reached") is False]
    outcomes = {(True, True): "both_win", (True, False): "model_only", (False, True): "root_only", (False, False): "neither_wins"}
    groups = {name: [] for name in outcomes.values()}
    for row in paired:
        model, root = row["continue_model"]["outcome"]["solved"], row["switch_to_root"]["outcome"]["solved"]
        groups[outcomes[model, root]].append(row["seed"])
    return {"routes": dict(Counter(row["route"] for row in rows)),
            "incumbent_wins": sum(row["won"] for row in rows),
            "incumbent_wins_by_route": dict(Counter(row["route"] for row in rows if row["won"])),
            "paired_model_branches": len(paired), "model_branches_without_checkpoint": unpaired,
            "paired_outcomes": groups, "paired_outcome_counts": {name: len(seeds) for name, seeds in groups.items()}}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    runtime, reserved, refs = _inputs(proof, target)
    _, (_, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=audit)
    rows, signals = [], []
    for seed in DEALS:
        row, signal = _case(seed, runtime, output, audit=audit)
        rows.append(row)
        if signal is not None:
            signals.append(signal)
        if len(rows) % 50 == 0:
            print(f"checked {len(rows)}/{len(DEALS)} new deals and collected {len(signals)} route pairs", file=sys.stderr, flush=True)
    summary = _summary(rows)
    if len(signals) != summary["paired_model_branches"] or set(DEALS) & set(reserved):
        raise ValueError("the signal and paired-label inventories disagree")
    dataset = output / DATASET
    write_jsonl(dataset, signals)
    refs["paired_route_signals"] = _reference(dataset, dataset.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "training_deals": DEALS, "excluded_observation_deals": reserved,
            "summary": summary, "cases": rows}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical paired training archives")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_finalist_gates"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (primary.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the paired winning trace inventory changed")
        for name in {Path(primary.name), Path(DATASET), *traces}:
            main = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent route labels or checkpoint evidence changed {name}")
    summary = report["summary"]
    pairs = summary["paired_model_branches"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "first_stages_reproduced": len(report["cases"]), "routes_reproduced": summary["routes"],
            "paired_model_routes_reproduced": pairs, "charged_root_routes_reproduced": pairs,
            "first_probe_results_reproduced": pairs * OPENING_CANDIDATE_LIMIT,
            "finalist_probe_snapshots_reproduced": pairs * checkpoint.FINALIST_COUNT, "winning_traces_reproduced": len(traces),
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
            report = _run(args.verification.resolve(), target.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paired route training collection failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
