"""Label every shortlisted opening at the incumbent finalist budget on the fifth training block."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_finalist_route_training as extension
from benchmarks import compare_expanded_finalist_route_gates as expanded
from benchmarks import measure_routed_opening_opportunities as historical
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, paused_opening_node
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


checkpoint, first_probe, collection, peak = extension.checkpoint, extension.first_probe, extension.collection, extension.peak
limits = checkpoint.limits
CAP, SECOND = checkpoint.backup.limits.CAP, checkpoint.backup.limits.PROBE
SETTINGS = {
    "sources": extension.SETTINGS, "candidate_cap": CAP, "charged_root_cap": checkpoint.ROOT_CAP,
    "candidate_trial": "each_original_shortlist_candidate_independently_capped",
    "comparison": "actual_promotion_and_selection_with_charged_original_queue",
    "observation_usage": "none",
}


def _inputs(proof, target):
    gate_path, gate, gate_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    gate_receipt = json.loads(proof.read_bytes())
    source, paired, paired_ref = _linked_archive(
        gate_path, gate["inputs"]["verified_extended_route_labels"], target, summary_key="training_reservation_disjointness_verified")
    paired_proof, _ = read_file_reference(gate_path, gate["inputs"]["verified_extended_route_labels"]["verification"])
    receipt = json.loads(paired_proof.read_bytes())
    old_proof, _ = read_file_reference(source, paired["inputs"]["verified_finalist_gates"]["verification"])
    runtime, reserved, _ = extension._inputs(old_proof, target)
    old_route_path, old_routes, old_route_ref = _linked_archive(
        source, paired["inputs"]["verified_finalist_routes"], target, summary_key="training_reservation_disjointness_verified")
    _, inventory, inventory_ref = _linked_archive(
        old_route_path, old_routes["inputs"]["verified_route_outcomes"], target, summary_key="training_reservation_disjointness_verified")
    by_seed = {row["seed"]: row for row in old_routes["cases"]}
    prior = []
    for row in inventory["cases"]:
        known = by_seed[row["seed"]]
        charged = known["switch_to_root"]["outcome"]
        if (row["original_queue"]["solved"] != charged["solved"]
                or row["incumbent"] != known["continue_model"]["selected"]
                or row["incumbent_won"] != known["continue_model"]["outcome"]["solved"]):
            raise ValueError(f"the historical root and candidate labels changed on {row['seed']}")
        prior.append({**row, "original_queue": charged})
    signal_path, signals_raw = read_file_reference(source, paired["inputs"]["paired_route_signals"])
    signals = [json.loads(line) for line in signals_raw.splitlines()]
    rows = [row for row in paired["cases"] if row["route"] == peak.MODEL]
    held = [row["seed"] for row in gate["blocks"][-1]["cases"]]
    seeds = [row["seed"] for row in rows]
    if (gate["settings"] != expanded.SETTINGS or paired["settings"] != extension.SETTINGS
            or old_routes["settings"] != checkpoint.SETTINGS or inventory["settings"] != historical.SETTINGS
            or gate["excluded_observation_deals"] != reserved or paired["excluded_observation_deals"] != reserved
            or old_routes["excluded_observation_deals"] != reserved or inventory["excluded_observation_deals"] != reserved
            or paired["training_deals"] != extension.DEALS or [row["seed"] for row in paired["cases"]] != extension.DEALS
            or set(extension.DEALS) & (set(reserved) | by_seed.keys()) or [row["seed"] for row in prior] != list(by_seed)
            or seeds != [signal["seed"] for signal in signals] or seeds != held
            or any(not row["checkpoint_reached"] or row["continue_model"]["terminal_cap"] != CAP
                   or row["switch_to_root"]["root_cap"] != checkpoint.ROOT_CAP for row in rows)
            or gate_receipt["held_out_deals_reproduced"] != len(prior) + len(rows)
            or receipt["paired_model_routes_reproduced"] != len(rows) or receipt["charged_root_routes_reproduced"] != len(rows)
            or any(not proof["byte_identical_reproduction"] or proof["observation_deals_used"] is not False for proof in (gate_receipt, receipt))):
        raise ValueError("expected the five disjoint cohorts and verified model branches in the added training block")
    return source, zip(rows, signals, strict=True), prior, runtime, reserved, {
        "verified_expanded_gates": gate_ref, "verified_new_paired_routes": paired_ref, "verified_historical_inventory": inventory_ref,
        "verified_historical_charged_routes": old_route_ref,
        "paired_route_signals": _reference(signal_path, signals_raw, target),
    }


def _finalists(seed, choices, signals, runtime):
    def preserve(first, finalists, allocated, expanded_nodes):
        early = (first, first_probe.FIRST_PROBE_ALLOCATION, sum(probe.result.expanded_nodes for probe in first))
        if first_probe._signals(seed, choices, early, runtime, audit=False) != signals["first_probe"]:
            raise ValueError(f"the live 20-node shortlist differs from the archived candidates on {seed}")
        if checkpoint._signals(seed, choices, (first, finalists, allocated, expanded_nodes), runtime) != signals["finalist_probe"]:
            raise ValueError(f"the live promotion or 40-node state differs from the archived candidates on {seed}")
        return True

    return first_probe._probe(choices, runtime, finalist_decision=preserve, pause_at_finalists=True)


def _check_resumed(choice, first, finalist, continuations, fixed):
    if finalist is None:
        pauses = []
        result, queue = solve_with_continuation(
            choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True, on_pause=pauses.append,
        )
        if result != first.result or paused_opening_node(result, pauses) != (first.pending, first.source):
            raise ValueError("a non-finalist did not reproduce its original first-probe pause")
    else:
        result, queue = finalist.result, continuations.get(first.position)
    resumed = result if queue is None else queue.resume(CAP, on_pause=None)
    if resumed != fixed:
        raise ValueError("the independent fixed cap differs from the resumed opening queue")


def _label(seed, choice, first, finalist, paused, incumbent, reference, source, output, *, audit):
    target = output / "comparison.json"
    fixed = solve(choice.board, CAP, PROBE_DEPTH, collapse_symmetries=True)
    if audit:
        _check_resumed(choice, first, finalist, paused.finalist_continuations, fixed)
    outcome = collection._head(fixed)
    if choice.index == incumbent:
        reference_trace = limits._compare_outcome(fixed, reference["outcome"], source, target, opening=choice.move)
        if reference_trace is not None:
            outcome["trace"] = reference_trace
    elif fixed.solved:
        outcome["trace"] = _arm(seed, fixed, output, f"opening_{choice.index}.json", CAP, PROBE_DEPTH, opening=choice.move)["trace"]
    row = {"index": choice.index, "position": first.position + 1, "promoted": finalist is not None,
           "selected": choice.index == incumbent, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class,
           "outcome": outcome}
    if finalist is not None:
        recorded = collection.snapshots._pending_record(finalist.pending, finalist.source)
        row["terminal_probe"] = {"snapshot": collection.snapshots._snapshot(recorded, finalist.pending, finalist.result),
                                 "joint_score": finalist.value, "result": collection._head(finalist.result)}
    return row


def _case(source, archived, signals, runtime, output, *, audit):
    seed = archived["seed"]
    target = output / "comparison.json"
    choices = collection.correction.promotion._choices(seed, runtime)
    paused = _finalists(seed, choices, signals, runtime)
    model, root_arm = archived["continue_model"], archived["switch_to_root"]
    finalist_indices = [choices[probe.position].index for probe in paused.second]
    if (len(choices) != OPENING_CANDIDATE_LIMIT or paused.phase != "finalist_pause" or paused.limit != SECOND
            or len(paused.second) != checkpoint.FINALIST_COUNT or finalist_indices != model["finalists"]
            or choices[paused.chosen].index != model["selected"]):
        raise ValueError(f"the original shortlist, promotion or finalist selection changed on {seed}")
    by_position = {probe.position: probe for probe in paused.second}
    rows = [_label(seed, choices[first.position], first, by_position.get(first.position), paused,
                   model["selected"], model, source, output, audit=audit) for first in paused.first]
    selected = next(row for row in rows if row["selected"])
    incumbent_result = selected["outcome"]
    total = FIRST_STAGE_NODES + paused.spent + CAP - SECOND
    expanded_nodes = (archived["first"]["expanded_nodes"] + paused.expanded + incumbent_result["expanded_nodes"]
                      - paused.result.expanded_nodes)
    if (total != model["total_allocated"] or total != limits.TOTAL or expanded_nodes != model["total_expanded"]
            or incumbent_result["solved"] != archived["won"]):
        raise ValueError(f"the incumbent's full budget or the selected candidate outcome changed on {seed}")
    root = root_arm["outcome"]
    if audit:
        fixed_root = solve(FreeCellGame(seed=seed), root_arm["root_cap"], INITIAL_DEPTH, collapse_symmetries=True)
        limits._compare_outcome(fixed_root, root, source, target)
    root_evidence = limits.peak._rebase_trace(root, source, target)
    return {"seed": seed, "first": archived["first"], "first_peak_expansion": archived["first_peak_expansion"],
            "incumbent": model["selected"], "incumbent_won": archived["won"], "original_queue": root_evidence,
            "finalists": finalist_indices, "candidates": rows}


def _summary(rows):
    summary = historical._summary(rows)
    candidates = [candidate for row in rows for candidate in row["candidates"]]
    summary.update(candidates=len(candidates), promoted_candidates=sum(row["promoted"] for row in candidates),
                   winning_candidates=sum(row["outcome"]["solved"] for row in candidates),
                   promoted_winning_candidates=sum(row["promoted"] and row["outcome"]["solved"] for row in candidates),
                   any_candidate_win=[row["seed"] for row in rows if any(item["outcome"]["solved"] for item in row["candidates"])])
    return summary


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    source, cohorts, prior, runtime, reserved, refs = _inputs(proof, target)
    _, (_, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for archived, signals in cohorts:
        rows.append(_case(source, archived, signals, runtime, output, audit=audit))
        if len(rows) % 10 == 0:
            print(f"verified {len(rows) * OPENING_CANDIDATE_LIMIT} candidate labels on {len(rows)} deals", file=sys.stderr, flush=True)
    print(f"verified all {len(rows) * OPENING_CANDIDATE_LIMIT} candidate labels", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "training_deals": extension.DEALS, "excluded_observation_deals": reserved,
            "summary": _summary(rows), "original_blocks_summary": _summary(prior), "all_training_blocks_summary": _summary(prior + rows),
            "cases": rows}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical candidate-label comparisons")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_expanded_gates"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (primary.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the new independent candidate trace inventory changed")
        for name in {Path(primary.name), *traces}:
            main = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent candidate searches or winning traces changed {name}")
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "model_branches_reproduced": len(report["cases"]), "candidate_limits_reproduced": summary["candidates"],
            "promoted_queues_reproduced": summary["promoted_candidates"],
            "unpromoted_queues_reproduced": summary["candidates"] - summary["promoted_candidates"],
            "charged_root_routes_reproduced": len(report["cases"]), "new_winning_traces_reproduced": len(traces),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    primary = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = primary
            report = _run(args.verification.resolve(), target.parent)
        else:
            target = primary.with_name("verification.json")
            if same_file_path(target, args.compare_to) or same_file_path(target, primary):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"expanded opening opportunity measurement failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
