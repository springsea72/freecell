"""Bind two-stage terminal snapshots to the verified 910-node labels on all five training blocks."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_extended_partner_gate_fits as gates
from benchmarks import measure_extended_opening_opportunities as inventory
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from opening_fusion import score_opening_states, score_opening_states_with_readout
from opening_probe_search import OPENING_CANDIDATE_LIMIT, score_joint_opening_finalists
from trace_io import move_to_dict, verify_trace


STAGES = (inventory.checkpoint.FINALIST_CAP, inventory.SECOND)
EARLY, LATE = (str(stage) for stage in STAGES)
CAP = inventory.CAP
collection, limits = inventory.collection, inventory.limits
DATASET = "terminal_candidates.jsonl"
SETTINGS = {
    "labels": inventory.SETTINGS, "source_folds": gates.SETTINGS["folds"], "stages": list(STAGES),
    "outcome_cap": CAP, "reused": "verified_promoted_snapshots_with_matching_seed_and_opening",
    "new": "resume_each_unpromoted_candidate_through_both_stages",
    "features": "pending_board_and_frozen_value_at_each_stage_plus_current_early_readout",
    "observation_usage": "none",
}


def _inputs(proof, target):
    gate_path, gate, gate_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    gate_receipt = json.loads(proof.read_bytes())
    label_path, labels, label_ref = _linked_archive(
        gate_path, gate["inputs"]["verified_new_opportunities"], target, summary_key="training_reservation_disjointness_verified")
    label_proof, _ = read_file_reference(gate_path, gate["inputs"]["verified_new_opportunities"]["verification"])
    label_receipt = json.loads(label_proof.read_bytes())
    prior_proof, _ = read_file_reference(label_path, labels["inputs"]["verified_expanded_gates"]["verification"])
    _, cohorts, old_labels, runtime, reserved, refs = inventory._inputs(prior_proof, target)
    signal_by_seed = {row["seed"]: signal for row, signal in cohorts}
    old_path, old_inventory, old_ref = _linked_archive(
        label_path, labels["inputs"]["verified_historical_inventory"], target, summary_key="training_reservation_disjointness_verified")
    archived = {}
    for key in ("first_collection", "extended_collection"):
        _, report, ref = _linked_archive(old_path, old_inventory["inputs"][key], target,
                                         summary_key="training_reservation_disjointness_verified")
        if report["settings"] != collection.SETTINGS or report["reserved_validation_deals"] != reserved:
            raise ValueError("the archived panel came from a different verified training partition")
        refs[key] = ref
        archived.update({row["seed"]: row for row in report["cases"] if row["route"] == inventory.peak.MODEL})
    all_labels = [*old_labels, *labels["cases"]]
    held = [row["seed"] for block in gate["blocks"] for row in block["cases"]]
    if (gate["settings"] != gates.SETTINGS or labels["settings"] != inventory.SETTINGS
            or gate["excluded_observation_deals"] != reserved or labels["excluded_observation_deals"] != reserved
            or held != [row["seed"] for row in all_labels] or set(held) & set(reserved) or held != sorted(set(held))
            or list(archived) != [row["seed"] for row in old_labels]
            or list(signal_by_seed) != [row["seed"] for row in labels["cases"]]
            or gate_receipt["held_out_deals_reproduced"] != len(all_labels)
            or label_receipt["candidate_limits_reproduced"] != len(labels["cases"]) * OPENING_CANDIDATE_LIMIT
            or any(not item["byte_identical_reproduction"] or item["observation_deals_used"] is not False
                   for item in (gate_receipt, label_receipt))):
        raise ValueError("expected all five verified candidate cohorts and their disjoint evaluation reservation")
    refs.update({"verified_replacement_gates": gate_ref, "verified_new_candidate_labels": label_ref, "verified_old_candidate_labels": old_ref})
    return old_path, label_path, old_labels, labels, archived, signal_by_seed, runtime, reserved, refs


def _archived_old(row, labels):
    expected = {item["index"]: item for item in labels["candidates"]}
    snapshots = {}
    for sample in row["finalists"]:
        label = expected[sample["index"]]
        if (not label["promoted"] or sample["probe_order"] != label["position"]
                or any(sample[key] != label[key] for key in ("move", "symmetry_class"))
                or sample["outcome"] != {key: value for key, value in label["outcome"].items() if key != "trace"}):
            raise ValueError(f"the archived finalist stage or label changed on {row['seed']}/{sample['index']}")
        snapshots[sample["index"]] = sample["snapshots"]
    return [sample["index"] for sample in row["finalists"]], snapshots


def _archived_new(labels, signals):
    first = signals["first_probe"]["openings"]
    early = {sample["index"]: sample for sample in signals["finalist_probe"]["finalists"]}
    snapshots = {}
    for label, start in zip(labels["candidates"], first, strict=True):
        if any(label[key] != start[key] for key in ("index", "position", "move", "symmetry_class")):
            raise ValueError(f"the archived opening choice changed on {labels['seed']}/{label['index']}")
        if label["promoted"]:
            sample = early[label["index"]]
            if any(label[key] != sample[key] for key in ("position", "move", "symmetry_class")):
                raise ValueError("the two finalists snapshots did not describe the same opening")
            snapshots[label["index"]] = {EARLY: sample["snapshot"], LATE: label["terminal_probe"]["snapshot"]}
    return labels["finalists"], snapshots


def _capture(choice, label, inherited, source, target, *, audit):
    snapshots = inherited
    fixed = label["outcome"]
    if snapshots is not None and any(snapshots[str(stage)] is None for stage in STAGES):
        raise ValueError("an inherited finalist must still have a pending position at both caps")
    if audit or snapshots is None:
        observations, final = collection.snapshots._measure_pauses(choice.board, fixed=False, stages=STAGES, cap=CAP)
        measured = {str(stage): collection.snapshots._snapshot(collection.snapshots._pending_record(node, reason), node, result)
                    for stage, (node, reason, result) in zip(STAGES, observations, strict=True)}
        if snapshots is not None and measured != snapshots:
            raise ValueError("a reused archived board did not reproduce during the continuous search")
        if audit:
            independent, terminal = collection.snapshots._measure_pauses(choice.board, fixed=True, stages=STAGES, cap=CAP)
            if independent != observations or terminal != final:
                raise ValueError("an independently capped search changed the produced board or ending")
        reference = limits._compare_outcome(final, fixed, source, target, opening=choice.move)
        if reference is not None:
            _, payload = read_file_reference(source, fixed["trace"])
            if audit and not verify_trace(json.loads(payload)):
                raise ValueError("the archived candidate win does not replay from the full deal")
        snapshots = measured
    else:
        reference = (None if not fixed["solved"] else _reference(*read_file_reference(source, fixed["trace"]), target))
    if reference is not None:
        fixed = {**fixed, "trace": reference}
    if any(snapshots[str(stage)] is None for stage in STAGES):
        raise ValueError("this collection requires a pending state on each measured cap")
    first, second = snapshots[EARLY], snapshots[LATE]
    delta = {key: second[key] - first[key] for key in ("expanded_nodes", "generated_nodes")}
    if any(delta[key] < 0 for key in delta):
        raise ValueError("the later pause has work counters below the earlier pause")
    return {"index": label["index"], "probe_order": label["position"], "move": label["move"],
            "symmetry_class": label["symmetry_class"], "promoted": label["promoted"], "snapshot_from_archive": inherited is not None,
            "snapshots": {stage: dict(snapshot) for stage, snapshot in snapshots.items()}, "additional_work": delta,
            "outcomes": {str(CAP): fixed}}


def _assign_scores(records, finalists, runtime):
    _, (value, torch, _), early_readout = runtime
    for stage in (EARLY, LATE):
        states = [row["snapshots"][stage]["state"] for row in records]
        for row, score in zip(records, score_opening_states(states, value, torch), strict=True):
            row["snapshots"][stage]["frozen_value"] = score
    before = [row["snapshots"][EARLY]["state"] for row in records]
    for row, score in zip(records, score_opening_states_with_readout(before, value, torch, early_readout), strict=True):
        row["snapshots"][EARLY]["learned_value"] = score
    by_index = {row["index"]: row for row in records}
    promoted = [by_index[index] for index in finalists]
    earlier = score_opening_states_with_readout([row["snapshots"][EARLY]["state"] for row in promoted], value, torch, early_readout)
    later = score_opening_states([row["snapshots"][LATE]["state"] for row in promoted], value, torch)
    positions = [row["probe_order"] for row in promoted]
    scores = score_joint_opening_finalists(positions, earlier, later)
    return promoted[max(range(len(scores)), key=scores.__getitem__)]["index"]


def _case(source, labels, finalists, inherited, runtime, target, *, audit):
    seed = labels["seed"]
    choices = collection.correction.promotion._choices(seed, runtime)
    records = []
    for position, (choice, label) in enumerate(zip(choices, labels["candidates"], strict=True), 1):
        if (choice.index, position, move_to_dict(choice.move), choice.symmetry_class) != (
            label["index"], label["position"], label["move"], label["symmetry_class"],
        ):
            raise ValueError(f"the same candidate coordinate or opening representative was not recovered on {seed}")
        try:
            records.append(_capture(choice, label, inherited.get(choice.index), source, target, audit=audit))
        except ValueError as exc:
            raise ValueError(f"{seed}/{choice.index}: {exc}") from exc
    if len(records) != OPENING_CANDIDATE_LIMIT or inherited.keys() != set(finalists):
        raise ValueError(f"incomplete shortlist or promoted snapshots on {seed}")
    selected = _assign_scores(records, finalists, runtime)
    if selected != labels["incumbent"]:
        raise ValueError(f"the recovered finalist scoring did not match the original selection on {seed}")
    for row in records:
        row.update(seed=seed, selected=row["index"] == selected)
    return records


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    old_path, label_path, old_labels, labels, archived, signals, runtime, reserved, refs = _inputs(proof, target)
    _, (_, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for label_source, block in ((old_path, old_labels), (label_path, labels["cases"])):
        for row in block:
            if row["seed"] in archived:
                finalists, inherited = _archived_old(archived[row["seed"]], row)
            else:
                finalists, inherited = _archived_new(row, signals[row["seed"]])
            rows.extend(_case(label_source, row, finalists, inherited, runtime, target, audit=audit))
            if len(rows) % (25 * OPENING_CANDIDATE_LIMIT) == 0:
                print(f"bound both terminal stages on {len(rows)} candidates", file=sys.stderr, flush=True)
    write_jsonl(output / DATASET, rows)
    refs["terminal_candidates"] = _reference(output / DATASET, (output / DATASET).read_bytes(), target)
    summary = inventory._summary([*old_labels, *labels["cases"]])
    if summary != labels["all_training_blocks_summary"] or summary["candidates"] != len(rows):
        raise ValueError("the reused terminal dataset does not match the known five-block outcomes")
    reused = sum(row["snapshot_from_archive"] for row in rows)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "summary": summary,
            "candidate_snapshots_reused_at_each_stage": reused,
            "candidate_snapshots_collected_at_each_stage": len(rows) - reused,
            "terminal_misses": [
                {"seed": row["seed"], "selected": row["incumbent"],
                 "winning_finalists": [item["index"] for item in row["candidates"] if item["promoted"] and item["outcome"]["solved"]]}
                for row in [*old_labels, *labels["cases"]] if row["seed"] in summary["terminal_misses"]
            ]}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical terminal data manifests")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_replacement_gates"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, DATASET):
            main = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independently capped queues changed {name}")
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "model_branches_reproduced": summary["model_routed_deals"],
            "candidate_limits_reproduced": summary["candidates"], "independent_pauses_reproduced": len(STAGES) * summary["candidates"],
            "reused_candidate_pauses_verified": len(STAGES) * report["candidate_snapshots_reused_at_each_stage"],
            "winning_traces_verified": summary["winning_candidates"],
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
            data = _run(args.verification.resolve(), primary.parent)
        else:
            target = primary.with_name("verification.json")
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"terminal candidate collection failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
