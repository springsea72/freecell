"""Extend the measured single-partner replacement labels to the fifth training block."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_expanded_promotion_readouts as promotion
from benchmarks import measure_routed_partner_replacements as prior
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import OPENING_CANDIDATE_LIMIT


extension = promotion.extension
CONTROL = promotion.CONTROL
SETTINGS = {
    "prior": prior.SETTINGS, "extended_labels": extension.SETTINGS, "budget": extension.limits.TOTAL,
    "block": [promotion.BLOCKS[-1][0], promotion.BLOCKS[-1][-1]],
    "labels": "whole_deal_outcome_and_original_frozen_leader_under_one_replacement",
    "observation_usage": "none",
}


def _inputs(proof, history_proof, target):
    latest_path, latest, latest_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    history_path, history, history_ref = _archive(history_proof, target, summary_key="training_reservation_disjointness_verified")
    latest_receipt, history_receipt = (json.loads(path.read_bytes()) for path in (proof, history_proof))
    _, _, old_promotion = _linked_archive(
        latest_path, latest["inputs"]["verified_original_promotion"], target, summary_key="training_reservation_disjointness_verified")
    _, _, historical_promotion = _linked_archive(
        history_path, history["inputs"]["verified_promotion_readouts"], target, summary_key="training_reservation_disjointness_verified")
    if old_promotion != historical_promotion:
        raise ValueError("the historical replacement study used another original promotion archive")
    source, labels, label_ref = _linked_archive(
        latest_path, latest["inputs"]["verified_new_opportunities"], target, summary_key="training_reservation_disjointness_verified")
    label_proof, _ = read_file_reference(latest_path, latest["inputs"]["verified_new_opportunities"]["verification"])
    label_receipt = json.loads(label_proof.read_bytes())
    gate_proof, _ = read_file_reference(source, labels["inputs"]["verified_expanded_gates"]["verification"])
    _, cohorts, old_inventory, runtime, reserved, _ = extension._inputs(gate_proof, target)
    signals = {row["seed"]: signal for row, signal in cohorts}
    new = {row["seed"]: row for row in labels["cases"]}
    evaluated = {row["seed"]: row for row in latest["blocks"][-1]["cases"]}
    history_rows = [row for block in history["blocks"] for row in block["cases"]]
    if (latest["settings"] != promotion.SETTINGS or history["settings"] != prior.SETTINGS or labels["settings"] != extension.SETTINGS
            or any(item["excluded_observation_deals"] != reserved for item in (latest, history, labels))
            or list(new) != [row["seed"] for row in labels["cases"]] or list(new) != list(signals) or list(new) != list(evaluated)
            or list(new) != sorted(set(new)) or not set(new) <= set(promotion.BLOCKS[-1])
            or set(new) & (set(reserved) | {row["seed"] for row in history_rows})
            or [row["seed"] for row in history_rows] != [row["seed"] for row in old_inventory]
            or latest_receipt["held_out_deals_reproduced"] != len(new) + len(history_rows)
            or latest_receipt["held_out_blocks_reproduced"] != len(promotion.BLOCKS)
            or label_receipt["candidate_limits_reproduced"] != OPENING_CANDIDATE_LIMIT * len(new)
            or history_receipt["reproduced_incumbent_runs"] != len(history_rows)
            or history_receipt["reproduced_replacement_runs"] != sum(len(row["trials"]) for row in history_rows)
            or history_receipt["reproduced_blocks"] != len(history["blocks"])
            or any(not item["byte_identical_reproduction"] or item["observation_deals_used"] is not False
                   for item in (latest_receipt, history_receipt, label_receipt))
            or history["summary"] != prior._summary(history_rows)):
        raise ValueError("expected the verified old replacements and new model-only cohort with disjoint seeds")
    for trial_row, inventory in zip(history_rows, old_inventory, strict=True):
        control = trial_row["incumbent"]
        if (trial_row["shortlist"] != [row["index"] for row in inventory["candidates"]]
                or control["selected"] != inventory["incumbent"] or prior._solved(control) != inventory["incumbent_won"]):
            raise ValueError(f"the prior baseline was changed on {trial_row['seed']}")
    refs = {"verified_expanded_promotion": latest_ref, "verified_historical_replacements": history_ref,
            "verified_new_opportunities": label_ref}
    return source, new, evaluated, signals, history_rows, runtime, reserved, labels["summary"]["promotion_misses"], refs


def _case(source, row, signal, evaluated, runtime, target, *, audit):
    seed = row["seed"]
    choices = promotion.promotion._choices(seed, runtime)
    archived, records, _, leader = promotion._capture_new(source, row, signal, choices, runtime, target, audit=audit)
    archived["shortlist"] = [sample["index"] for sample in records]
    if leader != evaluated["frozen_leader"] or row["original_queue"]["solved"] != evaluated["continued_root_solved"]:
        raise ValueError(f"paired route or promotion lead changed on {seed}")
    result = prior._case(seed, archived, evaluated, records, runtime, target, audit=audit)
    roster = result["incumbent"]["finalists"]
    if (prior._solved(result["incumbent"]) != evaluated["methods"][CONTROL]["outcome"]["solved"]
            or len({tuple(trial["requested_roster"]) for trial in result["trials"]}) != len(result["trials"])):
        raise ValueError(f"the replacement plans or the incumbent result do not match on {seed}")
    first_expanded = row["first"]["expanded_nodes"]
    for trial in (result["incumbent"], *result["trials"]):
        if (trial["phase"] != "continuation" or trial["limit"] != int(promotion.CAP)
                or not first_expanded + trial["expanded"] <= FIRST_STAGE_NODES + trial["allocated"] == extension.limits.TOTAL):
            raise ValueError(f"a replacement changed the overall search budget on {seed}")
        if trial["finalists"][0] != roster[0] or len(trial["finalists"]) != len(roster):
            raise ValueError(f"a replacement changed the protected slot or finalist width on {seed}")
    for trial in result["trials"]:
        if trial["finalists"] != trial["requested_roster"]:
            raise ValueError(f"a replacement did not reach exactly the requested three finalists on {seed}")
    return {**result, "first_stage_expanded": first_expanded, "continued_root_solved": row["original_queue"]["solved"]}


def _change(trial):
    return {key: trial[key] for key in ("slot", "incoming", "outgoing", "retained_partner", "finalists", "covered", "selected")}


def _diagnosis(rows, misses):
    by_seed = {row["seed"]: row for row in rows}
    return {
        "original_promotion_misses": [
            {"seed": seed, "coverage_repairs": sum(trial["labels"]["adds_coverage"] for trial in by_seed[seed]["trials"]),
             "winning_replacements": [_change(trial) for trial in by_seed[seed]["trials"] if trial["labels"]["adds_win"]]}
            for seed in misses
        ],
        "incumbent_win_losses": [
            {"seed": row["seed"], "original_selection": row["incumbent"]["selected"], "replacements": [
                {**_change(trial), "original_winner_still_promoted": trial["labels"]["preserves_incumbent_win_path"]}
                for trial in row["trials"] if trial["labels"]["loses_win"]
            ]}
            for row in rows if prior._solved(row["incumbent"])
        ],
    }


def _run(proof, history_proof, target, *, audit=False):
    source, new, evaluated, signals, old, runtime, reserved, misses, refs = _inputs(proof, history_proof, target)
    _, (_, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed, row in new.items():
        rows.append(_case(source, row, signals[seed], evaluated[seed], runtime, target, audit=audit))
        if len(rows) % 10 == 0 or len(rows) == len(new):
            print(f"replayed {len(rows) * 10} single-partner replacements on {len(rows)} new deals", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "cases": rows,
            "summary": prior._summary(rows), "original_blocks_summary": prior._summary(old),
            "all_training_blocks_summary": prior._summary([*old, *rows]), "diagnosis": _diagnosis(rows, misses)}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical new replacement labels")
    refs = json.loads(raw)["inputs"]
    proof, _ = read_file_reference(primary, refs["verified_expanded_promotion"]["verification"])
    historical, _ = read_file_reference(primary, refs["verified_historical_replacements"]["verification"])
    rebuilt = _run(proof, historical, primary, audit=True)
    with TemporaryDirectory(dir=primary.parent) as directory:
        output = Path(directory) / primary.name
        write_json(output, rebuilt)
        if output.read_bytes() != raw:
            raise ValueError("independent capped searches changed the replacement report")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "reproduced_incumbent_runs": rebuilt["summary"]["model_routed_deals"],
            "reproduced_replacement_runs": rebuilt["summary"]["substitutions"],
            "historical_replacement_labels_compared": rebuilt["original_blocks_summary"]["substitutions"],
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--historical-verification", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.historical_verification is None):
        parser.error("--historical-verification is required with --verification")
    primary = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = primary
            target.parent.mkdir(parents=True, exist_ok=False)
            data = _run(args.verification.resolve(), args.historical_verification.resolve(), target)
        else:
            target = primary.with_name("verification.json")
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"expanded partner replacement measurement failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
