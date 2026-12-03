"""Add 8101–8450 promotion labels and plan isolated third-slot fitting folds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_narrow_window_finalist_labels as finalist
from benchmarks import build_narrow_window_promotion_labels as recent
from benchmarks import build_opening_finalist_40_labels as label_files
from benchmarks import compare_joint_rank_paused_routes as first_stage
from benchmarks import compare_routed_refreshed_opening_heads as historical
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from opening_probe_search import OPENING_CANDIDATE_LIMIT


SETTINGS = {**recent.SETTINGS, "folds": 4,
            "fold_strata": ["current_third_slot_only", "new_third_slot_coverage", "other_pairs", "no_pairs"],
            "strata_tie_break": "seed_order", "fold_assignment": "round_robin_across_ordered_strata"}
EARLY_FILE = "early_fit_promotion_pauses.jsonl"


def _older_inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    rows = report["cases"]
    if (
        report["deals"] != historical.DEALS or report["settings"] != historical.SETTINGS
        or report["reserved_validation_deals"] != historical.RESERVED
        or [row["seed"] for row in rows] != historical.DEALS
        or receipt["observed_controls_reproduced"] != len(rows) or receipt["reservation_disjointness_verified"] is not True
    ):
        raise ValueError("expected all independently verified 8101–8450 historical controls")
    early = [(source, row["seed"], row["methods"][historical.CONTROL], {}) for row in rows
             if row["methods"][historical.CONTROL]["first_stage"]["first_stage_reason"] == "max_nodes_exceeded"]
    if any(trial["route"] == "first_stage" for _, _, trial, _ in early):
        raise ValueError("an archived first-stage pause did not enter a fallback route")
    return early, evidence


def _read_partition(source, name, partition):
    path, raw = read_file_reference(source, partition["labels"])
    if path.resolve() != (source.parent / f"{name}_promotion_pauses.jsonl").resolve():
        raise ValueError("the inherited labels must come from their verified partition file")
    grouped = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        grouped[row["seed"]].append(row)
        if row["outcome"]["solved"]:
            read_file_reference(source, row["outcome"]["trace"])
    if list(grouped) != [row["seed"] for row in partition["cases"]] or any(
        len(rows) != OPENING_CANDIDATE_LIMIT or len({row["index"] for row in rows}) != OPENING_CANDIDATE_LIMIT
        for rows in grouped.values()
    ):
        raise ValueError("an inherited seed or shortlist differs from the archive")
    paired = [(rows, recent._promoted(rows)) for rows in grouped.values()]
    if {**recent._summary(paired), "source_deals": partition["source_deals"], "labels": partition["labels"]} != partition:
        raise ValueError("the inherited promotions or pair counts cannot be reconstructed")
    return paired, path, raw


def _inputs(older_proof, recent_proof, target):
    earlier, old_ref = _older_inputs(older_proof, target)
    source, report, evidence = _archive(recent_proof, target, summary_key="summary_independently_recounted")
    late_proof, _ = read_file_reference(source, report["inputs"]["later_finalist_probes"]["verification"])
    models, readout, groups, refs = recent._inputs(late_proof, source)
    receipt = json.loads(recent_proof.read_bytes())
    parts = report["partitions"]
    if (
        report["inputs"] != refs or report["settings"] != recent.SETTINGS or report["reserved_validation_deals"] != finalist.RESERVED
        or set(parts) != set(finalist.PARTITIONS)
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["terminal_labels_reproduced"] != sum(part["candidates"] for part in parts.values())
        or receipt["first_probe_snapshots_reproduced"] != receipt["terminal_labels_reproduced"]
        or receipt["review_promotions_matched"] != len(groups["review"])
    ):
        raise ValueError("expected the independently verified 910-node label partitions")
    inherited, references = {}, {}
    for name in finalist.PARTITIONS:
        part = parts[name]
        if part["source_deals"] != finalist.PARTITIONS[name] or [row["seed"] for row in part["cases"]] != [case[0] for case in groups[name]]:
            raise ValueError("a verified fitting or review seed inventory changed")
        inherited[name], path, raw = _read_partition(source, name, part)
        references[name] = _reference(path, raw, target)
    old, fit, review, reserved = map(set, (historical.DEALS, *finalist.PARTITIONS.values(), finalist.RESERVED))
    if len(old | fit | review | reserved) != sum(map(len, (old, fit, review, reserved))):
        raise ValueError("historical fitting, observation or reserved seed ranges overlap")
    checkpoint, payload = read_file_reference(source, refs["encoder_checkpoint"])
    refs = {"early_observed_controls": old_ref, "later_promotion_labels": evidence,
            "encoder_checkpoint": _reference(checkpoint, payload, target)}
    return models, readout, earlier, inherited, references, refs


def _third_only(row):
    return not row["protected_winning_indices"] and row["baseline_promoted"][2] in row["winning_indices"]


def _folds(rows):
    all_seeds = {row["seed"] for row in rows}
    paired = {row["seed"]: len(row["third_slot"]["pairs"]) for row in rows if row["third_slot"]["pairs"]}
    current_only = {row["seed"] for row in rows if _third_only(row)}
    added = {row["seed"] for row in rows if row["third_slot_can_add_deal_coverage"]}
    if not (current_only | added) <= paired.keys() or current_only & added:
        raise ValueError("third-slot coverage and supervised pairs are inconsistent")
    count = SETTINGS["folds"]
    ordered = [*sorted(current_only), *sorted(added), *sorted(paired.keys() - current_only - added),
               *sorted(all_seeds - paired.keys())]
    if len(paired) < count:
        return {"ready": False, "pair_seeds": len(paired), "folds": []}
    folds, covered = [], set()
    for index in range(count):
        validation = set(ordered[index::count])
        pair_seeds = sorted(validation & paired.keys())
        if validation & covered or not pair_seeds:
            raise ValueError("the proposed folds repeat a seed or lack third-slot validation supervision")
        folds.append({"fold": index + 1, "validation_seeds": sorted(validation), "training_seeds": sorted(all_seeds - validation),
                      "validation_pair_seeds": pair_seeds, "validation_pairs": sum(paired[seed] for seed in pair_seeds),
                      "validation_current_third_only_seeds": sorted(validation & current_only),
                      "validation_third_slot_gain_seeds": sorted(validation & added)})
        covered.update(validation)
    if covered != all_seeds:
        raise ValueError("the proposed folds did not cover all historical fitting seeds")
    return {"ready": True, "pair_seeds": len(paired), "folds": folds}


def _collect(older_proof, recent_proof, output, target, *, fixed):
    models, readout, earlier, inherited, references, refs = _inputs(older_proof, recent_proof, target)
    labeled = []
    for stage in earlier:
        if fixed:
            first_stage._audit_first_stage(stage)
        _, seed, _, _ = stage
        labeled.append(recent._case((seed, None, None, None), models, readout, output, fixed=fixed))
        if len(labeled) % 10 == 0 or len(labeled) == len(earlier):
            print(f"labeled {len(labeled)}/{len(earlier)} earlier first-stage pauses", file=sys.stderr, flush=True)
    path = output / EARLY_FILE
    write_jsonl(path, (row for rows, _ in labeled for row in rows))
    early_ref = _reference(path, path.read_bytes(), output / "comparison.json")
    early = {"source_deals": historical.DEALS, "labels": early_ref, **recent._summary(labeled)}
    merged = recent._summary(labeled + inherited["fit"])
    plan = _folds(merged["cases"])
    merged["current_third_only_seeds"] = [row["seed"] for row in merged["cases"] if _third_only(row)]
    return {"inputs": refs, "settings": SETTINGS, "early_fit": early,
            "fit": {**merged, "source_deals": historical.DEALS + finalist.PARTITIONS["fit"],
                    "label_sources": [early_ref, references["fit"]]},
            "review": {**recent._summary(inherited["review"]), "source_deals": finalist.PARTITIONS["review"],
                       "labels": references["review"]},
            "reserved_validation_deals": finalist.RESERVED, "fold_plan": plan}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical expansion reports")
    report = json.loads(raw)
    older, recent_proof = (read_file_reference(comparison, report["inputs"][name]["verification"])[0]
                           for name in ("early_observed_controls", "later_promotion_labels"))
    with TemporaryDirectory(dir=comparison.parent) as folder:
        rebuilt = Path(folder)
        if _collect(older, recent_proof, rebuilt, comparison, fixed=True) != report:
            raise ValueError("the independent historical pauses, labels or fitting folds differ")
        paths = label_files._artifacts(rebuilt)
        if any(label_files._artifacts(root) != paths for root in (comparison.parent, duplicate.parent)):
            raise ValueError("the independent reproduction has a different artifact inventory")
        for relative in paths:
            primary, copy = comparison.parent / relative, duplicate.parent / relative
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (rebuilt / relative).read_bytes():
                raise ValueError(f"could not reproduce the exact historical output: {relative}")
    early = report["early_fit"]
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "reservation_disjointness_verified": True,
            "early_first_stages_reproduced": early["pause_deals"], "early_terminal_labels_reproduced": early["candidates"],
            "early_winning_traces_reproduced": early["winning_candidates"],
            "inherited_labels_recounted": report["fit"]["candidates"] - early["candidates"] + report["review"]["candidates"],
            "folds_recounted": len(report["fold_plan"]["folds"]), "byte_identical_files": len(paths) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--early-verification", type=Path, help="verified 8101–8450 controls")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--later-verification", type=Path, help="verified 8451–8800 20-node promotion labels")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if (args.early_verification is None) != (args.later_verification is None):
        parser.error("--early-verification and --later-verification must be supplied together")
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.early_verification is not None:
            output.mkdir(parents=True, exist_ok=False)
            target = comparison
            result = _collect(args.early_verification.resolve(), args.later_verification.resolve(), output, target, fixed=False)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"historical promotion label expansion failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
