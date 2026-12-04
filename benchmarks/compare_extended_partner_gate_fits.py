"""Fit replacement gates with five blocks and reproduce the four-block control."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_expanded_promotion_readouts as promotion_study
from benchmarks import compare_routed_partner_gate_fits as original
from benchmarks import measure_extended_partner_replacements as extension
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FIRST_STAGE_NODES


supervision, promotion = original.supervision, original.promotion
CONTROL, FEATURES, GATED, FITS = original.CONTROL, original.FEATURES, original.GATED, original.FITS
BLOCKS = promotion_study.BLOCKS
TOTAL = extension.extension.limits.TOTAL
SETTINGS = {
    "original": original.SETTINGS, "extension": extension.SETTINGS,
    "folds": [[block[0], block[-1]] for block in BLOCKS],
    "control": "reproduce_original_four_fits_on_the_same_four_held_out_blocks",
    "qualification": original.SETTINGS["qualification"],
    "observation_usage": "none",
}


def _inputs(proof, original_proof, target):
    source, new, new_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    old_source, old, old_ref = _archive(original_proof, target, summary_key="training_reservation_disjointness_verified")
    receipt, old_receipt = (json.loads(path.read_bytes()) for path in (proof, original_proof))
    _, _, matched = _linked_archive(
        source, new["inputs"]["verified_historical_replacements"], target, summary_key="training_reservation_disjointness_verified")
    _, _, historical = _linked_archive(
        old_source, old["inputs"]["verified_single_partner_outcomes"], target, summary_key="training_reservation_disjointness_verified")
    if matched != historical:
        raise ValueError("the two experiments did not use the same archived replacement labels")
    historical_proof, _ = read_file_reference(old_source, old["inputs"]["verified_single_partner_outcomes"]["verification"])
    catalog, samples, runtime, reserved, _ = original._inputs(historical_proof, target)
    label_source, labels, label_ref = _linked_archive(
        source, new["inputs"]["verified_new_opportunities"], target, summary_key="training_reservation_disjointness_verified")
    signal_path, raw_signals = read_file_reference(label_source, labels["inputs"]["paired_route_signals"])
    signals = {row["seed"]: row for row in map(json.loads, raw_signals.splitlines())}
    label_rows = {row["seed"]: row for row in labels["cases"]}
    current = new["cases"]
    new_seeds = [row["seed"] for row in current]
    fit_path, raw_fits = read_file_reference(old_source, old["inputs"]["fit_parameters"])
    old_folds = json.loads(raw_fits)["folds"]
    old_rows = [row for block in old["blocks"] for row in block["cases"]]
    if (new["settings"] != extension.SETTINGS or old["settings"] != original.SETTINGS
            or any(item["excluded_observation_deals"] != reserved for item in (new, old, labels))
            or set(new_seeds) & (catalog.keys() | set(reserved)) or set(catalog) & set(reserved)
            or new_seeds != sorted(set(new_seeds)) or new_seeds != list(signals) or new_seeds != list(label_rows)
            or not set(new_seeds) <= set(BLOCKS[-1]) or list(catalog) != [row["seed"] for row in old_rows]
            or len(old_folds) != len(BLOCKS) - 1 or old_receipt["held_out_blocks_reproduced"] != len(old_folds)
            or old_receipt["held_out_deals_reproduced"] != len(catalog)
            or old_receipt["live_rosters_reproduced"] != sum(block["unique_live_searches"] for block in old["blocks"])
            or receipt["reproduced_incumbent_runs"] != len(current)
            or receipt["reproduced_replacement_runs"] != sum(len(row["trials"]) for row in current)
            or receipt["historical_replacement_labels_compared"] != sum(len(row["trials"]) for row in catalog.values())
            or any(not item["byte_identical_reproduction"] or item["observation_deals_used"] is not False
                   for item in (receipt, old_receipt))):
        raise ValueError("expected verified, disjoint old and new whole-game replacement cohorts")
    for row in old_rows:
        for trial in row["methods"].values():
            if trial["outcome"] is not None:
                trial["outcome"] = extension.extension.limits.peak._rebase_trace(trial["outcome"], old_source, target)
    refs = {"verified_extended_replacements": new_ref, "verified_original_gates": old_ref, "verified_new_opportunities": label_ref,
            "original_parameters": _reference(fit_path, raw_fits, target),
            "new_route_signals": _reference(signal_path, raw_signals, target)}
    return (catalog, samples, runtime, reserved, current, label_source, label_rows, signals,
            old_folds, {row["seed"]: row for row in old_rows}, old, refs)


def _fit(block, train, held, deals, vectors, torch):
    if set(train) & set(held):
        raise ValueError("a held-out seed entered the replacement fit or threshold calculation")
    fits, gates, calibrated = original._train(train, deals, vectors, torch)
    classes = Counter(trial["class"] for seed in train for trial in deals[seed]["trials"])
    details = {"first_seed": block[0], "last_seed": block[-1], "training_seeds": train, "held_out_seeds": held,
               "training_class_counts": {str(label): count for label, count in classes.items()}, "calibration": calibrated,
               "models": {name: supervision._export(fitted) for name, fitted in fits.items()}}
    return fits, gates, details


def _run(proof, original_proof, output, *, audit=False):
    target = output / "comparison.json"
    (catalog, samples, runtime, reserved, new_rows, label_source, label_rows, signals,
     original_folds, original_rows, original_report, refs) = _inputs(proof, original_proof, target)
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(promotion.training.SETTINGS["training_seed"])
    initial = {name: parameter.detach().clone() for name, parameter in value.model.state_dict().items()}
    for row in new_rows:
        seed = row["seed"]
        choices = promotion._choices(seed, runtime)
        archived, captures, _, leader = promotion_study._capture_new(
            label_source, label_rows[seed], signals[seed], choices, runtime, target, audit=audit,
        )
        if (row["shortlist"] != [item["index"] for item in captures] or row["frozen_leader"] != leader
                or row["first_stage_expanded"] != archived["first"]["expanded_nodes"]
                or row["incumbent"]["selected"] != archived["incumbent"]
                or original.replacements._solved(row["incumbent"]) != archived["won"]):
            raise ValueError(f"the new slot labels disagree with the verified probes on {seed}")
        catalog[seed], samples[seed] = row, captures

    deals, vectors = original._prepare(catalog, samples, value.model, torch)
    sections, fold_parameters, recreated = [], [], []
    for index, block in enumerate(BLOCKS):
        train = [seed for seed in deals if seed not in block]
        held = [seed for seed in deals if seed in block]
        fits, gates, details = _fit(block, train, held, deals, vectors, torch)
        baseline_fit = None
        if index < len(original_folds):
            baseline_fit = _fit(block, [seed for seed in train if seed in original_rows], held, deals, vectors, torch)
            if baseline_fit[2] != original_folds[index]:
                raise ValueError(f"the original coefficients or thresholds changed in fold {block[0]}–{block[-1]}")
        fold_parameters.append({"first_seed": block[0], "last_seed": block[-1], "expanded": details,
                                "original": None if baseline_fit is None else baseline_fit[2]})

        rows, unique, original_count = [], 0, 0
        for seed in held:
            arguments = (seed, deals[seed], samples[seed], runtime)
            cache = {}
            before = None
            if baseline_fit is not None:
                before, count = original._live(
                    *arguments, *baseline_fit[:2], vectors[seed], target, audit=audit, replay_cache=cache,
                )
                if before != original_rows[seed]:
                    raise ValueError(f"the original proposal scores, replacements or live outcome changed on {seed}")
                original_count += count
                recreated.append(before)
            row, _ = original._live(*arguments, fits, gates, vectors[seed], target, audit=audit, replay_cache=cache)
            if any(trial["phase"] != "continuation" or trial["limit"] != original.limits.CAP
                   or FIRST_STAGE_NODES + trial["allocated"] != TOTAL for trial in cache.values()):
                raise ValueError(f"a replayed panel changed the fixed whole-game budget on {seed}")
            rows.append({**row, "original_fit": before})
            unique += len(cache)
        if baseline_fit is not None and original_count != original_report["blocks"][index]["unique_live_searches"]:
            raise ValueError(f"the original roster count changed in fold {block[0]}–{block[-1]}")
        sections.append({"first_seed": block[0], "last_seed": block[-1], "cases": rows, "summary": original._summary(rows),
                         "unique_live_searches": unique, "original_searches_reproduced": original_count})
        print(f"replayed {unique} distinct rosters for {block[0]}–{block[-1]}", file=sys.stderr, flush=True)

    rows = [row for block in sections for row in block["cases"]]
    if len(rows) != len(deals) or {row["seed"] for row in rows} != deals.keys():
        raise ValueError("each model-routed deal requires exactly one held-out decision")
    restored = original._summary(recreated)
    if restored != original_report["summary"]:
        raise ValueError("the old four-block summary did not reproduce")
    summary = original._summary(rows)
    eligible = [name for name in GATED if summary[name]["added_wins"] and not summary[name]["lost_wins"]]
    selected, locked = CONTROL, None
    if eligible:
        fits, gates, calibrated = original._train(list(deals), deals, vectors, torch)
        eligible = [name for name in eligible if gates[name.removesuffix("_gate")] is not None]
        selected = min(eligible, default=CONTROL, key=lambda name: (-len(summary[name]["wins"]), len(summary[name]["changed"])))
        if selected != CONTROL:
            method = selected.removesuffix("_gate")
            locked = {"method": selected, "model": supervision._export(fits[method]), "calibration": calibrated[method]}
    if any(not torch.equal(parameter, initial[name]) for name, parameter in value.model.state_dict().items()):
        raise ValueError("training altered the frozen state checkpoint")
    path = output / FITS
    write_json(path, {"folds": fold_parameters, "full_training_candidate": locked})
    refs["fit_parameters"] = _reference(path, path.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": sections,
            "summary": summary, "original_control_summary": restored, "new_block_summary": sections[-1]["summary"],
            "expanded_fit_historical_summary": original._summary([row for row in rows if row["seed"] in original_rows]),
            "selected": selected, "eligible_for_independent_evaluation": eligible, "locked_candidate": locked is not None}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical expanded replacement fits")
    references = json.loads(raw)["inputs"]
    proof, _ = read_file_reference(primary, references["verified_extended_replacements"]["verification"])
    original_proof, _ = read_file_reference(primary, references["verified_original_gates"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, original_proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, FITS):
            main = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent refitting or capped replacement replay changed {name}")
    blocks = report["blocks"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "original_folds_reproduced": len(BLOCKS) - 1, "held_out_blocks_reproduced": len(blocks),
            "held_out_deals_reproduced": sum(len(block["cases"]) for block in blocks),
            "live_rosters_reproduced": sum(block["unique_live_searches"] for block in blocks),
            "original_live_rosters_reproduced": sum(block["original_searches_reproduced"] for block in blocks),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--original-verification", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.original_verification is None):
        parser.error("--original-verification is required with --verification")
    primary = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = primary
            target.parent.mkdir(parents=True, exist_ok=False)
            report = _run(args.verification.resolve(), args.original_verification.resolve(), target.parent)
        else:
            target = primary.with_name("verification.json")
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"expanded partner gate fitting failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
