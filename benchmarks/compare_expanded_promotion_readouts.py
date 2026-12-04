"""Reproduce the original promotion readouts and test five-block training with the new shortlist labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_promotion_readouts as original
from benchmarks import measure_extended_opening_opportunities as extension
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import OPENING_CANDIDATE_LIMIT


promotion, training, collection, limits = original.promotion, original.training, original.collection, original.limits
CAP, STAGE, METHODS = str(limits.CAP), original.STAGE, original.METHODS
CONTROL, FITTED, JOINT = METHODS
BASELINE_METHODS = {name: f"original_fit_{name}" for name in (FITTED, JOINT)}
BASELINE_KEYS = (CONTROL, *BASELINE_METHODS.values())
BLOCKS = (*original.backup.BLOCKS, range(extension.extension.DEALS[0], extension.extension.DEALS[-1] + 1))
READOUTS = original.READOUTS
SETTINGS = {
    "original": original.SETTINGS, "extension": extension.SETTINGS,
    "folds": [[block[0], block[-1]] for block in BLOCKS],
    "qualification": original.SETTINGS["qualification"],
    "observation_usage": "none",
}


def _inputs(proof, original_proof, target):
    source, current, extension_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    old_source, old, original_ref = _archive(original_proof, target, summary_key="training_reservation_disjointness_verified")
    receipt, old_receipt = (json.loads(path.read_bytes()) for path in (proof, original_proof))
    _, _, historical = _linked_archive(
        source, current["inputs"]["verified_historical_inventory"], target, summary_key="training_reservation_disjointness_verified")
    _, _, old_historical = _linked_archive(
        old_source, old["inputs"]["verified_opening_opportunities"], target, summary_key="training_reservation_disjointness_verified")
    if historical != old_historical:
        raise ValueError("the original and added labels must share the same archived four-block inventory")
    old_inventory, _ = read_file_reference(old_source, old["inputs"]["verified_opening_opportunities"]["verification"])
    history_source, cases, measured, runtime, reserved, _ = original._inputs(old_inventory, target)

    signal_path, raw_signals = read_file_reference(source, current["inputs"]["paired_route_signals"])
    signals = [json.loads(line) for line in raw_signals.splitlines()]
    snapshots, raw_snapshots = read_file_reference(old_source, old["inputs"]["promotion_pauses"])
    old_pauses = defaultdict(list)
    for row in map(json.loads, raw_snapshots.splitlines()):
        row["outcomes"][CAP] = extension.limits.peak._rebase_trace(row["outcomes"][CAP], old_source, target)
        old_pauses[row["seed"]].append(row)
    readouts, raw_readouts = read_file_reference(old_source, old["inputs"]["readouts"])
    old_readouts = json.loads(raw_readouts)["folds"]
    old_trials = [row for block in old["blocks"] for row in block["cases"]]
    old_rows = {row["seed"]: row for row in old_trials}
    for row in old_rows.values():
        for trial in row["methods"].values():
            if trial["outcome"] is not None:
                trial["outcome"] = extension.limits.peak._rebase_trace(trial["outcome"], old_source, target)

    new_rows = current["cases"]
    new_seeds = [row["seed"] for row in new_rows]
    if (current["settings"] != extension.SETTINGS or old["settings"] != original.SETTINGS
            or current["training_deals"] != list(BLOCKS[-1])
            or current["excluded_observation_deals"] != reserved or old["excluded_observation_deals"] != reserved
            or set(new_seeds) & (cases.keys() | set(reserved)) or set(cases) & set(reserved) or not set(new_seeds) <= set(BLOCKS[-1])
            or len(new_seeds) != len(set(new_seeds)) or new_seeds != [row["seed"] for row in signals]
            or len(old_readouts) != len(BLOCKS) - 1 or list(cases) != [row["seed"] for row in old_trials]
            or old_pauses.keys() != cases.keys()
            or receipt["model_branches_reproduced"] != len(new_rows)
            or receipt["candidate_limits_reproduced"] != OPENING_CANDIDATE_LIMIT * len(new_rows)
            or receipt["charged_root_routes_reproduced"] != len(new_rows)
            or old_receipt["candidate_probes_reproduced"] != OPENING_CANDIDATE_LIMIT * len(cases)
            or old_receipt["held_out_blocks_reproduced"] != len(old_readouts)
            or old_receipt["live_promotion_and_terminal_trials_reproduced"] != len(cases) * len(METHODS)
            or any(not item["byte_identical_reproduction"] or item["observation_deals_used"] is not False
                   for item in (receipt, old_receipt))):
        raise ValueError("expected verified original fits, new candidate labels and disjoint whole-deal folds")
    refs = {"verified_new_opportunities": extension_ref, "verified_original_promotion": original_ref,
            "original_promotion_pauses": _reference(snapshots, raw_snapshots, target),
            "original_readouts": _reference(readouts, raw_readouts, target),
            "new_route_signals": _reference(signal_path, raw_signals, target)}
    return (history_source, cases, measured, old_pauses, old_rows, old_readouts, old["summary"],
            source, zip(new_rows, signals, strict=True), runtime, reserved, refs)


def _capture_new(source, row, signal, choices, runtime, target, *, audit):
    seed = row["seed"]
    paused = extension._finalists(seed, choices, signal, runtime)
    if (paused.phase != "finalist_pause" or paused.limit != extension.SECOND
            or [choices[probe.position].index for probe in paused.second] != row["finalists"]
            or choices[paused.chosen].index != row["incumbent"]):
        raise ValueError(f"the live promotion and terminal selection changed on {seed}")
    archived = {**row, "won": row["incumbent_won"], "finalists": [{"index": index} for index in row["finalists"]]}
    samples, partners, leader = original._capture(source, archived, row, choices, runtime, target, audit=audit, paused=paused)
    return archived, samples, partners, leader


def _fit(block, included, held, partner_groups, model, encoded, torch):
    if set(included) & set(held):
        raise ValueError("a held-out deal was used to fit a promotion head")
    head = training._fit(model.state_value, encoded, included, STAGE, training.METHOD, torch)
    return {"first_seed": block[0], "last_seed": block[-1], "training_seeds": included, "held_out_seeds": held,
            "coefficients": training._coefficients(head),
            "training_pairs": sum(original._pair_count(partner_groups[seed]) for seed in included)}


def _trial(seed, archived, records, leader, runtime, weights, old_weights, target, *, audit):
    choices = promotion._choices(seed, runtime)
    outcomes = {row["index"]: row["outcomes"][CAP] for row in records}
    methods = {name: original._live(seed, choices, runtime, name, weights, outcomes, leader, records, target, audit=audit)
               for name in METHODS}
    if old_weights is not None:
        methods.update({alias: original._live(seed, choices, runtime, name, old_weights, outcomes, leader, records, target, audit=audit)
                        for name, alias in BASELINE_METHODS.items()})
    baseline = methods[CONTROL]
    if (baseline["finalists"] != [row["index"] for row in archived["finalists"]]
            or baseline["selected"] != archived["incumbent"]
            or (baseline["outcome"] or {}).get("solved", False) != archived["won"]
            or any(item["phase"] != "continuation" or item["allocated"] + FIRST_STAGE_NODES != extension.limits.TOTAL
                   for item in methods.values())):
        raise ValueError(f"the fixed promotion comparison changed the original result or total search budget on {seed}")
    return methods


def _run(proof, original_proof, output, *, audit=False):
    target = output / "comparison.json"
    (history_source, cases, measured, old_pauses, old_trials, old_readouts, original_summary,
     source, new_data, runtime, reserved, refs) = _inputs(proof, original_proof, target)
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(training.SETTINGS["training_seed"])
    model = value.model
    before = {name: parameter.detach().clone() for name, parameter in model.state_dict().items()}

    records, partner_groups, leaders = {}, {}, {}
    for seed, archived in cases.items():
        choices = promotion._choices(seed, runtime)
        records[seed], partner_groups[seed], leaders[seed] = original._capture(
            history_source, archived, measured[seed], choices, runtime, target, audit=audit,
        )
        if records[seed] != old_pauses[seed]:
            raise ValueError(f"the original training cards, scores or labels changed on {seed}")
    for measured_row, signal in new_data:
        seed = measured_row["seed"]
        choices = promotion._choices(seed, runtime)
        cases[seed], records[seed], partner_groups[seed], leaders[seed] = _capture_new(
            source, measured_row, signal, choices, runtime, target, audit=audit,
        )
        measured[seed] = measured_row
    encoded = training._fit_inputs(partner_groups, model, STAGE, torch, cap=limits.CAP)
    print(f"matched {len(records) * OPENING_CANDIDATE_LIMIT} first-probe states with fixed cap labels", file=sys.stderr, flush=True)

    fits, sections = [], []
    for index, block in enumerate(BLOCKS):
        train = [seed for seed in records if seed not in block]
        held = [seed for seed in records if seed in block]
        fit = _fit(block, train, held, partner_groups, model, encoded, torch)
        historical = None
        if index < len(old_readouts):
            historical = _fit(block, [seed for seed in train if seed in old_trials], held, partner_groups, model, encoded, torch)
            if historical != old_readouts[index]:
                raise ValueError(f"the original four-block coefficients changed in fold {block[0]}–{block[-1]}")
        fits.append({"first_seed": block[0], "last_seed": block[-1], "expanded": fit, "original": historical})
        rows = []
        for seed in held:
            archived = cases[seed]
            methods = _trial(seed, archived, records[seed], leaders[seed], runtime, fit["coefficients"],
                             None if historical is None else historical["coefficients"], target, audit=audit)
            row = {"seed": seed, "route": collection.peak.MODEL, "continued_root_solved": measured[seed]["original_queue"]["solved"],
                   "frozen_leader": leaders[seed], "first_stage_expanded": archived["first"]["expanded_nodes"], "methods": methods}
            if historical is not None:
                original_methods = {CONTROL: methods[CONTROL], **{name: methods[alias] for name, alias in BASELINE_METHODS.items()}}
                if {**row, "methods": original_methods} != old_trials[seed]:
                    raise ValueError(f"the original four-block promotion result changed on {seed}")
            rows.append(row)
        sections.append({"first_seed": block[0], "last_seed": block[-1], "cases": rows, "summary": promotion._summary(rows)})
        count = sum(len(row["methods"]) for row in rows)
        print(f"replayed {count} promotion and terminal plans for {block[0]}–{block[-1]}", file=sys.stderr, flush=True)

    all_rows = [row for group in sections for row in group["cases"]]
    if len(all_rows) != len(records) or {row["seed"] for row in all_rows} != records.keys():
        raise ValueError("each model-routed deal must be held out exactly once")
    old_rows = [row for row in all_rows if row["seed"] in old_trials]
    recreated = promotion._summary(old_rows, methods=BASELINE_KEYS)
    if {CONTROL: recreated[CONTROL], **{name: recreated[alias] for name, alias in BASELINE_METHODS.items()}} != original_summary:
        raise ValueError("the reproduced original promotion results disagree with the archive")
    summary = promotion._summary(all_rows)
    eligible = [name for name in (FITTED, JOINT) if summary[name]["added_wins"] and not summary[name]["lost_wins"]]
    selected = min(eligible, default=CONTROL, key=lambda name: (-len(summary[name]["wins"]), -len(summary[name]["covered"])))
    locked = None
    if eligible:
        full = training._fit(model.state_value, encoded, list(records), STAGE, training.METHOD, torch)
        locked = training._coefficients(full)
    if any(not torch.equal(parameter, before[name]) for name, parameter in model.state_dict().items()):
        raise ValueError("fitting changed the frozen scoring checkpoint")
    path = output / READOUTS
    write_json(path, {"folds": fits, "full_training_candidate": locked, "selected": selected})
    refs["readouts"] = _reference(path, path.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": sections, "summary": summary,
            "original_control_summary": original_summary, "expanded_fit_historical_summary": promotion._summary(old_rows),
            "new_block_summary": sections[-1]["summary"], "eligible_for_independent_evaluation": eligible, "selected": selected,
            "candidate_snapshots": sum(map(len, records.values())), "training_pairs": sum(map(original._pair_count, partner_groups.values()))}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical expanded promotion comparisons")
    refs = json.loads(raw)["inputs"]
    proof, _ = read_file_reference(primary, refs["verified_new_opportunities"]["verification"])
    original_proof, _ = read_file_reference(primary, refs["verified_original_promotion"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, original_proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, READOUTS):
            main = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent promotion heads or capped continuations changed {name}")
    rows = [row for block in report["blocks"] for row in block["cases"]]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "original_folds_reproduced": len(BLOCKS) - 1, "held_out_blocks_reproduced": len(report["blocks"]),
            "held_out_deals_reproduced": len(rows), "candidate_probes_reproduced": report["candidate_snapshots"],
            "live_promotion_and_terminal_trials_reproduced": sum(len(row["methods"]) for row in rows),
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
        print(f"expanded promotion comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
