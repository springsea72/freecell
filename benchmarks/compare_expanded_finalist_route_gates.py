"""Measure how the fifth training block changes the finalist route gates."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_finalist_route_training as extension
from benchmarks import compare_finalist_probe_route_gates as prior
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_probe_search import OPENING_CANDIDATE_LIMIT


first_gate, previous, peak, queue_features = prior.first_gate, prior.previous, prior.peak, prior.queue_features
BASELINE, FEATURES, METHODS = prior.BASELINE, prior.FEATURES, prior.METHODS
READOUTS = prior.READOUTS
BLOCKS = (*first_gate.blocks, range(extension.DEALS[0], extension.DEALS[-1] + 1))
ORIGINAL = {name: f"original_fit_{name}" for name in FEATURES}
ORIGINAL_METHODS = (BASELINE, *ORIGINAL.values())
SETTINGS = {
    "source": prior.SETTINGS,
    "extension": extension.SETTINGS,
    "blocks": [[block[0], block[-1]] for block in BLOCKS],
    "control": "reproduce_original_four_training_folds_before_comparing_the_expanded_fits",
    "evaluation": "leave_one_500_deal_block_out",
    "eligible_methods": list(FEATURES),
    "qualification": prior.SETTINGS["qualification"],
    "observation_usage": "none",
}


def _inputs(proof, target):
    new_source, new, new_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    new_receipt = json.loads(proof.read_bytes())
    old_source, old, old_ref = _linked_archive(
        new_source, new["inputs"]["verified_finalist_gates"], target, summary_key="training_reservation_disjointness_verified")
    old_proof, _ = read_file_reference(new_source, new["inputs"]["verified_finalist_gates"]["verification"])
    old_receipt = json.loads(old_proof.read_bytes())
    paired_proof, _ = read_file_reference(old_source, old["inputs"]["verified_finalist_probe_routes"]["verification"])
    control_proof, _ = read_file_reference(old_source, old["inputs"]["verified_first_probe_gates"]["verification"])
    _, _, matched_routes = _linked_archive(
        old_source, old["inputs"]["verified_finalist_probe_routes"], target, summary_key="training_reservation_disjointness_verified")
    _, _, extended_routes = _linked_archive(
        new_source, new["inputs"]["verified_finalist_routes"], target, summary_key="training_reservation_disjointness_verified")
    if matched_routes != extended_routes:
        raise ValueError("the two training archives did not use the same model checkpoint")
    cases, measured, snapshots, early, signals, _, runtime, reserved, old_route_source, _ = prior._inputs(
        paired_proof, control_proof, target)
    evidence = {seed: (measured[seed], snapshots[seed], early[seed], signals[seed], old_route_source) for seed in cases}
    new_rows = [row for row in new["cases"] if row["route"] == peak.MODEL]
    path, raw = read_file_reference(new_source, new["inputs"]["paired_route_signals"])
    new_signals = [json.loads(line) for line in raw.splitlines()]
    known_rows = [row for block in old["blocks"] for row in block["cases"]]
    known = {row["seed"]: row for row in known_rows}
    old_weights, old_raw = read_file_reference(old_source, old["inputs"]["route_readouts"])
    original = json.loads(old_raw)
    if (old["settings"] != prior.SETTINGS or new["settings"] != extension.SETTINGS
            or new["training_deals"] != extension.DEALS or [row["seed"] for row in new["cases"]] != extension.DEALS
            or set(extension.DEALS) & (cases.keys() | set(reserved))
            or old["excluded_observation_deals"] != reserved or new["excluded_observation_deals"] != reserved
            or list(cases) != [row["seed"] for row in known_rows] or len(original["folds"]) != len(BLOCKS) - 1
            or old_receipt["held_out_deals_reproduced"] != len(cases)
            or old_receipt["held_out_blocks_reproduced"] != len(original["folds"])
            or new_receipt["first_stages_reproduced"] != len(extension.DEALS)
            or new_receipt["paired_model_routes_reproduced"] != len(new_rows)
            or new_receipt["charged_root_routes_reproduced"] != len(new_rows)
            or new_receipt["first_probe_results_reproduced"] != len(new_rows) * OPENING_CANDIDATE_LIMIT
            or new_receipt["finalist_probe_snapshots_reproduced"] != len(new_rows) * extension.checkpoint.FINALIST_COUNT
            or [row["seed"] for row in new_rows] != [row["seed"] for row in new_signals]
            or any(not receipt["byte_identical_reproduction"] or receipt["observation_deals_used"] is not False
                   for receipt in (new_receipt, old_receipt))):
        raise ValueError("expected disjoint verified training archives and the original four-fold comparison")
    for row, signal in zip(new_rows, new_signals, strict=True):
        seed = row["seed"]
        model, root = row["continue_model"], row["switch_to_root"]
        if (not row["checkpoint_reached"] or row["won"] != model["outcome"]["solved"]
                or model["phase"] != "continuation" or root["root_cap"] != extension.checkpoint.ROOT_CAP
                or row["finalist_checkpoint_allocated"] != extension.checkpoint.ALLOCATION):
            raise ValueError(f"a new paired route has an incompatible checkpoint or budget on {seed}")
        cases[seed] = {"seed": seed, "first": row["first"], "peak_cards": row["peak_cards"],
                       "first_peak_expansion": row["first_peak_expansion"],
                       "peak_age": row["first"]["expanded_nodes"] - row["first_peak_expansion"],
                       "root": root["outcome"], "model": {peak.CURRENT: {"outcome": model["outcome"]}}}
        evidence[seed] = (row, signal["root_pause"], signal["first_probe"], signal["finalist_probe"], new_source)
    refs = {"verified_extended_route_labels": new_ref, "verified_original_gates": old_ref,
            "original_route_readouts": _reference(old_weights, old_raw, target),
            "paired_route_signals": _reference(path, raw, target)}
    return cases, evidence, known, original["folds"], old["summary"], runtime, reserved, refs


def _fit_block(bounds, training, held, features, torch):
    fits, calibration = first_gate._fit(training, features, torch, methods=FEATURES)
    details = {**bounds, "training_seeds": [row["seed"] for row in training], "held_out_seeds": [row["seed"] for row in held],
               "calibration": calibration, "fits": {name: queue_features._export(fit) for name, fit in fits.items()}}
    if set(details["training_seeds"]) & set(details["held_out_seeds"]):
        raise ValueError("a deal cannot appear in both sides of a gate fit")
    return fits, details


def _live_features(root, early, signals):
    values = prior._features(root, early, signals)
    return {**values, **{name: values[method] for method, name in ORIGINAL.items()}}


def _replay(row, evidence, fits, original_fits, features, known, runtime, target, *, audit):
    seed = row["seed"]
    _, (_, torch, _), _ = runtime
    scores = {name: first_gate._score(head, row, features[name][seed], torch) for name, (head, _) in fits.items()}
    routes = {BASELINE: peak._decision(row, peak.BASELINE),
              **{name: previous._to_root(row, scores[name], margin) for name, (_, margin) in fits.items()}}
    if original_fits is not None:
        original_scores = {name: first_gate._score(head, row, features[name][seed], torch)
                           for name, (head, _) in original_fits.items()}
        original_routes = {name: previous._to_root(row, original_scores[name], margin)
                           for name, (_, margin) in original_fits.items()}
        if (original_scores != known["scores"] or queue_features._truth(row) != known["exclusive_winner"]
                or {name: {"route": route, "solved": won} for name, (route, won) in {BASELINE: routes[BASELINE], **original_routes}.items()}
                != known["decisions"]):
            raise ValueError(f"the archived fitted scores or decisions changed on {seed}")
        scores.update({ORIGINAL[name]: value for name, value in original_scores.items()})
        routes.update({ORIGINAL[name]: value for name, value in original_routes.items()})
        fits = {**fits, **{ORIGINAL[name]: value for name, value in original_fits.items()}}
    outcomes, root, early, finalists, source = evidence
    live = first_gate._replay(row, outcomes, root, early, fits, scores, routes, runtime, source, target,
                             audit=audit, finalist_signal=finalists, finalist_features=_live_features)
    return {"seed": seed, "exclusive_winner": queue_features._truth(row), "scores": scores,
            "decisions": {name: {"route": route, "solved": won} for name, (route, won) in routes.items()}, "live_routes": live}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    cases, evidence, known, locked_folds, old_summary, runtime, reserved, refs = _inputs(proof, target)
    _, (_, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(123)
    features = {name: {} for name in FEATURES}
    for seed, (_, root, early, finalists, _) in evidence.items():
        for name, vector in prior._features(root, early, finalists).items():
            features[name][seed] = vector

    results, all_fits, historical_predictions, new_predictions = [], [], [], []
    for index, block in enumerate(BLOCKS):
        bounds = {"first_seed": block[0], "last_seed": block[-1]}
        training = [row for seed, row in cases.items() if seed not in block]
        held = [row for seed, row in cases.items() if seed in block]
        fits, details = _fit_block(bounds, training, held, features, torch)
        original_fits, original_details = None, None
        if index < len(locked_folds):
            without_extension = [row for row in training if row["seed"] in known]
            original_fits, original_details = _fit_block(bounds, without_extension, held, features, torch)
            if original_details != locked_folds[index]:
                raise ValueError(f"the original fitted readouts changed for {block[0]}–{block[-1]}")
        all_fits.append({**bounds, "expanded": details, "original": original_details})
        records = [_replay(row, evidence[row["seed"]], fits, original_fits, features, known.get(row["seed"]),
                           runtime, target, audit=audit) for row in held]
        count = sum(len(row["live_routes"]) for row in records)
        results.append({**bounds, "cases": records, "live_plans": count,
                        "summary": previous._summary(held, records, methods=METHODS)})
        (historical_predictions if original_fits is not None else new_predictions).extend(records)
        print(f"replayed {count} expanded-fit route plans for {block[0]}–{block[-1]}", file=sys.stderr, flush=True)

    predictions = historical_predictions + new_predictions
    if len(predictions) != len(cases) or {row["seed"] for row in predictions} != cases.keys():
        raise ValueError("each paired deal requires one prediction outside its own fitting block")
    old_cases = [row for seed, row in cases.items() if seed in known]
    new_cases = [row for seed, row in cases.items() if seed not in known]
    replayed = previous._summary(old_cases, historical_predictions, methods=ORIGINAL_METHODS)
    original_summary = {BASELINE: replayed[BASELINE], **{name: replayed[original] for name, original in ORIGINAL.items()}}
    if original_summary != old_summary:
        raise ValueError("the original summary did not match its independent four-fold archive")
    summary = previous._summary(list(cases.values()), predictions, methods=METHODS)
    eligible = [name for name in FEATURES if summary[name]["added"] and not summary[name]["lost"]]
    selected, locked = BASELINE, None
    if eligible:
        fits, calibration = first_gate._fit(list(cases.values()), features, torch, methods=eligible)
        eligible = [name for name in eligible if fits[name][1] is not None]
        selected = min(eligible, default=BASELINE, key=lambda name: (-len(summary[name]["added"]), len(summary[name]["route_changes"])))
        if selected != BASELINE:
            locked = {"method": selected, "readout": queue_features._export(fits[selected]), "calibration": calibration[selected]}
    readouts = output / READOUTS
    write_json(readouts, {"folds": all_fits, "locked_independent_candidate": locked})
    refs["route_readouts"] = _reference(readouts, readouts.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": results,
            "summary": summary, "original_control_summary": original_summary,
            "expanded_fit_historical_summary": previous._summary(old_cases, historical_predictions, methods=METHODS),
            "new_block_summary": previous._summary(new_cases, new_predictions, methods=METHODS),
            "selected": selected, "eligible_for_independent_evaluation": eligible}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical expanded route comparisons")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_extended_route_labels"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, READOUTS):
            main = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent capped routes or expanded fits changed {name}")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "original_folds_reproduced": len(BLOCKS) - 1, "held_out_blocks_reproduced": len(report["blocks"]),
            "held_out_deals_reproduced": sum(len(block["cases"]) for block in report["blocks"]),
            "live_route_plans_reproduced": sum(block["live_plans"] for block in report["blocks"]),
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
            target.parent.mkdir(parents=True, exist_ok=False)
            report = _run(args.verification.resolve(), target.parent)
        else:
            target = primary.with_name("verification.json")
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"expanded finalist route fitting failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
