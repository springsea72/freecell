"""Calibrate each route change separately without reopening the held-out deal set."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paired_opening_route_signals as paired
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


prior, augmented, peak = paired.prior, paired.augmented, paired.peak
TO_ROOT, TO_MODEL, SEPARATE = "to_root", "to_model", "separate"
DIRECTIONS = {TO_ROOT: (peak.CONTINUE,), TO_MODEL: (peak.MODEL,), SEPARATE: (peak.CONTINUE, peak.MODEL)}
METHODS = {f"{feature}_{mode}": (feature, targets) for feature in paired.METHODS for mode, targets in DIRECTIONS.items()}
SETTINGS = {"source": paired.SETTINGS, "comparison": "reuse_the_same_seed_folds_features_and_symmetric_controls",
            "directions": {mode: list(targets) for mode, targets in DIRECTIONS.items()},
            "fit": "per_direction_fit_margin_only_on_training_pauses_preserve_incumbent_wins",
            "lock": "maximize_held_out_added_wins_then_minimize_feature_cost_then_route_changes_then_direction_count",
            "observation_gate": "locked_configuration_retains_all_incumbent_wins_and_adds_at_least_one",
            "reservation_usage": "none"}
LOCK = "directional_readouts.json"


def _inputs(proof, target):
    origin, archived, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    source, _ = read_file_reference(origin, archived["inputs"]["verified_short_previews"]["verification"])
    data, _ = paired._inputs(source, target)
    _, raw = read_file_reference(origin, archived["inputs"]["paired_states"])
    rows = [json.loads(line) for line in raw.splitlines()]
    captures = {row["seed"]: row for row in rows}
    train, seen, reserved = set(data[5]), set(data[6]), set(data[7])
    if (archived["settings"] != paired.SETTINGS or receipt["first_stage_pauses_reproduced"] != 427
            or receipt["opening_positions_reproduced"] != 3416 or receipt["reserved_deals_used"] is not False
            or receipt["matched_folds_reproduced"] != 4 or set(captures) != train | seen or len(captures) != len(rows)
            or train & seen or (train | seen) & reserved or archived["reserved_validation_deals"] != data[7]):
        raise ValueError("expected the verified paired comparison and unchanged unused reservation")
    return data, archived, captures, {"verified_paired_routes": reference}


def _allow(row, score, margin, *, target):
    candidate = prior._from_score(row, score, margin)
    return candidate if candidate[0] == target else peak._decision(row, peak.BASELINE)


def _fit(rows, features, torch):
    symmetric = prior._fit_rules(rows, features, torch, methods=paired.METHODS)
    thresholds = {}
    for method, (head, _) in symmetric.items():
        values = prior._scores(head, rows, features[method], torch)
        thresholds[method] = {target: prior._choose_margin(rows, values, decide=partial(_allow, target=target))
                              for target in (peak.CONTINUE, peak.MODEL)}
    return symmetric, thresholds


def _predict(rows, fits, features, torch):
    symmetric, thresholds = fits
    result = augmented._predict(rows, symmetric, features, torch)
    for row in rows:
        record = result[row["seed"]]
        incumbent = record["decisions"][prior.INCUMBENT]["route"]
        alternative = peak.CONTINUE if incumbent == peak.MODEL else peak.MODEL
        for name, (feature, targets) in METHODS.items():
            margin = thresholds[feature][alternative] if alternative in targets else None
            route, solved = prior._from_score(row, record["scores"][feature], margin)
            record["decisions"][name] = {"route": route, "solved": solved}
    return result


def _summaries(rows, records):
    summaries = augmented._summary(rows, records, methods=paired.METHODS)
    for method in METHODS:
        decisions = {seed: (row["decisions"][method]["route"], row["decisions"][method]["solved"]) for seed, row in records.items()}
        summaries[method] = peak._summary(rows, decisions)
    return summaries


def _check_controls(records, archive):
    control = {str(seed): {**row, "decisions": {name: row["decisions"][name] for name in (prior.INCUMBENT, *paired.METHODS)}}
               for seed, row in records.items()}
    if control != archive:
        raise ValueError("the symmetric controls did not reproduce their verified scores and routes")


def _out_of_fold(groups, folds, features, torch):
    old = [row for name in augmented.OLD_GROUPS for row in groups[name]]
    added = groups[augmented.ADDED]
    rows = old + added
    seeds = {row["seed"] for row in rows}
    records, fit_log = {}, []
    for fold in folds:
        training = set(fold["historical_training"] + fold["new_training"] + fold["additional_training"])
        held = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        if training & held or training | held != seeds or held & records.keys():
            raise ValueError("the directional fits did not preserve the verified deal separation")
        fits = _fit([row for row in rows if row["seed"] in training], features, torch)
        for cohort in (old, added):
            records.update(_predict([row for row in cohort if row["seed"] in held], fits, features, torch))
        fit_log.append({"fold": fold["fold"], "training_pauses": len(training), "validation_pauses": len(held),
                        "directional_margins": fits[1]})
    if records.keys() != seeds:
        raise ValueError("there must be exactly one held-out prediction per training pause")
    return rows, records, fit_log


def _rank(method, summaries):
    feature, targets = METHODS[method]
    reports = [group[method] for group in summaries.values()]
    return (-sum(len(row["added"]) for row in reports), paired.METHODS.index(feature),
            sum(len(row["route_changes"]) for row in reports), len(targets))


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, archived, captures, refs = _inputs(proof, target)
    groups, observed, folds, model, torch, snapshots, seen, reserved, _, runtimes, _ = data
    parameters = {name: value.detach().clone() for name, value in model.state_dict().items()}
    features = paired._encode_captured(snapshots, {seed: captures[seed] for seed in snapshots}, model, torch)
    rows, predictions, fit_log = _out_of_fold(groups, folds, features, torch)
    _check_controls(predictions, archived["out_of_fold"]["cases"])
    summaries = {name: _summaries(cohort, {row["seed"]: predictions[row["seed"]] for row in cohort}) for name, cohort in groups.items()}
    eligible = [name for name in METHODS if not any(group[name]["lost"] for group in summaries.values())
                and any(group[name]["added"] for group in summaries.values())]
    selected = min(eligible, default=prior.INCUMBENT, key=lambda name: _rank(name, summaries))
    fitted = _fit(rows, features, torch)
    output.mkdir(parents=True, exist_ok=False)
    lock = output / LOCK
    write_json(lock, {"selected": selected, "eligible": eligible, "readouts": {name: prior._export(rule) for name, rule in fitted[0].items()},
                      "directional_margins": fitted[1]})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected} from grouped historical holdouts", file=sys.stderr, flush=True)
    held_features = paired._encode_captured(seen, {seed: captures[seed] for seed in seen}, model, torch)
    observation_predictions, observations = {}, {}
    for name, cohort in observed.items():
        records = _predict(cohort, fitted, held_features, torch)
        _check_controls(records, archived["observed"][name]["cases"])
        observation_predictions.update(records)
        observations[name] = {"cases": records, "summary": _summaries(cohort, records)}
    if any(not torch.equal(value, parameters[name]) for name, value in model.state_dict().items()):
        raise ValueError("the frozen encoder changed while fitting directional rules")
    results = [group["summary"][selected] for group in observations.values()]
    live = {"training": paired._audit_switches(groups, predictions, runtimes),
            "observed": paired._audit_switches(observed, observation_predictions, runtimes)} if audit else None
    return {"settings": SETTINGS, "inputs": refs, "folds": fit_log, "selected": selected, "eligible": eligible,
            "out_of_fold": {"cases": predictions, "summary": summaries}, "observed": observations, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": selected != prior.INCUMBENT and any(result["added"] for result in results)
            and not any(result["lost"] for result in results)}, live


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independent byte-identical directional comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_paired_routes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as root:
        output = Path(root) / "refit"
        rebuilt, live = _run(proof, output, audit=True)
        temp = output / comparison.name
        rebuilt["inputs"]["verified_paired_routes"] = {key: _reference(*read_file_reference(temp, ref), comparison)
                                                       for key, ref in rebuilt["inputs"]["verified_paired_routes"].items()}
        write_json(temp, rebuilt)
        for name in (comparison.name, LOCK):
            path = comparison.parent / name
            copy = duplicate if name == comparison.name else duplicate.with_name(name)
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the rerun changed the directional decision or fitted lock in {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "lock_reproduced_before_observation": True, "matched_folds_reproduced": len(report["folds"]),
            "held_out_deals_reproduced": len(report["out_of_fold"]["cases"]), "live_changed_routes_reproduced": live,
            "reserved_deals_used": False}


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
            data, _ = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"directional route gate comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
