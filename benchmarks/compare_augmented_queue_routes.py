"""Compare the same route readouts before and after adding independent training deals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_additional_route_training as collection
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import INITIAL_DEPTH
from solver import solve


prior, peak = collection.prior, collection.peak
ADDED, BEFORE, AFTER = "additional_training_deals", "before", "after"
OLD_GROUPS = (peak.OLD, peak.NEW)
SETTINGS = {"readout": prior.SETTINGS, "scopes": [BEFORE, AFTER], "new_assignment": "stratify_by_exclusive_winning_route_then_seed",
            "scope_comparison": "hold_out_identical_deals_within_both_scopes",
            "selection": "retain_all_incumbent_wins_in_every_held_out_cohort_then_maximize_added_wins",
            "observation_gate": "retain_all_incumbent_observation_wins_and_add_one", "reservation_usage": "none"}


def _read_rows(path, ref):
    _, raw = read_file_reference(path, ref)
    rows = [json.loads(line) for line in raw.splitlines()]
    indexed = {row["seed"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("a paused deal appeared more than once in its captured queue artifact")
    return indexed


def _inputs(proof, target):
    path, labels, label_refs = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    pauses = labels["summary"]["pause_seeds"]
    if (labels["settings"] != collection.SETTINGS or labels["training_deals"] != collection.DEALS
            or receipt["first_stages_reproduced"] != len(collection.DEALS) or receipt["paired_route_trials_reproduced"] != 2 * len(pauses)
            or receipt["pending_positions_reproduced"] != labels["pending_positions"]):
        raise ValueError("expected the verified training-only 9201–9500 route data")
    prior_proof, _ = read_file_reference(path, labels["inputs"]["verified_queue_study"]["verification"])
    prior_path, prior_report, prior_refs = _archive(prior_proof, target, summary_key="lock_reproduced_before_observation")
    routes_proof, _ = read_file_reference(prior_path, prior_report["inputs"]["verified_routes"]["verification"])
    paired, observed, folds, model, torch, refs = prior._inputs(routes_proof, target)
    old_features = _read_rows(prior_path, prior_report["inputs"]["snapshots"])
    new_features = _read_rows(path, labels["snapshots"])
    training = {**paired["held_out"]["cases"], ADDED: [row for row in labels["cases"] if "root" in row]}
    sets = {name: {row["seed"] for row in rows} for name, rows in training.items()}
    old = sets[peak.OLD] | sets[peak.NEW]
    seen = {row["seed"] for rows in observed.values() for row in rows}
    all_train = old | sets[ADDED]
    reserved = labels["reserved_validation_deals"]
    if (prior_report["settings"] != prior.SETTINGS or list(new_features) != pauses or set(new_features) != sets[ADDED]
            or len(old) != 261 or len(seen) != 77 or old & sets[ADDED]
            or all_train & (seen | set(reserved)) or seen & set(reserved)
            or set(old_features) != old | seen or reserved != prior_report["reserved_validation_deals"]
            or labels["summary"] != collection._inventory(labels["cases"])):
        raise ValueError("old, additional, observed and reserved deals or queue positions do not match")
    old_snapshots = {seed: old_features[seed] for seed in old}
    holdout_snapshots = {seed: old_features[seed] for seed in seen}
    return training, observed, folds, model, torch, old_snapshots | new_features, holdout_snapshots, reserved, prior_report, {
        "additional_labels": label_refs, "previous_route_readouts": prior_refs, "encoder_checkpoint": refs["encoder_checkpoint"],
    }


def _extended_folds(folds, rows):
    labels = (peak.MODEL, peak.CONTINUE, None)
    order = [row["seed"] for label in labels for row in rows if prior._truth(row) == label]
    seeds = set(order)
    return [{**fold, "additional_validation": sorted(order[index::len(folds)]),
             "additional_training": sorted(seeds - set(order[index::len(folds)]))} for index, fold in enumerate(folds)]


def _inventory(rows):
    return {"pauses": len(rows), "root_only": sorted(row["seed"] for row in rows if prior._truth(row) == peak.CONTINUE),
            "model_only": sorted(row["seed"] for row in rows if prior._truth(row) == peak.MODEL)}


def _predict(cases, fits, features, torch):
    # Use the incumbent for the reference and keep both learned override rules.
    return prior._predict(cases, fits, features, {}, torch)


def _summary(rows, predictions, *, methods=prior.CANDIDATES):
    result = {}
    for method in (prior.INCUMBENT, *methods):
        decisions = {seed: (row["decisions"][method]["route"], row["decisions"][method]["solved"]) for seed, row in predictions.items()}
        summary = peak._summary(rows, decisions)
        if method != prior.INCUMBENT:
            summary["ungated_correct"] = {route: sum(row["truth"] == route and sign * row["scores"][method] > 0 for row in predictions.values())
                                         for route, sign in ((peak.CONTINUE, 1), (peak.MODEL, -1))}
        result[method] = summary
    return result


def _remove_window_controls(rows):
    return {seed: {**row, "decisions": {key: item for key, item in row["decisions"].items() if key in (prior.INCUMBENT, *prior.CANDIDATES)}}
            for seed, row in rows.items()}


def _run(verification, output):
    target = output / "comparison.json"
    groups, observed, folds, model, torch, snapshots, observed_snapshots, reserved, previous, refs = _inputs(verification, target)
    old = [row for name in OLD_GROUPS for row in groups[name]]
    recent = groups[ADDED]
    rows = old + recent
    original = {row["seed"] for row in old}
    all_seeds = {row["seed"] for row in rows}
    encoded = prior._encode_snapshots(snapshots.values(), model, torch)
    encoder = {name: value.detach().clone() for name, value in model.state_dict().items()}
    folds = _extended_folds(folds, recent)
    predictions = {BEFORE: {}, AFTER: {}}
    details = []
    for fold in folds:
        fit_old = set(fold["historical_training"] + fold["new_training"])
        fit_new = set(fold["additional_training"])
        valid = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        if fit_old - original or fit_new & original or (fit_old | fit_new) & valid or (fit_old | fit_new | valid) != all_seeds:
            raise ValueError("an added-deal fold overlapped existing training, validation or reservation")
        subsets = {BEFORE: [row for row in old if row["seed"] in fit_old],
                   AFTER: [row for row in rows if row["seed"] in fit_old | fit_new]}
        testing = ([row for row in old if row["seed"] in valid], [row for row in recent if row["seed"] in valid])
        fit_log = {}
        for scope, fit_on in subsets.items():
            if valid & predictions[scope].keys():
                raise ValueError("a validation deal was already scored in another fold")
            fit = prior._fit_rules(fit_on, encoded, torch)
            for group in testing:
                predictions[scope].update(_predict(group, fit, encoded, torch))
            fit_log[scope] = {"margins": {name: rule[1] for name, rule in fit.items()}, "inventory": _inventory(fit_on)}
        details.append({"fold": fold["fold"], "additional_validation": fold["additional_validation"], "fits": fit_log})
    if any(records.keys() != all_seeds for records in predictions.values()):
        raise ValueError("matched validation did not cover every added and historical pause")
    if json.loads(json.dumps({seed: predictions[BEFORE][seed] for seed in original})) != _remove_window_controls(previous["out_of_fold"]["cases"]):
        raise ValueError("the before-augmentation control did not reproduce the previous held-out scores")
    summaries = {scope: {name: _summary(cohort, {row["seed"]: records[row["seed"]] for row in cohort})
                         for name, cohort in groups.items()} for scope, records in predictions.items()}
    eligible = [name for name in prior.CANDIDATES if not any(group[name]["lost"] for group in summaries[AFTER].values())
                and any(group[name]["added"] for group in summaries[AFTER].values())]
    chosen = min(eligible, default=prior.INCUMBENT, key=lambda name: -sum(len(group[name]["added"]) for group in summaries[AFTER].values()))
    full = {BEFORE: prior._fit_rules(old, encoded, torch), AFTER: prior._fit_rules(rows, encoded, torch)}
    output.mkdir(parents=True, exist_ok=False)
    lock = output / "readouts.json"
    write_json(lock, {"chosen": chosen, "eligible": eligible, "readouts": {scope: {name: prior._export(head) for name, head in fit.items()}
                                                                         for scope, fit in full.items()}})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {chosen} before encoding observation states", file=sys.stderr, flush=True)
    seen = prior._encode_snapshots(observed_snapshots.values(), model, torch)
    observations = {}
    for name, cases in observed.items():
        observations[name] = {}
        for scope, fit in full.items():
            records = _predict(cases, fit, seen, torch)
            observations[name][scope] = {"cases": records, "summary": _summary(cases, records)}
        if json.loads(json.dumps(observations[name][BEFORE]["cases"])) != _remove_window_controls(previous["observed"][name]["cases"]):
            raise ValueError(f"the unaffected control changed in observation group {name}")
    if any(not torch.equal(value, encoder[name]) for name, value in model.state_dict().items()):
        raise ValueError("the frozen queue encoder changed during either training")
    results = [group[AFTER]["summary"][chosen] for group in observations.values()]
    return {"settings": SETTINGS, "inputs": refs, "training_inventory": {name: _inventory(cohort) for name, cohort in groups.items()},
            "folds": details, "out_of_fold": {"cases": predictions, "summary": summaries}, "observed": observations,
            "selected": chosen, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": chosen != prior.INCUMBENT and any(row["added"] for row in results) and not any(row["lost"] for row in results)}


def _audit_switches(comparison, report):
    path, raw = read_file_reference(comparison, report["inputs"]["additional_labels"]["report"])
    labels = json.loads(raw)
    proof, _ = read_file_reference(path, labels["inputs"]["verified_queue_study"]["verification"])
    runtime, _, _ = collection._inputs(proof, comparison)
    route_path, route_raw = read_file_reference(comparison, report["inputs"]["previous_route_readouts"]["report"])
    route_study = json.loads(route_raw)
    audit_prior = {"inputs": {"verified_routes": {name: _reference(*read_file_reference(route_path, ref), comparison)
                                                   for name, ref in route_study["inputs"]["verified_routes"].items()}},
                   "out_of_fold": {"cases": {seed: row for seed, row in report["out_of_fold"]["cases"][AFTER].items()
                                             if seed in route_study["out_of_fold"]["cases"]}},
                   "observed": {name: section[AFTER] for name, section in report["observed"].items()}}
    old_changed = prior._audit_switches(comparison, audit_prior)
    extra = {str(row["seed"]): row for row in labels["cases"] if "root" in row}
    changed = Counter()
    for seed, row in report["out_of_fold"]["cases"][AFTER].items():
        if seed not in extra:
            continue
        alternatives = [(name, result) for name, result in row["decisions"].items()
                        if result["route"] != row["decisions"][prior.INCUMBENT]["route"]]
        if not alternatives:
            continue
        archived = extra[seed]
        route = alternatives[0][1]["route"]
        if route == peak.CONTINUE:
            result = solve(FreeCellGame(seed=int(seed)), peak.TOTAL, INITIAL_DEPTH, collapse_symmetries=True)
            _check_result(result, archived["root"])
            solved = result.solved
        else:
            model = archived["model"][peak.CURRENT]
            live = peak.promotion._trial(peak.promotion._choices(int(seed), runtime), runtime, peak.CURRENT, {},
                                        {model["selected"]: model["outcome"]})
            outcome = model["outcome"]
            expected = {**model, "outcome": None if outcome is None else {key: value for key, value in outcome.items() if key != "trace"}}
            if live != expected:
                raise ValueError(f"the verified additional model route did not replay for {seed}")
            solved = (live["outcome"] or {}).get("solved", False)
        for name, decision in alternatives:
            if decision != {"route": route, "solved": solved}:
                raise ValueError(f"new route switch did not reproduce for {seed}/{name}")
            changed[name] += 1
    return {"historical_and_observed": old_changed, "additional_validation_deals": dict(changed)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical augmented route results")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["additional_labels"]["verification"])
    lock, lock_raw = read_file_reference(comparison, report["inputs"]["selection"])
    twin = duplicate.with_name(lock.name)
    if same_file_path(lock, twin) or twin.read_bytes() != lock_raw:
        raise ValueError("the augmented route weights or lock changed")
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        folder = Path(location) / "refit"
        rebuilt = _run(proof, folder)
        temp = folder / comparison.name
        for key, ref in rebuilt["inputs"].items():
            if key in ("additional_labels", "previous_route_readouts"):
                rebuilt["inputs"][key] = {name: _reference(*read_file_reference(temp, item), comparison) for name, item in ref.items()}
            else:
                path, payload = read_file_reference(temp, ref)
                rebuilt["inputs"][key] = _reference(lock if key == "selection" else path, payload, comparison)
        write_json(temp, rebuilt)
        if temp.read_bytes() != raw or (folder / lock.name).read_bytes() != lock_raw:
            raise ValueError("independent fitting changed the matched route decisions or historical lock")
    return {"report": _reference(comparison, raw, target), "readouts": _reference(lock, lock_raw, target),
            "byte_identical_reproduction": True, "matched_folds_reproduced": len(report["folds"]),
            "matched_scope_predictions_reproduced": sum(map(len, report["out_of_fold"]["cases"].values())),
            "lock_reproduced_before_observation": True, "live_changed_routes_reproduced": _audit_switches(comparison, report),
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
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"augmented route readout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
