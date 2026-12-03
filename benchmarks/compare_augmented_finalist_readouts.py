"""Measure the effect of additional independent training deals on finalist scores."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_new_finalist_training_labels as collection
from benchmarks import compare_finalist_pause_changes as change
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame


current, staged, expanded = change.current, change.staged, change.expanded
PRIOR, AUGMENTED = "historical_only", "augmented"
HISTORICAL, NEW = "historical", "new_training_deals"
METHODS = (change.JOINT, change.CORRECTION)
SETTINGS = {"scoring": change.SETTINGS, "training": "eight_shortlisted_in_both_scopes", "scopes": [PRIOR, AUGMENTED],
            "new_deal_assignment": "balance_shortlist_pair_counts_across_the_same_four_folds",
            "validation": "same_finalists_and_test_deals_in_both_scopes; each_fit_excludes_every_validation_deal",
            "selection": "retain_control_wins_in_both_training_cohorts_then_most_added_across_cohorts",
            "observation_gate": "retain_all_current_routed_wins_and_add_one", "reservation_usage": "none"}


def _inputs(verification, target):
    label_path, source, label_ref = _archive(verification, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(verification.read_bytes())
    if (source["settings"] != collection.SETTINGS or source["training_only_deals"] != collection.DEALS
            or receipt["first_stage_routes_reproduced"] != len(collection.DEALS)
            or receipt["terminal_labels_reproduced"] != source["summary"]["shortlist"]["candidates"]
            or receipt["pause_limits_reproduced"] != 2 * receipt["terminal_labels_reproduced"]):
        raise ValueError("the new collection does not have the verified training-only deal and candidate inventory")
    previous, old_raw = read_file_reference(label_path, source["inputs"]["prior_budget_comparison"]["report"])
    change_proof, _ = read_file_reference(previous, json.loads(old_raw)["inputs"]["pause_changes"]["verification"])
    old_path, old_comparison, old_ref = _archive(change_proof, target, summary_key="lock_reproduced_before_observation")
    expansion_proof, _ = read_file_reference(old_path, old_comparison["inputs"]["expanded_training"]["verification"])
    old, budget, previous_budget, pauses, label_data, archive, value, torch, frozen, inherited, extra, _ = change._inputs(expansion_proof, target)
    if old_comparison["settings"] != change.SETTINGS or source["reserved_validation_deals"] != label_data["reserved_validation_deals"]:
        raise ValueError("the previous and augmented views use different score methods or reservations")
    finalists, shortlisted = change._history(pauses, label_data["partitions"][HISTORICAL], inherited, extra)
    _, raw = read_file_reference(label_path, source["labels"])
    new = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        new[row["seed"]].append(row)
    if (list(new) != source["summary"]["paused_seeds"] or
            json.loads(json.dumps(collection._inventory(new, source["cases"]))) != source["summary"]):
        raise ValueError("the newly collected groups changed their routed and mixed-deal inventory")
    recent = {}
    eligible, excluded = [], {}
    for case in source["cases"]:
        seed = case["seed"]
        if seed not in new:
            continue
        arm = case["methods"][staged.BASELINE]
        probes = arm["probes"]
        if (probes["shortlist"] != [row["index"] for row in new[seed]] or len(new[seed]) != collection.OPENING_CANDIDATE_LIMIT or
                len({row["symmetry_class"] for row in new[seed]}) != collection.OPENING_CANDIDATE_LIMIT):
            raise ValueError(f"new seed {seed} does not match the original eight shortlisted classes")
        phase = arm["outcome"]["opening_probe_phase"]
        if phase != "continuation":
            excluded[seed] = phase
            continue
        by_index = {row["index"]: row for row in new[seed]}
        panel = [by_index[entry["opening_index"]] for entry in probes["second_attempts"]]
        if len(panel) != staged.WIDTH or any(row["snapshots"][stage] is None for row in panel for stage in expanded.STAGES):
            excluded[seed] = "incomplete_finalist_pauses"
            continue
        eligible.append(case)
        recent[seed] = panel
    if not recent or set(recent) & set(finalists):
        raise ValueError("the additional finalist validation cohort is empty or overlaps old training deals")
    refs = {"verified_new_labels": label_ref, "prior_pause_change_comparison": old_ref}
    groups = {HISTORICAL: shortlisted, NEW: new}
    panels = {HISTORICAL: finalists, NEW: recent}
    cases = {HISTORICAL: archive[HISTORICAL]["cases"], NEW: eligible}
    return old, old_comparison, budget, previous_budget, pauses, label_data, archive, value, torch, frozen, refs, groups, panels, cases, excluded


def _folds(old_folds, recent_pairs):
    ordered = sorted(recent_pairs, key=lambda seed: (-recent_pairs[seed], seed))
    splits = []
    for index, fold in enumerate(old_folds):
        held = set(ordered[index::len(old_folds)])
        splits.append({"fold": fold["fold"], "historical_training": fold["training_seeds"], "historical_validation": fold["validation_seeds"],
                       "new_training": sorted(recent_pairs.keys() - held), "new_validation": sorted(held),
                       "new_validation_pairs_in_shortlist": sum(recent_pairs[seed] for seed in held)})
    return splits


def _run(verification, output, *, audit=None):
    target = output / "comparison.json"
    old, old_comparison, budget, previous_budget, pauses, label_data, archive, value, torch, frozen, refs, groups, panels, cases, excluded = _inputs(
        verification, target)
    model = value.model
    usable, pairs, inventories = {}, {}, {}
    for name, rows in groups.items():
        usable[name], pairs[name], inventories[name] = expanded._stats(rows)
    folds = _folds(old["folds"], pairs[NEW])
    reserved = set(label_data["reserved_validation_deals"])
    observed_seeds = {case["seed"] for name in staged.GROUPS[1:] for case in archive[name]["cases"]}
    all_seeds = usable[HISTORICAL].keys() | usable[NEW].keys()
    if ((reserved | observed_seeds) & all_seeds or usable[HISTORICAL].keys() & usable[NEW].keys()
            or {seed for fold in folds for seed in fold["historical_validation"] + fold["new_validation"]} != all_seeds):
        raise ValueError("a historical, new training, observed or reserved deal crossed its partition")
    old_fit = change._encode(usable[HISTORICAL], model, torch)
    new_fit = change._encode(usable[NEW], model, torch)
    combined = tuple(a | b for a, b in zip(old_fit, new_fit, strict=True))
    initial = torch.nn.Linear(model.state_value.in_features, 1, bias=False)
    torch.nn.init.zeros_(initial.weight)
    scored = {name: change._encode(rows, model, torch) for name, rows in panels.items()}
    predicted = {name: {scope: {} for scope in (PRIOR, AUGMENTED)} for name in cases}
    scored_folds = set()
    for fold in folds:
        history_train, new_train = fold["historical_training"], fold["new_training"]
        fit_seeds = set(history_train + new_train)
        validation = {HISTORICAL: set(fold["historical_validation"]), NEW: set(fold["new_validation"])}
        held = validation[HISTORICAL] | validation[NEW]
        if held & (fit_seeds | scored_folds) or held | fit_seeds != all_seeds:
            raise ValueError("a deal was fitted and validated in the same fold or validated twice")
        scored_folds.update(held)
        heads = {PRIOR: change._fit(model, initial, old_fit, history_train, torch),
                 AUGMENTED: change._fit(model, initial, combined, history_train + new_train, torch)}
        for name, cohort in cases.items():
            test = [case for case in cohort if case["seed"] in validation[name]]
            for scope, fit in heads.items():
                predicted[name][scope].update(change._evaluate(panels[name], scored[name], fit, test, torch))
                if audit is not None:
                    audit[scope].update(dict.fromkeys((case["seed"] for case in test), change._weights(fit)))
    historical = {}
    for name, cohort in cases.items():
        if any(predicted[name][scope].keys() != panels[name].keys() for scope in (PRIOR, AUGMENTED)):
            raise ValueError("out-of-fold scores did not cover the same finalist sets for both fits")
        historical[name] = {scope: {"predictions": rows, "summary": current._summary(rows, cohort)} for scope, rows in predicted[name].items()}
    if json.loads(json.dumps(historical[HISTORICAL][PRIOR])) != old_comparison[HISTORICAL][expanded.EIGHT]:
        raise ValueError("historical-only fit did not reproduce the earlier matched out-of-fold control")
    fitting = {PRIOR: change._fit(model, initial, old_fit, list(usable[HISTORICAL]), torch),
               AUGMENTED: change._fit(model, initial, combined, list(usable[HISTORICAL]) + list(usable[NEW]), torch)}
    weights = {scope: change._weights(fit) for scope, fit in fitting.items()}
    incumbent = {method: [historical[name][AUGMENTED]["summary"]["methods"][method] for name in cases] for method in METHODS}
    eligible = [method for method, rows in incumbent.items() if not any(row["lost"] for row in rows) and any(row["added"] for row in rows)]
    selected = min(eligible, default=current.CONTROL, key=lambda method: -sum(len(row["added"]) for row in incumbent[method]))
    output.mkdir(parents=True, exist_ok=False)
    lock = output / "readouts.json"
    write_json(lock, {"settings": SETTINGS, "folds": folds, "training_seeds": {name: list(rows) for name, rows in usable.items()},
                      "selected": selected, "eligible": eligible, "weights": weights})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected} before reading older observation labels", file=sys.stderr, flush=True)

    _, raw = read_file_reference(budget, previous_budget["inputs"]["outcomes"])
    labels = json.loads(raw)
    observed = {}
    for name in staged.GROUPS[1:]:
        rows = change.training._partition(pauses, label_data["partitions"][name])
        for seed, group in rows.items():
            for row in group:
                row["outcomes"][str(change.CAP)] = labels[name][str(seed)][str(row["index"])]
        encoded = change._encode(rows, model, torch)
        observed[name] = {}
        for scope, fit in fitting.items():
            scores = change._evaluate(rows, encoded, fit, archive[name]["cases"], torch)
            observed[name][scope] = {"predictions": scores, "summary": current._summary(scores, archive[name]["cases"])}
        if json.loads(json.dumps(observed[name][PRIOR])) != old_comparison["observed"][name][expanded.EIGHT]:
            raise ValueError(f"the historical-only control changed on {name}")
    actual = [rows[AUGMENTED]["summary"]["methods"][selected] for rows in observed.values()]
    if any(not torch.equal(tensor, frozen[name]) for name, tensor in model.state_dict().items()):
        raise ValueError("fitting changed the frozen encoder or value readout")
    return {"settings": SETTINGS, "inputs": refs, "folds": folds, "training_inventories": inventories,
            "out_of_fold_excluded_new": excluded, "out_of_fold": historical, "observed": observed, "selected": selected,
            "qualifies_for_fresh_validation": any(row["routed_added"] for row in actual) and not any(row["routed_lost"] for row in actual),
            "reserved_validation_deals": sorted(reserved)}


def _audit_live(comparison, report, lock, weights):
    label_path, raw = read_file_reference(comparison, report["inputs"]["verified_new_labels"]["report"])
    new = json.loads(raw)
    prior, _ = read_file_reference(label_path, new["inputs"]["prior_budget_comparison"]["verification"])
    runtime, _, _ = collection._inputs(prior, comparison)
    _, label_raw = read_file_reference(label_path, new["labels"])
    terminal = defaultdict(dict)
    for line in label_raw.splitlines():
        candidate = json.loads(line)
        terminal[candidate["seed"]][str(candidate["index"])] = candidate["outcomes"][str(change.CAP)]
    count, wins = Counter(), Counter()
    for case in new["cases"]:
        seed = case["seed"]
        if seed not in weights[AUGMENTED]:
            continue
        routing = runtime[0]
        choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
        for scope in (PRIOR, AUGMENTED):
            predictions = report["out_of_fold"][NEW][scope]["predictions"][str(seed)]
            for method in METHODS:
                wins[scope, method] += change._live_trial(choices, runtime, weights[scope][seed], method,
                                                          case["methods"][staged.BASELINE]["probes"], predictions, terminal[seed])
                count[scope, method] += 1
    old_report, old_raw = read_file_reference(comparison, report["inputs"]["prior_pause_change_comparison"]["report"])
    earlier, raw = read_file_reference(old_report, json.loads(old_raw)["inputs"]["expanded_training"]["report"])
    expanded_report = json.loads(raw)
    fixed_path, raw = read_file_reference(earlier, expanded_report["inputs"]["current_budget"]["report"])
    _, outcomes = read_file_reference(fixed_path, json.loads(raw)["inputs"]["outcomes"])
    fixed = json.loads(outcomes)
    labels, raw = read_file_reference(earlier, expanded_report["inputs"]["finalist_labels"]["labels"])
    staged_proof, _ = read_file_reference(labels, json.loads(raw)["inputs"]["staged_comparison"]["verification"])
    groups, _, _ = current.labels._cases(staged_proof, comparison)
    history_and_observed = Counter()
    for name, (route, cases) in groups.items():
        routing = route[0]
        for index, case in enumerate(cases, 1):
            seed = case["seed"]
            if name == HISTORICAL:
                predicted = report["out_of_fold"][HISTORICAL][AUGMENTED]["predictions"][str(seed)]
                head = weights[AUGMENTED][seed]
            else:
                predicted = report["observed"][name][AUGMENTED]["predictions"][str(seed)]
                head = lock["weights"][AUGMENTED]
            choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
            for method in METHODS:
                change._live_trial(choices, route, head, method, case["methods"][staged.BASELINE]["probes"], predicted, fixed[name][str(seed)])
                history_and_observed[name] += 1
            if index % 25 == 0 or index == len(cases):
                print(f"replayed augmented readouts on {index}/{len(cases)} {name} deals", file=sys.stderr, flush=True)
    return {"new_training_deal_folds": {scope: {method: {"trials": count[scope, method], "winning_paths": wins[scope, method]}
                                                 for method in METHODS} for scope in (PRIOR, AUGMENTED)},
            "historical_and_observed_augmented_trials": dict(history_and_observed)}


def _verify(comparison, copy, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, copy) or copy.read_bytes() != raw:
        raise ValueError("expected a separate byte-identical augmentation report")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_new_labels"]["verification"])
    lock_path, lock_raw = read_file_reference(comparison, report["inputs"]["selection"])
    twin = copy.with_name(lock_path.name)
    if same_file_path(lock_path, twin) or twin.read_bytes() != lock_raw:
        raise ValueError("expected a separate byte-identical lock and readout export")
    capture = defaultdict(dict)
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        folder = Path(location) / "audit"
        rebuilt = _run(proof, folder, audit=capture)
        temporary = folder / comparison.name
        for key in ("verified_new_labels", "prior_pause_change_comparison"):
            rebuilt["inputs"][key] = {name: _reference(*read_file_reference(temporary, ref), comparison)
                                       for name, ref in rebuilt["inputs"][key].items()}
        write_json(temporary, rebuilt)
        if temporary.read_bytes() != raw or (folder / lock_path.name).read_bytes() != lock_raw:
            raise ValueError("independent augmented fitting changed the lock, choices or readout weights")
    lock = json.loads(lock_raw)
    return {"report": _reference(comparison, raw, target), "readouts": _reference(lock_path, lock_raw, target),
            "byte_identical_reproduction": True, "lock_reproduced_before_observation": True,
            "matched_folds_reproduced": len(report["folds"]), "matched_scope_predictions_reproduced": sum(map(len, capture.values())),
            "actual_opening_trials": _audit_live(comparison, report, lock, capture), "reserved_deals_used": False}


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
            result = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, item) for item in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"augmented finalist readout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
