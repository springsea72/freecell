"""Compare preserved-leader promotion before and after adding training-only opening labels."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_additional_finalist_training_labels as labels
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


peak, promotion = labels.peak, labels.peak.promotion
BEFORE, AFTER = "before", "after"
ADDED = "additional_training_deals"
METHODS = promotion.METHODS
SETTINGS = {"promotion": promotion.SETTINGS, "training_scopes": [BEFORE, AFTER], "new_folds": "stratify_by_pair_count_then_deal_seed",
            "comparison": "same_held_out_deals_fixed_routing_and_terminal_budget", "protected": "frozen_leader_and_all_control_coverage_and_wins",
            "selection": "add_a_branch_win_and_retain_existing_routed_wins", "observation": "after_training_lock_keep_routed_wins_and_add_one"}
LOCK = "readouts.json"


def _inputs(proof, target):
    source, fresh, label_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    route_path, added_routes, _ = _linked_archive(source, fresh["inputs"]["verified_training_routes"], target,
                                                 summary_key="training_reservation_disjointness_verified")
    queue_path, queue, _ = _linked_archive(route_path, added_routes["inputs"]["verified_queue_study"], target,
                                          summary_key="lock_reproduced_before_observation")
    peak_path, combined, peak_ref = _linked_archive(queue_path, queue["inputs"]["verified_routes"], target,
                                                   summary_key="lock_reproduced_before_observation")
    recent_proof, _ = read_file_reference(peak_path, combined["inputs"]["new_routes"]["verification"])
    recent_path, _ = read_file_reference(peak_path, combined["inputs"]["new_routes"]["report"])
    previous, data, _ = peak._inputs(recent_proof, target)
    _, previous_fit, previous_ref = _linked_archive(recent_path, previous["inputs"]["verified_promotion"], target,
                                                   summary_key="lock_reproduced_before_observation")
    folds, known, cases, inherited, _, runtimes, reserved, model, torch, frozen, new_20, _, _, _ = data
    if (fresh["settings"] != labels.SETTINGS or previous_fit["settings"] != promotion.SETTINGS or combined["settings"] != peak.SETTINGS
            or receipt["shortlist_outcomes_reproduced"] != 712 or receipt["live_model_routes_reproduced"] != 89
            or receipt["pause_limits_reproduced"] != 2136 or reserved != fresh["reserved_validation_deals"]
            or fresh["training_only_deals"] != added_routes["training_deals"] or len(fresh["cases"]) != 89):
        raise ValueError("expected the verified additional eight-candidate and previous partner experiments")
    _, raw = read_file_reference(source, fresh["labels"])
    latest = {}
    for line in raw.splitlines():
        row = json.loads(line)
        latest.setdefault(row["seed"], []).append(row)
    new_routes = {row["seed"]: row for row in added_routes["cases"] if "root" in row}
    new_cases = {}
    for row in fresh["cases"]:
        seed = row["seed"]
        route = new_routes[seed]
        model_outcome = route["model"][peak.CURRENT]
        arm = {"probes": row["probes"], "outcome": {"solved": row["model_won"], "opening_probe_phase": model_outcome["phase"]}}
        if (row["root_outcome"] != route["root"]["solved"] or row["incumbent_route"] != peak._decision(route, peak.BASELINE)[0]
                or row["probes"]["selected_index"] != model_outcome["selected"] or row["model_won"] != model_outcome["outcome"]["solved"]):
            raise ValueError(f"the additional opening labels do not match the verified paired routes for {seed}")
        new_cases[seed] = {"seed": seed, "methods": {peak.staged.BASELINE: arm}}
    if latest.keys() != new_cases.keys() or latest.keys() != new_routes.keys() or sum(map(len, latest.values())) != 712:
        raise ValueError("the additional labels omitted an actual pause or candidate")
    groups = {**cases, ADDED: list(new_cases.values())}
    route_rows = {**{name: {row["seed"]: row for row in rows} for name, rows in combined["held_out"]["cases"].items()}, ADDED: new_routes}
    if any({row["seed"] for row in group} != route_rows[name].keys() for name, group in groups.items()):
        raise ValueError("the paired root routes and training fold inputs differ")
    old = {row["seed"] for name, group in cases.items() for row in group}
    observed = {row["seed"] for group in previous["observed"].values() for row in group["cases"]}
    if (len(old) != 261 or len(observed) != 77 or old & latest.keys() or (old | latest.keys()) & observed
            or (old | latest.keys() | observed) & set(reserved)):
        raise ValueError("the historical, new, observed, and reserved deals must stay separate")
    return (folds, groups, {**known, ADDED: latest}, inherited, new_20 | latest,
            {**runtimes, ADDED: runtimes[peak.NEW]}, reserved, model, torch, frozen, route_rows, previous, previous_fit), {
        "additional_labels": label_ref, "previous_partner_fit": previous_ref, "verified_route_outcomes": peak_ref,
    }


def _pair_counts(deal):
    rows = deal["rows"]
    winners = sum(row["outcomes"][str(labels.CAP)]["solved"] for row in rows)
    return winners * (len(rows) - winners)


def _folds(folds, encoded, new):
    order = sorted(new, key=lambda seed: (-_pair_counts(encoded[seed]), seed))
    return [{**fold, "additional_validation": sorted(order[index::len(folds)]),
             "additional_training": sorted(new - set(order[index::len(folds)]))} for index, fold in enumerate(folds)]


def _fit_seeds(fold):
    old = fold["historical_training"] + fold["new_training"]
    return {BEFORE: old, AFTER: old + fold["additional_training"]}


def _pack(route_row, winners, methods):
    route, _ = peak._decision(route_row, peak.BASELINE)
    packed = {}
    for name, trial in methods.items():
        result = trial["outcome"]
        packed[name] = {"finalists": trial["finalists"], "selected": trial["selected"],
                        "outcome": None if result is None else {key: item for key, item in result.items() if key != "trace"},
                        "covered": sorted(winners.intersection(trial["finalists"]))}
    return {"seed": route_row["seed"], "route": route, "continued_root_solved": route_row["root"]["solved"],
            "winning_indices": sorted(winners), "methods": packed}


def _replay(method, weights, predictions, choices, runtime, outcomes, live_by_panel):
    trial = predictions[method]
    panel = tuple(trial["finalists"])
    new = panel not in live_by_panel
    if new:
        live_by_panel[panel] = promotion._trial(choices, runtime, method, weights, outcomes)
    peak._same_models({method: trial}, {method: live_by_panel[panel]})
    return new


def _training(groups, folds, encoded, terminal_scores, rows_by_seed, routes, runtimes, previous, fit, torch, *, audit):
    names = {row["seed"]: name for name, group in groups.items() for row in group}
    cases = {row["seed"]: row for group in groups.values() for row in group}
    old = set(cases) - set(routes[ADDED])
    reproduced = {row["seed"]: row["methods"] for group in previous["folds_out"].values() for row in group["cases"]}
    rows = {name: {BEFORE: [], AFTER: []} for name in groups}
    seen, log, searches = set(), [], 0
    for fold in folds:
        scope = _fit_seeds(fold)
        held = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        if (set(scope[BEFORE]) != old - held or set(scope[AFTER]) != cases.keys() - held or held & seen):
            raise ValueError("the matched promotion fits cross or omit a validation deal")
        seen.update(held)
        heads = {name: fit(seeds) for name, seeds in scope.items()}
        weights = {name: promotion.training._coefficients(head) for name, head in heads.items()}
        log.append({"fold": fold["fold"], "additional_validation": fold["additional_validation"], "weights": weights})
        for seed in sorted(held):
            name = names[seed]
            attempts = rows_by_seed[seed]
            outcomes = {item["index"]: item["outcomes"][str(labels.CAP)] for item in attempts}
            winners = {index for index, outcome in outcomes.items() if outcome["solved"]}
            roster = cases[seed]["methods"][peak.staged.BASELINE]["probes"]["second_attempts"]
            leader = roster[0]["opening_index"]
            choices = promotion._choices(seed, runtimes[name]) if audit else None
            live_by_panel = {}
            for window in (BEFORE, AFTER):
                predicted = peak._projection(cases[seed], encoded[seed], terminal_scores[seed], attempts, heads[window], torch)
                if any(trial["finalists"][0] != leader for trial in predicted.values()):
                    raise ValueError(f"an additional readout displaced the frozen leader on {seed}")
                peak._same_models({promotion.CONTROL: predicted[promotion.CONTROL]},
                                  {promotion.CONTROL: routes[name][seed]["model"][peak.CURRENT]})
                if window == BEFORE and seed in reproduced:
                    peak._same_models(predicted, reproduced[seed])
                if audit:
                    for method in METHODS:
                        searches += _replay(method, weights[window], predicted, choices, runtimes[name], outcomes, live_by_panel)
                rows[name][window].append(_pack(routes[name][seed], winners, predicted))
        print(f"compared promotion scopes on {len(held)} held-out deals in fold {fold['fold']}", file=sys.stderr, flush=True)
    if seen != cases.keys():
        raise ValueError("every training deal must be evaluated once outside its fitting fold")
    return rows, log, searches


def _sections(rows):
    return {name: {scope: {"cases": cases, "summary": promotion._summary(cases)} for scope, cases in results.items()}
            for name, results in rows.items()}


def _observed(previous, previous_fit, runtimes, weights, *, audit):
    report, searches = {}, 0
    for name, group in previous["observed"].items():
        before = {row["seed"]: row for row in previous_fit["observed"][name]["cases"]}
        rows = {BEFORE: [], AFTER: []}
        for case in group["cases"]:
            seed = case["seed"]
            cached = before[seed]
            choices = promotion._choices(seed, runtimes[name])
            measured = promotion._capture(seed, choices, runtimes[name], audit=audit, capture_terminal=True)
            outcomes = {item["index"]: item["outcomes"][str(labels.CAP)] for item in measured}
            winners = {index for index, outcome in outcomes.items() if outcome["solved"]}
            if sorted(winners) != cached["winning_indices"]:
                raise ValueError(f"the observation labels changed on {seed}")
            models = {method: promotion._trial(choices, runtimes[name], method, weights, outcomes) for method in METHODS}
            searches += len(models)
            peak._same_models({promotion.CONTROL: models[promotion.CONTROL]}, {promotion.CONTROL: case["model"][peak.CURRENT]})
            leader = cached["methods"][promotion.CONTROL]["finalists"][0]
            if any(model["finalists"][0] != leader for model in models.values() if model["finalists"]):
                raise ValueError(f"a review replay changed the frozen leader on {seed}")
            rows[BEFORE].append(_pack(case, winners, cached["methods"]))
            rows[AFTER].append(_pack(case, winners, models))
        report[name] = rows
        print(f"replayed the fixed and augmented partner searches on {len(group['cases'])} observation deals in {name}", file=sys.stderr, flush=True)
    return report, searches


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, refs = _inputs(proof, target)
    folds, groups, known, inherited, new_20, runtimes, reserved, model, torch, frozen, routes, older, previous_fit = data
    encoded, terminal, labeled = peak._model_inputs(known, groups, inherited, new_20, runtimes, model, torch)
    folds = _folds(folds, encoded, set(routes[ADDED]))

    def fit(seeds):
        return promotion.training._fit(model.state_value, encoded, seeds, promotion.STAGE, promotion.training.METHOD, torch)

    raw, fold_log, training_replays = _training(groups, folds, encoded, terminal, labeled, routes, runtimes, previous_fit, fit, torch, audit=audit)
    sections = _sections(raw)
    eligible = []
    for name in METHODS[1:]:
        scores = [group[AFTER]["summary"][name] for group in sections.values()]
        if any(score["added_wins"] for score in scores) and not any(score["lost_coverage"] or score["lost_wins"] or score["routed_lost"] for score in scores):
            eligible.append(name)
    selected = min(eligible, default=promotion.CONTROL, key=lambda name: (-sum(len(group[AFTER]["summary"][name]["routed_added"]) for group in sections.values()),
                                                                         -sum(len(group[AFTER]["summary"][name]["added_wins"]) for group in sections.values())))
    old_seeds = [row["seed"] for name in (peak.OLD, peak.NEW) for row in groups[name]]
    coefficients = {BEFORE: promotion.training._coefficients(fit(old_seeds)), AFTER: promotion.training._coefficients(fit(list(encoded)))}
    saved = previous_fit["inputs"]["selection"]
    old_path, _ = read_file_reference(target, refs["previous_partner_fit"]["report"])
    _, prior_lock = read_file_reference(old_path, saved)
    if coefficients[BEFORE] != json.loads(prior_lock)["coefficients"]:
        raise ValueError("the unaugmented training scope did not reproduce its frozen coefficients")
    output.mkdir(parents=True, exist_ok=False)
    lock = output / LOCK
    write_json(lock, {"selected": selected, "eligible": eligible, "coefficients": coefficients, "folds": folds})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected} before replaying observation partners", file=sys.stderr, flush=True)
    observed, observation_replays = _observed(older, previous_fit, runtimes, coefficients[AFTER], audit=audit)
    observations = _sections(observed)
    actual = [group[AFTER]["summary"][selected] for group in observations.values()]
    pair_counts = {}
    for name, rows in groups.items():
        counts = [_pair_counts(encoded[row["seed"]]) for row in rows]
        pair_counts[name] = {"pauses": len(rows), "pairs": sum(counts), "deals_with_pairs": sum(bool(count) for count in counts)}
    if any(not torch.equal(param, frozen[name]) for name, param in model.state_dict().items()):
        raise ValueError("partner fitting changed the frozen model")
    return {"inputs": refs, "settings": SETTINGS, "folds": fold_log, "training_pairs": pair_counts, "folds_out": sections,
            "observed": observations, "selected": selected, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": selected != promotion.CONTROL and any(row["routed_added"] for row in actual)
            and not any(row["routed_lost"] for row in actual)}, {"training": training_replays, "observed": observation_replays}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical promotion scope comparisons")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["additional_labels"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory) / "refit"
        rebuilt, searches = _run(proof, output, audit=True)
        temp = output / comparison.name
        for name in ("additional_labels", "previous_partner_fit", "verified_route_outcomes"):
            rebuilt["inputs"][name] = {key: _reference(*read_file_reference(temp, ref), comparison) for key, ref in rebuilt["inputs"][name].items()}
        write_json(temp, rebuilt)
        for name in (comparison.name, LOCK):
            path = comparison.parent / name
            copy = duplicate if name == comparison.name else duplicate.with_name(name)
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent matched fits or actual branch outcomes changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "matched_folds_reproduced": len(saved["folds"]), "lock_reproduced_before_observation": True,
            "held_out_scope_predictions_reproduced": sum(len(data["cases"]) for group in saved["folds_out"].values() for data in group.values()),
            "fixed_budget_model_branches_reproduced": searches, "reserved_deals_used": False}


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
        print(f"additional promotion partner comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
