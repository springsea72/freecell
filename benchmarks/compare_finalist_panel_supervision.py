"""Learn single-partner replacements from whole-panel terminal outcomes."""

import argparse
from collections import Counter
import json
from math import inf, nextafter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_single_partner_replacement as swap
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from learned_policy import state_value_scores_from_output
from policy_features import MOVE_FEATURE_SIZE, state_to_features


partners, peak, promotion = swap.partners, swap.peak, swap.promotion
CONTROL, SCALAR, ENCODED = swap.CONTROL, "scalar", "encoded"
FEATURES = (SCALAR, ENCODED)
METHODS = (CONTROL, *FEATURES, *(f"{name}_gate" for name in FEATURES))
NEUTRAL, GAIN, LOSS = range(3)
CAP = str(partners.labels.CAP)
EPOCHS, LR, PENALTY = 120, 0.035, 0.02
LOCK, DATASET = "panel_readouts.json", "panel_labels.jsonl"
SETTINGS = {"source": swap.SETTING, "alternatives": "five_outsiders_for_either_partner_in_existing_slot_order",
            "targets": ["no_new_model_win_or_regression", "added_model_win", "lost_model_win_or_coverage"],
            "features": "frozen_and_current_readout_20_node_scores_and_candidate_encoding_differences",
            "terminal_scores": "score_in_the_actual_three_candidate_batch_before_joint_ranking",
            "optimizer": {"epochs": EPOCHS, "learning_rate": LR, "l2": PENALTY, "weighting": "equal_classes_then_deals"},
            "ranking": "gain_logit_minus_loss_logit", "gate": "fit_only_on_training_keep_all_coverage_and_wins_add_a_model_win",
            "observation": "after_training_lock", "additional_search_nodes_in_policy": 0}


def _inputs(verification, target):
    source, previous, reference = _archive(verification, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(verification.read_bytes())
    input_proof, _ = read_file_reference(source, previous["inputs"]["verified_partner_fits"]["verification"])
    data, archived, lock, _ = swap._inputs(input_proof, target)
    if (previous["settings"] != swap.SETTING or receipt["matched_folds_reproduced"] != 4
            or receipt["training_live_model_searches"] != 1050 or receipt["observation_live_model_searches"] != 231
            or previous["reserved_validation_deals"] != data[6] or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified single-slot comparison and untouched reservation")
    return data, archived, lock, previous, {"verified_single_replacement": reference}


def _panels(roster, candidates):
    if len(roster) != 3 or len(set(roster)) != 3 or len(candidates) != 8 or len(set(candidates)) != 8 or set(roster) - set(candidates):
        raise ValueError("expected three distinct incumbent openings in an eight-candidate shortlist")
    return [(slot, candidate, [*roster[:slot], candidate, *roster[slot + 1:]])
            for slot in (1, 2) for candidate in candidates if candidate not in roster]


def _trial_record(result, outcomes):
    return {"finalists": result["finalists"], "selected": result["selected"],
            "outcome": {"solved": result["outcome"]["solved"]},
            "covered": [index for index in sorted(result["finalists"]) if outcomes[index]["solved"]]}


def _change_features(slot, challenger, outgoing, kept, leader, first, vectors):
    delta = [a - b for comparison in (outgoing, kept, leader) for a, b in zip(first[challenger], first[comparison], strict=True)]
    scalar = [float(slot == 2), *first[challenger], *first[outgoing], *first[kept], *first[leader], *delta]
    encoded = [*scalar, *(vectors[challenger] - vectors[outgoing]).tolist(), *(vectors[challenger] - vectors[kept]).tolist()]
    return scalar, encoded


def _deal(seed, route, roster, candidates, first, vectors, outcomes, run):
    baseline = _trial_record(run(roster), outcomes)
    selected_route, _ = peak._decision(route, peak.BASELINE)
    trials, features = [], {name: [] for name in FEATURES}
    for slot, challenger, panel in _panels(roster, candidates):
        outgoing, kept = roster[slot], roster[3 - slot]
        result = _trial_record(run(panel), outcomes)
        gains = result["outcome"]["solved"] and not baseline["outcome"]["solved"]
        harms = ((baseline["outcome"]["solved"] and not result["outcome"]["solved"])
                 or (bool(baseline["covered"]) and not result["covered"]))
        category = GAIN if gains else LOSS if harms else NEUTRAL
        scalar, encoded = _change_features(slot, challenger, outgoing, kept, roster[0], first, vectors)
        features[SCALAR].append(scalar)
        features[ENCODED].append(encoded)
        trials.append({"slot": slot, "challenger": challenger, "class": category, **result})
    return {"seed": seed, "route": selected_route, "continued_root_solved": route["root"]["solved"],
            "control": baseline, "trials": trials}, features


def _first_features(rows, model, torch):
    observations = [row["snapshots"][promotion.STAGE] for row in rows]
    encoded = promotion.training._fit_inputs({rows[0]["seed"]: rows}, model, promotion.STAGE, torch, cap=partners.labels.CAP)
    features = encoded[rows[0]["seed"]]["features"][promotion.STAGE]
    indices = [row["index"] for row in rows]
    scores = {index: (snap["frozen_value"], snap["learned_value"]) for index, snap in zip(indices, observations, strict=True)}
    return scores, dict(zip(indices, features, strict=True))


def _project(panel, positions, states, outcomes, runtime):
    _, (value, torch, _), readout = runtime
    early = torch.tensor([states["40"][index] for index in panel], dtype=torch.float32, device=value.device)
    late = torch.tensor([states["120"][index] + [0.0] * MOVE_FEATURE_SIZE for index in panel], dtype=torch.float32, device=value.device)
    with torch.inference_mode():
        scores_40 = torch.nn.functional.linear(value.model.state_encoder(early), *readout).flatten().tolist()
        scores_120 = state_value_scores_from_output(value.model(late)).tolist()
    terminal = dict(zip(panel, zip(scores_40, scores_120, strict=True), strict=True))
    return swap._project(panel, terminal, positions, outcomes)


def _training_cases(groups, rows_by_seed, first_pauses, route_rows, runtimes, model, torch, previous, *, audit):
    cohorts, features = {}, {}
    prior = {row["seed"]: row for group in previous["folds_out"].values() for row in group["cases"]}
    for name, rows in groups.items():
        entries = {}
        for count, case in enumerate(rows, 1):
            seed = case["seed"]
            route = route_rows[name][seed]
            roster = swap._baseline(case["methods"][peak.staged.BASELINE]["probes"])
            candidates = rows_by_seed[seed]
            positions = {row["index"]: row["probe_order"] for row in candidates}
            outcomes = {row["index"]: row["outcomes"][CAP] for row in candidates}
            states = {stage: {row["index"]: state_to_features(row["snapshots"][stage]["state"]) for row in candidates}
                      for stage in ("40", "120")}
            paused = promotion._bind(first_pauses[seed], candidates)
            first, encoded = _first_features(paused, model, torch)
            runtime = runtimes[name]
            choices = promotion._choices(seed, runtime) if audit else None

            def project(panel):
                projected = _project(panel, positions, states, outcomes, runtime)
                if audit and panel != roster:
                    live = promotion._trial(choices, runtime, CONTROL, {}, outcomes, finalists=panel)
                    try:
                        peak._same_models({CONTROL: projected}, {CONTROL: live})
                    except ValueError as exc:
                        raise ValueError(f"{exc} on {seed}/{panel}, projected {projected['selected']}, live {live['selected']}") from exc
                return projected

            peak._same_models({CONTROL: _project(roster, positions, states, outcomes, runtime)},
                              {CONTROL: route["model"][peak.CURRENT]})
            entry, features[seed] = _deal(seed, route, roster, list(positions), first, encoded, outcomes, project)
            known = {tuple(result["finalists"]): result for result in prior[seed]["methods"].values()}
            for result in (entry["control"], *entry["trials"]):
                if tuple(result["finalists"]) in known:
                    saved = known[tuple(result["finalists"])]
                    if any(result[key] != saved[key] for key in ("selected", "covered")) or result["outcome"]["solved"] != saved["outcome"]["solved"]:
                        raise ValueError(f"the archived fixed-budget search differs on {seed}")
            entries[seed] = entry
            if audit and count % 50 == 0:
                print(f"independently replayed all ten panels on {count}/{len(rows)} {name} deals", file=sys.stderr, flush=True)
        cohorts[name] = entries
        print(f"labeled all ten fixed-budget panels on {len(entries)} {name} deals", file=sys.stderr, flush=True)
    return cohorts, features


def _fit(seeds, deals, vectors, feature, torch):
    keys, targets, rows = [], [], []
    for seed in seeds:
        for trial, vector in zip(deals[seed]["trials"], vectors[seed][feature], strict=True):
            keys.append((seed, trial["class"]))
            targets.append(trial["class"])
            rows.append(vector)
    per_deal = Counter(keys)
    per_class = Counter(category for _, category in per_deal)
    if per_class.keys() != {NEUTRAL, GAIN, LOSS}:
        raise ValueError("a training fold does not contain neutral, winning and harmful replacements")
    x = torch.tensor(rows, dtype=torch.float32)
    center, scale = x.mean(dim=0), x.std(dim=0, unbiased=False).clamp_min(1e-3)
    x = (x - center) / scale
    target = torch.tensor(targets, dtype=torch.long)
    weights = torch.tensor([1 / (3 * per_class[category] * per_deal[seed, category]) for seed, category in keys], dtype=torch.float32)
    head = torch.nn.Linear(x.shape[1], 3)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.Adam(head.parameters(), lr=LR)
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        errors = torch.nn.functional.cross_entropy(head(x), target, reduction="none")
        loss = (weights * errors).sum() + PENALTY * head.weight.square().sum()
        loss.backward()
        optimizer.step()
    return head.eval(), center, scale


def _scores(fitted, rows, torch):
    head, center, scale = fitted
    with torch.inference_mode():
        values = head((torch.tensor(rows, dtype=torch.float32) - center) / scale)
        return (values[:, GAIN] - values[:, LOSS]).tolist()


def _plan(fits, features, deal, torch):
    result = {}
    for method, fitted in fits.items():
        scores = _scores(fitted, features[method], torch)
        index = max(range(len(scores)), key=scores.__getitem__)
        result[method] = (scores[index], deal["trials"][index])
    return result


def _margin(seeds, plan, feature, deals):
    trials = []
    for seed in seeds:
        value, proposal = plan[seed][feature]
        if value > 0:
            gained = proposal["class"] == GAIN
            trials.append((value, proposal["class"] == LOSS, gained, gained and deals[seed]["route"] == peak.MODEL))
    options = []
    for limit in {0.0, *(nextafter(score, inf) for score, _, _, _ in trials)}:
        chosen = [(lost, added, routed) for score, lost, added, routed in trials if score >= limit]
        gains = sum(added for _, added, _ in chosen)
        if gains and not any(lost for lost, _, _ in chosen):
            options.append((-sum(routed for _, _, routed in chosen), -gains, len(chosen), -limit))
    return -min(options)[-1] if options else None


def _scored(deal, plan, gates):
    methods = {CONTROL: deal["control"]}
    scores = {}
    for feature, (score, trial) in plan.items():
        scores[feature] = score
        methods[feature] = trial
        gate = gates[feature]
        methods[f"{feature}_gate"] = trial if gate is not None and score > 0 and score >= gate else deal["control"]
    return {"seed": deal["seed"], "route": deal["route"], "continued_root_solved": deal["continued_root_solved"], "scores": scores, "methods": methods}


def _train(cohorts, vectors, folds, torch):
    deals = {seed: row for rows in cohorts.values() for seed, row in rows.items()}
    held, log = {}, []
    for fold in folds:
        fit_seeds = partners._fit_seeds(fold)[partners.AFTER]
        validation = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        if set(fit_seeds) != deals.keys() - validation or validation & held.keys():
            raise ValueError("an outcome-trained replacement fold overlaps or omits validation deals")
        fits = {feature: _fit(fit_seeds, deals, vectors, feature, torch) for feature in FEATURES}
        train_plan = {seed: _plan(fits, vectors[seed], deals[seed], torch) for seed in fit_seeds}
        gates = {feature: _margin(fit_seeds, train_plan, feature, deals) for feature in FEATURES}
        for seed in validation:
            held[seed] = _scored(deals[seed], _plan(fits, vectors[seed], deals[seed], torch), gates)
        log.append({"fold": fold["fold"], "validation_seeds": sorted(validation), "margins": gates})
        print(f"trained end-to-end panel supervision in fold {fold['fold']}/{len(folds)}", file=sys.stderr, flush=True)
    if held.keys() != deals.keys():
        raise ValueError("the panel comparison did not evaluate every training deal outside its fitting fold")
    groups = {name: [held[seed] for seed in rows] for name, rows in cohorts.items()}
    return deals, _summaries(groups), log


def _summaries(groups):
    return {name: {"cases": rows, "summary": promotion._summary(rows, methods=METHODS)} for name, rows in groups.items()}


def _export(fitted):
    head, center, scale = fitted
    return {"weights": head.weight.detach().tolist(), "bias": head.bias.detach().tolist(), "center": center.tolist(), "scale": scale.tolist()}


def _observe(older, archived, runtimes, model, final, gates, torch, *, audit):
    evaluated, coverage = {}, {}
    for name, cohort in older["observed"].items():
        known = {row["seed"]: row for row in archived["observed"][name][partners.AFTER]["cases"]}
        rows, opportunities = [], []
        for route in cohort["cases"]:
            seed = route["seed"]
            choices = promotion._choices(seed, runtimes[name])
            measured = promotion._capture(seed, choices, runtimes[name], audit=audit, capture_terminal=True)
            first, vectors = _first_features(measured, model, torch)
            outcomes = {row["index"]: row["outcomes"][CAP] for row in measured}
            roster = known[seed]["methods"][CONTROL]["finalists"]
            baseline = promotion._trial(choices, runtimes[name], CONTROL, {}, outcomes)
            peak._same_models({CONTROL: baseline}, known[seed]["methods"])

            def live(panel):
                if panel == roster:
                    return baseline
                result = promotion._trial(choices, runtimes[name], CONTROL, {}, outcomes, finalists=panel)
                if result["finalists"] != panel:
                    raise ValueError(f"an observation replacement changed the fixed panel on {seed}")
                return result

            deal, feature_rows = _deal(seed, route, roster, list(outcomes), first, vectors, outcomes, live)
            rows.append(_scored(deal, _plan(final, feature_rows, deal, torch), gates))
            opportunities.extend({"seed": seed, "slot": trial["slot"], "challenger": trial["challenger"], "selected": trial["selected"]}
                                 for trial in deal["trials"] if trial["class"] == GAIN)
        evaluated[name], coverage[name] = rows, opportunities
        print(f"replayed all promotion panels on {len(rows)} observation deals in {name}", file=sys.stderr, flush=True)
    return _summaries(evaluated), coverage


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, archived, prior_lock, previous, refs = _inputs(proof, target)
    initial, groups, known, inherited, new_20, runtimes, reserved, model, torch, frozen, routes, older, _ = data
    encoded, _, candidates = peak._model_inputs(known, groups, inherited, new_20, runtimes, model, torch)
    folds = partners._folds(initial, encoded, set(routes[partners.ADDED]))
    if folds != prior_lock["folds"]:
        raise ValueError("the original seed partition changed")
    cohorts, vectors = _training_cases(groups, candidates, inherited | new_20, routes, runtimes, model, torch, previous, audit=audit)
    deals, training, log = _train(cohorts, vectors, folds, torch)
    eligible = []
    for feature in FEATURES:
        method = f"{feature}_gate"
        outcomes = [group["summary"][method] for group in training.values()]
        if any(row["added_wins"] for row in outcomes) and not any(row["lost_wins"] or row["lost_coverage"] or row["routed_lost"] for row in outcomes):
            eligible.append(method)
    selected = min(eligible, default=CONTROL, key=lambda method: (-sum(len(group["summary"][method]["routed_added"]) for group in training.values()),
                                                                  -sum(len(group["summary"][method]["added_wins"]) for group in training.values())))
    all_seeds = list(deals)
    fitted = {feature: _fit(all_seeds, deals, vectors, feature, torch) for feature in FEATURES}
    fit_plan = {seed: _plan(fitted, vectors[seed], deals[seed], torch) for seed in all_seeds}
    gates = {feature: _margin(all_seeds, fit_plan, feature, deals) for feature in FEATURES}
    output.mkdir(parents=True, exist_ok=False)
    lock = output / LOCK
    write_json(lock, {"selected": selected, "eligible": eligible, "margins": gates, "weights": {name: _export(head) for name, head in fitted.items()}})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    labels = output / DATASET
    write_jsonl(labels, (deals[seed] for seed in sorted(deals)))
    refs["training_panels"] = _reference(labels, labels.read_bytes(), target)
    print(f"locked {selected} before evaluating observed panels", file=sys.stderr, flush=True)
    observed, opportunities = _observe(older, archived, runtimes, model, fitted, gates, torch, audit=audit)
    if any(not torch.equal(value, frozen[name]) for name, value in model.state_dict().items()):
        raise ValueError("fitting replacement outcomes changed the frozen model")
    observed_results = [group["summary"][selected] for group in observed.values()]
    inventory = {name: {"panels": dict(Counter(trial["class"] for row in rows.values() for trial in row["trials"])),
                        "gain_deals": sorted(seed for seed, row in rows.items() if any(trial["class"] == GAIN for trial in row["trials"])),
                        "loss_deals": sorted(seed for seed, row in rows.items() if any(trial["class"] == LOSS for trial in row["trials"]))}
                 for name, rows in cohorts.items()}
    return {"inputs": refs, "settings": SETTINGS, "training_inventory": inventory, "folds": log, "selected": selected,
            "folds_out": training, "observed": observed, "observed_possible_model_gains": opportunities, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": selected != CONTROL and any(o["routed_added"] for o in observed_results)
            and not any(o["routed_lost"] for o in observed_results)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separately generated byte-identical whole-panel label comparisons")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_single_replacement"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        folder = Path(directory) / "refit"
        rebuilt = _run(proof, folder, audit=True)
        temp = folder / comparison.name
        rebuilt["inputs"]["verified_single_replacement"] = {key: _reference(*read_file_reference(temp, ref), comparison)
                                                           for key, ref in rebuilt["inputs"]["verified_single_replacement"].items()}
        write_json(temp, rebuilt)
        for name in (comparison.name, DATASET, LOCK):
            path = comparison.parent / name
            copy = duplicate if name == comparison.name else duplicate.with_name(name)
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"the independent live panels or fits changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "lock_reproduced_before_observation": True, "matched_folds_reproduced": len(saved["folds"]),
            "training_replacement_trials_reproduced": sum(sum(group["panels"].values()) for group in saved["training_inventory"].values()),
            "observation_live_searches_reproduced": 11 * sum(len(group["cases"]) for group in saved["observed"].values()), "reserved_deals_used": False}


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
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"finalist panel supervision failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
