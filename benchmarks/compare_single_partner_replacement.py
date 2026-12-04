"""Compare keeping either incumbent promotion partner with a fold-fitted replacement gate."""

import argparse
import json
from math import inf, nextafter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_additional_promotion_partners as partners
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_probe_search import score_joint_opening_finalists


peak, promotion = partners.peak, partners.promotion
CONTROL = promotion.CONTROL
KEEP_SECOND, KEEP_THIRD = "keep_current_second", "keep_current_third"
SLOTS = {KEEP_SECOND: 2, KEEP_THIRD: 1}
GATED = {name: f"{name}_gap_gate" for name in SLOTS}
METHODS = (CONTROL, *SLOTS, *GATED.values())
SETTING = {"source": partners.SETTINGS, "slots_replaced": SLOTS, "challenger": "largest_paired_score_outside_current_three",
           "margin": "positive_challenger_minus_replaced_score_fit_inside_training_fold_only",
           "training_gate": "retain_current_coverage_and_model_and_routed_wins_then_add_a_win",
           "observation_gate": "keep_the_locked_control_routed_wins_and_add_one", "budget_changes": 0}
LOCK = "single_partner_lock.json"


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    labels_proof, _ = read_file_reference(source, report["inputs"]["additional_labels"]["verification"])
    _, payload = read_file_reference(source, report["inputs"]["selection"])
    data, _ = partners._inputs(labels_proof, target)
    counts = receipt["fixed_budget_model_branches_reproduced"]
    if (report["settings"] != partners.SETTINGS or receipt["matched_folds_reproduced"] != 4
            or receipt["held_out_scope_predictions_reproduced"] != 700 or counts["observed"] != 231
            or not counts["training"] or receipt["reserved_deals_used"] is not False or report["reserved_validation_deals"] != data[6]):
        raise ValueError("expected verified fixed-budget partner scores and the original reservation")
    return data, report, json.loads(payload), {"verified_partner_fits": reference}


def _baseline(probes):
    return [attempt["opening_index"] for attempt in probes["second_attempts"]]


def _proposals(panel, indices, scores):
    paired = dict(zip(indices, scores, strict=True))
    outside = [index for index in indices if index not in panel]
    if not outside or len(panel) != 3 or len(set(panel)) != 3 or any(index not in paired for index in panel[1:]):
        raise ValueError("expected a protected frozen leader, two scored partners, and challengers outside the incumbent panel")
    challenger = max(outside, key=paired.__getitem__)
    proposals = {}
    for name, slot in SLOTS.items():
        adjusted = list(panel)
        adjusted[slot] = challenger
        proposals[name] = {"finalists": adjusted, "gap": paired[challenger] - paired[panel[slot]],
                           "removed_index": panel[slot], "challenger_index": challenger}
    return proposals


def _project(panel, terminal, positions, outcomes):
    early, late = zip(*(terminal[index] for index in panel), strict=True)
    values = score_joint_opening_finalists([positions[index] for index in panel], early, late)
    selected = panel[max(range(len(panel)), key=values.__getitem__)]
    return {"finalists": panel, "selected": selected, "outcome": outcomes[selected]}


def _training_case(case, route, encoded, terminal, candidates, head, torch):
    rows = encoded["rows"]
    with torch.inference_mode():
        scores = head(encoded["features"][promotion.STAGE]).flatten().tolist()
    panel = _baseline(case["methods"][peak.staged.BASELINE]["probes"])
    proposals = _proposals(panel, [row["index"] for row in rows], scores)
    positions = {row["index"]: row["probe_order"] for row in candidates}
    outcomes = {row["index"]: row["outcomes"][str(partners.labels.CAP)] for row in candidates}
    winners = {index for index, value in outcomes.items() if value["solved"]}
    models = {CONTROL: _project(panel, terminal, positions, outcomes), **{
        name: _project(variant["finalists"], terminal, positions, outcomes) for name, variant in proposals.items()}}
    peak._same_models({CONTROL: models[CONTROL]}, {CONTROL: route["model"][peak.CURRENT]})
    return {**partners._pack(route, winners, models), "proposals": proposals}


def _effect(case, name):
    standard, changed = (case["methods"][method] for method in (CONTROL, name))
    coverage_lost = bool(standard["covered"]) and not changed["covered"]
    standard_won = bool((standard["outcome"] or {}).get("solved"))
    changed_won = bool((changed["outcome"] or {}).get("solved"))
    return bool(coverage_lost or (standard_won and not changed_won)), bool(changed_won and not standard_won)


def _margin(rows, name):
    changes = []
    for row in rows:
        gap = row["proposals"][name]["gap"]
        if gap > 0:
            lost, added = _effect(row, name)
            changes.append((gap, lost, added, added and row["route"] == peak.MODEL))
    margins = {0.0, *(nextafter(gap, inf) for gap, _, _, _ in changes)}
    options = []
    for margin in margins:
        accepted = [(lost, added, routed) for gap, lost, added, routed in changes if gap >= margin]
        wins = sum(added for _, added, _ in accepted)
        if wins and not any(lost for lost, _, _ in accepted):
            options.append((-sum(routed for _, _, routed in accepted), -wins, len(accepted), -margin))
    return -min(options)[-1] if options else None


def _apply(rows, gates):
    for name, gate in gates.items():
        gap = rows["proposals"][name]["gap"]
        methods = rows["methods"]
        methods[GATED[name]] = methods[name] if gate is not None and gap > 0 and gap >= gate else methods[CONTROL]
    return rows


def _summary(groups):
    return {name: {"cases": rows, "summary": promotion._summary(rows, methods=METHODS)} for name, rows in groups.items()}


def _check_live(record, candidates, runtime):
    choices = promotion._choices(record["seed"], runtime)
    outcomes = {row["index"]: row["outcomes"][str(partners.labels.CAP)] for row in candidates}
    for method in (CONTROL, *SLOTS):
        expected = record["methods"][method]
        live = promotion._trial(choices, runtime, CONTROL, {}, outcomes, finalists=expected["finalists"])
        peak._same_models({method: expected}, {method: live})


def _train(groups, folds, encoded, terminal, labels, routes, runtimes, fit, recorded, torch, *, audit):
    predicted = {name: [] for name in groups}
    inventory = {row["seed"]: (name, row) for name, group in groups.items() for row in group}
    before = {row["seed"]: row for group in recorded["folds_out"].values() for row in group[partners.AFTER]["cases"]}
    logs, seen = [], set()
    for fold, verified in zip(folds, recorded["folds"], strict=True):
        held = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        fitting = partners._fit_seeds(fold)[partners.AFTER]
        if set(fitting) != inventory.keys() - held or seen & held:
            raise ValueError("the replacement gate overlaps a validation deal")
        head = fit(fitting)
        if promotion.training._coefficients(head) != verified["weights"][partners.AFTER]:
            raise ValueError("the isolated paired head no longer matches the verified fit")
        data = {seed: _training_case(case, routes[name][seed], encoded[seed], terminal[seed], labels[seed], head, torch)
                for seed, (name, case) in inventory.items()}
        train = [data[seed] for seed in fitting]
        gates = {name: _margin(train, name) for name in SLOTS}
        for seed in sorted(held):
            name, _ = inventory[seed]
            record = _apply(data[seed], gates)
            if record["methods"][CONTROL] != before[seed]["methods"][CONTROL]:
                raise ValueError(f"the incumbent changed on {seed}")
            if audit:
                _check_live(record, labels[seed], runtimes[name])
            predicted[name].append(record)
        logs.append({"fold": fold["fold"], "validation_seeds": sorted(held), "margins": gates})
        seen.update(held)
        print(f"scored both replacement slots on {len(held)} held-out deals in fold {fold['fold']}", file=sys.stderr, flush=True)
    if seen != inventory.keys():
        raise ValueError("the held-out comparison did not cover every seed exactly once")
    return _summary(predicted), logs, inventory


def _observe(older, incumbent, runtimes, head, frozen_gate, model, torch, *, audit):
    outcome = {}
    for name, group in older["observed"].items():
        base = {row["seed"]: row for row in incumbent["observed"][name][partners.AFTER]["cases"]}
        rows = []
        for route in group["cases"]:
            seed = route["seed"]
            archived = base[seed]
            panel = archived["methods"][CONTROL]["finalists"]
            choices = promotion._choices(seed, runtimes[name])
            measured = promotion._capture(seed, choices, runtimes[name], audit=audit, capture_terminal=True)
            if max(measured, key=lambda row: row["snapshots"][promotion.STAGE]["frozen_value"])["index"] != panel[0]:
                raise ValueError(f"the model shortlist changed on observation deal {seed}")
            partners_only = [label for label in measured if label["index"] != panel[0]]
            features = promotion.training._fit_inputs({seed: partners_only}, model, promotion.STAGE, torch, cap=partners.labels.CAP)
            with torch.inference_mode():
                scores = head(features[seed]["features"][promotion.STAGE]).flatten().tolist()
            proposals = _proposals(panel, [row["index"] for row in partners_only], scores)
            outcomes = {row["index"]: row["outcomes"][str(partners.labels.CAP)] for row in measured}
            winners = {index for index, result in outcomes.items() if result["solved"]}
            incumbent_trial = promotion._trial(choices, runtimes[name], CONTROL, {}, outcomes)
            peak._same_models({CONTROL: incumbent_trial}, archived["methods"])
            trials = {CONTROL: incumbent_trial, **{key: promotion._trial(choices, runtimes[name], CONTROL, {}, outcomes, finalists=proposal["finalists"])
                                                   for key, proposal in proposals.items()}}
            for key, proposal in proposals.items():
                if trials[key]["finalists"] != proposal["finalists"]:
                    raise ValueError(f"single-slot replacement failed to reproduce its intended panel on {seed}")
            record = {**partners._pack(route, winners, trials), "proposals": proposals}
            rows.append(_apply(record, frozen_gate))
        outcome[name] = rows
        print(f"replayed both replacement slots on {len(rows)} observation deals in {name}", file=sys.stderr, flush=True)
    return _summary(outcome)


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, archived, recorded_lock, refs = _inputs(proof, target)
    original, groups, known, inherited, new_20, runtimes, reserved, model, torch, frozen, routes, older, _ = data
    encoded, terminal, labels = peak._model_inputs(known, groups, inherited, new_20, runtimes, model, torch)
    folds = partners._folds(original, encoded, set(routes[partners.ADDED]))
    if folds != recorded_lock["folds"]:
        raise ValueError("the new promotion experiment changed the verified folds")

    def fit(seeds):
        return promotion.training._fit(model.state_value, encoded, seeds, promotion.STAGE, promotion.training.METHOD, torch)

    training, logs, inventory = _train(groups, folds, encoded, terminal, labels, routes, runtimes, fit, archived, torch, audit=audit)
    eligible = []
    for method in GATED.values():
        results = [group["summary"][method] for group in training.values()]
        if any(row["added_wins"] for row in results) and not any(row["lost_wins"] or row["lost_coverage"] or row["routed_lost"] for row in results):
            eligible.append(method)
    selected = min(eligible, default=CONTROL, key=lambda method: (-sum(len(g["summary"][method]["routed_added"]) for g in training.values()),
                                                                   -sum(len(g["summary"][method]["added_wins"]) for g in training.values())))
    final = fit(list(encoded))
    coefficients = promotion.training._coefficients(final)
    if coefficients != recorded_lock["coefficients"][partners.AFTER]:
        raise ValueError("the final paired head differs from the verified augmented coefficients")
    baseline = [_training_case(case, routes[name][seed], encoded[seed], terminal[seed], labels[seed], final, torch)
                for seed, (name, case) in inventory.items()]
    gates = {name: _margin(baseline, name) for name in SLOTS}
    output.mkdir(parents=True, exist_ok=False)
    lock = output / LOCK
    write_json(lock, {"selected": selected, "eligible": eligible, "margins": gates, "coefficients": coefficients, "folds": logs})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected} before replaying observation replacements", file=sys.stderr, flush=True)
    observed = _observe(older, archived, runtimes, final, gates, model, torch, audit=audit)
    outcomes = [group["summary"][selected] for group in observed.values()]
    if any(not torch.equal(value, frozen[name]) for name, value in model.state_dict().items()):
        raise ValueError("single-partner fitting changed the frozen model")
    return {"inputs": refs, "settings": SETTING, "folds": logs, "selected": selected, "eligible": eligible,
            "folds_out": training, "observed": observed, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": selected != CONTROL and any(row["routed_added"] for row in outcomes)
            and not any(row["routed_lost"] for row in outcomes)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical single-partner comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_partner_fits"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        folder = Path(directory) / "refit"
        rebuilt = _run(proof, folder, audit=True)
        temp = folder / comparison.name
        rebuilt["inputs"]["verified_partner_fits"] = {key: _reference(*read_file_reference(temp, ref), comparison)
                                                     for key, ref in rebuilt["inputs"]["verified_partner_fits"].items()}
        write_json(temp, rebuilt)
        for name in (comparison.name, LOCK):
            path = comparison.parent / name
            twin = duplicate if name == comparison.name else duplicate.with_name(name)
            if same_file_path(path, twin) or path.read_bytes() != twin.read_bytes() or path.read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"the independent single-slot model trial or gate changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "matched_folds_reproduced": len(report["folds"]), "lock_reproduced_before_observation": True,
            "training_live_model_searches": 3 * sum(len(group["cases"]) for group in report["folds_out"].values()),
            "observation_live_model_searches": 3 * sum(len(group["cases"]) for group in report["observed"].values()),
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
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"single partner replacement comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
