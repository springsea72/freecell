"""Train terminal corrections on 40-to-120-node changes with matched deal folds."""

import argparse
import json
from math import inf, nextafter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_independent_finalist_scores as terminal
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_fusion import state_dict_from_key
from policy_features import state_to_features


partners, peak, promotion = terminal.partners, terminal.peak, terminal.promotion
CONTROL, ANCHOR = terminal.CONTROL, "independent_anchor_gate"
HISTORY, AUGMENTED = "history_correction", "augmented_correction"
SCOPES = (HISTORY, AUGMENTED)
METHODS = (CONTROL, ANCHOR, *SCOPES, *(f"{name}_gate" for name in SCOPES))
LOCK = "terminal_corrections.json"
SETTINGS = {"source": terminal.SETTINGS, "anchor": "verified_fold_specific_eight_candidate_score",
            "correction": "zero_initialized_bias_free_linear_on_encoding_120_minus_40",
            "historical_training": "8101_8700_pauses_only", "augmented_training": "include_9001_9500_pauses",
            "gate_calibration": "same_full_training_complement_for_both_corrections",
            "selection": "keep_existing_model_and_routed_wins_add_one", "observation": "after_lock", "additional_search_nodes": 0}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    prior, _ = read_file_reference(source, report["inputs"]["verified_training_panels"]["verification"])
    _, raw = read_file_reference(source, report["inputs"]["selection"])
    data, earlier, locks, _ = terminal._inputs(prior, target)
    if (report["settings"] != terminal.SETTINGS or receipt["matched_folds_reproduced"] != 4
            or receipt["training_live_searches"] != 1750 or receipt["observation_live_searches"] != 385
            or receipt["reserved_deals_used"] is not False or report["reserved_validation_deals"] != data[6]):
        raise ValueError("expected verified isolated scores and their unchanged reservation")
    return data, earlier, locks, report, json.loads(raw), {"verified_independent_scores": reference}


def _delta(early, late, model, torch):
    with torch.inference_mode():
        before = model.state_encoder(torch.tensor([state_to_features(early)], dtype=torch.float32))
        after = model.state_encoder(torch.tensor([state_to_features(late)], dtype=torch.float32))
    return (after - before).flatten().tolist()


def _prepare(rows, labels, model, torch):
    return {seed: {"rows": [{"outcome": rows[seed]["outcomes"][row["index"]]} for row in group],
                   "features": {"120": torch.tensor([_delta(row["snapshots"]["40"]["state"], row["snapshots"]["120"]["state"], model, torch)
                                                     for row in group], dtype=torch.float32)}} for seed, group in labels.items()}


def _bases(rows, anchor):
    return {seed: terminal._scores(anchor, row["positions"]) for seed, row in rows.items()}


def _fit(initial, encoded, seeds, offsets, torch):
    logits = {seed: torch.tensor(list(offsets[seed].values()), dtype=torch.float32) for seed in seeds}
    fitted = promotion.training._fit(initial, encoded, seeds, "120", promotion.training.METHOD, torch, fixed_logits=logits)
    return fitted.weight.detach().flatten().tolist()


def _residual(weight, vectors, torch):
    with torch.inference_mode():
        return [torch.nn.functional.linear(torch.tensor([vector], dtype=torch.float32), weight).item() for vector in vectors]


def _score_tables(rows, bases, encoded, fits, torch):
    prepared = {name: torch.tensor([weight], dtype=torch.float32) for name, weight in fits.items()}
    values = {}
    for seed, row in rows.items():
        base = bases[seed]
        if list(base) != list(row["positions"]):
            raise ValueError("terminal score and candidate orders disagree")
        corrections = {name: _residual(weight, encoded[seed]["features"]["120"].tolist(), torch) for name, weight in prepared.items()}
        values[seed] = {name: {index: score + delta for (index, score), delta in zip(base.items(), results, strict=True)}
                        for name, results in corrections.items()}
    return values


def _proposal(row, scores):
    selected = max(row["finalists"], key=lambda index: (scores[index], -row["order"][index]))
    return selected, scores[selected] - scores[row["control"]]


def _gate(seeds, rows, proposals, name):
    changes = []
    for seed in seeds:
        row = rows[seed]
        selected, gap = proposals[seed][name]
        if gap > 0 and selected != row["control"]:
            baseline = row["outcomes"][row["control"]]["solved"]
            changed = row["outcomes"][selected]["solved"]
            gains = changed and not baseline
            changes.append((gap, baseline and not changed, gains, gains and row["route"] == peak.MODEL))
    choices = []
    for limit in {0.0, *(nextafter(gap, inf) for gap, _, _, _ in changes)}:
        moves = [(lost, added, routed) for gap, lost, added, routed in changes if gap >= limit]
        wins = sum(added for _, added, _ in moves)
        if wins and not any(lost for lost, _, _ in moves):
            choices.append((-sum(routed for _, _, routed in moves), -wins, len(moves), -limit))
    return -min(choices)[-1] if choices else None


def _when_gated(control, proposed, gap, margin):
    return proposed if margin is not None and gap > 0 and gap >= margin else control


def _predictions(row, base, proposed, gates, anchor_margin):
    control = row["control"]
    anchor, gap = _proposal(row, base)
    selected = {CONTROL: control, ANCHOR: _when_gated(control, anchor, gap, anchor_margin)}
    for name, (candidate, difference) in proposed.items():
        selected[name] = candidate
        selected[f"{name}_gate"] = _when_gated(control, candidate, difference, gates[name])
    covered = sorted(index for index in row["finalists"] if row["outcomes"][index]["solved"])
    return {"seed": row["seed"], "route": row["route"], "continued_root_solved": row["continued_root_solved"],
            "methods": {name: {"finalists": row["finalists"], "selected": index, "covered": covered,
                               "outcome": {"solved": row["outcomes"][index]["solved"]}} for name, index in selected.items()}}


def _live_correction(weight, runtime):
    _, (value, torch, _), _ = runtime
    coefficients = torch.tensor([weight], dtype=torch.float32)

    def evaluate(early, late):
        vectors = [_delta(state_dict_from_key(a.state_key), state_dict_from_key(b.state_key), value.model, torch)
                   for a, b in zip(early, late, strict=True)]
        return _residual(coefficients, vectors, torch)

    return evaluate


def _live(row, runtime, outcomes, anchor, anchor_margin, weights, gates):
    choices = promotion._choices(row["seed"], runtime)
    methods = {CONTROL: terminal._live(choices, runtime, outcomes, None, None, gated=False),
               ANCHOR: terminal._live(choices, runtime, outcomes, anchor, anchor_margin, gated=True)}
    for name, weight in weights.items():
        correction = _live_correction(weight, runtime)
        methods[name] = terminal._live(choices, runtime, outcomes, anchor, None, gated=False, correction=correction)
        methods[f"{name}_gate"] = terminal._live(choices, runtime, outcomes, anchor, gates[name], gated=True, correction=correction)
    return methods


def _summary(groups):
    return {name: {"cases": rows, "summary": promotion._summary(rows, methods=METHODS)} for name, rows in groups.items()}


def _train(groups, folds, locked, encoded, runtimes, fit, torch, previous, *, audit):
    rows = {seed: row for group in groups.values() for seed, row in group.items()}
    names = {seed: name for name, group in groups.items() for seed in group}
    recorded = {row["seed"]: row["methods"] for group in previous["folds_out"].values() for row in group["cases"]}
    old, held, log = set(groups[peak.OLD]), {}, []
    for fold, baseline in zip(folds, locked, strict=True):
        valid = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        fitting = partners._fit_seeds(fold)[partners.AFTER]
        historical = fold["historical_training"]
        if (valid & held.keys() or set(fitting) != rows.keys() - valid or set(historical) != old - valid
                or baseline["fold"] != fold["fold"] or set(baseline["validation_seeds"]) != valid):
            raise ValueError("the correction uses different fitting and validation deals")
        anchor = baseline["readouts"][terminal.EIGHT]
        anchor_margin = baseline["margins"][terminal.EIGHT]
        bases = _bases(rows, anchor)
        weights = {HISTORY: fit(historical, bases), AUGMENTED: fit(fitting, bases)}
        corrected = _score_tables(rows, bases, encoded, weights, torch)
        proposals = {seed: {name: _proposal(row, table) for name, table in corrected[seed].items()} for seed, row in rows.items()}
        gates = {name: _gate(fitting, rows, proposals, name) for name in SCOPES}
        for seed in sorted(valid):
            row = rows[seed]
            prediction = _predictions(row, bases[seed], proposals[seed], gates, anchor_margin)
            for name, reference in ((CONTROL, CONTROL), (ANCHOR, f"{terminal.EIGHT}_gate")):
                if prediction["methods"][name] != recorded[seed][reference]:
                    raise ValueError(f"an unchanged terminal control drifted on {seed}/{name}")
            if audit:
                actual = _live(row, runtimes[names[seed]], row["outcomes"], anchor, anchor_margin, weights, gates)
                for name, result in actual.items():
                    expected = prediction["methods"][name]
                    if any(result[key] != expected[key] for key in ("selected", "finalists", "covered")) or result["outcome"]["solved"] != expected["outcome"]["solved"]:
                        raise ValueError(f"the fixed-budget live correction differs on {seed}/{name}")
            held[seed] = prediction
        log.append({"fold": fold["fold"], "validation_seeds": sorted(valid), "historical_training_pauses": len(historical),
                    "augmented_training_pauses": len(fitting), "margins": gates, "corrections": weights})
        print(f"compared historical and augmented correction on {len(valid)} holdouts in fold {fold['fold']}", file=sys.stderr, flush=True)
    if held.keys() != rows.keys():
        raise ValueError("some candidate groups lacked a separate validation prediction")
    return rows, _summary({name: [held[seed] for seed in group] for name, group in groups.items()}), log


def _observe(older, immediate, runtimes, anchor, anchor_margin, weights, gates, *, audit):
    groups = {}
    for name, group in older["observed"].items():
        cached = {row["seed"]: row for row in immediate["observed"][name]["cases"]}
        rows = []
        for route in group["cases"]:
            seed = route["seed"]
            runtime = runtimes[name]
            choices = promotion._choices(seed, runtime)
            measured = promotion._capture(seed, choices, runtime, audit=audit, capture_terminal=True)
            outcomes = {row["index"]: row["outcomes"][terminal.CAP] for row in measured}
            trials = _live(route, runtime, outcomes, anchor, anchor_margin, weights, gates)
            expected = cached[seed]["methods"]
            for method, archived in ((CONTROL, CONTROL), (ANCHOR, f"{terminal.EIGHT}_gate")):
                winner, source = trials[method], expected[archived]
                if winner["selected"] != source["selected"] or winner["finalists"] != source["finalists"] or winner["outcome"]["solved"] != source["outcome"]["solved"]:
                    raise ValueError(f"the unchanged observation comparator differs on {seed}/{method}")
            if any(result["finalists"] != trials[CONTROL]["finalists"] for result in trials.values()):
                raise ValueError(f"a corrected terminal decision changed the incumbent shortlist on {seed}")
            rows.append(partners._pack(route, {index for index, result in outcomes.items() if result["solved"]}, trials))
        groups[name] = rows
        print(f"replayed both data scopes on {len(rows)} observed fixed promotion deals in {name}", file=sys.stderr, flush=True)
    return _summary(groups)


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, earlier, locks, report, prior, refs = _inputs(proof, target)
    _, groups, known, _, _, runtimes, reserved, model, torch, frozen, routes, older, _ = data
    rows = terminal._training_rows(groups, known, routes, runtimes, earlier)
    by_seed = {seed: row for group in rows.values() for seed, row in group.items()}
    candidates = {seed: group for corpus in known.values() for seed, group in corpus.items()}
    encoded = _prepare(by_seed, candidates, model, torch)
    start = torch.nn.Linear(model.state_value.in_features, 1, bias=False)
    torch.nn.init.zeros_(start.weight)

    def fit(seeds, offsets):
        return _fit(start, encoded, seeds, offsets, torch)

    by_seed, history, logs = _train(rows, locks["folds"], prior["folds"], encoded, runtimes, fit, torch, report, audit=audit)
    eligible = []
    for scope in SCOPES:
        name = f"{scope}_gate"
        scores = [group["summary"][name] for group in history.values()]
        if any(row["added_wins"] for row in scores) and not any(row["lost_wins"] or row["routed_lost"] for row in scores):
            eligible.append(name)
    selected = min(eligible, default=CONTROL, key=lambda name: (-sum(len(group["summary"][name]["routed_added"]) for group in history.values()),
                                                                -sum(len(group["summary"][name]["added_wins"]) for group in history.values())))
    anchor, anchor_margin = prior["readouts"][terminal.EIGHT], prior["margins"][terminal.EIGHT]
    bases = _bases(by_seed, anchor)
    weights = {HISTORY: fit(list(rows[peak.OLD]), bases), AUGMENTED: fit(list(by_seed), bases)}
    corrected = _score_tables(by_seed, bases, encoded, weights, torch)
    proposals = {seed: {name: _proposal(row, table) for name, table in corrected[seed].items()} for seed, row in by_seed.items()}
    gates = {name: _gate(by_seed, by_seed, proposals, name) for name in SCOPES}
    output.mkdir(parents=True, exist_ok=False)
    lock = output / LOCK
    write_json(lock, {"selected": selected, "eligible": eligible, "anchor": anchor, "anchor_margin": anchor_margin, "corrections": weights,
                      "margins": gates, "folds": logs})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected} before opening the observation cohort", file=sys.stderr, flush=True)
    observations = _observe(older, report, runtimes, anchor, anchor_margin, weights, gates, audit=audit)
    actual = [group["summary"][selected] for group in observations.values()]
    if any(not torch.equal(param, frozen[name]) for name, param in model.state_dict().items()):
        raise ValueError("fitting the correction changed the frozen encoder")
    return {"inputs": refs, "settings": SETTINGS, "folds": logs, "selected": selected, "eligible": eligible,
            "folds_out": history, "observed": observations, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": selected != CONTROL and any(row["routed_added"] for row in actual)
            and not any(row["routed_lost"] for row in actual)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independent byte-identical augmented terminal correction reports")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_independent_scores"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory) / "refit"
        rebuilt = _run(proof, output, audit=True)
        temp = output / comparison.name
        rebuilt["inputs"]["verified_independent_scores"] = {name: _reference(*read_file_reference(temp, item), comparison)
                                                              for name, item in rebuilt["inputs"]["verified_independent_scores"].items()}
        write_json(temp, rebuilt)
        for name in (comparison.name, LOCK):
            path = comparison.parent / name
            copy = duplicate if name == comparison.name else duplicate.with_name(name)
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent model terminal search or residual fit changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "matched_folds_reproduced": len(saved["folds"]), "lock_reproduced_before_observation": True,
            "training_live_searches": len(METHODS) * sum(len(group["cases"]) for group in saved["folds_out"].values()),
            "observation_live_searches": len(METHODS) * sum(len(group["cases"]) for group in saved["observed"].values()), "reserved_deals_used": False}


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
        print(f"augmented terminal correction failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
