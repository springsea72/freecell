"""Fit single-partner replacement gates and replay held-out terminal searches."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import measure_routed_partner_replacements as replacements
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


supervision, readouts = replacements.panels, replacements.readouts
backup, promotion, limits = replacements.backup, replacements.promotion, replacements.limits
FEATURES = supervision.FEATURES
CONTROL = promotion.CONTROL
GATED = tuple(f"{name}_gate" for name in FEATURES)
METHODS = (CONTROL, *FEATURES, *GATED)
FITS = "fold_readouts.json"
SETTINGS = {"source": replacements.SETTINGS, "features": list(FEATURES),
            "class_targets": ["unchanged_whole_game_victory", "added_whole_game_victory", "lost_whole_game_victory"],
            "fit": {key: supervision.SETTINGS[key] for key in ("optimizer", "ranking")},
            "folds": "train_and_calibrate_only_on_other_three_existing_deal_blocks",
            "gate": "highest_positive_score_preserving_all_training_wins_and_adding_at_least_one",
            "qualification": "retain_all_incumbent_wins_and_add_one_in_held_out_games",
            "observation_usage": "none"}


def _inputs(proof, target):
    source, comparison, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, comparison["inputs"]["verified_promotion_readouts"]["verification"])
    cases, _, samples, runtime, reserved, _ = replacements._inputs(previous, target)
    catalog = {row["seed"]: row for block in comparison["blocks"] for row in block["cases"]}
    if (comparison["settings"] != replacements.SETTINGS or comparison["excluded_observation_deals"] != reserved
            or receipt["observation_deals_used"] is not False or set(cases) & set(reserved) or catalog.keys() != cases.keys()
            or receipt["reproduced_blocks"] != len(backup.BLOCKS) or receipt["reproduced_incumbent_runs"] != len(cases)
            or receipt["reproduced_replacement_runs"] != sum(len(row["trials"]) for row in catalog.values())
            or len(catalog) != sum(len(block["cases"]) for block in comparison["blocks"])):
        raise ValueError("expected all four verified blocks of actual single-partner replacements")
    return catalog, samples, runtime, reserved, {"verified_single_partner_outcomes": reference}


def _prepare(catalog, samples, model, torch):
    deals, vectors = {}, {}
    for seed, row in catalog.items():
        first, encoded = supervision._first_features(samples[seed], model, torch)
        baseline = row["incumbent"]
        roster = baseline["finalists"]
        trials, features = [], {name: [] for name in FEATURES}
        for trial, (slot, incoming, expected) in zip(row["trials"], supervision._panels(roster, row["shortlist"]), strict=True):
            outgoing, kept = roster[slot], roster[3 - slot]
            labels = replacements._labels(baseline, trial)
            if ((trial["slot"], trial["incoming"], trial["outgoing"], trial["retained_partner"], trial["requested_roster"])
                    != (slot + 1, incoming, outgoing, kept, expected) or trial["labels"] != labels):
                raise ValueError(f"the verified roster or win label changed on {seed}/{expected}")
            category = supervision.GAIN if labels["adds_win"] else supervision.LOSS if labels["loses_win"] else supervision.NEUTRAL
            scalar, vector = supervision._change_features(slot, incoming, outgoing, kept, roster[0], first, encoded)
            features[supervision.SCALAR].append(scalar)
            features[supervision.ENCODED].append(vector)
            trials.append({**trial, "class": category})
        deals[seed] = {"seed": seed, "route": readouts.collection.peak.MODEL, "control": baseline, "trials": trials}
        vectors[seed] = features
    return deals, vectors


def _train(seeds, deals, vectors, torch):
    fits = {name: supervision._fit(seeds, deals, vectors, name, torch) for name in FEATURES}
    plans = {seed: supervision._plan(fits, vectors[seed], deals[seed], torch) for seed in seeds}
    gates = {name: supervision._margin(seeds, plans, name, deals) for name in FEATURES}
    calibrated = {}
    for name in FEATURES:
        threshold = gates[name]
        active = [(seed, plan[name][1]["class"]) for seed, plan in plans.items()
                  if threshold is not None and plan[name][0] > 0 and plan[name][0] >= threshold]
        gained = [seed for seed, label in active if label == supervision.GAIN]
        lost = [seed for seed, label in active if label == supervision.LOSS]
        if lost or threshold is not None and not gained:
            raise ValueError("the training threshold did not protect the calibration games")
        calibrated[name] = {"threshold": threshold, "changed": [seed for seed, _ in active], "added": gained, "lost": lost}
    return fits, gates, calibrated


def _live(seed, deal, records, runtime, fits, gates, features, target, *, audit, replay_cache=None):
    torch = runtime[1][1]
    plan = supervision._plan(fits, features, deal, torch)
    scheduled = {CONTROL: deal["control"]}
    for name, (score, proposed) in plan.items():
        scheduled[name] = proposed
        threshold = gates[name]
        scheduled[f"{name}_gate"] = proposed if threshold is not None and score > 0 and score >= threshold else deal["control"]
    choices = promotion._choices(seed, runtime)
    outcomes = {row["index"]: row["outcomes"][str(limits.CAP)] for row in records}
    lead = deal["control"]["finalists"][0]
    replayed = {} if replay_cache is None else replay_cache
    previous_count = len(replayed)
    live = {}
    for name in METHODS:
        previous = scheduled[name]
        panel = tuple(previous.get("requested_roster", previous["finalists"]))
        if panel not in replayed:
            forced = None if panel == tuple(deal["control"]["finalists"]) else panel
            replayed[panel] = readouts._live(seed, choices, runtime, promotion.CONTROL, {}, outcomes, lead, records, target,
                                            audit=audit, finalists=forced)
        actual = replayed[panel]
        if (any(actual[key] != previous[key] for key in ("finalists", "covered", "selected", "phase", "limit", "allocated", "expanded"))
                or replacements._solved(actual) != replacements._solved(previous)):
            raise ValueError(f"a held-out panel outcome changed on {seed}/{name}")
        live[name] = {**actual, "replacement": None if "slot" not in previous else {key: previous[key] for key in ("slot", "incoming", "outgoing", "retained_partner")}}
    return {"seed": seed, "route": deal["route"],
            "proposal_scores": {name: score for name, (score, _) in plan.items()}, "methods": live}, len(replayed) - previous_count


def _summary(rows):
    raw = promotion._summary(rows, methods=METHODS)
    return {name: {**raw[name],
                   "changed": [row["seed"] for row in rows if row["methods"][name]["replacement"] is not None]}
            for name in METHODS}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    catalog, samples, runtime, reserved, refs = _inputs(proof, target)
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(promotion.training.SETTINGS["training_seed"])
    before = {name: parameter.detach().clone() for name, parameter in value.model.state_dict().items()}
    deals, vectors = _prepare(catalog, samples, value.model, torch)
    sections, fold_parameters = [], []
    for block in backup.BLOCKS:
        training = [seed for seed in deals if seed not in block]
        held_out = [seed for seed in deals if seed in block]
        fits, gates, calibrated = _train(training, deals, vectors, torch)
        classes = Counter(trial["class"] for seed in training for trial in deals[seed]["trials"])
        fold_parameters.append({"first_seed": block[0], "last_seed": block[-1], "training_seeds": training,
                                "held_out_seeds": held_out, "training_class_counts": dict(classes), "calibration": calibrated,
                                "models": {name: supervision._export(fitted) for name, fitted in fits.items()}})
        rows, unique = [], 0
        for seed in held_out:
            row, count = _live(seed, deals[seed], samples[seed], runtime, fits, gates, vectors[seed], target, audit=audit)
            rows.append(row)
            unique += count
        sections.append({"first_seed": block[0], "last_seed": block[-1], "cases": rows, "summary": _summary(rows), "unique_live_searches": unique})
        print(f"fit and calibrated on the other blocks; replayed {unique} distinct held-out rosters in {block[0]}–{block[-1]}",
              file=sys.stderr, flush=True)
    all_rows = [row for block in sections for row in block["cases"]]
    if len(all_rows) != len(deals) or {row["seed"] for row in all_rows} != deals.keys():
        raise ValueError("each deal must be evaluated exactly once outside its own fitting fold")
    if any(not torch.equal(parameter, before[name]) for name, parameter in value.model.state_dict().items()):
        raise ValueError("the fixed feature encoder changed during replacement scoring")
    summary = _summary(all_rows)
    eligible = [name for name in GATED if summary[name]["added_wins"] and not summary[name]["lost_wins"]]
    selected = CONTROL
    final = None
    if eligible:
        fits, gates, calibrated = _train(list(deals), deals, vectors, torch)
        eligible = [name for name in eligible if gates[name.removesuffix("_gate")] is not None]
        selected = min(eligible, default=CONTROL, key=lambda name: (-len(summary[name]["wins"]), len(summary[name]["changed"])))
        if selected != CONTROL:
            name = selected.removesuffix("_gate")
            final = {"method": selected, "model": supervision._export(fits[name]), "calibration": calibrated[name]}
    path = output / FITS
    write_json(path, {"folds": fold_parameters, "full_training_candidate": final})
    refs["fit_parameters"] = _reference(path, path.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": sections, "summary": summary,
            "selected": selected, "eligible_for_independent_evaluation": eligible, "locked_candidate": final is not None}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independently produced byte-identical replacement gate comparisons")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_single_partner_outcomes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        rebuilt = Path(directory)
        report = _run(proof, rebuilt, audit=True)
        write_json(rebuilt / comparison.name, report)
        for name in (comparison.name, FITS):
            primary, copy = comparison.parent / name, duplicate if name == comparison.name else duplicate.parent / name
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (rebuilt / name).read_bytes():
                raise ValueError(f"the independent refit or terminal search changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "held_out_blocks_reproduced": len(report["blocks"]), "held_out_deals_reproduced": sum(len(block["cases"]) for block in report["blocks"]),
            "live_rosters_reproduced": sum(block["unique_live_searches"] for block in report["blocks"]),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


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
            target.parent.mkdir(parents=True, exist_ok=False)
            data = _run(args.verification.resolve(), target.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"routed partner gate comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
