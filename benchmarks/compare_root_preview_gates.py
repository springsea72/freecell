"""Fit early return gates on shallow paid probes and replay six held-out blocks."""

import argparse
from bisect import bisect_left, bisect_right
from itertools import groupby
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_root_probe_previews as collected
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


protection, base, paired = collected.protection, collected.base, collected.paired
METHODS = {f"preview_{cap}_{feature}": (cap, feature) for cap in collected.BUCKETS for feature in base.panels.FEATURES}
FOCUS = (9567, 9734, 9984, 11025, 11769, 12317)
SETTINGS = {"source": collected.SETTINGS, "methods": {name: list(parts) for name, parts in METHODS.items()},
            "entry_target": "direct_root_win_lost_by_preview_vs_known_model_gain", "entry_features": base.root_reader.QUEUE,
            "preview_target": "paid_shallow_root_win_vs_any_verified_model_win", "preview_features": protection.SETTINGS["after_20_features"],
            "scores": "negative_root_logit_at_entry_and_preview_then_existing_opening_gain_minus_loss_logit",
            "fit_calibration": "joint_training_only_thresholds_preserve_all_incumbent_wins_then_maximize_gains",
            "qualification": "retain_all_109_held_out_incumbent_wins_and_add_at_least_one",
            "total_nodes": paired.TOTAL}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_root_probe_protection"]["verification"])
    groups, ranges, signals, runtime, excluded, opportunities, refs = collected._inputs(previous, target)
    _, raw = read_file_reference(source, report["inputs"]["preview_signals"])
    saved = [json.loads(line) for line in raw.splitlines()]
    past = [row for block in report["blocks"] for row in block["cases"]]
    seeds = [row["seed"] for group in groups for row in group]
    gates_path, raw = read_file_reference(target, refs["verified_root_probe_gates"]["report"])
    gates = json.loads(raw)
    _, raw = read_file_reference(gates_path, gates["inputs"]["readouts"])
    old_fits = json.loads(raw)["folds"]
    if (report["settings"] != collected.SETTINGS or report["excluded_observation_deals"] != excluded
            or report["reserved_validation_deals"] != paired.RESERVED or set(seeds).intersection(excluded + paired.RESERVED)
            or any(report["inputs"][key] != ref for key, ref in _rebased_refs(target, source, refs).items())
            or seeds != [row["seed"] for row in past] or seeds != [signal["seed"] for signal in saved]
            or [row["seed"] for row in report["gain_opportunities"]] != opportunities
            or [(block["first_seed"], block["last_seed"]) for block in report["blocks"]] != ranges
            or report["summary"] != collected._summary(past) or report["summary"]["incumbent_wins"] != 109
            or not receipt["byte_identical_reproduction"] or receipt["continued_20_node_models_reproduced"] != len(seeds)
            or receipt["preview_returns_reproduced"] != len(seeds) * len(collected.BUCKETS)
            or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected six previously verified shallow-probe cohorts with the same reserved deals")
    refs["verified_shallow_probe_collection"] = reference
    refs["preview_signals"] = _reference(*read_file_reference(source, report["inputs"]["preview_signals"]), target)
    refs["verified_20_node_readouts"] = _reference(*read_file_reference(gates_path, gates["inputs"]["readouts"]), target)
    return groups, ranges, signals, runtime, excluded, opportunities, refs, dict(zip(seeds, past, strict=True)), dict(zip(seeds, saved, strict=True)), old_fits


def _rebased_refs(target, source, refs):
    return {key: {kind: _reference(*read_file_reference(target, ref), source) for kind, ref in value.items()}
            for key, value in refs.items()}


def _observations(cases, past, saved, signals, entry, model, torch):
    features = {cap: {} for cap in collected.BUCKETS}
    for seed, case in cases.items():
        row, observed = past[seed], saved[seed]
        persisted_model = row["continued_model"]
        model_label = case["row"]["model"]
        if (row["direct_root"] != case["direct"] or row["paid_root_after_20"] != case["paid"]
                or observed["root_pause"] != signals[seed]["root_pause"]
                or any(value != model_label[key] for key, value in persisted_model.items() if key != "outcome")
                or persisted_model["outcome"]["solved"] != model_label["outcome"]["solved"]):
            raise ValueError("the preview training source changed a root state or measured model label")
        case["row"] = {**case["row"], "root": {**case["row"]["root"], **row["paid_root"]}}
        case["shallow"] = {}
        for cap, signal in zip(collected.BUCKETS, observed["previews"], strict=True):
            returned = row["paid_root"][f"after_{cap}"]
            if (signal["seed"] != seed or signal["nodes_per_opening"] != cap or signal["allocated"] != cap * 8
                    or signal["allocated"] != returned["probe_allocated"] or signal["expanded"] != returned["probe_expanded"]
                    or returned["root_cap"] + returned["probe_allocated"] != paired.TOTAL):
                raise ValueError("the shallow feature record does not match its measured paid route")
            case["shallow"][cap] = returned["outcome"]["solved"]
            features[cap][seed] = protection._frontier_features(signal, entry[base.root_reader.STATS][seed], model, torch)
    return features


def _fit_router(train, cases, entry, features, cap, torch):
    before, after = [], []
    for seed in train:
        case = cases[seed]
        reachable = any(arm["outcome"]["solved"] for arm in case["trials"])
        paid = case["shallow"][cap]
        before.append(protection._readout_targets(seed, case["direct"] and not paid, not case["direct"] and reachable))
        after.append(protection._readout_targets(seed, paid, reachable))
    return (base.root_reader._fit(before, entry[base.root_reader.QUEUE], torch),
            base.root_reader._fit(after, features[cap], torch))


def _score(seed, fit, entry, gate_features, plans, torch):
    root, preview, opening = fit[:3]
    score = base._score_entry(root, seed, entry, torch)
    preview_score = base._score_entry(preview, seed, gate_features, torch)
    plan_score, index = base._score_post(opening, plans, torch)
    return score, preview_score, plan_score, index


def _threshold_masks(scores):
    ranked = sorted(enumerate(scores), key=lambda item: -item[1])
    mask = 0
    for score, tied in groupby(ranked, key=lambda item: item[1]):
        for index, _ in tied:
            mask |= 1 << index
        yield score, mask


def _calibrate(train, cases, values, depth):
    ordered = sorted(train, key=lambda seed: -values[seed][0])
    entry, preview, post, plan = zip(*(values[seed] for seed in ordered), strict=True)
    rows = [cases[seed] for seed in ordered]
    direct = sum(1 << i for i, row in enumerate(rows) if row["direct"])
    shallow = sum(1 << i for i, row in enumerate(rows) if row["shallow"][depth])
    paid = sum(1 << i for i, row in enumerate(rows) if row["paid"])
    model = sum(1 << i for i, row in enumerate(rows) if row["trials"][plan[i]]["outcome"]["solved"])
    ends = [i for i, score in enumerate(entry) if i+1 == len(entry) or score != entry[i+1]]
    tail = [(threshold, selected, model & selected | paid & ~selected) for threshold, selected in _threshold_masks(post)]
    best, margins = None, (None, None, None)
    for frontier, keep_going in _threshold_masks(preview):
        early_wins = shallow & ~keep_going
        for post_cutoff, use_model, deep_wins in tail:
            wins = early_wins | deep_wins & keep_going
            losses = direct & ~wins
            # Probe an entry-score prefix, keeping all tied scores together.
            # No safe prefix crosses the first loss. Take the shortest safe prefix containing all reachable gains.
            first_loss = (losses & -losses).bit_length() - 1 if losses else len(entry)
            last_safe_group = bisect_right(ends, first_loss-1) - 1
            if last_safe_group < 0:
                continue
            allowed = (1 << (ends[last_safe_group]+1)) - 1
            gains = wins & ~direct & allowed
            if not gains:
                continue
            end = ends[bisect_left(ends, gains.bit_length()-1)]
            prefix = (1 << (end+1)) - 1
            continued = keep_going & prefix
            thresholds = entry[end], frontier, post_cutoff
            rank = gains.bit_count(), -(end+1), -continued.bit_count(), -(continued & use_model).bit_count(), *thresholds
            if best is None or rank > best:
                best, margins = rank, thresholds
    return margins


def _route(scores, fit):
    entry, preview, post, _ = scores
    first_cutoff, preview_cutoff, post_cutoff = fit[3:]
    if first_cutoff is None or entry < first_cutoff:
        return base.CONTROL
    if preview < preview_cutoff:
        return base.PREVIEW_RETURN
    return base.RETURN if post < post_cutoff else base.MODEL


def _decision(case, scores, fit, cap):
    route = _route(scores, fit)
    entry, preview, post, index = scores
    result = {"route": route, "entry_score": entry}
    if route == base.CONTROL:
        return {**result, "solved": case["direct"]}
    result.update(preview_depth=cap, preview_score=preview)
    if route == base.PREVIEW_RETURN:
        return {**result, "solved": case["shallow"][cap]}
    if route == base.RETURN:
        return {**result, "post_score": post, "solved": case["paid"]}
    return {**result, "post_score": post, "panel_index": index, "finalists": case["panels"][index],
            "solved": case["trials"][index]["outcome"]["solved"]}


def _export(fit):
    root, preview, opening, first_cutoff, preview_cutoff, post_cutoff = fit
    return {"entry": base.root_reader._export((root, first_cutoff)), "preview": base.root_reader._export((preview, preview_cutoff)),
            "opening": {**base.panels._export(opening), "margin": post_cutoff}}


def _replay(case, archived, saved, entry, fits, records, runtime, source, scratch, target, preview_source, *, audit):
    seed = case["seed"]
    _, (value, torch, _), _ = runtime

    def validate_entry(_name, key, live, fit, record):
        score = base._score_entry(fit[0], key, live[base.root_reader.QUEUE][key], torch)
        enters = fit[3] is not None and score >= fit[3]
        if score != record["entry_score"] or enters != (record["route"] != base.CONTROL):
            raise ValueError("the live root score changed whether to spend the shallow budget")

    def evaluate_preview(name, fit, record, live):
        cap, _ = METHODS[name]
        expected = saved["previews"][collected.BUCKETS.index(cap)]
        if live != expected:
            raise ValueError("the shallow frontier differs from the verified snapshot")
        features = protection._frontier_features(live, entry[base.root_reader.STATS][seed], value.model, torch)
        score = base._score_entry(fit[1], seed, features, torch)
        if score != record["preview_score"] or (score < fit[4]) != (record["route"] == base.PREVIEW_RETURN):
            raise ValueError("the live shallow score changed whether to return or continue")

    def evaluate_post(name, observed, fit, record, _live, vectors):
        cap, feature = METHODS[name]
        proposal, index = base._score_post(fit[2], vectors[feature], torch)
        return _decision(observed, (record["entry_score"], record["preview_score"], proposal, index), fit, cap)

    return base._replay(case, archived, entry, fits, records, runtime, source, scratch, target, audit=audit,
                        validate_entry=validate_entry, evaluate_preview=evaluate_preview, evaluate_post=evaluate_post,
                        preview_source=preview_source, verify_controls=seed in FOCUS)


def _fit_methods(train, cases, entry, features, post, heads, torch, *, methods=METHODS):
    per_depth = {cap: _fit_router(train, cases, entry, features, cap, torch) for cap in {METHODS[name][0] for name in methods}}
    result = {}
    for name in methods:
        cap, feature = METHODS[name]
        fit = (*per_depth[cap], heads[feature])
        values = {seed: _score(seed, fit, entry[base.root_reader.QUEUE][seed], features[cap][seed], post[seed][feature], torch)
                  for seed in train}
        result[name] = (*fit, *_calibrate(train, cases, values, cap))
    return result


def _summary(rows):
    totals = base._summarize(rows, METHODS)
    for name, summary in totals.items():
        summary["shallow_returns"] = sum(row["methods"][name]["route"] == base.PREVIEW_RETURN for row in rows)
    return totals


def _opportunities(rows, seeds):
    selected = {row["seed"]: row["methods"] for row in rows if row["seed"] in seeds}
    categories = (base.CONTROL, base.PREVIEW_RETURN, base.RETURN, "wrong_panel", "gained")
    result = {name: {label: [] for label in categories} for name in METHODS}
    for seed, methods in selected.items():
        for name, record in methods.items():
            route = record["route"]
            label = ("gained" if record["solved"] else "wrong_panel") if route == base.MODEL else route
            result[name][label].append(seed)
    return {"seeds": list(selected), "outcomes": result}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, ranges, signals, runtime, excluded, opportunities, refs, past, saved, old_fits = _inputs(proof, target)
    sources = {key: read_file_reference(target, refs[key]["report"])[0]
               for key in ("verified_historical_root_training", "verified_bidirectional_training", "verified_shallow_probe_collection")}
    rows = [row for group in groups for row in group]
    _, (value, torch, _), _ = runtime
    cases, _, entry, post = base._prepare(rows, signals, value.model, torch)
    features = _observations(cases, past, saved, signals, entry, value.model, torch)
    blocks, exports, scored = [], [], []
    output.mkdir(parents=True, exist_ok=audit)
    with TemporaryDirectory(dir=output.parent) as scratch_dir:
        scratch = Path(scratch_dir)
        for (lower, upper), cohort, prior in zip(ranges, groups, old_fits, strict=True):
            held = [row["seed"] for row in cohort]
            train = [seed for seed in cases if not lower <= seed <= upper]
            if (prior["training_deals"] != train or prior["held_out_deals"] != held or set(train).intersection(held)
                    or (prior["first_seed"], prior["last_seed"]) != (lower, upper)):
                raise ValueError("the opening readout or thresholds would alter the disjoint holdout")
            heads = {feature: protection._restore(prior["methods"][f"queue_{feature}"], torch)[1] for feature in base.panels.FEATURES}
            fits = _fit_methods(train, cases, entry, features, post, heads, torch)
            exports.append({"first_seed": lower, "last_seed": upper, "training_deals": train, "held_out_deals": held,
                            "methods": {name: _export(fit) for name, fit in fits.items()}})
            evaluated = []
            for seed in held:
                case = cases[seed]
                predictions = {name: _decision(case, _score(seed, fits[name], entry[base.root_reader.QUEUE][seed], features[cap][seed],
                                                           post[seed][feature], torch), fits[name], cap)
                               for name, (cap, feature) in METHODS.items()}
                source = sources["verified_historical_root_training" if seed < paired.DEALS[0] else "verified_bidirectional_training"]
                real = _replay(case, signals[seed], saved[seed], entry, fits, predictions, runtime, source, scratch, target,
                               sources["verified_shallow_probe_collection"], audit=audit)
                evaluated.append({"seed": seed, "direct_root": case["direct"], "methods": predictions, "live_plans": real})
            scored.extend(evaluated)
            blocks.append({"first_seed": lower, "last_seed": upper, "cases": evaluated, "summary": _summary(evaluated)})
            print(f"held out {len(held)} deals in {lower}–{upper}; replayed {sum(len(row['live_plans']) for row in evaluated)} plans",
                  file=sys.stderr, flush=True)
    if [row["seed"] for row in scored] != list(cases):
        raise ValueError("the preview policy did not score every held-out deal exactly once")
    summary = _summary(scored)
    qualified = [name for name, result in summary.items() if result["added"] and not result["lost"]]
    selected = min(qualified, key=lambda name: (-len(summary[name]["added"]), summary[name]["probed"], name)) if qualified else None
    locked = None
    if selected is not None:
        all_seeds = list(cases)
        cap, feature = METHODS[selected]
        head = base.panels._fit(all_seeds, cases, post, feature, torch)
        fitted = _fit_methods(all_seeds, cases, entry, features, post, {feature: head}, torch, methods=(selected,))[selected]
        if fitted[3] is not None:
            locked = {"method": selected, "training_deals": all_seeds, "preview_depth": cap, "fit": _export(fitted)}
    artifact = output / base.LOCK
    write_json(artifact, {"folds": exports, "locked": locked})
    refs["readouts"] = _reference(artifact, artifact.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "incumbent_wins": [seed for seed, case in cases.items() if case["direct"]],
            "excluded_observation_deals": excluded, "reserved_validation_deals": paired.RESERVED,
            "summary": summary, "blocks": blocks, "opportunities": _opportunities(scored, opportunities),
            "focus": [row for row in scored if row["seed"] in FOCUS], "qualified": qualified, "selected": selected, "locked": locked is not None}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical fitted preview reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_shallow_probe_collection"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, base.LOCK):
            original = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent preview fit or replay changed in {name}")
    rows = [row for block in report["blocks"] for row in block["cases"]]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True, "folds_reproduced": len(report["blocks"]),
            "held_out_deals_reproduced": len(rows), "live_plans_reproduced": sum(len(row["live_plans"]) for row in rows),
            "focus_deals_reproduced": len(report["focus"]), "gain_opportunities_recounted": len(report["opportunities"]["seeds"]),
            "training_reservation_disjointness_verified": True, "reserved_or_observed_deals_used_for_training": False,
            "independent_candidate_locked": report["locked"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verification is not None:
            target, data = primary, _run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"root preview gate failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
