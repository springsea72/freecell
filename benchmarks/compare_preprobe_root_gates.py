"""Fit root-to-model decisions before spending any opening-probe nodes."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_root_preview_gates as preview
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_fusion import state_dict_from_key, successor_values
from policy_features import state_to_features
from trace_io import move_to_dict


base, paired, protection = preview.base, preview.paired, preview.protection
SUCCESSORS = "root_and_successors"
METHODS = {f"{name}_{kind}": (entry, kind) for name, entry in (("queue", base.root_reader.QUEUE), ("successors", SUCCESSORS))
           for kind in base.panels.FEATURES}
FOCUS = (9734, 9984, 11025, 11138, 11769)
SETTINGS = {"methods": {name: list(parts) for name, parts in METHODS.items()}, "source": preview.SETTINGS,
            "entry_features": "frozen_root_frontier_and_optional_eight_unprobed_successors",
            "successor_features": "min_max_mean_frozen_value_and_mean_shared_encoder",
            "panel_targets": "whole_deal_gain_or_loss_vs_direct_root", "panel_fit": base.panels.SETTINGS["optimizer"],
            "entry_targets": "pair_actual_inner_held_out_selected_panel_win_vs_direct_root",
            "fit_calibration": "same_outer_six_blocks_and_inner_block_leaveout_preserve_all_training_wins",
            "qualification": "retain_all_109_held_out_incumbent_wins_and_add_at_least_one",
            "total_nodes": paired.TOTAL, "entry_probe_charge": 0}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_shallow_probe_collection"]["verification"])
    groups, ranges, signals, runtime, excluded, opportunities, refs, _, _, _ = preview._inputs(previous, target)
    prior = [row for block in report["blocks"] for row in block["cases"]]
    rows = [row for group in groups for row in group]
    seeds = [row["seed"] for row in rows]
    if (report["settings"] != preview.SETTINGS or report["excluded_observation_deals"] != excluded
            or report["reserved_validation_deals"] != paired.RESERVED or set(seeds).intersection(excluded + paired.RESERVED)
            or not receipt["byte_identical_reproduction"] or receipt["folds_reproduced"] != len(groups)
            or receipt["held_out_deals_reproduced"] != len(rows) or receipt["reserved_or_observed_deals_used_for_training"] is not False
            or report["incumbent_wins"] != [row["seed"] for row in rows if row["won"]]
            or seeds != [row["seed"] for row in prior] or report["qualified"] or report["locked"]
            or report["opportunities"]["seeds"] != opportunities or len(opportunities) != 26):
        raise ValueError("expected the verified six-block shallow gate comparison and its untouched reservations")
    return groups, ranges, signals, runtime, excluded, opportunities, {"verified_preview_gate": reference, **refs}


def _successor_features(seed, saved, root_features, runtime):
    _, (value, torch, _), _ = runtime
    choices = paired.promotion._choices(seed, runtime)
    origins = [(choice.index, move_to_dict(choice.move), choice.symmetry_class) for choice in choices]
    archived = [(item["index"], item["move"], item["symmetry_class"]) for item in saved["first_probe"]["openings"]]
    if len(choices) != paired.OPENING_CANDIDATE_LIMIT or origins != archived:
        raise ValueError("unprobed opening generation changed the eight verified successors")
    boards = [choice.board for choice in choices]
    scores = successor_values(boards, value, torch)
    inputs = torch.tensor([state_to_features(state_dict_from_key(board.state_key())) for board in boards], dtype=torch.float32)
    with torch.inference_mode():
        encoding = value.model.state_encoder(inputs).mean(dim=0).tolist()
    return choices, [*root_features, min(scores), max(scores), sum(scores) / len(scores), *encoding]


def _prepare(groups, signals, runtime):
    rows = [row for group in groups for row in group]
    _, (value, torch, _), _ = runtime
    cases, _, entry, post = base._prepare(rows, signals, value.model, torch)
    successors = {}
    for seed, case in cases.items():
        _, successors[seed] = _successor_features(seed, signals[seed], entry[base.root_reader.QUEUE][seed], runtime)
        for trial in case["trials"]:
            trial["class"] = base._category(trial["outcome"]["solved"], case["direct"])
    entry[SUCCESSORS] = successors
    return cases, entry, post


def _threshold(seeds, root_wins, model_wins, scores):
    ordered = sorted(seeds, key=scores.__getitem__, reverse=True)
    best, cutoff = (0, 0, 0.0), None
    gains = loss = count = 0
    for score, tied in groupby(ordered, key=scores.__getitem__):
        for seed in tied:
            gains += model_wins[seed] and not root_wins[seed]
            loss += root_wins[seed] and not model_wins[seed]
            count += 1
        if loss:
            break
        rank = gains, -count, score
        if rank > best:
            best, cutoff = rank, score
    return cutoff


def _panel_labels(seeds, cases, post, heads, torch):
    predictions = {}
    for seed in seeds:
        case = cases[seed]
        predictions[seed] = {}
        for kind, head in heads.items():
            score, index = base._score_post(head, post[seed][kind], torch)
            predictions[seed][kind] = {"panel_index": index, "panel_score": score, "solved": case["trials"][index]["outcome"]["solved"]}
    return predictions


def _inner_labels(outer, groups, ranges, cases, post, torch, cache):
    records, provenance = {}, []
    for inner, held in enumerate(groups):
        if inner == outer:
            continue
        train = [row["seed"] for i, group in enumerate(groups) if i not in (outer, inner) for row in group]
        seeds = [row["seed"] for row in held]
        if set(train).intersection(seeds) or records.keys() & set(seeds):
            raise ValueError("inner model readout cannot see its own seed's outcomes")
        pair = tuple(sorted((outer, inner)))
        if pair not in cache:
            cache[pair] = {kind: base.panels._fit(train, cases, post, kind, torch) for kind in base.panels.FEATURES}
        predictions = _panel_labels(seeds, cases, post, cache[pair], torch)
        records.update(predictions)
        provenance.append({"held_range": list(ranges[inner]), "training_deals": train,
                           "predictions": [{"seed": seed, "methods": predictions[seed]} for seed in seeds]})
    return records, provenance


def _entry_fit(train, cases, entry, labels, torch):
    roots = {seed: cases[seed]["direct"] for seed in train}
    fits = {}
    for name, (feature, opening) in METHODS.items():
        models = {seed: labels[seed][opening]["solved"] for seed in train}
        if not any(roots[s] and not models[s] for s in train) or not any(models[s] and not roots[s] for s in train):
            fits[name] = None, None
            continue
        targets = [protection._readout_targets(seed, roots[seed], models[seed]) for seed in train]
        head = base.root_reader._fit(targets, entry[feature], torch)
        scores = {seed: base._score_entry(head, seed, entry[feature][seed], torch) for seed in train}
        fits[name] = head, _threshold(train, roots, models, scores)
    return fits


def _decision(case, score, cutoff, plan):
    if cutoff is None or score < cutoff:
        return {"route": base.CONTROL, "solved": case["direct"], "entry_score": score}
    index = plan["panel_index"]
    return {"route": base.MODEL, "solved": plan["solved"], "entry_score": score,
            "post_score": plan["panel_score"], "panel_index": index, "finalists": case["panels"][index]}


def _replay(case, signal, entry, models, gates, records, runtime, source, scratch, target, *, audit):
    _, (_, torch, _), _ = runtime

    def prepare(seed, checked):
        choices, features = _successor_features(seed, signal, checked[base.root_reader.QUEUE][seed], runtime)
        if features != entry[SUCCESSORS][seed]:
            raise ValueError("unprobed successor features changed while deciding the root route")
        return choices, {SUCCESSORS: {seed: features}}

    def validate(name, seed, live, fit, record):
        feature, _ = METHODS[name]
        head, cutoff = gates[name]
        score = None if head is None else base._score_entry(head, seed, live[feature][seed], torch)
        if score != record["entry_score"] or (cutoff is not None and score >= cutoff) != (record["route"] == base.MODEL):
            raise ValueError("the live entry score changed the decision taken before probe allocation")

    def evaluate(name, observed, fit, record, _live, vectors):
        _, kind = METHODS[name]
        score, index = base._score_post(models[kind], vectors[kind], torch)
        plan = {"panel_score": score, "panel_index": index, "solved": observed["trials"][index]["outcome"]["solved"]}
        return _decision(observed, record["entry_score"], gates[name][1], plan)

    return base._replay(case, signal, entry, gates, records, runtime, source, scratch, target, audit=audit, prepare_entry=prepare,
                        validate_entry=validate, evaluate_post=evaluate, verify_controls=case["seed"] in FOCUS)


def _serialize(gates, heads):
    return {"entry": {name: base.root_reader._export(fit) if fit[0] is not None else None for name, fit in gates.items()},
            "opening": {name: base.panels._export(head) for name, head in heads.items()}}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, ranges, signals, runtime, excluded, opportunities, refs = _inputs(proof, target)
    historical, _ = read_file_reference(target, refs["verified_historical_root_training"]["report"])
    recent, _ = read_file_reference(target, refs["verified_bidirectional_training"]["report"])
    cases, entry, post = _prepare(groups, signals, runtime)
    _, (_, torch, _), _ = runtime
    blocks, exports, scored, cache, out_of_fold = [], [], [], {}, {}
    output.mkdir(parents=True, exist_ok=audit)
    with TemporaryDirectory(dir=output.parent) as directory:
        scratch = Path(directory)
        for outer, ((low, high), held) in enumerate(zip(ranges, groups, strict=True)):
            held_seeds = [case["seed"] for case in held]
            train = [seed for seed in cases if not low <= seed <= high]
            labels, provenance = _inner_labels(outer, groups, ranges, cases, post, torch, cache)
            if set(labels) != set(train) or set(train).intersection(held_seeds):
                raise ValueError("inner plan labels or entry calibration crossed the outer holdout")
            models = {kind: base.panels._fit(train, cases, post, kind, torch) for kind in base.panels.FEATURES}
            gates = _entry_fit(train, cases, entry, labels, torch)
            predictions = _panel_labels(held_seeds, cases, post, models, torch)
            out_of_fold.update(predictions)
            cohort = []
            for seed in held_seeds:
                case = cases[seed]
                records = {name: _decision(case, base._score_entry(gates[name][0], seed, entry[feature][seed], torch)
                                          if gates[name][0] is not None else None, gates[name][1], predictions[seed][kind])
                           for name, (feature, kind) in METHODS.items()}
                source = historical if seed < paired.DEALS[0] else recent
                live = _replay(case, signals[seed], entry, models, gates, records, runtime, source, scratch, target, audit=audit)
                cohort.append({"seed": seed, "direct_root": case["direct"], "methods": records, "live_plans": live})
            blocks.append({"first_seed": low, "last_seed": high, "cases": cohort, "summary": base._summarize(cohort, METHODS)})
            exports.append({"first_seed": low, "last_seed": high, "training_deals": train, "held_out_deals": held_seeds,
                            "inner_folds": provenance, **_serialize(gates, models)})
            scored.extend(cohort)
            print(f"held out {len(held_seeds)} deals in {low}–{high}; replayed {sum(len(row['live_plans']) for row in cohort)} plans",
                  file=sys.stderr, flush=True)
    if list(out_of_fold) != list(cases) or [row["seed"] for row in scored] != list(cases):
        raise ValueError("expected exactly one held-out decision and panel label per deal")
    summary = base._summarize(scored, METHODS)
    qualified = [name for name, result in summary.items() if result["added"] and not result["lost"]]
    selected = min(qualified, key=lambda name: (-len(summary[name]["added"]), summary[name]["probed"], name)) if qualified else None
    locked = None
    if selected is not None:
        train = list(cases)
        _, kind = METHODS[selected]
        final_gate = _entry_fit(train, cases, entry, out_of_fold, torch)[selected]
        if final_gate[1] is not None:
            final_head = base.panels._fit(train, cases, post, kind, torch)
            locked = {"method": selected, "training_deals": train, **_serialize({selected: final_gate}, {kind: final_head})}
    artifact = output / base.LOCK
    write_json(artifact, {"folds": exports, "locked": locked})
    refs["readouts"] = _reference(artifact, artifact.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "incumbent_wins": [seed for seed, case in cases.items() if case["direct"]],
            "excluded_observation_deals": excluded, "reserved_validation_deals": paired.RESERVED, "summary": summary, "blocks": blocks,
            "focus": [row for row in scored if row["seed"] in FOCUS], "gain_opportunities": [row for row in scored if row["seed"] in opportunities],
            "qualified": qualified, "selected": selected, "locked": locked is not None}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical pre-probe reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_preview_gate"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, base.LOCK):
            original = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent entry fit or replay changed in {name}")
    rows = [row for block in report["blocks"] for row in block["cases"]]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True, "outer_blocks_reproduced": len(report["blocks"]),
            "inner_splits_reproduced": len(report["blocks"]) * (len(report["blocks"])-1), "held_out_deals_reproduced": len(rows),
            "live_plans_reproduced": sum(len(row["live_plans"]) for row in rows), "focus_deals_reproduced": len(report["focus"]),
            "gain_opportunities_checked": len(report["gain_opportunities"]), "training_reservation_disjointness_verified": True,
            "reserved_or_observed_deals_used_for_training": False, "independent_candidate_locked": report["locked"]}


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
        print(f"pre-probe root comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
