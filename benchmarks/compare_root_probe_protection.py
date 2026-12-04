"""Test separate protection against paying for probes and against leaving the paid root."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_root_probe_gates as base
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


ROOT, RETURN, MODEL = base.CONTROL, base.RETURN, base.MODEL
BASES = ("stats_scalar", "queue_scalar")
MODES = ("entry", "after_20", "both")
METHODS = {f"{kind}_{mode}": (kind, mode) for kind in BASES for mode in MODES}
FOCUS = (9734, 9984, 11769)
SETTINGS = {"baseline_settings": base.SETTINGS, "base_plans": list(BASES), "protection_modes": list(MODES),
            "entry_target": "direct_root_wins_and_paid_root_loses", "entry_features": base.root_reader.QUEUE,
            "after_20_target": "any_model_panel_wins_vs_paid_root", "after_20_features": "mean_candidate_encoding_and_probe_score_ranges",
            "calibration": "fit_protection_margins_on_training_only_preserve_all_wins_and_maximize_gains",
            "proposal_scores": "original_verified_opening_readouts_and_margins", "total_nodes": base.paired.TOTAL,
            "qualification": "preserve_all_109_incumbent_wins_and_add_at_least_one"}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_historical_root_training"]["verification"])
    groups, ranges, signals, runtime, excluded, refs = base._inputs(previous, target)
    _, raw = read_file_reference(source, report["inputs"]["readouts"])
    readouts = json.loads(raw)
    previous_rows = [row for block in report["blocks"] for row in block["cases"]]
    rows = [row for group in groups for row in group]
    if (report["settings"] != base.SETTINGS or report["excluded_observation_deals"] != excluded
            or report["reserved_validation_deals"] != base.paired.RESERVED
            or report["incumbent_wins"] != [row["seed"] for row in rows if row["won"]]
            or report["summary"] != base._summarize(previous_rows) or report["qualified"] or readouts["locked"] is not None
            or [row["seed"] for row in previous_rows] != [row["seed"] for row in rows]
            or receipt["folds_reproduced"] != len(groups) or receipt["held_out_deals_reproduced"] != len(rows)
            or receipt["live_changed_plans_reproduced"] != sum(len(row["live_plans"]) for row in previous_rows)
            or not receipt["byte_identical_reproduction"] or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected the verified unqualified probe gates on the six frozen deal blocks")
    return groups, ranges, signals, runtime, excluded, previous_rows, readouts, {"verified_root_probe_gates": reference, **refs}


def _restore(encoded, torch):
    def head(params, weights, bias):
        mass = torch.tensor(weights, dtype=torch.float32)
        layer = torch.nn.Linear(mass.shape[1], mass.shape[0])
        with torch.no_grad():
            layer.weight.copy_(mass)
            layer.bias.copy_(torch.tensor(bias, dtype=torch.float32))
        return layer.eval(), torch.tensor(params["center"], dtype=torch.float32), torch.tensor(params["scale"], dtype=torch.float32)

    early, late = encoded["entry"], encoded["opening"]
    return (head(early, [early["weight"]], [early["bias"]]), head(late, late["weights"], late["bias"]), early["margin"], late["margin"])


def _readout_targets(seed, positive, negative):
    return {"seed": seed, "root": {"solved": positive}, "model": {base.root_reader.CURRENT: {"outcome": {"solved": negative}}}}


def _frontier_features(signal, stats, model, torch):
    openings = signal["openings"]
    x = torch.tensor([base.state_to_features(row["snapshot"]["state"]) for row in openings], dtype=torch.float32)
    with torch.inference_mode():
        encoding = model.state_encoder(x).mean(dim=0).tolist()
    scores = []
    for key in ("frozen_score", "current_score"):
        values = [row[key] for row in openings]
        scores.extend((min(values), max(values), sum(values) / len(values)))
    return [*stats, signal["expanded"] / signal["allocated"], *scores, *encoding]


def _fit_guards(seeds, cases, entry, frontier, torch):
    risk_labels, preference_labels = [], []
    for seed in seeds:
        case = cases[seed]
        risky = case["direct"] and not case["paid"]
        risk_labels.append(_readout_targets(seed, risky, not risky))
        model_wins = any(trial["outcome"]["solved"] for trial in case["trials"])
        preference_labels.append(_readout_targets(seed, case["paid"], model_wins))
    return (base.root_reader._fit(risk_labels, entry[base.root_reader.QUEUE], torch),
            base.root_reader._fit(preference_labels, frontier, torch))


def _risk(head, seed, features, torch):
    return -base._score_entry(head, seed, features, torch)


def _calibrate(seeds, cases, records, risks, preferences, mode):
    probed = [seed for seed in seeds if records[seed]["route"] != ROOT]
    entry_limits = sorted({risks[seed] for seed in probed}) if mode != "after_20" else [None]
    after_limits = sorted({preferences[seed] for seed in probed if records[seed]["route"] == MODEL}) if mode != "entry" else [None]
    best = None
    chosen = {"enabled": False, "risk_ceiling": None, "model_floor": None}
    for ceiling in entry_limits:
        accepted = [seed for seed in probed if ceiling is None or risks[seed] <= ceiling]
        for floor in after_limits:
            gains = losses = model_runs = 0
            for seed in accepted:
                record = records[seed]
                plays_model = record["route"] == MODEL and (floor is None or preferences[seed] >= floor)
                solved = record["solved"] if plays_model else cases[seed]["paid"]
                direct = cases[seed]["direct"]
                gains += solved and not direct
                losses += direct and not solved
                model_runs += plays_model
                if losses:
                    break
            if not gains or losses:
                continue
            # The final two coordinates prefer tighter safeguards for equivalent training decisions.
            rank = gains, -len(accepted), -model_runs, -ceiling if ceiling is not None else 0.0, floor if floor is not None else 0.0
            if best is None or rank > best:
                best = rank
                chosen = {"enabled": True, "risk_ceiling": ceiling, "model_floor": floor}
    return chosen


def _entry_stop(fit, score, risk, protection):
    if fit[2] is None or score < fit[2]:
        return "base_entry_margin"
    if not protection["enabled"]:
        return "no_safe_training_margin"
    ceiling = protection["risk_ceiling"]
    if ceiling is not None and risk > ceiling:
        return "probe_cost_risk"
    return None


def _decision(case, fit, raw, risk, preference, protection):
    score = raw["entry_score"]
    stop = _entry_stop(fit, score, risk, protection)
    if stop is not None:
        return {"route": ROOT, "solved": case["direct"], "entry_score": score, "probe_risk": risk, "decision": stop}
    elif raw["route"] == ROOT:
        raise ValueError("the protected decision cannot probe a deal rejected by the base gate")
    result = {**raw, "probe_risk": risk, "paid_root_preference_score": preference}
    floor = protection["model_floor"]
    if raw["route"] == MODEL and floor is not None and preference < floor:
        result.pop("panel_index")
        result.pop("finalists")
        return {**result, "route": RETURN, "solved": case["paid"], "decision": "whole_game_protection"}
    return {**result, "decision": "base_plan"}


def _scores(cases, originals, guards, entry, post, frontier, torch):
    risk_head, preference_head = guards
    risks, preferences, records = {}, {}, {}
    for seed, case in cases.items():
        risks[seed] = _risk(risk_head, seed, entry[base.root_reader.QUEUE][seed], torch)
        preferences[seed] = base._score_entry(preference_head, seed, frontier[seed], torch)
        records[seed] = {}
        for kind, fit in originals.items():
            early, late = base.METHODS[kind]
            score = base._score_entry(fit[0], seed, entry[early][seed], torch)
            proposal = base._score_post(fit[1], post[seed][late], torch)
            records[seed][kind] = base._decision(case, score, proposal, fit)
    return risks, preferences, records


def _score_fold(train, cases, originals, guards, entry, post, frontier, torch, *, methods=METHODS):
    risks, preferences, records = _scores(cases, originals, guards, entry, post, frontier, torch)
    protections = {}
    for name in methods:
        kind, mode = METHODS[name]
        training_records = {seed: records[seed][kind] for seed in train}
        protections[name] = _calibrate(train, cases, training_records, risks, preferences, mode)
    return protections, risks, preferences, records


def _replay(case, signal, entry, originals, guards, protections, records, runtime, source, scratch, target, *, audit):
    seed = case["seed"]
    _, (value, torch, _), _ = runtime

    def check_entry(name, key, observed, fit, record):
        kind, _ = METHODS[name]
        score = base._score_entry(fit[0], key, observed[base.METHODS[kind][0]][key], torch)
        risk = _risk(guards[0], key, observed[base.root_reader.QUEUE][key], torch)
        stop = _entry_stop(fit, score, risk, protections[name])
        if (score != record["entry_score"] or risk != record["probe_risk"]
                or (stop is None) != (record["route"] != ROOT) or stop is not None and stop != record["decision"]):
            raise ValueError("the live pre-probe gate did not reproduce")

    def decide_post(name, live_case, fit, record, live, vectors):
        kind, _ = METHODS[name]
        features = _frontier_features(live, entry[base.root_reader.STATS][seed], value.model, torch)
        preference = base._score_entry(guards[1], seed, features, torch)
        planned = base._score_post(fit[1], vectors[base.METHODS[kind][1]], torch)
        unprotected = base._decision(live_case, record["entry_score"], planned, fit)
        return _decision(live_case, fit, unprotected, record["probe_risk"], preference, protections[name])

    return base._replay(case, signal, entry, {name: originals[kind] for name, (kind, _) in METHODS.items()}, records, runtime,
                        source, scratch, target, audit=audit, validate_entry=check_entry, evaluate_post=decide_post,
                        verify_controls=seed in FOCUS)


def _opportunities(rows, cases):
    seeds = [seed for seed, case in cases.items() if not case["direct"] and any(trial["outcome"]["solved"] for trial in case["trials"])]
    records = {row["seed"]: row["methods"] for row in rows}
    if len(seeds) != 26:
        raise ValueError("the eligible model gain inventory changed")
    return {"seeds": seeds,
            "outcomes": {name: {"gained": [seed for seed in seeds if records[seed][name]["solved"]],
                                "direct_root": [seed for seed in seeds if records[seed][name]["route"] == ROOT],
                                "paid_root": [seed for seed in seeds if records[seed][name]["route"] == RETURN],
                                "wrong_panel": [seed for seed in seeds if records[seed][name]["route"] == MODEL and not records[seed][name]["solved"]]}
                         for name in METHODS}}


def _export_guards(guards):
    return {"probe_payment_risk": base.root_reader._export((guards[0], None)),
            "after_20_model_preference": base.root_reader._export((guards[1], None))}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, ranges, signals, runtime, excluded, previous, readouts, refs = _inputs(proof, target)
    history_path, _ = read_file_reference(target, refs["verified_historical_root_training"]["report"])
    recent_path, _ = read_file_reference(target, refs["verified_bidirectional_training"]["report"])
    archived = {row["seed"]: row for row in previous}
    rows = [row for group in groups for row in group]
    _, (value, torch, _), _ = runtime
    cases, oracle, entry, post = base._prepare(rows, signals, value.model, torch)
    frontier = {seed: _frontier_features(signal["first_probe"], entry[base.root_reader.STATS][seed], value.model, torch)
                for seed, signal in signals.items()}
    all_seeds = list(cases)
    blocks, exports, scored = [], [], []
    output.mkdir(parents=True, exist_ok=audit)
    with TemporaryDirectory(dir=output.parent) as scratch_dir:
        scratch = Path(scratch_dir)
        for (lower, upper), cohort, prior in zip(ranges, groups, readouts["folds"], strict=True):
            held = [row["seed"] for row in cohort]
            train = [seed for seed in all_seeds if not lower <= seed <= upper]
            if (prior["training_deals"] != train or prior["held_out_deals"] != held or set(train).intersection(held)
                    or (prior["first_seed"], prior["last_seed"]) != (lower, upper)):
                raise ValueError("a protection readout would change the original disjoint fold assignments")
            originals = {kind: _restore(prior["methods"][kind], torch) for kind in BASES}
            guards = _fit_guards(train, cases, entry, frontier, torch)
            protections, risks, preferences, base_records = _score_fold(train, cases, originals, guards, entry, post, frontier, torch)
            exports.append({"first_seed": lower, "last_seed": upper, "training_deals": train, "held_out_deals": held,
                            "readouts": _export_guards(guards), "margins": protections})
            evaluated = []
            for seed in held:
                if any(record != archived[seed]["methods"][kind] for kind, record in base_records[seed].items()):
                    raise ValueError(f"restoring the original gate changed its held-out decision for {seed}")
                case = cases[seed]
                decisions = {name: _decision(case, originals[kind], base_records[seed][kind], risks[seed], preferences[seed], protections[name])
                             for name, (kind, _) in METHODS.items()}
                source = history_path if seed < base.paired.DEALS[0] else recent_path
                live = _replay(case, signals[seed], entry, originals, guards, protections, decisions, runtime, source, scratch, target, audit=audit)
                evaluated.append({"seed": seed, "direct_root": case["direct"], "original_methods": base_records[seed],
                                  "methods": decisions, "live_plans": live})
            blocks.append({"first_seed": lower, "last_seed": upper, "cases": evaluated, "summary": base._summarize(evaluated, METHODS)})
            scored.extend(evaluated)
            print(f"held out {len(held)} deals in {lower}–{upper}; replayed {sum(len(row['live_plans']) for row in evaluated)} plans",
                  file=sys.stderr, flush=True)
    if [row["seed"] for row in scored] != all_seeds:
        raise ValueError("the protected gate did not score every held-out deal exactly once")
    summary = base._summarize(scored, METHODS)
    qualified = [name for name, result in summary.items() if result["added"] and not result["lost"]]
    selected = min(qualified, key=lambda name: (-len(summary[name]["added"]), summary[name]["probed"], name)) if qualified else None
    locked = None
    if selected is not None:
        kind, _ = METHODS[selected]
        refit = base._fit(all_seeds, cases, oracle, entry, post, torch)[kind]
        guards = _fit_guards(all_seeds, cases, entry, frontier, torch)
        protections, _, _, _ = _score_fold(all_seeds, cases, {kind: refit}, guards, entry, post, frontier, torch, methods=(selected,))
        if protections[selected]["enabled"]:
            locked = {"method": selected, "training_deals": all_seeds, "base_fit": base._export(refit),
                      "readouts": _export_guards(guards), "margins": protections[selected]}
    artifact = output / base.LOCK
    write_json(artifact, {"folds": exports, "locked": locked})
    refs["readouts"] = _reference(artifact, artifact.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "incumbent_wins": [seed for seed in all_seeds if cases[seed]["direct"]],
            "excluded_observation_deals": excluded, "reserved_validation_deals": base.paired.RESERVED,
            "summary": summary, "blocks": blocks, "opportunities": _opportunities(scored, cases),
            "focus": [row for row in scored if row["seed"] in FOCUS],
            "qualified": qualified, "selected": selected, "locked": locked is not None}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical protection reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_root_probe_gates"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, base.LOCK):
            original = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent fits, replay or lock changed in {name}")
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
        print(f"root probe protection comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
