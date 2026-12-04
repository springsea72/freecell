"""Fit score gates for a fixed-budget backup, with entire deal blocks held out."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_backup_scores as backup
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


collection, limits = backup.collection, backup.limits
FEATURES = ("margin_40", "margin_120", "scaled_margin_change")
BACKUPS = (backup.JOINT, backup.LATE)
RULES = {f"{method}__{feature}_{direction}": (method, feature, sign)
         for method in BACKUPS for feature in FEATURES for direction, sign in (("high", 1), ("low", -1))}
COMBINED = "training_selected"
SETTINGS = {"fixed_search": backup.SETTINGS, "backup_methods": list(BACKUPS), "signals": list(FEATURES),
            "margin": "backup_score_minus_incumbent_score",
            "change": "margin_120_divided_by_locked_scale_120_minus_margin_40_divided_by_locked_scale_40",
            "thresholds": "unique_directed_training_scores_and_disabled",
            "reserves": "zero_and_training_backup_winning_floors",
            "fit": "keep_all_incumbent_wins_then_maximize_added_wins_then_fewest_triggers_then_smallest_reserve",
            "rule_selection": "train_only_rank_by_same_objective_then_specification_order",
            "qualification": "training_selected_fit_adds_a_held_out_win_without_any_held_out_loss",
            "reserved_validation_usage": "none"}


def _inputs(proof, target):
    source, comparison, ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous_proof, _ = read_file_reference(source, comparison["inputs"]["extended_collection"]["verification"])
    first, extended, budget, reserved, _ = backup._inputs(previous_proof, target)
    if (comparison["settings"] != backup.SETTINGS or comparison["reserved_validation_deals"] != reserved
            or receipt["held_out_blocks_reproduced"] != 4 or receipt["model_panels_reproduced"] != len(comparison["cases"])
            or receipt["reserved_deals_used"] is not False or sum(receipt["live_schedules_by_block"].values()) != 279):
        raise ValueError("expected the verified four-block backup comparison")
    lock_path, lock_raw = read_file_reference(extended[0], extended[1]["inputs"]["selection"])
    lock = json.loads(lock_raw)
    refs = {"verified_backup_scores": ref, "locked_terminal_readouts": _reference(lock_path, lock_raw, target)}
    checked = {row["seed"]: row for row in comparison["cases"]}
    cases, rows = {}, {}
    for parent, archive in (first, extended):
        for item in archive["cases"]:
            seed = item["seed"]
            cases[seed] = item
            if "finalists" not in item:
                continue
            rebuilt = backup._case(parent, item, target)
            expected = dict(checked[seed])
            expected["winning_traces"] = {index: _reference(*read_file_reference(source, trace), target)
                                          for index, trace in expected["winning_traces"].items()}
            if rebuilt != expected:
                raise ValueError(f"the verified bounds or selected backup changed on {seed}")
            rebuilt["signals"] = _signals(item["finalists"], rebuilt, lock["anchor"]["scale"])
            rows[seed] = rebuilt
    if rows.keys() != checked.keys():
        raise ValueError("the verified backup comparison changed its model branch inventory")
    return cases, rows, budget, reserved, refs


def _signals(finalists, row, scales):
    by_index = {candidate["index"]: candidate["independent_scores"] for candidate in finalists}
    first, last = by_index[row["incumbent"]]
    scale_first, scale_last = scales
    features = {}
    for method in BACKUPS:
        early, late = by_index[row["selected"][method]]
        gap_40, gap_120 = early - first, late - last
        features[method] = dict(zip(FEATURES, (gap_40, gap_120, gap_120 / scale_last - gap_40 / scale_first), strict=True))
    return features


def _score(row, rule):
    method, feature, sign = RULES[rule]
    return sign * row["signals"][method][feature]


def _applied(row, fit):
    threshold = fit["threshold"]
    return fit["reserve"] if threshold is not None and _score(row, fit["rule"]) >= threshold else 0


def _assess(rows, fit):
    method = RULES[fit["rule"]][0]
    adds, losses, triggers = [], [], []
    for row in rows:
        reserve = _applied(row, fit)
        if not reserve:
            continue
        seed, before = row["seed"], row["incumbent_won"]
        won = limits._wins(row["bounds"][method], reserve)
        triggers.append(seed)
        if won and not before:
            adds.append(seed)
        elif before and not won:
            losses.append(seed)
    return {"added": adds, "lost": losses, "triggered": triggers}


def _fit(training, rule):
    method = RULES[rule][0]
    entries = sorted(((_score(row, rule), row) for row in training), key=lambda item: -item[0])
    floors = {row["bounds"][method]["reserve_floor_reach_alternative"] for row in training} - {None}
    best = (0, 0, 0, 0)
    fit = {"rule": rule, "reserve": 0, "threshold": None}
    for reserve in sorted(floors):
        added, lost = 0, 0
        for index, (score, row) in enumerate(entries):
            before = row["incumbent_won"]
            after = limits._wins(row["bounds"][method], reserve)
            added += after and not before
            lost += before and not after
            if lost:
                break
            # Equal-score rows cross the threshold together.
            if index + 1 < len(entries) and entries[index + 1][0] == score:
                continue
            key = (-added, index + 1, reserve, -score)
            if key < best:
                best = key
                fit = {"rule": rule, "reserve": reserve, "threshold": score}
    return fit


def _choose(rows):
    fitted = {name: _fit(rows, name) for name in RULES}
    assessed = {name: _assess(rows, rule) for name, rule in fitted.items()}
    if any(result["lost"] for result in assessed.values()):
        raise ValueError("a fitted gate lost a training win")
    chosen = min(RULES, key=lambda name: (-len(assessed[name]["added"]), len(assessed[name]["triggered"]), fitted[name]["reserve"]))
    return fitted, assessed, chosen


def _folds(cases, rows):
    folds = []
    for block in backup.BLOCKS:
        training = [row for seed, row in rows.items() if seed not in block]
        validation = [row for seed, row in rows.items() if seed in block]
        fitted, assessed, chosen = _choose(training)
        trials = {name: {"fit": fit, "training": assessed[name], "held_out": _assess(validation, fit)}
                  for name, fit in fitted.items()}
        trials[COMBINED] = trials[chosen]
        folds.append({"first_seed": block[0], "last_seed": block[-1], "training_deals": len(cases) - len(block),
                      "held_out_deals": len(block), "held_out_panels": len(validation),
                      "incumbent_held_out_wins": sum(cases[seed]["won"] for seed in block), "rules": trials})
    return folds


def _summary(folds):
    summary = {}
    for name in (*RULES, COMBINED):
        counts = {category: [seed for fold in folds for seed in fold["rules"][name]["held_out"][category]]
                  for category in ("added", "lost", "triggered")}
        counts["qualifies"] = bool(counts["added"] and not counts["lost"])
        summary[name] = counts
    return summary


def _audit_row(row, archived, fold, runtime, lock, weight, target):
    choices = collection.correction.promotion._choices(row["seed"], runtime)
    paused = backup._prepare(choices, runtime, archived)
    live = []
    for record, probe in zip(archived["finalists"], paused.second, strict=True):
        reads, _ = collection._probe_records(choices[probe.position], probe, audit=True, cap=None)
        measured = {**record, "snapshots": reads, "baseline_joint_score": probe.value}
        measured.update(collection._readout(measured, runtime, lock["anchor"], weight))
        live.append(measured)
    if backup._selectors(live, row["incumbent"]) != row["selected"] or _signals(live, row, lock["anchor"]["scale"]) != row["signals"]:
        raise ValueError(f"live backup selection or gate signals changed on {row['seed']}")
    plans = {backup._schedule(row["incumbent"], row["incumbent"], 0): row["incumbent_won"]}
    for trial in fold["rules"].values():
        fit = trial["fit"]
        method = RULES[fit["rule"]][0]
        reserve = _applied(row, fit)
        plan = backup._schedule(row["incumbent"], row["selected"][method], reserve)
        expected = limits._wins(row["bounds"][method], reserve)
        if plans.setdefault(plan, expected) != expected:
            raise ValueError(f"duplicate schedules disagree on {row['seed']}")
    for index, (plan, expected) in enumerate(plans.items()):
        retained = paused if index == 0 else backup._prepare(choices, runtime, archived)
        if backup._test_schedule(choices, archived, row, target, retained, plan) != expected:
            raise ValueError(f"live backup gate differs on {row['seed']}/{plan}")
    return len(plans), len(plans) - 1


def _audit(cases, rows, folds, budget, reserved, target):
    runtime, same_reserved, lock, _ = collection._inputs(budget, target, cases)
    if same_reserved != reserved:
        raise ValueError("reserved deals changed during backup gate replay")
    torch = runtime[1][1]
    weight = torch.tensor([lock["corrections"][collection.correction.AUGMENTED]], dtype=torch.float32)
    trials = {}
    for block, fold in zip(backup.BLOCKS, folds, strict=True):
        schedules, splits = 0, 0
        for seed in block:
            if seed in rows:
                count, different = _audit_row(rows[seed], cases[seed], fold, runtime, lock, weight, target)
                schedules += count
                splits += different
        trials[str(block[0])] = {"schedules": schedules, "splits": splits}
        print(f"replayed {schedules} schedules including {splits} allocations for {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    return trials


def _run(proof, target, *, audit=False):
    cases, rows, budget, reserved, refs = _inputs(proof, target)
    folds = _folds(cases, rows)
    summary = _summary(folds)
    lock = None
    if summary[COMBINED]["qualifies"]:
        fitted, _, selected = _choose(list(rows.values()))
        lock = fitted[selected]
    trials = _audit(cases, rows, folds, budget, reserved, target) if audit else {}
    return {"settings": SETTINGS, "inputs": refs, "reserved_validation_deals": reserved, "folds": folds,
            "summary": summary, "locked_gate_for_independent_validation": lock, "cases": list(rows.values())}, trials


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independently produced byte-identical backup gate comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_backup_scores"]["verification"])
    rebuilt, trials = _run(proof, comparison, audit=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        path = Path(folder) / comparison.name
        write_json(path, rebuilt)
        if path.read_bytes() != raw:
            raise ValueError("independent live replay changed the backup gate comparison")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "held_out_blocks_reproduced": len(rebuilt["folds"]), "model_panels_reproduced": len(rebuilt["cases"]),
            "live_schedules_by_block": trials, "training_reservation_disjointness_verified": True, "reserved_deals_used": False}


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
            data, _ = _run(args.verification.resolve(), target)
            target.parent.mkdir(parents=True, exist_ok=False)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"terminal backup gate comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
