"""Compare backup finalist scores under seed-block-held-out continuation budgets."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_finalist_budget_training as collection
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from trace_io import move_to_dict


limits = collection.limits
REFERENCE, JOINT, EARLY, LATE, CORRECTED = "corrected_top", "joint_runner_up", "independent_40", "frozen_120", "corrected_other"
METHODS = (REFERENCE, JOINT, EARLY, LATE, CORRECTED)
BLOCKS = (range(collection.DEALS[0], collection.DEALS[-1] + 1), *collection.EXTENSION_BLOCKS)
SETTINGS = {"sources": collection.SETTINGS, "methods": list(METHODS), "tie_break": "original_shortlist_order",
            "reserve_range_inclusive": [0, limits.REMAINDER], "training_selection": "retain_every_incumbent_win_then_add_most_then_smallest_reserve",
            "evaluation": "fit_only_on_the_other_three_500_deal_blocks", "continuation_order": "incumbent_then_backup",
            "qualification": "at_least_one_held_out_gain_and_no_held_out_loss", "reserved_validation_usage": "none"}


def _inputs(proof, target):
    source, latest, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    earlier, first, prior_ref = _linked_archive(source, latest["inputs"]["previous_training_collection"], target,
                                                summary_key="training_reservation_disjointness_verified")
    prior_proof, _ = read_file_reference(source, latest["inputs"]["previous_training_collection"]["verification"])
    budget, _, _ = collection._extension(prior_proof, target)
    expected = [seed for block in BLOCKS[1:] for seed in block]
    reserved = latest["reserved_validation_deals"]
    if (latest["settings"] != collection.SETTINGS or latest["training_deals"] != expected
            or [row["seed"] for row in latest["cases"]] != expected or latest["summary"] != collection._summary(latest["cases"])
            or receipt["training_blocks_reproduced"] != [[block[0], block[-1]] for block in BLOCKS[1:]]
            or receipt["first_stages_independently_reproduced"] != len(expected) or receipt["reserved_deals_used"] is not False
            or reserved != first["reserved_validation_deals"] or set(first["training_deals"] + expected) & set(reserved)
            or any(first["inputs"][key] != latest["inputs"][key] for key in ("selection", "frozen_manifest", "opening_fit_splits"))):
        raise ValueError("expected four disjoint verified training blocks with the same frozen scores")
    return (earlier, first), (source, latest), budget, reserved, {"first_collection": prior_ref, "extended_collection": reference}


def _selectors(finalists, incumbent):
    available = [item for item in finalists if item["snapshots"]["120"] is not None]
    others = [item for item in available if item["index"] != incumbent]
    if len(available) != 3 or len(others) != 2:
        raise ValueError("expected the incumbent and two pending backup choices")
    values = {item["index"]: dict(zip((JOINT, EARLY, LATE, CORRECTED),
                                     (item["baseline_joint_score"], *item["independent_scores"], item["corrected_score"]), strict=True))
              for item in available}
    if any(not isfinite(score) for scores in values.values() for score in scores.values()):
        raise ValueError("non-finite terminal scores cannot choose a backup")

    def choose(options, method):
        return max(options, key=lambda item: (values[item["index"]][method], -item["probe_order"]))["index"]

    if choose(available, JOINT) != incumbent:
        raise ValueError("joint rank no longer identifies the incumbent")
    return {REFERENCE: choose(available, CORRECTED), **{method: choose(others, method) for method in (JOINT, EARLY, LATE, CORRECTED)}}


def _case(source, archived, target):
    seed, incumbent = archived["seed"], archived["incumbent"]
    finalists = archived["finalists"]
    indices = [item["index"] for item in finalists]
    minima = archived["minimum_caps"]
    if (archived["route"] != collection.peak.MODEL or archived["probe_allocated"] != collection.previous.PROBE_COST
            or len(set(indices)) != 3 or any(archived["shortlist"][item["probe_order"] - 1] != item["index"] for item in finalists)
            or {str(item["index"]) for item in finalists if item["outcome"]["solved"]} != minima.keys()
            or archived["won"] != (str(incumbent) in minima)):
        raise ValueError(f"the verified panel or fixed budget changed on {seed}")
    selectors = _selectors(finalists, incumbent)
    bounds = {name: limits._bounds(incumbent, index, minima) for name, index in selectors.items()}
    if selectors[REFERENCE] != archived["alternative"] or bounds[REFERENCE] != archived["bounds"]:
        raise ValueError(f"the previous corrected selector changed on {seed}")
    traces = {index: _reference(*read_file_reference(source, entry["winning_trace"]), target) for index, entry in minima.items()}
    return {"seed": seed, "incumbent": incumbent, "incumbent_won": archived["won"], "finalists": indices,
            "selected": selectors, "bounds": bounds, "winning_traces": traces,
            "other_winning_finalists": [index for index in indices if index != incumbent and str(index) in minima]}


def _results(rows, method, reserve):
    added, lost = [], []
    for row in rows:
        won = limits._wins(row["bounds"][method], reserve)
        if won and not row["incumbent_won"]:
            added.append(row["seed"])
        elif row["incumbent_won"] and not won:
            lost.append(row["seed"])
    return {"added": added, "lost": lost}


def _fit(training, method):
    relevant = [row for row in training if row["incumbent_won"] or row["other_winning_finalists"]]
    for reserve in range(limits.REMAINDER + 1):
        result = _results(relevant, method, reserve)
        if not result["lost"]:
            yield -len(result["added"]), reserve


def _coverage(rows, method):
    candidates, protections = [], []
    for row in rows:
        bounds = row["bounds"][method]
        if bounds["agreed"]:
            continue
        floor, ceiling = bounds["reserve_floor_reach_alternative"], bounds["reserve_ceiling_keep_incumbent"]
        if not row["incumbent_won"] and floor is not None:
            candidates.append({"seed": row["seed"], "reserve_at_least": floor})
        if row["incumbent_won"] and not limits._wins(bounds, ceiling + 1):
            protections.append({"seed": row["seed"], "first_losing_reserve": ceiling + 1,
                                "reserve_that_recovers_win": floor})
    return {"opportunities": candidates, "risk_to_incumbent_wins": protections}


def _folds(rows, cases):
    folds = []
    for block in BLOCKS:
        training = [row for seed, row in rows.items() if seed not in block]
        held_out = [row for seed, row in rows.items() if seed in block]
        methods = {}
        for method in METHODS:
            _, reserve = min(_fit(training, method))
            methods[method] = {"reserve": reserve, "training": _results(training, method, reserve),
                               "held_out": _results(held_out, method, reserve), **_coverage(held_out, method)}
        folds.append({"first_seed": block[0], "last_seed": block[-1], "training_deals": len(cases) - len(block),
                      "held_out_deals": len(block), "held_out_model_panels": len(held_out),
                      "held_out_incumbent_wins": sum(cases[seed]["won"] for seed in block),
                      "held_out_opportunities": [r["seed"] for r in held_out if not r["incumbent_won"] and r["other_winning_finalists"]],
                      "methods": methods})
    return folds


def _summary(folds):
    summary = {}
    for name in METHODS:
        trials = [fold["methods"][name] for fold in folds]
        added = [seed for trial in trials for seed in trial["held_out"]["added"]]
        lost = [seed for trial in trials for seed in trial["held_out"]["lost"]]
        summary[name] = {"covered_opportunities": [row["seed"] for trial in trials for row in trial["opportunities"]],
                         "at_risk": [row["seed"] for trial in trials for row in trial["risk_to_incumbent_wins"]],
                         "fold_reserves": [trial["reserve"] for trial in trials], "held_out_added": added,
                         "held_out_lost": lost, "qualifies": bool(added and not lost)}
    return summary


def _prepare(choices, runtime, archived):
    _, (value, torch, _), readout = runtime
    search = collection.previous.ranks._search(runtime[1], readout, {}, second_probe_nodes=limits.PROBE)
    paused = search((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                    pause_at_finalists=True)
    if (paused.phase != "finalist_pause" or paused.spent != archived["probe_allocated"] or paused.expanded != archived["probe_expanded"]
            or [choice.index for choice in choices] != archived["shortlist"] or choices[paused.chosen].index != archived["incumbent"]
            or [choices[attempt.position].index for attempt in paused.second] != [item["index"] for item in archived["finalists"]]):
        raise ValueError(f"live shortlist, promotion or incumbent changed on {archived['seed']}")
    return paused


def _schedule(incumbent, backup, reserve):
    if incumbent == backup or reserve == 0:
        return ((incumbent, limits.CAP),)
    order = ((incumbent, limits.CAP - reserve), (backup, limits.PROBE + reserve))
    return tuple((index, cap) for index, cap in order if cap > limits.PROBE)


def _test_schedule(choices, archived, row, target, paused, plan):
    by_index = {choices[attempt.position].index: attempt for attempt in paused.second}
    spent, expanded = paused.spent, paused.expanded
    won = False
    for index, cap in plan:
        probe = by_index[index]
        result = paused.finalist_continuations[probe.position].resume(cap, on_pause=None)
        spent += cap - limits.PROBE
        expanded += result.expanded_nodes - probe.result.expanded_nodes
        if result.solved:
            _, payload = read_file_reference(target, row["winning_traces"][str(index)])
            choice = choices[probe.position]
            if json.loads(payload)["moves"] != [move_to_dict(move) for move in (choice.move, *result.moves)]:
                raise ValueError(f"the resumed backup changed the verified path on {archived['seed']}/{index}")
            won = True
            break
    if expanded > spent or spent > FALLBACK_NODES:
        raise ValueError(f"continued queues exceeded the budget on {archived['seed']}")
    return won


def _audit_panel(archived, row, fold, choices, runtime, anchor, coefficients, target):
    paused = _prepare(choices, runtime, archived)
    live = []
    for stored, probe in zip(archived["finalists"], paused.second, strict=True):
        states, _ = collection._probe_records(choices[probe.position], probe, audit=True, cap=None)
        record = {**stored, "snapshots": states, "baseline_joint_score": probe.value}
        record.update(collection._readout(record, runtime, anchor, coefficients))
        if record != stored:
            raise ValueError(f"independently measured readouts changed on {row['seed']}/{stored['index']}")
        live.append(record)
    if _selectors(live, row["incumbent"]) != row["selected"]:
        raise ValueError(f"independently measured backup scores changed on {row['seed']}")
    plans = {}
    for method, backup in row["selected"].items():
        bounds = row["bounds"][method]
        reserves = {fold["methods"][method]["reserve"]}
        if not bounds["agreed"]:
            floor, ceiling = bounds["reserve_floor_reach_alternative"], bounds["reserve_ceiling_keep_incumbent"]
            if floor is not None:
                reserves.update((floor - 1, floor))
            if ceiling is not None:
                reserves.update((ceiling, ceiling + 1))
        for reserve in sorted(reserves):
            plan = _schedule(row["incumbent"], backup, reserve)
            expected = limits._wins(bounds, reserve)
            if plans.setdefault(plan, expected) != expected:
                raise ValueError(f"duplicate schedules disagree on {row['seed']}")
    for index, (plan, expected) in enumerate(plans.items()):
        retained = paused if index == 0 else _prepare(choices, runtime, archived)
        if _test_schedule(choices, archived, row, target, retained, plan) != expected:
            raise ValueError(f"live held-out schedule disagrees on {row['seed']}/{plan}")
    return len(plans)


def _run(proof, target, *, audit=False):
    first, extended, budget, reserved, refs = _inputs(proof, target)
    cases, rows = {}, {}
    for source, archive in (first, extended):
        for item in archive["cases"]:
            seed = item["seed"]
            cases[seed] = item
            if "finalists" in item:
                rows[seed] = _case(source, item, target)
    folds = _folds(rows, cases)
    trials = {}
    if audit:
        runtime, same_reserved, lock, _ = collection._inputs(budget, target, cases)
        if same_reserved != reserved:
            raise ValueError("reserved deals changed during live replay")
        torch = runtime[1][1]
        weight = torch.tensor([lock["corrections"][collection.correction.AUGMENTED]], dtype=torch.float32)
        for block, fold in zip(BLOCKS, folds, strict=True):
            count = 0
            for seed in block:
                if seed in rows:
                    choices = collection.correction.promotion._choices(seed, runtime)
                    count += _audit_panel(cases[seed], rows[seed], fold, choices, runtime, lock["anchor"], weight, target)
            trials[str(block[0])] = count
            print(f"verified {count} retained-queue schedules for deals {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "reserved_validation_deals": reserved, "folds": folds,
            "summary": _summary(folds), "cases": list(rows.values())}, trials


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical backup score comparisons")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["extended_collection"]["verification"])
    rebuilt, trials = _run(proof, comparison, audit=True)
    if json.dumps(rebuilt, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n" != raw:
        raise ValueError("independent live replay changed the archived comparison")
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
        print(f"terminal backup score comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
