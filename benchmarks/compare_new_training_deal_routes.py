"""Complete both routes and validate a tail-window choice on isolated deal folds."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_augmented_promotion_partners as promotion
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import INITIAL_DEPTH, tail_peak_improved
from solver import FoundationStats, solve, solve_with_continuation


collection, staged, augmented = promotion.collection, promotion.staged, promotion.augmented
FIRST, TOTAL, WINDOW = collection.FIRST_STAGE_NODES, collection.TOTAL_NODES, collection.FUSION_TAIL_EXPANSIONS
CURRENT, CONTINUE, MODEL = promotion.CONTROL, "continuation", "model_branch"
BASELINE = {"window": WINDOW, "partners": CURRENT}
SETTINGS = {"first_stage_nodes": FIRST, "total_nodes": TOTAL, "control": BASELINE, "model_variants": list(promotion.METHODS),
            "window_candidates": "integer_boundaries_between_observed_peak_ages_plus_full_range_and_current_limit",
            "fit_selection": "keep_all_control_training_wins_then_add_wins_then_minimize_route_changes_and_window_shift",
            "fold_isolation": "refit_partners_and_the_route_on_each_outer_fold_without_the_validation_deals",
            "history_gate": "out_of_fold_add_a_win_and_retain_all_current_wins",
            "observation_gate": "retain_all_archived_routed_wins_and_add_one"}


def _inputs(proof, target):
    parent, partner_report, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    if (partner_report["settings"] != promotion.SETTINGS or receipt["matched_folds_reproduced"] != 4
            or receipt["new_fixed_probe_results_reproduced"] != 496 or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified paired promotion trials and matched deal folds")
    aug, aug_raw = read_file_reference(parent, partner_report["inputs"]["augmented_comparison"]["report"])
    labels_path, labels_raw = read_file_reference(aug, json.loads(aug_raw)["inputs"]["verified_new_labels"]["report"])
    labels = json.loads(labels_raw)
    if labels["settings"] != collection.SETTINGS or labels["training_only_deals"] != collection.DEALS:
        raise ValueError("route selection must use the training-only 9001–9200 collection")
    augmented_proof, _ = read_file_reference(parent, partner_report["inputs"]["augmented_comparison"]["verification"])
    folds, known, cases, inherited, archived, runtimes, reserved, model, torch, frozen, _ = promotion._inputs(augmented_proof, target)
    if folds != partner_report["folds"] or reserved != labels["reserved_validation_deals"]:
        raise ValueError("route and partner folds or the reserved cohort changed")
    path, raw = read_file_reference(parent, partner_report["inputs"]["new_20_node_labels"])
    new = {}
    for line in raw.splitlines():
        row = json.loads(line)
        new.setdefault(row["seed"], []).append(row)
    if new.keys() != known[augmented.NEW].keys():
        raise ValueError("the new route labels and first probe features cover different deals")
    partner_rows = {name: {row["seed"]: row for row in group["cases"]} for name, group in
                    {**partner_report["folds_out"], **partner_report["observed"]}.items()}
    _, locked_raw = read_file_reference(parent, partner_report["inputs"]["selection"])
    return (folds, known, cases, inherited, archived, runtimes, reserved, model, torch, frozen, new, partner_rows,
            json.loads(locked_raw), {"verified_promotion": reference, "new_deal_labels": _reference(labels_path, labels_raw, target),
                                     "first_probe_labels": _reference(path, raw, target)})


def _first(board, *, audit):
    stats = FoundationStats()
    kwargs = {"collapse_symmetries": True, "foundation_stats": stats}
    if audit:
        result, queue = solve(board, FIRST, INITIAL_DEPTH, **kwargs), None
    else:
        result, queue = solve_with_continuation(board, FIRST, INITIAL_DEPTH, **kwargs)
    if result.reason != "max_nodes_exceeded" or stats.first_peak_expansion is None:
        raise ValueError("the route study only scores root searches that paused")
    # Resuming the queue can change the solver's statistics after the routing decision.
    return result, queue, FoundationStats(stats.peak_cards, stats.first_peak_expansion)


def _route_row(case, partners, root, stats, *, recorded_route):
    seed = case["seed"]
    previous = partners[CURRENT]
    original = case["methods"][staged.BASELINE]
    if (previous["selected"] != original["probes"]["selected_index"] or previous["phase"] != original["outcome"]["opening_probe_phase"]
            or (previous["outcome"] or {}).get("solved", False) != original["outcome"]["solved"]):
        raise ValueError(f"the archived control model branch changed on {seed}")
    if "first_stage" in case and collection.splits._first_stage(root[0], stats.peak_cards, stats.first_peak_expansion) != case["first_stage"]:
        raise ValueError(f"the foundation peak changed on {seed}")
    age = root[0].expanded_nodes - stats.first_peak_expansion
    route = CONTINUE if tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, root[0].expanded_nodes, tail_expansions=WINDOW) else MODEL
    if recorded_route is not None and route != recorded_route:
        raise ValueError(f"the default route changed on seed {seed}")
    if case["route"] == CONTINUE and root[1]["solved"] != case["continued_root_solved"]:
        raise ValueError(f"the original route's success flag changed on {seed}")
    return {"seed": seed, "recorded_route": case["route"], "default_route": route, "peak_age": age,
            "peak_cards": stats.peak_cards, "first_stage_expanded": root[0].expanded_nodes,
            "root": root[1], "model": partners}


def _new_route(case, partners, output, *, audit):
    board = FreeCellGame(seed=case["seed"])
    earlier, queue, stats = _first(board, audit=audit)
    _check_result(earlier, case["root"])
    reused = case["route"] == CONTINUE
    if reused and not audit:
        root = case["route_outcome"]
    elif audit:
        result = solve(board, TOTAL, INITIAL_DEPTH, collapse_symmetries=True)
        root = _result_fields(result)
    else:
        result = queue.resume(TOTAL)
        root = _result_fields(result)
    if reused and root != case["route_outcome"]:
        raise ValueError("an independently replayed root continuation changed")
    if not reused and root["solved"]:
        path = output / "traces" / f"seed_{case['seed']:06d}" / "root_5000.json"
        root = _result(result, path, output, case["seed"], TOTAL)
    route = _route_row(case, partners, (earlier, root), stats, recorded_route=case["route"])
    if not reused and case["route_outcome"] != partners[CURRENT]["outcome"]:
        raise ValueError("the original model route result differs from its verified matched trial")
    return route


def _decision(row, rule):
    if row["peak_cards"] and row["peak_age"] < rule["window"]:
        return CONTINUE, row["root"]["solved"]
    return MODEL, (row["model"][rule["partners"]]["outcome"] or {}).get("solved", False)


def _choose(rows):
    windows = sorted({0, WINDOW, FIRST + 1, *(row["peak_age"] + 1 for row in rows if row["peak_cards"])})
    baseline = {row["seed"]: _decision(row, BASELINE) for row in rows}
    best, best_key = dict(BASELINE), None
    for rank, method in enumerate(promotion.METHODS):
        for window in windows:
            rule = {"window": window, "partners": method}
            predicted = {row["seed"]: _decision(row, rule) for row in rows}
            if any(won and not predicted[seed][1] for seed, (_, won) in baseline.items()):
                continue
            added = sum(won and not baseline[seed][1] for seed, (_, won) in predicted.items())
            if not added:
                continue
            switches = sum(route != baseline[seed][0] for seed, (route, _) in predicted.items())
            key = (-added, switches, abs(window - WINDOW), rank, window)
            if best_key is None or key < best_key:
                best, best_key = rule, key
    return best


def _summary(rows, predictions, *, archived=False):
    base = {row["seed"]: (row["recorded_route"], row["root"]["solved"] if row["recorded_route"] == CONTINUE
                          else (row["model"][CURRENT]["outcome"] or {}).get("solved", False)) if archived else _decision(row, BASELINE)
            for row in rows}
    result = {"winning_seeds": sorted(seed for seed, (_, won) in predictions.items() if won),
              "baseline_winning_seeds": sorted(seed for seed, (_, won) in base.items() if won),
              "added": sorted(seed for seed, (_, won) in predictions.items() if won and not base[seed][1]),
              "lost": sorted(seed for seed, (_, won) in predictions.items() if not won and base[seed][1]),
              "route_changes": sorted(seed for seed, (route, _) in predictions.items() if route != base[seed][0])}
    return result


def _capacity(rows):
    roots = {row["seed"] for row in rows if row["root"]["solved"]}
    result = {}
    for method in promotion.METHODS:
        model = {row["seed"] for row in rows if (row["model"][method]["outcome"] or {}).get("solved")}
        actual = [_decision(row, {**BASELINE, "partners": method}) for row in rows]
        result[method] = {"root_only": sorted(roots - model), "model_only": sorted(model - roots), "both": sorted(roots & model),
                          "wins_under_current_window": [row["seed"] for row, (_, won) in zip(rows, actual, strict=True) if won]}
    return result


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    (folds, known, cases, inherited, archived, runtimes, reserved, model, torch, frozen, new, verified, previous_lock, refs) = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    old, recent = augmented.HISTORICAL, augmented.NEW
    runtime = runtimes[recent]
    groups = {}
    for name, cohort in cases.items():
        for case in cohort:
            seed = case["seed"]
            bound = promotion._bind(inherited[seed] if name == old else new[seed], known[name][seed])
            groups[seed] = promotion._partners(bound, case["methods"][staged.BASELINE])
    encoded = promotion.training._fit_inputs(groups, model, promotion.STAGE, torch, cap=collection.CAP)

    def fit(seeds):
        return promotion.training._coefficients(promotion.training._fit(model.state_value, encoded, seeds, promotion.STAGE,
                                                                         promotion.training.METHOD, torch))

    measured, boards, expected = {}, {}, {}
    for case in cases[recent]:
        seed = case["seed"]
        measured[seed] = _new_route(case, verified[recent][seed]["methods"], output, audit=audit)
        boards[seed] = promotion._choices(seed, runtime)
        expected[seed] = {row["index"]: row["outcomes"][str(collection.CAP)] for row in known[recent][seed]}
    print(f"completed both routes on {len(measured)} new pauses", file=sys.stderr, flush=True)

    def with_fit(row, weights):
        seed = row["seed"]
        methods = {CURRENT: row["model"][CURRENT]}
        for method in promotion.METHODS[1:]:
            trial = promotion._trial(boards[seed], runtime, method, weights, expected[seed])
            trial["covered"] = [index for index in sorted(trial["finalists"]) if expected[seed][index]["solved"]]
            methods[method] = trial
        return {**row, "model": methods}

    policies, predictions, calibrated = [], {}, set()
    for fold in folds:
        train = fold["historical_training"] + fold["new_training"]
        held = set(fold["historical_validation"] + fold["new_validation"])
        if set(train) & (held | set(reserved)) or set(train) | held != groups.keys() or calibrated & set(fold["new_validation"]):
            raise ValueError("route thresholds or partner readouts crossed their fold boundary")
        weights = fit(train)
        training = [with_fit(measured[seed], weights) for seed in fold["new_training"]]
        rule = _choose(training)
        for seed in fold["new_validation"]:
            row = measured[seed]
            if audit and with_fit(row, weights)["model"] != row["model"]:
                raise ValueError(f"the held-out partner model branches changed for {seed}")
            predictions[seed] = _decision(row, rule)
        calibrated.update(fold["new_validation"])
        policies.append({"fold": fold["fold"], "selected": rule,
                         "training": _summary(training, {row["seed"]: _decision(row, rule) for row in training})})
        print(f"fitted route and partner policies for isolated fold {fold['fold']}/4", file=sys.stderr, flush=True)
    if predictions.keys() != measured.keys():
        raise ValueError("folds did not cover all of the 62 new pauses")
    improvements = _summary(list(measured.values()), predictions)
    full = [with_fit(row, previous_lock["coefficients"]) for row in measured.values()]
    diagnostic = _choose(full)
    selected = diagnostic if improvements["added"] and not improvements["lost"] else dict(BASELINE)
    lock_path = output / "selection.json"
    write_json(lock_path, {"chosen": selected, "full_training_fit": diagnostic, "matched_fold_outcomes": improvements, "fold_policies": policies})
    refs["selection"] = _reference(lock_path, lock_path.read_bytes(), target)
    print(f"locked {selected} before opening observation routes", file=sys.stderr, flush=True)

    observed = {}
    for name in staged.GROUPS[1:]:
        _, observed_cases = archived[name]
        rows = []
        for case in observed_cases:
            board = FreeCellGame(seed=case["seed"])
            first, queue, stats = _first(board, audit=audit)
            result = solve(board, TOTAL, INITIAL_DEPTH, collapse_symmetries=True) if audit else queue.resume(TOTAL)
            rows.append(_route_row(case, verified[name][case["seed"]]["methods"], (first, _result_fields(result)), stats,
                                   recorded_route=case["route"]))
        observed[name] = {"cases": rows, "capacity": _capacity(rows),
                          "selected_result": _summary(rows, {row["seed"]: _decision(row, selected) for row in rows}, archived=True),
                          "training_fit_diagnostic": _summary(rows, {row["seed"]: _decision(row, diagnostic) for row in rows}, archived=True)}
        print(f"completed {name} observation routes", file=sys.stderr, flush=True)
    actual = [block["selected_result"] for block in observed.values()]
    if any(not torch.equal(parameter, frozen[name]) for name, parameter in model.state_dict().items()):
        raise ValueError("the route study changed frozen encoder parameters")
    return {"settings": SETTINGS, "inputs": refs, "training_fold_routes": policies, "selected": selected,
            "full_training_fit": diagnostic, "training": {"cases": list(measured.values()), "capacity": _capacity(measured.values()),
                                                            "fold_predictions": predictions, "summary": improvements},
            "observed": observed, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": selected != BASELINE and any(row["added"] for row in actual) and not any(row["lost"] for row in actual)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or duplicate.read_bytes() != raw:
        raise ValueError("expected separate byte-identical dual-route comparisons")
    report = json.loads(raw)
    source, _ = read_file_reference(comparison, report["inputs"]["verified_promotion"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        directory = Path(location) / "replay"
        rebuilt = _run(source, directory, audit=True)
        path = directory / comparison.name
        for key, ref in rebuilt["inputs"].items():
            if key == "verified_promotion":
                rebuilt["inputs"][key] = {name: _reference(*read_file_reference(path, item), comparison) for name, item in ref.items()}
            else:
                filename, contents = read_file_reference(path, ref)
                rebuilt["inputs"][key] = _reference(comparison.with_name(filename.name) if key == "selection" else filename, contents, comparison)
        write_json(path, rebuilt)
        files = {Path(comparison.name), Path("selection.json"), *(p.relative_to(directory) for p in (directory / "traces").rglob("*.json"))}
        traces = {p for p in files if p.parts[0] == "traces"}
        for root in (comparison.parent, duplicate.parent):
            if {p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces:
                raise ValueError("the new root victory trace inventory differs")
        for relative in files:
            primary, twin = comparison.parent / relative, duplicate.parent / relative
            if same_file_path(primary, twin) or primary.read_bytes() != twin.read_bytes() or primary.read_bytes() != (directory / relative).read_bytes():
                raise ValueError(f"independent fixed search or nested fitting changed {relative}")
    train = report["training"]["cases"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "lock_reproduced_before_observation": True, "matched_deal_folds_reproduced": len(report["training_fold_routes"]),
            "training_original_queues_reproduced": len(train), "new_original_queue_results": sum(row["recorded_route"] == MODEL for row in train),
            "observed_original_queues_reproduced": sum(len(group["cases"]) for group in report["observed"].values()),
            "held_out_partner_trials_reproduced": len(train) * (len(promotion.METHODS) - 1),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(files), "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, data = comparison, _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, item) for item in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"new training deal route comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
