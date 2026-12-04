"""Compare age-only and peak-conditioned routing on matched historical and new folds."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_new_training_deal_routes as recent
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import INITIAL_DEPTH
from opening_probe_search import score_joint_opening_finalists
from solver import solve


promotion, augmented, staged = recent.promotion, recent.augmented, recent.staged
FIRST, TOTAL, WINDOW = recent.FIRST, recent.TOTAL, recent.WINDOW
CURRENT, CONTINUE, MODEL = recent.CURRENT, recent.CONTINUE, recent.MODEL
AGE, PEAK = "age_only", "age_with_peak"
OLD, NEW = augmented.HISTORICAL, augmented.NEW
BASELINE = {"partners": CURRENT, "low_window": WINDOW, "high_window": WINDOW, "peak_split": None}
ROOT_ARCHIVES = (
    "paused_initial_routes_8101_8250", "paused_queue_home_signal_8101_8300", "paused_route_values_8101_8300",
    "routed_refreshed_opening_heads_8101_8450", "joint_rank_route_window_8451_8700",
)
SETTINGS = {"initial_cap": FIRST, "total_cap": TOTAL, "incumbent": BASELINE, "families": [AGE, PEAK],
            "peak_rule": "use_high_window_when_peak_cards_is_at_least_peak_split",
            "route": "continue_when_peak_is_positive_and_age_is_strictly_less_than_the_window",
            "fit": "keep_each_baseline_win_within_both_training_cohorts_then_add_wins_then_minimize_route_changes_and_rule_size",
            "validation": "use_existing_four_deal_folds_and_refit_model_partners_without_the_same_validation_deals",
            "validation_gate": "add_a_win_and_retain_all_incumbent_wins_in_both_cohorts",
            "observation_gate": "add_a_win_and_retain_all_actual_observation_wins"}


def _archived_roots(seeds, target):
    earliest, source_counts, references = {}, Counter(), {}
    reports = Path(__file__).resolve().parent.parent / "reports"
    for name in ROOT_ARCHIVES:
        proof = reports / name / "verification.json"
        source, report, references[name] = _archive(proof, target, summary_key="summary_independently_recounted")
        cases = report.get("cases", []) + report.get("earlier_cases", []) + report.get("recent_cases", [])
        for case in cases:
            seed = case["seed"]
            if seed not in seeds:
                continue
            trial = (case.get("routes", {}).get(CONTINUE) or case.get("route_trials", {}).get(CONTINUE)
                     or case.get("methods", {}).get("frozen"))
            if not trial or trial["route"] != CONTINUE:
                continue
            outcome, stage = trial["outcome"], trial["first_stage"]
            if ((outcome["node_limit"], outcome["search_start_step"], stage["first_stage_reason"]) != (TOTAL, 0, "max_nodes_exceeded")
                    or outcome["opening"] is not None or outcome["expanded_nodes"] != outcome["total_expanded_nodes"]):
                raise ValueError("a prior continuation did not use the fixed original queue budget")
            root = {key: outcome[key] for key in ("solved", "reason", "explored_nodes", "generated_nodes", "max_frontier", "expanded_nodes")}
            root["moves"] = []
            if root["solved"]:
                path, raw = read_file_reference(source, trial["winning_path"])
                trace = json.loads(raw)
                root["moves"] = trace["moves"]
                if len(root["moves"]) != outcome["path_length"]:
                    raise ValueError("an archived original-queue victory changed its path length")
                root["trace"] = _reference(path, raw, target)
            peak = stage["peak_foundation_cards"]
            age = stage["first_peak_expansion"]
            count = trial["first_stage_expanded_nodes"]
            row = {"seed": seed, "peak_age": count - int(age), "peak_cards": None if peak == "None" else int(peak),
                   "first_stage_expanded": count, "root": root, "root_source": name}
            if seed in earliest:
                existing = earliest[seed]
                keys = ("peak_age", "peak_cards", "first_stage_expanded")
                if (any(existing[key] != row[key] for key in keys) or
                        {k: v for k, v in existing["root"].items() if k != "trace"} != {k: v for k, v in root.items() if k != "trace"}):
                    raise ValueError(f"verified original-queue archives disagree on {seed}")
            else:
                source_counts[name] += 1
                earliest[seed] = row
    return earliest, dict(source_counts), references


def _historical_root(case, previous, output, *, audit):
    seed = case["seed"]
    if previous is not None and not audit:
        return previous
    board = FreeCellGame(seed=seed)
    first, queue, stats = recent._first(board, audit=audit)
    last = solve(board, TOTAL, INITIAL_DEPTH, collapse_symmetries=True) if audit else queue.resume(TOTAL)
    age = first.expanded_nodes - stats.first_peak_expansion
    if previous is not None:
        _check_result(last, previous["root"])
        if (age, stats.peak_cards, first.expanded_nodes) != (previous["peak_age"], previous["peak_cards"], previous["first_stage_expanded"]):
            raise ValueError(f"the archived root pause did not reproduce for {seed}")
        return previous
    root = _result_fields(last)
    if last.solved:
        trace = output / "traces" / f"seed_{seed:06d}" / "root_5000.json"
        root = _result(last, trace, output, seed, TOTAL)
    return {"seed": seed, "peak_age": age, "peak_cards": stats.peak_cards, "first_stage_expanded": first.expanded_nodes,
            "root": root, "root_source": "new_fixed_result"}


def _inputs(proof, target):
    path, current, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    if (current["settings"] != recent.SETTINGS or receipt["training_original_queues_reproduced"] != 62
            or receipt["observed_original_queues_reproduced"] != 77 or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified two-route study for the new training deals")
    promotion_proof, _ = read_file_reference(path, current["inputs"]["verified_promotion"]["verification"])
    data = recent._inputs(promotion_proof, target)
    counts = {name: len(cases) for name, cases in data[2].items()}
    if counts != {OLD: 199, NEW: 62} or current["reserved_validation_deals"] != data[6]:
        raise ValueError("the combined analysis changed the 199 historical or 62 additional pauses")
    return current, data, reference


def _model_inputs(groups, cases, inherited, new_20, runtimes, model, torch):
    partners, terminal_scores, rows_by_seed = {}, {}, {}
    for name, entries in cases.items():
        encoded = promotion.training._fit_inputs(groups[name], model, "40", torch, cap=recent.collection.CAP)
        weight, bias = runtimes[name][2]
        for case in entries:
            seed = case["seed"]
            rows = groups[name][seed]
            pauses = promotion._bind(inherited[seed] if name == OLD else new_20[seed], rows)
            partners[seed] = promotion._partners(pauses, case["methods"][staged.BASELINE])
            rows_by_seed[seed] = rows
            with torch.inference_mode():
                early = torch.nn.functional.linear(encoded[seed]["features"]["40"], weight, bias).flatten().tolist()
            terminal_scores[seed] = {row["index"]: (score, row["snapshots"]["120"]["frozen_value"])
                                     for row, score in zip(rows, early, strict=True)}
    encoded = promotion.training._fit_inputs(partners, model, promotion.STAGE, torch, cap=recent.collection.CAP)
    return encoded, terminal_scores, rows_by_seed


def _projection(case, features, terminal_scores, rows, head, torch):
    partner_rows = features["rows"]
    positions = [row["probe_order"] for row in partner_rows]
    current = [row["snapshots"][promotion.STAGE]["learned_value"] for row in partner_rows]
    with torch.inference_mode():
        fitted = head(features["features"][promotion.STAGE]).flatten().tolist()
    joint = score_joint_opening_finalists(positions, current, fitted)
    archived = case["methods"][staged.BASELINE]["probes"]
    lead = archived["second_attempts"][0]["opening_index"]
    positions_by_index = {row["index"]: row["probe_order"] for row in rows}
    outcomes = {row["index"]: row["outcomes"][str(recent.collection.CAP)] for row in rows}
    results = {}
    for method, scores in zip(promotion.METHODS, (current, fitted, joint), strict=True):
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], positions[index]))
        panel = [lead, *(partner_rows[index]["index"] for index in order[:2])]
        order_positions = [positions_by_index[index] for index in panel]
        earlier, later = zip(*(terminal_scores[index] for index in panel), strict=True)
        values = score_joint_opening_finalists(order_positions, earlier, later)
        selected = panel[max(range(len(values)), key=values.__getitem__)]
        results[method] = {"finalists": panel, "selected": selected, "outcome": outcomes[selected]}
    return results


def _decision(row, rule):
    window = rule["high_window"] if rule["peak_split"] is not None and (row["peak_cards"] or 0) >= rule["peak_split"] else rule["low_window"]
    if row["peak_cards"] and row["peak_age"] < window:
        return CONTINUE, row["root"]["solved"]
    return MODEL, (row["model"][rule["partners"]]["outcome"] or {}).get("solved", False)


def _window(rows, method):
    changes = defaultdict(list)
    lost, added, switches = 0, 0, 0
    for row in rows:
        baseline_route, baseline_win = _decision(row, BASELINE)
        model_win = (row["model"][method]["outcome"] or {}).get("solved", False)
        root_win = row["root"]["solved"]
        lost += baseline_win and not model_win
        added += model_win and not baseline_win
        switches += baseline_route != MODEL
        if row["peak_cards"]:
            threshold = max(1, row["peak_age"] + 1)
            changes[threshold].append((int(baseline_win and not root_win) - int(baseline_win and not model_win),
                                       int(root_win and not baseline_win) - int(model_win and not baseline_win),
                                       int(baseline_route != CONTINUE) - int(baseline_route != MODEL)))
    best = None
    for window in sorted({1, WINDOW, FIRST + 1, *changes}):
        for wins_lost, wins_added, routes_changed in changes.get(window, ()):
            lost += wins_lost
            added += wins_added
            switches += routes_changed
        if lost:
            continue
        key = (-added, switches, abs(window - WINDOW), window)
        if best is None or key < best[0]:
            best = key, window
    return best


def _fit_routes(rows, *, methods=promotion.METHODS):
    fits, keys = {family: dict(BASELINE) for family in (AGE, PEAK)}, {family: None for family in (AGE, PEAK)}
    pivots = sorted({row["peak_cards"] for row in rows if row["peak_cards"]})[1:]

    def consider(low, high, pivot, method, rank):
        if low is None or high is None:
            return
        rule = {"low_window": low[1], "high_window": high[1], "peak_split": pivot, "partners": method}
        wins, changes = (low[0][index] + (high[0][index] if pivot is not None else 0) for index in (0, 1))
        if wins >= 0:
            return
        key = (wins, changes, int(pivot is not None), abs(low[1] - WINDOW) + abs(high[1] - WINDOW), rank, pivot or 0)
        for family in ((AGE, PEAK) if pivot is None else (PEAK,)):
            if keys[family] is None or key < keys[family]:
                fits[family], keys[family] = rule, key

    for rank, method in enumerate(methods):
        best = _window(rows, method)
        consider(best, best, None, method, rank)
        for pivot in pivots:
            low = [row for row in rows if (row["peak_cards"] or 0) < pivot]
            high = [row for row in rows if (row["peak_cards"] or 0) >= pivot]
            consider(_window(low, method), _window(high, method), pivot, method, rank)
    return fits


def _summary(rows, decisions):
    normal = {row["seed"]: _decision(row, BASELINE) for row in rows}
    if decisions.keys() != normal.keys():
        raise ValueError("the route prediction inventory differs from its paired controls")
    return {"baseline_wins": sorted(seed for seed, (_, won) in normal.items() if won),
            "wins": sorted(seed for seed, (_, won) in decisions.items() if won),
            "added": sorted(seed for seed, (_, won) in decisions.items() if won and not normal[seed][1]),
            "lost": sorted(seed for seed, (_, won) in decisions.items() if not won and normal[seed][1]),
            "route_changes": sorted(seed for seed, (route, _) in decisions.items() if route != normal[seed][0])}


def _trials_for(head, entries, features, scores, labels, torch):
    return {case["seed"]: _projection(case, features[case["seed"]], scores[case["seed"]], labels[case["seed"]], head, torch)
            for case in entries}


def _same_models(predicted, reference):
    for method, trial in predicted.items():
        original = reference[method]
        result = trial["outcome"]
        previous = original["outcome"]
        outcome = None if result is None else {key: value for key, value in result.items() if key != "trace"}
        original_result = None if previous is None else {key: value for key, value in previous.items() if key != "trace"}
        if (trial["finalists"] != original["finalists"] or trial["selected"] != original["selected"]
                or original_result != outcome):
            raise ValueError("the projected promotion or terminal choice differs from the verified live trial")


def _rebase_trace(outcome, source, target):
    if "trace" not in outcome:
        return outcome
    path, raw = read_file_reference(source, outcome["trace"])
    return {**outcome, "trace": _reference(path, raw, target)}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    previous, data, prior_ref = _inputs(proof, target)
    (folds, known, cases, inherited, _, runtimes, reserved, model, torch, frozen, new_20, verified, _, _) = data
    output.mkdir(parents=True, exist_ok=audit)
    archive, sources, archive_refs = _archived_roots({case["seed"] for case in cases[OLD]}, target)
    roots = {case["seed"]: _historical_root(case, archive.get(case["seed"]), output, audit=audit) for case in cases[OLD]}
    source, _ = read_file_reference(target, prior_ref["report"])
    labels_source, _ = read_file_reference(source, previous["inputs"]["new_deal_labels"])
    for row in previous["training"]["cases"]:
        roots[row["seed"]] = {**{key: value for key, value in row.items() if key != "model"},
                              "root": _rebase_trace(row["root"], source, target)}
    if roots.keys() != {case["seed"] for group in cases.values() for case in group} or roots.keys() & set(reserved):
        raise ValueError("the fixed historical, additional and reserved sets do not line up")
    print(f"bound {len(archive)} archived and {len(cases[OLD]) - len(archive)} newly measured historical root outcomes", file=sys.stderr, flush=True)
    forced_route_tags = []
    for case in cases[OLD]:
        row = roots[case["seed"]]
        expected = CONTINUE if row["peak_cards"] and row["peak_age"] < WINDOW else MODEL
        if case["route"] != expected:
            if case["route"] != MODEL or case["continued_root_solved"] is not None:
                raise ValueError(f"the historical default route changed on {case['seed']}")
            forced_route_tags.append(case["seed"])
        if case["route"] == CONTINUE and case["continued_root_solved"] is not None and case["continued_root_solved"] != row["root"]["solved"]:
            raise ValueError(f"the reconstructed root route differs from the archived decision for {case['seed']}")
    features, scores, labels = _model_inputs(known, cases, inherited, new_20, runtimes, model, torch)
    all_cases = [case for entries in cases.values() for case in entries]
    by_name = {case["seed"]: name for name, entries in cases.items() for case in entries}

    def fit(seeds):
        return promotion.training._fit(model.state_value, features, seeds, promotion.STAGE, promotion.training.METHOD, torch)

    def project(cases, head):
        trials = _trials_for(head, cases, features, scores, labels, torch)
        return {seed: {**roots[seed], "model": methods} for seed, methods in trials.items()}

    decisions, matched, fold_results = {AGE: {}, PEAK: {}}, {}, []
    for fold in folds:
        train = fold["historical_training"] + fold["new_training"]
        held = set(fold["historical_validation"] + fold["new_validation"])
        if (set(train) & (held | set(reserved)) or (set(train) | held) != roots.keys() or held & matched.keys()):
            raise ValueError("models and windows must use the identical isolated deal split")
        head = fit(train)
        subset = [case for case in all_cases if case["seed"] in held]
        fitting = project([case for case in all_cases if case["seed"] in train], head)
        policies = _fit_routes(list(fitting.values()))
        test = project(subset, head)
        weights = promotion.training._coefficients(head)
        for case in subset:
            seed = case["seed"]
            data = test[seed]
            name = by_name[seed]
            _same_models(data["model"], verified[name][seed]["methods"])
            if audit:
                runtime = runtimes[name]
                choices = promotion._choices(seed, runtime)
                terminal = {row["index"]: row["outcomes"][str(recent.collection.CAP)] for row in labels[seed]}
                live = {method: promotion._trial(choices, runtime, method, weights, terminal) for method in promotion.METHODS}
                _same_models(data["model"], live)
            if name == NEW:
                data["model"] = {method: {**trial, "outcome": _rebase_trace(trial["outcome"], labels_source, target)}
                                 for method, trial in data["model"].items()}
            matched[seed] = data
            for family, rule in policies.items():
                decisions[family][seed] = _decision(data, rule)
        fold_results.append({"fold": fold["fold"], "rules": policies})
        print(f"matched the held-out route and promotion scores for fold {fold['fold']}/4", file=sys.stderr, flush=True)
    summaries = {family: {name: _summary([matched[case["seed"]] for case in group],
                                         {case["seed"]: decisions[family][case["seed"]] for case in group})
                          for name, group in cases.items()} for family in (AGE, PEAK)}
    eligible = [family for family, groups in summaries.items()
                if not any(row["lost"] for row in groups.values()) and any(row["added"] for row in groups.values())]
    chosen = min(eligible, default=None, key=lambda family: -sum(len(row["added"]) for row in summaries[family].values()))
    all_fitted = project(all_cases, fit(list(roots)))
    full = _fit_routes(list(all_fitted.values()))
    selected = full[chosen] if chosen else BASELINE
    lock = output / "selection.json"
    write_json(lock, {"selected": selected, "selected_family": chosen, "eligible": eligible, "full_training_rules": full,
                      "folds": fold_results, "out_of_fold_summary": summaries})
    print(f"locked {chosen or 'current routing'} before scoring the observed groups", file=sys.stderr, flush=True)
    observed = {}
    for name, section in previous["observed"].items():
        rows = section["cases"]
        observed[name] = {label: _summary(rows, {row["seed"]: _decision(row, rule) for row in rows})
                          for label, rule in {**full, "selected": selected}.items()}
        if any(recent._decision(row, recent.BASELINE)[0] != row["recorded_route"] for row in rows):
            raise ValueError("the observation control does not match the recorded route")
    if any(not torch.equal(parameter, frozen[name]) for name, parameter in model.state_dict().items()):
        raise ValueError("routing experiments changed the frozen state model")
    outcomes = [block["selected"] for block in observed.values()]
    return {"settings": SETTINGS, "inputs": {"new_routes": prior_ref, "historical_root_archives": archive_refs,
                                             "selection": _reference(lock, lock.read_bytes(), target)},
            "root_reuse": {"by_archive": sources, "reused": len(archive), "newly_measured": len(cases[OLD]) - len(archive)},
            "historical_forced_model_routes_reclassified": forced_route_tags,
            "held_out": {"cases": {name: [matched[case["seed"]] for case in group] for name, group in cases.items()},
                         "decisions": decisions, "summary": summaries, "folds": fold_results},
            "observed": observed, "selected": selected, "selected_family": chosen, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": chosen is not None and any(row["added"] for row in outcomes) and not any(row["lost"] for row in outcomes)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or duplicate.read_bytes() != raw:
        raise ValueError("expected two separately generated matching peak-conditioned reports")
    report = json.loads(raw)
    source, _ = read_file_reference(comparison, report["inputs"]["new_routes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        directory = Path(location)
        rebuilt = _run(source, directory, audit=True)
        write_json(directory / comparison.name, rebuilt)
        traces = {path.relative_to(directory) for path in (directory / "traces").rglob("*.json")}
        for parent in (comparison.parent, duplicate.parent):
            if {path.relative_to(parent) for path in (parent / "traces").rglob("*.json")} != traces:
                raise ValueError("the new root trace inventory changed")
        for name in {Path(comparison.name), Path("selection.json"), *traces}:
            primary = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (directory / name).read_bytes():
                raise ValueError(f"the independent historical root or held-out model comparison differs at {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "history_and_observation_are_disjoint": True, "lock_reproduced_before_observation": True,
            "historical_root_replays": len(report["held_out"]["cases"][OLD]),
            "live_held_out_model_branches_reproduced": sum(len(group) for group in report["held_out"]["cases"].values()) * len(promotion.METHODS),
            "matched_deal_folds": len(report["held_out"]["folds"]), "exact_new_winning_traces": len(traces),
            "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verification", type=Path)
    group.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, ref) for ref in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"peak-conditioned route comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
