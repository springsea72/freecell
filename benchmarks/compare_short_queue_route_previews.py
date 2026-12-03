"""Compare route preferences learned before and after a capped original-queue preview."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_augmented_queue_routes as augmented
from benchmarks import measure_augmented_route_limits as limits
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from opening_probe_search import PROBE_DEPTH
from solver import FoundationStats, solve_with_continuation


prior, peak = augmented.prior, augmented.peak
PREVIEWS = (20, 40)
FEATURES = {f"{kind}_{cap}": cap for cap in PREVIEWS for kind in ("queue", "change")}
METHODS = (*prior.CANDIDATES, *FEATURES)
SETTINGS = {"source": augmented.SETTINGS, "preview_nodes": PREVIEWS, "readouts": METHODS,
            "change_features": "original_queue_features_plus_preview_minus_original",
            "model_budget": "subtract_preview_cap_from_fallback_only_if_model_used",
            "early_finish": "keep_terminal_original_result_if_solved", "selection": "preserve_all_incumbent_wins_then_maximize_added_wins",
            "observation": "lock_before_capture_and_require_all_incumbent_wins_plus_one"}
DATASET, LOCK = "preview_trials.jsonl", "readouts.json"


def _inputs(proof, target):
    source, measured, evidence = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    fit_path, baseline, fit_reference = _linked_archive(source, measured["inputs"]["verified_fit"], target,
                                                       summary_key="lock_reproduced_before_observation")
    label_proof, _ = read_file_reference(fit_path, baseline["inputs"]["additional_labels"]["verification"])
    groups, observed, folds, model, torch, snapshots, seen, reserved, _, _ = augmented._inputs(label_proof, target)
    cases, runtimes, _, expected_reservation, _ = limits._inputs(
        read_file_reference(source, measured["inputs"]["verified_fit"]["verification"])[0], target)
    if (measured["settings"] != limits.SETTINGS or len(cases) != 53
            or receipt["fresh_boundary_searches"] != 212 or receipt["staged_model_boundary_searches"] != 8
            or measured["summary"]["all_wins"]["root_ceiling"] < max(PREVIEWS) or reserved != expected_reservation
            or (groups.keys() | observed.keys()) - runtimes.keys()):
        raise ValueError("expected the verified short-preview budget bounds for the four model wins")
    return (groups, observed, augmented._extended_folds(folds, groups[augmented.ADDED]), model, torch, snapshots, seen, reserved,
            baseline, runtimes, {"verified_budget_limits": evidence, "verified_zero_preview": fit_reference})


def _fresh(board, cap, *, audit):
    stats, pending = FoundationStats(), []
    result, queue = solve_with_continuation(board, cap, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                           on_pause=pending.append, pause_frontier_limit=None if audit else prior.COUNT)
    return result, queue, stats, pending


def _model(seed, archived, choices, runtime, preview, *, audit):
    budget = FALLBACK_NODES - preview
    search = limits._model_trial(runtime, choices, budget)
    selected = None if search.chosen is None else choices[search.chosen].index
    finalists = [choices[probe.position].index for probe in search.second]
    if (selected != archived["selected"] or finalists != archived["finalists"] or search.expanded > search.spent or search.spent > budget
            or (search.phase == "continuation" and (search.limit, search.spent) != (limits.CAP - preview, budget))):
        raise ValueError(f"the budgeted model route changed its shortlist, phase allocation or final queue on {seed}")
    result = search.result
    if result is not None and result.solved:
        _check_result(result, archived["outcome"])
    if audit and result is not None:
        independent, _ = solve_with_continuation(choices[search.chosen].board, search.limit, PROBE_DEPTH, collapse_symmetries=True)
        if independent != result:
            raise ValueError(f"the selected model queue changed at its independent retained limit on {seed}/{preview}")
    return {"budget": budget, "spent": search.spent, "expanded": search.expanded, "phase": search.phase, "selected": selected,
            "finalists": finalists, "limit": search.limit, "outcome": None if result is None else _result_fields(result)}


def _capture(row, original, runtime, *, audit):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    root, queue, stats, pending = _fresh(board, peak.FIRST, audit=audit)
    if queue is None or len(pending) != 1 or prior._pause_record(seed, root, stats, pending[0]) != original:
        raise ValueError(f"the original pause differs from the verified queue on {seed}")
    choices = peak.promotion._choices(seed, runtime)
    trials = {}
    for preview in PREVIEWS:
        cap = peak.FIRST + preview
        pending.clear()
        if root.reason == "max_nodes_exceeded":
            root = queue.resume(cap)
        sample = prior._pause_record(seed, root, stats, pending[0]) if pending else None
        if audit:
            fresh, _, fresh_stats, fresh_pending = _fresh(board, cap, audit=True)
            fresh_sample = prior._pause_record(seed, fresh, fresh_stats, fresh_pending[0]) if fresh_pending else None
            if fresh != root or fresh_sample != sample:
                raise ValueError(f"the resumed and fresh root previews differ on {seed}/{preview}")
        affordable = None if root.solved else _model(seed, row["model"][peak.CURRENT], choices, runtime, preview, audit=audit)
        trials[str(preview)] = {"root": _result_fields(root), "snapshot": sample, "model": affordable}
    if root.reason == "max_nodes_exceeded":
        root = queue.resume(peak.TOTAL, on_pause=None)
    _check_result(root, row["root"])
    return {"seed": seed, "previews": trials}


def _collect(groups, snapshots, runtimes, *, audit):
    captures = {}
    for name, group in groups.items():
        captures.update({row["seed"]: _capture(row, snapshots[row["seed"]], runtimes[name], audit=audit) for row in group})
        print(f"replayed both previews on {len(group)} pauses in {name}", file=sys.stderr, flush=True)
    return captures


def _encode(snapshots, records, model, torch):
    vectors = prior._encode_snapshots(snapshots.values(), model, torch)
    original = vectors[prior.QUEUE]
    for preview in PREVIEWS:
        later = (row["previews"][str(preview)]["snapshot"] for row in records.values())
        encoded = prior._encode_snapshots((snap for snap in later if snap is not None), model, torch)[prior.QUEUE]
        vectors[f"queue_{preview}"] = {seed: encoded.get(seed, base) for seed, base in original.items()}
        vectors[f"change_{preview}"] = {seed: [*base, *(after - before for after, before in zip(encoded.get(seed, base), base, strict=True))]
                                       for seed, base in original.items()}
    return vectors


def _affordable(trial):
    return ((trial["model"] or {}).get("outcome") or {}).get("solved", False)


def _decision(row, score, margin, trial):
    route, solved = peak._decision(row, peak.BASELINE)
    if margin is None:
        return route, solved
    if trial["root"]["solved"]:
        return peak.CONTINUE, True
    if abs(score) >= margin and score != 0:
        route = peak.CONTINUE if score > 0 else peak.MODEL
    return route, row["root"]["solved"] if route == peak.CONTINUE else _affordable(trial)


def _fit_rows(rows, trials):
    return [{**row, "model": {peak.CURRENT: {"outcome": {"solved": _affordable(trials[row["seed"]])}}}}
            for row in rows if not trials[row["seed"]]["root"]["solved"]]


def _fit(rows, features, trials, torch):
    fitted = prior._fit_rules(rows, features, torch)
    for name, preview in FEATURES.items():
        affordable = trials[preview]
        head = prior._fit(_fit_rows(rows, affordable), features[name], torch)
        scores = prior._scores(head, rows, features[name], torch)
        margin = prior._choose_margin(rows, scores, decide=lambda row, score, gate: _decision(row, score, gate, affordable[row["seed"]]))
        fitted[name] = head, margin
    return fitted


def _predict(rows, fitted, features, trials, torch):
    baseline = {name: fitted[name] for name in prior.CANDIDATES}
    result = augmented._predict(rows, baseline, features, torch)
    for name, preview in FEATURES.items():
        head, margin = fitted[name]
        scores = prior._scores(head, rows, features[name], torch)
        for row in rows:
            seed = row["seed"]
            free = trials[preview][seed]
            route, solved = _decision(row, scores[seed], margin, free)
            result[seed]["scores"][name] = scores[seed]
            result[seed]["decisions"][name] = {"route": route, "solved": solved, "charged_preview": preview if margin is not None else 0}
    return result


def _check_baseline(predictions, archived):
    comparison = {str(seed): {**row, "scores": {name: row["scores"][name] for name in prior.CANDIDATES},
                             "decisions": {name: row["decisions"][name] for name in (prior.INCUMBENT, *prior.CANDIDATES)}}
                  for seed, row in predictions.items()}
    if comparison != archived:
        raise ValueError("zero preview did not reproduce the verified matched scores and routes")


def _summaries(rows, predictions):
    result = augmented._summary(rows, predictions)
    for name in FEATURES:
        choices = {seed: (entry["decisions"][name]["route"], entry["decisions"][name]["solved"]) for seed, entry in predictions.items()}
        result[name] = peak._summary(rows, choices)
        result[name]["charged_previews"] = sum(bool(entry["decisions"][name]["charged_preview"]) for entry in predictions.values())
    return result


def _by_preview(records):
    return {preview: {seed: row["previews"][str(preview)] for seed, row in records.items()} for preview in PREVIEWS}


def _fold_predictions(groups, folds, features, trials, torch):
    old = [row for name in augmented.OLD_GROUPS for row in groups[name]]
    recent = groups[augmented.ADDED]
    rows = old + recent
    seeds = {row["seed"] for row in rows}
    predictions, gates = {}, []
    for fold in folds:
        valid = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        training = set(fold["historical_training"] + fold["new_training"] + fold["additional_training"])
        if training & valid or training | valid != seeds or valid & predictions.keys():
            raise ValueError("a deal crossed the verified folds")
        fitted = _fit([row for row in rows if row["seed"] in training], features, trials, torch)
        for cohort in (old, recent):
            predictions.update(_predict([row for row in cohort if row["seed"] in valid], fitted, features, trials, torch))
        gates.append({"fold": fold["fold"], "margins": {name: rule[1] for name, rule in fitted.items()}})
    if predictions.keys() != seeds:
        raise ValueError("folds did not cover every training pause")
    return rows, predictions, gates


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, observed, folds, model, torch, original, seen, reserved, baseline, runtimes, refs = _inputs(proof, target)
    frozen = {name: value.detach().clone() for name, value in model.state_dict().items()}
    captures = _collect(groups, original, runtimes, audit=audit)
    features, trials = _encode(original, captures, model, torch), _by_preview(captures)
    rows, predictions, gates = _fold_predictions(groups, folds, features, trials, torch)
    _check_baseline(predictions, baseline["out_of_fold"]["cases"][augmented.AFTER])
    summary = {name: _summaries(cohort, {row["seed"]: predictions[row["seed"]] for row in cohort}) for name, cohort in groups.items()}
    eligible = [name for name in METHODS if not any(group[name]["lost"] for group in summary.values())
                and any(group[name]["added"] for group in summary.values())]
    selected = min(eligible, default=prior.INCUMBENT,
                   key=lambda name: (-sum(len(group[name]["added"]) for group in summary.values()), FEATURES.get(name, 0)))
    full = _fit(rows, features, trials, torch)
    output.mkdir(parents=True, exist_ok=False)
    lock = output / LOCK
    write_json(lock, {"selected": selected, "eligible": eligible, "readouts": {name: prior._export(value) for name, value in full.items()}})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected} before replaying observation previews", file=sys.stderr, flush=True)
    held = _collect(observed, seen, runtimes, audit=audit)
    held_features, held_trials = _encode(seen, held, model, torch), _by_preview(held)
    results = {}
    for name, cohort in observed.items():
        records = _predict(cohort, full, held_features, held_trials, torch)
        _check_baseline(records, baseline["observed"][name][augmented.AFTER]["cases"])
        results[name] = {"cases": records, "summary": _summaries(cohort, records)}
    if any(not torch.equal(value, frozen[name]) for name, value in model.state_dict().items()):
        raise ValueError("the frozen state encoder changed while fitting preview readouts")
    dataset = output / DATASET
    write_jsonl(dataset, (record for seed, record in sorted((captures | held).items())))
    refs["live_trials"] = _reference(dataset, dataset.read_bytes(), target)
    observed_gate = [group["summary"][selected] for group in results.values()]
    return {"settings": SETTINGS, "inputs": refs, "folds": gates, "selected": selected, "reserved_validation_deals": reserved,
            "out_of_fold": {"cases": predictions, "summary": summary}, "observed": results,
            "trial_counts": {"training_pauses": len(captures), "observation_pauses": len(held),
                             "model_trials": sum(trial["model"] is not None for row in (captures | held).values() for trial in row["previews"].values())},
            "qualifies_for_fresh_validation": selected != prior.INCUMBENT and any(group["added"] for group in observed_gate)
            and not any(group["lost"] for group in observed_gate)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical preview comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_budget_limits"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        output = Path(location) / "refit"
        rebuilt = _run(proof, output, audit=True)
        reproduction = output / comparison.name
        for name, ref in rebuilt["inputs"].items():
            if name in ("selection", "live_trials"):
                continue
            rebuilt["inputs"][name] = {key: _reference(*read_file_reference(reproduction, item), comparison) for key, item in ref.items()}
        write_json(reproduction, rebuilt)
        for file in (comparison.name, LOCK, DATASET):
            path = comparison.parent / file
            copy = duplicate if file == comparison.name else duplicate.with_name(file)
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / file).read_bytes():
                raise ValueError(f"independent fresh previews or matched fitting changed {file}")
    counts = report["trial_counts"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "lock_reproduced_before_observation": True, "matched_folds_reproduced": len(report["folds"]),
            "root_preview_caps_replayed": len(PREVIEWS) * (counts["training_pauses"] + counts["observation_pauses"]),
            "reduced_model_trials_replayed": counts["model_trials"], "reserved_deals_used": False}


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
        print(f"short queue preview comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
