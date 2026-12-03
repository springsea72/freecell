"""Compare original-queue readouts with both routes' pre-search board evidence."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import process_time_ns

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_short_queue_route_previews as short
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_narrow_window_opening_representatives import _rightmost_choices
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import INITIAL_DEPTH, pending_head
from opening_fusion import score_pending_openings, state_dict_from_key, successor_values
from opening_probe_search import OPENING_CANDIDATE_LIMIT
from policy_features import state_to_features
from solver import solve


augmented, prior, peak = short.augmented, short.prior, short.peak
PAIRED_VALUES, PAIRED_ENCODING = "paired_values", "paired_encoding"
METHODS = (*prior.CANDIDATES, PAIRED_VALUES, PAIRED_ENCODING)
SETTINGS = {"source": augmented.SETTINGS, "readouts": list(METHODS), "opening_representative": "rightmost_free_cell",
            "opening_limit": OPENING_CANDIDATE_LIMIT, "queue_limit": prior.COUNT,
            "scalar_features": ["opening_max_minus_queue_max", "opening_mean_minus_queue_mean"],
            "encoding_features": "opening_mean_encoding_minus_queue_mean_encoding",
            "extra_search_nodes": 0, "candidate_gate": "retain_incumbent_wins_in_each_cohort_and_add_one",
            "observation_usage": "after_training_lock_only"}
DATASET, LOCK = "paired_states.jsonl", "readouts.json"


def _inputs(proof, target):
    source, study, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    limits_proof, _ = read_file_reference(source, study["inputs"]["verified_budget_limits"]["verification"])
    data = short._inputs(limits_proof, target)
    if (study["settings"] != json.loads(json.dumps(short.SETTINGS)) or receipt["root_preview_caps_replayed"] != 854
            or receipt["reduced_model_trials_replayed"] != 851 or receipt["reserved_deals_used"] is not False
            or study["reserved_validation_deals"] != data[7]):
        raise ValueError("expected the verified equal-budget preview control and unchanged reservation")
    return data, {"verified_short_previews": reference, "verified_zero_preview": data[-1]["verified_zero_preview"]}


def _paired(board, snapshot, runtime):
    choices = _rightmost_choices(board, *runtime[0]._opening_models())
    value, torch, _ = runtime[1]
    opening = [state_dict_from_key(choice.board.state_key()) for choice in choices]
    queue = [node["state"] for node in snapshot["positions"]]
    batch = torch.tensor([state_to_features(state) for state in [*opening, *queue]], dtype=torch.float32, device=value.device)
    with torch.inference_mode():
        encoded = value.model.state_encoder(batch)
        values = value.model.state_value(encoded).flatten().cpu().tolist()
        cutoff = len(choices)
        difference = (encoded[:cutoff].mean(dim=0) - encoded[cutoff:].mean(dim=0)).cpu().tolist()
    return choices, values[:cutoff], values[cutoff:], difference


def _capture(row, snapshot, runtime, *, audit):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    if audit:
        actual, queue, stats, pauses = short._fresh(board, peak.FIRST, audit=True)
        if queue is None or len(pauses) != 1 or prior._pause_record(seed, actual, stats, pauses[0]) != snapshot:
            raise ValueError(f"the reused original queue does not match a fresh pause on {seed}")
    choices, opening, queue, difference = _paired(board, snapshot, runtime)
    classes = {symmetric_state_key(choice.board.state_key()) for choice in choices}
    if (len(classes) != OPENING_CANDIDATE_LIMIT or len(choices) != len(classes) or len(queue) != prior.COUNT
            or not all(map(isfinite, [*opening, *queue, *difference]))):
        raise ValueError(f"the compared board positions are incomplete on {seed}")
    if audit:
        value, torch, _ = runtime[1]
        legal = board.generate_legal_moves()
        for choice in choices:
            fresh = board.clone()
            if choice.move != legal[choice.index - 1] or not fresh.apply_move(choice.move) or fresh.state_key() != choice.board.state_key():
                raise ValueError(f"the current shortlist contains a different physical representative on {seed}")
        opening_scores = successor_values([choice.board for choice in choices], value, torch)
        pending = pending_head(pauses[0])[:prior.COUNT] or (pauses[0].active,)
        queue_scores = score_pending_openings(pending, value, torch)
        # The joint feature pass and separate inference batches round float32 sums differently.
        if not torch.allclose(torch.tensor([*opening, *queue]), torch.tensor([*opening_scores, *queue_scores]), atol=1e-6):
            raise ValueError(f"paired scores differ from separate frozen checkpoint calls on {seed}")
    return {"seed": seed, "legal_successor_count": len(board.generate_legal_moves()),
            "opening": [{"index": choice.index, "class": choice.symmetry_class, "score": score}
                        for choice, score in zip(choices, opening, strict=True)],
            "queue_values": queue, "encoding_difference": difference}


def _features(groups, snapshots, runtimes, model, torch, *, audit):
    captured = {}
    for name, cohort in groups.items():
        captured.update({row["seed"]: _capture(row, snapshots[row["seed"]], runtimes[name], audit=audit) for row in cohort})
        print(f"captured opening and queue evidence for {len(cohort)} pauses in {name}", file=sys.stderr, flush=True)
    return _encode_captured(snapshots, captured, model, torch), captured


def _encode_captured(snapshots, captured, model, torch):
    features = prior._encode_snapshots(snapshots.values(), model, torch)
    scalar = {}
    for seed, row in captured.items():
        opening = [item["score"] for item in row["opening"]]
        queue = row["queue_values"]
        scalar[seed] = [max(opening) - max(queue), sum(opening) / len(opening) - sum(queue) / len(queue)]
    features[PAIRED_VALUES] = {seed: [*vector, *scalar[seed]] for seed, vector in features[prior.QUEUE].items()}
    features[PAIRED_ENCODING] = {seed: [*vector, *captured[seed]["encoding_difference"]] for seed, vector in features[PAIRED_VALUES].items()}
    return features


def _folds(groups, folds, features, torch):
    old = [row for name in augmented.OLD_GROUPS for row in groups[name]]
    added = groups[augmented.ADDED]
    rows = old + added
    inventory = {row["seed"] for row in rows}
    held_out, details = {}, []
    for fold in folds:
        training = set(fold["historical_training"] + fold["new_training"] + fold["additional_training"])
        valid = set(fold["historical_validation"] + fold["new_validation"] + fold["additional_validation"])
        if training & valid or training | valid != inventory or valid & held_out.keys():
            raise ValueError("a deal crossed the matched folds")
        fit = prior._fit_rules([row for row in rows if row["seed"] in training], features, torch, methods=METHODS)
        for cohort in (old, added):
            held_out.update(augmented._predict([row for row in cohort if row["seed"] in valid], fit, features, torch))
        details.append({"fold": fold["fold"], "training_pauses": len(training), "validation_pauses": len(valid),
                        "margins": {name: rule[1] for name, rule in fit.items()}})
    if held_out.keys() != inventory:
        raise ValueError("the matched folds did not score every training pause")
    return rows, held_out, details


def _audit_switches(groups, predictions, runtimes):
    counts, unique = Counter(), 0
    for name, cohort in groups.items():
        for row in cohort:
            seed = row["seed"]
            decisions = predictions[seed]["decisions"]
            changed = [(method, result) for method, result in decisions.items() if result["route"] != decisions[prior.INCUMBENT]["route"]]
            if not changed:
                continue
            route = changed[0][1]["route"]
            if route == peak.CONTINUE:
                actual = solve(FreeCellGame(seed=seed), peak.TOTAL, INITIAL_DEPTH, collapse_symmetries=True)
                _check_result(actual, row["root"])
                won = actual.solved
            else:
                runtime = runtimes[name]
                choices = peak.promotion._choices(seed, runtime)
                control = row["model"][peak.CURRENT]
                live = short._model(seed, control, choices, runtime, 0, audit=True)
                outcome = control["outcome"]
                expected = None if outcome is None else {key: val for key, val in outcome.items() if key != "trace"}
                if live["outcome"] != expected:
                    raise ValueError(f"the switch changed the archived model search on {seed}")
                won = (live["outcome"] or {}).get("solved", False)
            for method, result in changed:
                if result != {"route": route, "solved": won}:
                    raise ValueError(f"the changed route did not replay on {seed}/{method}")
                counts[method] += 1
            unique += 1
    return {"unique_searches": unique, "decisions": dict(counts)}


def _workload(data):
    return {"paused_deals": len(data), "legal_successors_scored_per_head": sum(row["legal_successor_count"] for row in data.values()),
            "opening_positions_rescored": sum(len(row["opening"]) for row in data.values()),
            "queue_positions_rescored": sum(len(row["queue_values"]) for row in data.values()), "additional_search_nodes": 0}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, refs = _inputs(proof, target)
    groups, observed, folds, model, torch, snapshots, seen, reserved, baseline, runtimes, _ = data
    frozen = {name: parameter.detach().clone() for name, parameter in model.state_dict().items()}
    features, captured = _features(groups, snapshots, runtimes, model, torch, audit=audit)
    rows, predictions, fold_log = _folds(groups, folds, features, torch)
    short._check_baseline(predictions, baseline["out_of_fold"]["cases"][augmented.AFTER])
    summaries = {name: augmented._summary(cohort, {row["seed"]: predictions[row["seed"]] for row in cohort}, methods=METHODS)
                 for name, cohort in groups.items()}
    eligible = [name for name in METHODS if not any(group[name]["lost"] for group in summaries.values())
                and any(group[name]["added"] for group in summaries.values())]
    selected = min(eligible, default=prior.INCUMBENT, key=lambda name: -sum(len(group[name]["added"]) for group in summaries.values()))
    fitted = prior._fit_rules(rows, features, torch, methods=METHODS)
    output.mkdir(parents=True, exist_ok=False)
    lock = output / LOCK
    write_json(lock, {"selected": selected, "eligible": eligible, "readouts": {name: prior._export(rule) for name, rule in fitted.items()}})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected} before capturing observation evidence", file=sys.stderr, flush=True)
    observed_features, observed_capture = _features(observed, seen, runtimes, model, torch, audit=audit)
    observed_predictions, observations = {}, {}
    for name, cohort in observed.items():
        records = augmented._predict(cohort, fitted, observed_features, torch)
        short._check_baseline(records, baseline["observed"][name][augmented.AFTER]["cases"])
        observed_predictions.update(records)
        observations[name] = {"cases": records, "summary": augmented._summary(cohort, records, methods=METHODS)}
    if any(not torch.equal(parameter, frozen[name]) for name, parameter in model.state_dict().items()):
        raise ValueError("the frozen encoder changed during the route comparison")
    measured = captured | observed_capture
    archive = output / DATASET
    write_jsonl(archive, (measured[seed] for seed in sorted(measured)))
    refs["paired_states"] = _reference(archive, archive.read_bytes(), target)
    results = [group["summary"][selected] for group in observations.values()]
    switched = None
    if audit:
        switched = {"training": _audit_switches(groups, predictions, runtimes),
                    "observed": _audit_switches(observed, observed_predictions, runtimes)}
    return {"settings": SETTINGS, "inputs": refs, "folds": fold_log, "selected": selected,
            "out_of_fold": {"cases": predictions, "summary": summaries}, "observed": observations,
            "workload": {"training": _workload(captured), "observed": _workload(observed_capture)},
            "reserved_validation_deals": reserved, "qualifies_for_fresh_validation": selected != prior.INCUMBENT
            and any(result["added"] for result in results) and not any(result["lost"] for result in results)}, switched


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical paired route comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_short_previews"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        output = Path(location) / "refit"
        rebuilt, switches = _run(proof, output, audit=True)
        temp = output / comparison.name
        for name in ("verified_short_previews", "verified_zero_preview"):
            rebuilt["inputs"][name] = {key: _reference(*read_file_reference(temp, ref), comparison) for key, ref in rebuilt["inputs"][name].items()}
        write_json(temp, rebuilt)
        for name in (comparison.name, LOCK, DATASET):
            path = comparison.parent / name
            copy = duplicate if name == comparison.name else duplicate.with_name(name)
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent fresh captures or refitting changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "lock_reproduced_before_observation": True, "matched_folds_reproduced": len(report["folds"]),
            "first_stage_pauses_reproduced": sum(group["paused_deals"] for group in report["workload"].values()),
            "opening_positions_reproduced": sum(group["opening_positions_rescored"] for group in report["workload"].values()),
            "live_changed_routes_reproduced": switches, "reserved_deals_used": False}


def _time(verification, target):
    path, report, reference = _archive(verification, target, summary_key="lock_reproduced_before_observation")
    proof, _ = read_file_reference(path, report["inputs"]["verified_short_previews"]["verification"])
    data, _ = _inputs(proof, target)
    groups, observed, _, _, _, snapshots, seen, _, _, runtimes, _ = data
    states = snapshots | seen
    cases = [(FreeCellGame(seed=row["seed"]), states[row["seed"]], runtimes[name])
             for name, group in (groups | observed).items() for row in group]
    _, captured = read_file_reference(path, report["inputs"]["paired_states"])
    records = {row["seed"]: row for row in map(json.loads, captured.splitlines())}
    for board, snapshot, runtime in cases:
        choices, opening, queue, difference = _paired(board, snapshot, runtime)
        row = records[snapshot["seed"]]
        if ([choice.index for choice in choices] != [item["index"] for item in row["opening"]]
                or opening != [item["score"] for item in row["opening"]] or queue != row["queue_values"] or difference != row["encoding_difference"]):
            raise ValueError("timed feature computation differs from the verified paired archive")
    rounds = []
    for _ in range(3):
        start = process_time_ns()
        for board, snapshot, runtime in cases:
            _paired(board, snapshot, runtime)
        rounds.append(process_time_ns() - start)
    return {"verified_study": reference, "measurement": "process_cpu_ns_warmed_models_without_search_or_artifact_io",
            "workload": report["workload"], "paused_deals": len(cases), "round_cpu_ns": rounds,
            "median_cpu_ns_per_pause": round(median(rounds) / len(cases))}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    mode.add_argument("--time", type=Path, help="verified paired route comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data, _ = _run(args.verification.resolve(), comparison.parent)
        elif args.time is not None:
            target = comparison.with_name("timing.json")
            if same_file_path(target, args.time):
                raise ValueError("write timings to a separate file")
            data = _time(args.time.resolve(), target)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paired opening route comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
