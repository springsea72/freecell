"""Train on eight shortlisted starts and evaluate the same three promoted queues."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_current_budget_finalist_readouts as current
from benchmarks import train_narrow_window_third_promotion as promotion
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import solve
from trace_io import move_to_dict


staged, training = current.staged, current.training
EARLY, LATE, CAP = current.EARLY, current.LATE, current.CAP
STAGES = (EARLY, LATE)
THREE, EIGHT = "three_finalists", "eight_shortlisted"
SETTINGS = {"baseline": current.SETTINGS, "stages": list(STAGES), "training_scopes": [THREE, EIGHT],
            "training_widths": {THREE: staged.WIDTH, EIGHT: OPENING_CANDIDATE_LIMIT}, "evaluation_width": staged.WIDTH,
            "historical_folds": "reuse_current_910_node_deal_folds", "incomplete_pauses": "require_both_stages",
            "selection": "retain_all_current_historical_wins_then_maximize_added_wins",
            "fresh_gate": "retain_all_current_routed_observation_wins_and_add_one"}


def _inputs(proof, expanded_proof, target):
    receipt_raw = proof.read_bytes()
    receipt = json.loads(receipt_raw)
    origin, prior_raw = read_file_reference(proof, receipt["report"])
    prior = json.loads(prior_raw)
    evidence = {"report": _reference(origin, prior_raw, target), "verification": _reference(proof, receipt_raw, target)}
    if (prior["settings"] != current.SETTINGS or receipt["out_of_fold_decisions_reproduced"] != 199
            or receipt["lock_reproduced_before_observation"] is not True or receipt["byte_identical_files"] != 20
            or receipt["fixed_results_reproduced"] != 828 or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the independently verified current 910-node readout comparison")
    label_proof, _ = read_file_reference(origin, prior["inputs"]["label_verification"])
    encoder, _ = read_file_reference(origin, prior["inputs"]["encoder_manifest"])
    expanded, extra, value, torch, frozen, refs = promotion._inputs(expanded_proof, target)
    source, label_report, archive, _, _, baseline_refs = training._inputs(label_proof, encoder, target)
    if refs["encoder_checkpoint"] != baseline_refs["encoder_checkpoint"] or promotion.labels.CAP != CAP:
        raise ValueError("both evaluation sources must use the same encoder and 910-node outcome")
    _, lock_raw = read_file_reference(origin, prior["inputs"]["selection"])
    previous_lock = json.loads(lock_raw)
    if previous_lock["settings"] != current.SETTINGS or not previous_lock["training_ready"]:
        raise ValueError("the previous three-finalist fold plan is unavailable")
    refs.update(current_budget=evidence, finalist_labels={name: baseline_refs[name] for name in ("labels", "label_verification")})
    inherited = promotion._partition_labels(expanded, extra["fit"]["label_sources"], extra["fit"])
    return origin, prior, previous_lock, source, label_report, archive, value, torch, frozen, inherited, refs


def _supplement(seed, inherited, known, value, torch, *, audit):
    board = FreeCellGame(seed=seed)
    moves = board.generate_legal_moves()
    snapshots = current.labels.snapshots
    pause_rows, missing = {}, []
    pending = {stage: [] for stage in STAGES}
    for old in inherited:
        index = old["index"]
        if index in known:
            row = known[index]
            if any(old[key] != row[key] for key in ("move", "symmetry_class", "probe_order")):
                raise ValueError(f"promotion and finalist inputs disagree for {seed}/{index}")
            pause_rows[index] = row
            continue
        inherited_outcome = {key: item for key, item in old["outcome"].items() if key != "trace"}
        move, child = moves[index - 1], board.clone()
        if old["move"] != move_to_dict(move) or not child.apply_move(move):
            raise ValueError(f"the unpromoted coordinate changed for {seed}/{index}")
        if audit:
            _check_result(solve(child, CAP, PROBE_DEPTH, collapse_symmetries=True), inherited_outcome)
        observations, _ = snapshots._measure_pauses(child, fixed=audit, stages=tuple(map(int, STAGES)), cap=None)
        row = {key: old[key] for key in ("seed", "index", "move", "symmetry_class", "probe_order")}
        row.update(snapshots={}, probes={}, outcomes={str(CAP): inherited_outcome})
        for stage, (node, source, result) in zip(STAGES, observations, strict=True):
            record = snapshots._pending_record(node, source)
            row["snapshots"][stage] = snapshots._snapshot(record, node, result)
            row["probes"][stage] = _result_fields(result)
            if node is not None:
                pending[stage].append((len(missing), node))
        pause_rows[index] = row
        missing.append(row)
    for stage, items in pending.items():
        snapshots._assign_values(missing, items, stage, value, torch)
    return list(pause_rows.values()), missing


def _history(source, part, archived, inherited, value, torch, output, *, audit):
    admitted = training._partition(source, part)
    if admitted.keys() != inherited.keys() or len(admitted) != len(archived):
        raise ValueError("the three- and eight-candidate sources use different historical deal seeds")
    shortlisted, additions = {}, []
    for count, case in enumerate(archived, 1):
        seed = case["seed"]
        baseline = case["methods"][staged.BASELINE]["probes"]
        old = inherited[seed]
        originals = [row["index"] for row in old]
        if (originals != baseline["shortlist"] or len(set(originals)) != OPENING_CANDIDATE_LIMIT
                or [row["index"] for row in admitted[seed]] != [attempt["opening_index"] for attempt in baseline["second_attempts"]]):
            raise ValueError(f"the shortlisted or promoted coordinates changed for {seed}")
        fixed = {row["index"]: row["outcome"] for row in old}
        finalists = [{**row, "outcomes": {str(CAP): {key: item for key, item in fixed[row["index"]].items() if key != "trace"}}}
                     for row in admitted[seed]]
        admitted[seed] = finalists
        full, missing = _supplement(seed, old, {row["index"]: row for row in finalists}, value, torch, audit=audit)
        shortlisted[seed] = full
        additions.extend(missing)
        if count % 25 == 0 or count == len(archived):
            print(f"assembled all eight candidates for {count}/{len(archived)} historical deals", file=sys.stderr, flush=True)
    path = output / "additional_pauses.jsonl"
    write_jsonl(path, additions)
    if len(additions) != len(admitted) * (OPENING_CANDIDATE_LIMIT - staged.WIDTH):
        raise ValueError("supplement did not cover each unpromoted opening exactly once")
    return admitted, shortlisted, _reference(path, path.read_bytes(), output / "comparison.json")


def _stats(groups):
    usable = {seed: [row for row in rows if all(row["snapshots"][stage] is not None for stage in STAGES)]
              for seed, rows in groups.items()}
    pairs = {}
    for seed, rows in usable.items():
        won = sum(row["outcomes"][str(CAP)]["solved"] for row in rows)
        pairs[seed] = won * (len(rows) - won)
    details = {"candidates": sum(map(len, groups.values())), "with_both_pauses": sum(map(len, usable.values())),
               "mixed_deals": sorted(seed for seed, count in pairs.items() if count), "pairs": sum(pairs.values())}
    return usable, pairs, details


def _fit(scope, model, archived, groups, finalists, finalist_features, folds, torch, audit_fits):
    usable, pairs, stats = _stats(groups)
    encoded = {stage: training._fit_inputs(usable, model, stage, torch, cap=CAP) for stage in STAGES}
    stats["pairs_by_fold"] = {fold["fold"]: sum(pairs[seed] for seed in fold["validation_seeds"]) for fold in folds}

    def fit(seeds):
        return {stage: training._fit(model.state_value, data, seeds, stage, training.METHOD, torch)
                for stage, data in encoded.items()}

    predictions = {}
    for fold in folds:
        validation = set(fold["validation_seeds"])
        fit_seeds = set(fold["training_seeds"])
        if predictions.keys() & validation or fit_seeds & validation or fit_seeds | validation != groups.keys():
            raise ValueError("each fit must exclude its validation deals, and every deal must be validated once")
        folded = fit(fold["training_seeds"])
        if audit_fits is not None and scope == EIGHT:
            audit_fits.update(dict.fromkeys(validation, {stage: training._coefficients(head) for stage, head in folded.items()}))
        cases = [case for case in archived if case["seed"] in validation]
        predictions.update(current._section(finalists, cases, finalist_features, folded, torch))
    if predictions.keys() != finalists.keys():
        raise ValueError("fold scores did not cover the entire historical finalist panel")
    full = fit(list(groups))
    return full, {"pair_inventory": stats, "summary": current._summary(predictions, archived), "predictions": predictions}


def _run(proof, expanded, output, *, audit=False, audit_fits=None):
    target = output / "comparison.json"
    origin, prior, lock, source, labels, archive, value, torch, frozen, inherited, refs = _inputs(proof, expanded, target)
    historical = archive["historical"]["cases"]
    parts = labels["partitions"]
    output.mkdir(parents=True, exist_ok=audit)
    admitted, shortlisted, refs["additional_pauses"] = _history(source, parts["historical"], historical, inherited,
                                                              value, torch, output, audit=audit)
    excluded = set(labels["reserved_validation_deals"]) | {row["seed"] for name in staged.GROUPS[1:] for row in parts[name]["cases"]}
    folds = current._folds(admitted, excluded)
    if folds != lock["folds"] or [fold["validation_pairs"] for fold in folds] != [6, 4, 4, 4]:
        raise ValueError("the comparison must use the exact same historical deal folds")
    finalist_features = {stage: training._fit_inputs(admitted, value.model, stage, torch, cap=CAP) for stage in STAGES}
    heads, history = {}, {}
    for scope, group in ((THREE, admitted), (EIGHT, shortlisted)):
        heads[scope], history[scope] = _fit(scope, value.model, historical, group, admitted, finalist_features, folds, torch, audit_fits)
    three = history[THREE]
    if (json.loads(json.dumps(three["predictions"])) != prior["partitions"]["historical"]["predictions"]
            or three["summary"] != lock["history"]):
        raise ValueError("the same three training candidates did not reproduce the previous fold scores")
    weights = {scope: {stage: training._coefficients(head) for stage, head in group.items()} for scope, group in heads.items()}
    if weights[THREE] != lock["stages"]:
        raise ValueError("the three-finalist control did not reproduce the full history coefficients")
    stats = history[EIGHT]["summary"]["methods"]
    eligible = [method for method in current.CHALLENGERS if stats[method]["added"] and not stats[method]["lost"]]
    selected = min(eligible, default=current.CONTROL, key=lambda method: -len(stats[method]["added"]))
    lock_path = output / "readouts.json"
    write_json(lock_path, {"settings": SETTINGS, "folds": folds, "training_seeds": list(admitted), "eligible": eligible,
                           "selected": selected, "scopes": weights, "historical_summaries": {scope: row["summary"] for scope, row in history.items()}})
    refs["selection"] = _reference(lock_path, lock_path.read_bytes(), target)
    print(f"locked {selected}; opening the verified observation outcomes", file=sys.stderr, flush=True)

    _, raw = read_file_reference(origin, prior["inputs"]["outcomes"])
    fixed = json.loads(raw)
    if any(row["outcomes"][str(CAP)] != {key: item for key, item in fixed["historical"][str(seed)][str(row["index"])].items() if key != "trace"}
           for seed, rows in admitted.items() for row in rows):
        raise ValueError("the 597 overlapping fixed outcomes disagree")
    observed = {}
    for name in staged.GROUPS[1:]:
        rows = training._partition(source, parts[name])
        for seed, group in rows.items():
            for row in group:
                row["outcomes"][str(CAP)] = fixed[name][str(seed)][str(row["index"])]
        cases = archive[name]["cases"]
        encoded = {stage: training._fit_inputs(rows, value.model, stage, torch, cap=CAP) for stage in STAGES}
        observed[name] = {}
        for scope, fit in heads.items():
            predictions = current._section(rows, cases, encoded, fit, torch)
            observed[name][scope] = {"summary": current._summary(predictions, cases), "predictions": predictions}
        if json.loads(json.dumps(observed[name][THREE])) != prior["partitions"][name]:
            raise ValueError(f"the three-finalist control disagrees on {name}")
    actual = [group[EIGHT]["summary"]["methods"][selected] for group in observed.values()]
    if any(not torch.equal(tensor, frozen[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("fitting modified the frozen checkpoint")
    return {"inputs": refs, "settings": SETTINGS, "folds": folds, "historical": history, "observed": observed,
            "selected": selected, "reserved_validation_deals": labels["reserved_validation_deals"],
            "qualifies_for_fresh_validation": any(row["routed_added"] for row in actual) and not any(row["routed_lost"] for row in actual)}


def _audit_live(comparison, report, lock, fold_weights):
    origin, payload = read_file_reference(comparison, report["inputs"]["current_budget"]["report"])
    _, outcomes = read_file_reference(origin, json.loads(payload)["inputs"]["outcomes"])
    fixed = json.loads(outcomes)
    source, label_raw = read_file_reference(comparison, report["inputs"]["finalist_labels"]["labels"])
    proof, _ = read_file_reference(source, json.loads(label_raw)["inputs"]["staged_comparison"]["verification"])
    groups, _, _ = current.labels._cases(proof, comparison)
    wins, count = Counter(), Counter()
    for name, (runtime, cases) in groups.items():
        routing = runtime[0]
        recorded = report["historical"] if name == "historical" else report["observed"][name]
        for number, case in enumerate(cases, 1):
            seed = case["seed"]
            choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
            control = case["methods"][staged.BASELINE]["probes"]
            panel = [row["opening_index"] for row in control["second_attempts"]]
            weights = fold_weights[seed] if name == "historical" else lock["scopes"][EIGHT]
            for method in current.CHALLENGERS:
                predicted = recorded[EIGHT]["predictions"][str(seed)]["methods"][method]["selected"]
                wins[method] += current._live_trial(choices, runtime, weights, method, control["shortlist"], panel,
                                                   predicted, fixed[name][str(seed)])
                count[method] += 1
            if number % 25 == 0 or number == len(cases):
                print(f"replayed expanded-training branches for {number}/{len(cases)} {name} deals", file=sys.stderr, flush=True)
    return {method: {"trials": count[method], "winning_paths": wins[method]} for method in current.CHALLENGERS}


def _verify(comparison, copy, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, copy) or copy.read_bytes() != raw:
        raise ValueError("expected separate byte-identical expanded-training comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["current_budget"]["verification"])
    expanded, _ = read_file_reference(comparison, report["inputs"]["extended_labels"]["verification"])
    folds = {}
    with TemporaryDirectory(dir=comparison.parent.parent) as name:
        directory = Path(name)
        rebuilt = _run(proof, expanded, directory, audit=True, audit_fits=folds)
        write_json(directory / comparison.name, rebuilt)
        for relative in (comparison.name, "readouts.json", "additional_pauses.jsonl"):
            primary = comparison.parent / relative
            duplicate = copy if relative == comparison.name else copy.with_name(relative)
            if same_file_path(primary, duplicate) or primary.read_bytes() != duplicate.read_bytes() or primary.read_bytes() != (directory / relative).read_bytes():
                raise ValueError(f"independent eight-candidate training or pause capture differs for {relative}")
    lock_path, lock_raw = read_file_reference(comparison, report["inputs"]["selection"])
    count = report["historical"][EIGHT]["pair_inventory"]["candidates"] - report["historical"][THREE]["pair_inventory"]["candidates"]
    return {"report": _reference(comparison, comparison.read_bytes(), target), "readouts": _reference(lock_path, lock_raw, target),
            "byte_identical_reproduction": True,
            "byte_identical_files": 3, "additional_candidates_reproduced": count, "fixed_results_reproduced": count,
            "pause_limits_reproduced": count * len(STAGES), "pair_inventory_recounted": True,
            "matched_folds_reproduced": len(report["folds"]), "historical_lock_reproduced_before_observation": True,
            "live_opening_branches": _audit_live(comparison, report, json.loads(lock_raw), folds), "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--current-verification", type=Path)
    action.add_argument("--compare-to", type=Path)
    parser.add_argument("--expanded-verification", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.current_verification is not None) != (args.expanded_verification is not None):
        parser.error("--expanded-verification is required with --current-verification only")
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.current_verification is not None:
            target = comparison
            result = _run(args.current_verification.resolve(), args.expanded_verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"expanded finalist fitting failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
