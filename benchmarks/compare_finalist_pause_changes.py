"""Compare static state value with a correction learned from 40-to-120-node changes."""

import argparse
from collections import Counter, defaultdict
import json
from math import isclose, isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_expanded_finalist_readouts as expanded
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings, score_pending_openings_with_readout, state_dict_from_key
from opening_probe_search import score_joint_opening_finalists, search_opening_probes
from policy_features import state_to_features


current, staged, training = expanded.current, expanded.staged, expanded.training
EARLY, LATE, CAP = expanded.EARLY, expanded.LATE, expanded.CAP
SCOPES = (expanded.THREE, expanded.EIGHT)
SINGLE, CORRECTION, JOINT = "fitted_120", "corrected_120", "joint_40_corrected_120"
METHODS = (current.CONTROL, current.FROZEN, SINGLE, CORRECTION, JOINT)
SETTINGS = {"stages": [int(EARLY), int(LATE)], "cap": CAP, "evaluation_width": staged.WIDTH, "methods": list(METHODS),
            "training": {key: training.SETTINGS[key] for key in ("loss", "epochs", "optimizer", "learning_rate", "weight_decay",
                                                                 "training_seed", "pairwise_weighting")},
            "correction": "frozen_120_logit_plus_zero_initialized_bias_free_linear_on_encoding_120_minus_40",
            "training_scopes": list(SCOPES), "historical_folds": "reuse_verified_910_node_deal_folds",
            "selection": "retain_all_current_historical_wins_then_maximize_added_wins",
            "selection_ties": "scope_order_then_method_order", "observation_gate": "retain_all_current_routed_wins_and_add_one"}


def _inputs(verification, target):
    path, report, ref = _archive(verification, target, summary_key="pair_inventory_recounted")
    receipt = json.loads(verification.read_bytes())
    if (report["settings"] != expanded.SETTINGS or receipt["matched_folds_reproduced"] != 4
            or receipt["additional_candidates_reproduced"] != 995 or receipt["pause_limits_reproduced"] != 1990
            or receipt["reserved_deals_used"] is not False or receipt["historical_lock_reproduced_before_observation"] is not True):
        raise ValueError("expected verified, budget-matched three- and eight-candidate pause records")
    prior_proof, _ = read_file_reference(path, report["inputs"]["current_budget"]["verification"])
    expansion_proof, _ = read_file_reference(path, report["inputs"]["extended_labels"]["verification"])
    source, prior, lock, labels_path, labels, archive, value, torch, frozen, inherited, _ = expanded._inputs(prior_proof, expansion_proof, target)
    extra, raw = read_file_reference(path, report["inputs"]["additional_pauses"])
    if lock["folds"] != report["folds"] or report["reserved_validation_deals"] != labels["reserved_validation_deals"]:
        raise ValueError("the predecessor used different historical folds or reserved deals")
    rows = defaultdict(dict)
    for line in raw.splitlines():
        row = json.loads(line)
        if row["index"] in rows[row["seed"]]:
            raise ValueError("a supplemental pause was listed twice")
        rows[row["seed"]][row["index"]] = row
    refs = {"expanded_training": ref, "additional_pauses": _reference(extra, raw, target)}
    return report, source, prior, labels_path, labels, archive, value, torch, frozen, inherited, rows, refs


def _history(labels_path, partition, inherited, extra):
    finalists = training._partition(labels_path, partition)
    if finalists.keys() != inherited.keys() or finalists.keys() != extra.keys():
        raise ValueError("training sources do not cover the same historical deals")
    shortlisted = {}
    for seed, old in inherited.items():
        finalists_by_index = {row["index"]: row for row in finalists[seed]}
        if finalists_by_index.keys() & extra[seed].keys() or finalists_by_index.keys() | extra[seed].keys() != {row["index"] for row in old}:
            raise ValueError(f"the three finalists and five supplemental candidates do not cover the shortlist for {seed}")
        indexed = finalists_by_index | extra[seed]
        shortlisted[seed] = []
        for inherited_row in old:
            row = indexed[inherited_row["index"]]
            outcome = {key: item for key, item in inherited_row["outcome"].items() if key != "trace"}
            if (any(row[key] != inherited_row[key] for key in ("move", "symmetry_class", "probe_order"))
                    or (row["index"] in extra[seed] and row["outcomes"][str(CAP)] != outcome)):
                raise ValueError(f"the pause or fixed label identity changed for {seed}/{row['index']}")
            row["outcomes"][str(CAP)] = outcome
            shortlisted[seed].append(row)
    return finalists, shortlisted


def _encode(groups, model, torch):
    early, late = (training._fit_inputs(groups, model, stage, torch, cap=CAP) for stage in (EARLY, LATE))
    changes, offsets = {}, {}
    for seed, record in late.items():
        earlier, later = early[seed]["features"][EARLY], record["features"][LATE]
        changes[seed] = {"rows": record["rows"], "features": {LATE: later - earlier}}
        with torch.no_grad():
            offsets[seed] = model.state_value(later).flatten()
    return late, changes, offsets


def _fit(model, initial_correction, encoded, seeds, torch):
    late, changes, offsets = encoded
    single = training._fit(model.state_value, late, seeds, LATE, training.METHOD, torch)
    residual = training._fit(initial_correction, changes, seeds, LATE, training.METHOD, torch, fixed_logits=offsets)
    return single, residual


def _scores(positions, previous, frozen, single, corrected):
    return {current.CONTROL: score_joint_opening_finalists(positions, previous, frozen), current.FROZEN: frozen,
            SINGLE: single, CORRECTION: corrected, JOINT: score_joint_opening_finalists(positions, previous, corrected)}


def _evaluate(finalists, encoded, heads, cases, torch):
    late, changes, offsets = encoded
    single, residual = heads
    results = {}
    for case in cases:
        seed = case["seed"]
        rows = finalists[seed]
        positions = [row["probe_order"] for row in rows]
        previous = [row["snapshots"][EARLY]["learned_value"] for row in rows]
        frozen = [row["snapshots"][LATE]["frozen_value"] for row in rows]
        with torch.inference_mode():
            alone = single(late[seed]["features"][LATE]).flatten().tolist()
            correction = residual(changes[seed]["features"][LATE]).flatten()
            corrected = (offsets[seed] + correction).tolist()
        if not all(map(isfinite, (*alone, *corrected))):
            raise ValueError(f"the trained readouts produced a nonfinite score for {seed}")
        scores = _scores(positions, previous, frozen, alone, corrected)
        results[seed] = {**current._choices(rows, positions, scores, case), "fitted_scores": {SINGLE: alone, CORRECTION: corrected},
                         "correction": correction.tolist()}
    return results


def _weights(heads):
    single, residual = heads
    return {SINGLE: training._coefficients(single), CORRECTION: residual.weight.detach().flatten().tolist()}


def _run(verification, output, *, replay_weights=None):
    target = output / "comparison.json"
    report, source, prior, label_path, labels, archive, value, torch, frozen, inherited, extra, refs = _inputs(verification, target)
    finals, all_eight = _history(label_path, labels["partitions"]["historical"], inherited, extra)
    historical = archive["historical"]["cases"]
    model, folds = value.model, report["folds"]
    excluded = set(labels["reserved_validation_deals"]) | {row["seed"] for name in staged.GROUPS[1:] for row in labels["partitions"][name]["cases"]}
    if current._folds(finals, excluded) != folds:
        raise ValueError("the validation plan does not isolate the full historical deal inventory")
    initial = torch.nn.Linear(model.state_value.in_features, 1, bias=False)
    torch.nn.init.zeros_(initial.weight)
    tested = _encode(finals, model, torch)
    history, full = {}, {}
    for scope, groups in zip(SCOPES, (finals, all_eight), strict=True):
        usable, pairs, inventory = expanded._stats(groups)
        inventory["pairs_by_fold"] = {str(fold["fold"]): sum(pairs[seed] for seed in fold["validation_seeds"]) for fold in folds}
        if inventory != report["historical"][scope]["pair_inventory"]:
            raise ValueError("a training scope does not reproduce its same-deal pair inventory")
        encoded = tested if scope == expanded.THREE else _encode(usable, model, torch)
        predictions = {}
        for fold in folds:
            held_out = set(fold["validation_seeds"])
            heads = _fit(model, initial, encoded, fold["training_seeds"], torch)
            predictions.update(_evaluate(finals, tested, heads, [case for case in historical if case["seed"] in held_out], torch))
            if replay_weights is not None:
                replay_weights[scope].update(dict.fromkeys(held_out, _weights(heads)))
        full[scope] = _fit(model, initial, encoded, list(usable), torch)
        if _weights(full[scope])[SINGLE] != _locked_single(verification, report, scope):
            raise ValueError("the single-pause control does not match the previous full-history 120-node readout")
        history[scope] = {"summary": current._summary(predictions, historical), "predictions": predictions}
    eligible = [(scope, method) for scope in SCOPES for method in (CORRECTION, JOINT)
                if (stats := history[scope]["summary"]["methods"][method])["added"] and not stats["lost"]]
    selected = min(eligible, default=None, key=lambda pair: -len(history[pair[0]]["summary"]["methods"][pair[1]]["added"]))
    output.mkdir(parents=True, exist_ok=False)
    lock = output / "readouts.json"
    write_json(lock, {"settings": SETTINGS, "folds": folds, "training_seeds": list(finals), "historically_eligible": eligible,
                      "selected": selected, "weights": {scope: _weights(heads) for scope, heads in full.items()}})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected or current.CONTROL}; opening the observation outcomes", file=sys.stderr, flush=True)

    _, raw = read_file_reference(source, prior["inputs"]["outcomes"])
    fixed = json.loads(raw)
    observed = {}
    for name in staged.GROUPS[1:]:
        rows = training._partition(label_path, labels["partitions"][name])
        for seed, group in rows.items():
            for row in group:
                row["outcomes"][str(CAP)] = fixed[name][str(seed)][str(row["index"])]
        cases = archive[name]["cases"]
        encoded = _encode(rows, model, torch)
        observed[name] = {}
        for scope, heads in full.items():
            scores = _evaluate(rows, encoded, heads, cases, torch)
            observed[name][scope] = {"summary": current._summary(scores, cases), "predictions": scores}
    if any(not torch.equal(tensor, frozen[name]) for name, tensor in model.state_dict().items()):
        raise ValueError("training changed a frozen model weight")
    review = [] if selected is None else [group[selected[0]]["summary"]["methods"][selected[1]] for group in observed.values()]
    return {"settings": SETTINGS, "inputs": refs, "historical": history, "observed": observed, "selected": selected,
            "qualifies_for_fresh_validation": any(row["routed_added"] for row in review) and not any(row["routed_lost"] for row in review),
            "reserved_validation_deals": labels["reserved_validation_deals"]}


def _locked_single(verification, report, scope):
    comparison, _ = read_file_reference(verification, json.loads(verification.read_bytes())["report"])
    _, raw = read_file_reference(comparison, report["inputs"]["selection"])
    return json.loads(raw)["scopes"][scope][LATE]


def _live_trial(choices, runtime, weights, method, probes, prediction, outcomes):
    _, model, previous = runtime
    value, torch, _ = model
    promote, _ = staged.same._scorers(staged.same.JOINT, model, previous, {})
    residual = torch.tensor([weights[CORRECTION]], dtype=torch.float32, device=value.device)
    states = {}

    def encode(nodes):
        raw = torch.tensor([state_to_features(state_dict_from_key(node.state_key)) for node in nodes], dtype=torch.float32,
                           device=value.device)
        with torch.inference_mode():
            return value.model.state_encoder(raw)

    def early(pending):
        nodes = [attempt.pending for attempt in pending]
        states[EARLY] = encode(nodes)
        return score_pending_openings_with_readout(nodes, value, torch, previous)

    def score(budget, nodes):
        if budget == int(LATE):
            states[LATE] = encode(nodes)
        return score_pending_openings(nodes, value, torch)

    def combine(positions, earlier, later):
        with torch.inference_mode():
            corrected = (value.model.state_value(states[LATE]) + (states[LATE] - states[EARLY]) @ residual.T).flatten().tolist()
        expected = dict(zip((probes["shortlist"].index(arm["opening_index"]) for arm in probes["second_attempts"]),
                            prediction["fitted_scores"][CORRECTION], strict=True))
        if any(not isclose(value, expected[pos], abs_tol=1e-6, rel_tol=0) for pos, value in zip(positions, corrected, strict=True)):
            raise ValueError("live two-stage correction did not reproduce the archived score")
        return _scores(positions, earlier, later, None, corrected)[method]

    search = search_opening_probes((choice.board for choice in choices), score, advance=staged.WIDTH, second_probe_nodes=int(LATE),
                                   finalist_score_at=int(EARLY), promote_finalists=promote, finalist_scorer=early,
                                   combine_finalist_scores=combine)
    if (search.phase, search.limit, search.spent) != ("continuation", CAP, FALLBACK_NODES):
        raise ValueError("live correction changed the 910-node continuation allocation")
    selected = choices[search.chosen].index
    if ([choice.index for choice in choices] != probes["shortlist"]
            or [choices[attempt.position].index for attempt in search.second] != [arm["opening_index"] for arm in probes["second_attempts"]]
            or selected != prediction["methods"][method]["selected"]):
        raise ValueError("live correction did not choose the predicted finalist on the unchanged shortlist")
    _check_result(search.result, outcomes[str(selected)])
    costs = {attempt.position: attempt.result.expanded_nodes for attempt in (*search.first, *search.second)}
    costs[search.chosen] = search.result.expanded_nodes
    if sum(costs.values()) != search.expanded or search.expanded > search.spent:
        raise ValueError("live correction exceeded the shared search budget")
    return search.result.solved


def _audit(comparison, report, lock, folds):
    previous, raw = read_file_reference(comparison, report["inputs"]["expanded_training"]["report"])
    previous_report = json.loads(raw)
    prior, prior_raw = read_file_reference(previous, previous_report["inputs"]["current_budget"]["report"])
    _, raw = read_file_reference(prior, json.loads(prior_raw)["inputs"]["outcomes"])
    fixed = json.loads(raw)
    source, label_raw = read_file_reference(previous, previous_report["inputs"]["finalist_labels"]["labels"])
    proof, _ = read_file_reference(source, json.loads(label_raw)["inputs"]["staged_comparison"]["verification"])
    groups, _, _ = current.labels._cases(proof, comparison)
    complete, wins = Counter(), Counter()
    for name, (runtime, cases) in groups.items():
        routing = runtime[0]
        recorded = report["historical"] if name == "historical" else report["observed"][name]
        for count, case in enumerate(cases, 1):
            seed = case["seed"]
            choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
            for scope in SCOPES:
                weight = folds[scope][seed] if name == "historical" else lock["weights"][scope]
                prediction = recorded[scope]["predictions"][str(seed)]
                for method in (CORRECTION, JOINT):
                    wins[scope, method] += _live_trial(choices, runtime, weight, method, case["methods"][staged.BASELINE]["probes"],
                                                      prediction, fixed[name][str(seed)])
                    complete[scope, method] += 1
            if count % 25 == 0 or count == len(cases):
                print(f"replayed both pause-change scorers for {count}/{len(cases)} {name} deals", file=sys.stderr, flush=True)
    return {scope: {method: {"trials": complete[scope, method], "winning_paths": wins[scope, method]}
                    for method in (CORRECTION, JOINT)} for scope in SCOPES}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or duplicate.read_bytes() != raw:
        raise ValueError("expected two separate byte-identical pause-change reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["expanded_training"]["verification"])
    lock, lock_bytes = read_file_reference(comparison, report["inputs"]["selection"])
    peer = duplicate.with_name(lock.name)
    if same_file_path(lock, peer) or peer.read_bytes() != lock_bytes:
        raise ValueError("expected two separate byte-identical pause-change readout files")
    folds = defaultdict(dict)
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory) / "audit"
        rebuilt = _run(verification, output, replay_weights=folds)
        real_target = output / comparison.name
        for key, ref in rebuilt["inputs"].items():
            if key == "expanded_training":
                rebuilt["inputs"][key] = {name: _reference(*read_file_reference(real_target, item), comparison) for name, item in ref.items()}
            else:
                path, contents = read_file_reference(real_target, ref)
                rebuilt["inputs"][key] = _reference(lock if key == "selection" else path, contents, comparison)
        write_json(real_target, rebuilt)
        if real_target.read_bytes() != raw or (output / lock.name).read_bytes() != lock_bytes:
            raise ValueError("independent fits changed the pause-change scores, weights or historical decision")
    return {"report": _reference(comparison, raw, target), "readouts": _reference(lock, lock_bytes, target),
            "byte_identical_reproduction": True, "lock_reproduced_before_observation": True,
            "out_of_fold_scope_decisions_reproduced": sum(map(len, folds.values())),
            "live_opening_branches": _audit(comparison, report, json.loads(lock_bytes), folds), "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verification", type=Path)
    action.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"pause-change readout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
