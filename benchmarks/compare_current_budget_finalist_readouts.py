"""Measure and evaluate the three finalists at the current 910-node queue cap."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_staged_finalist_budget_labels as labels
from benchmarks import compare_staged_finalist_scores as staged
from benchmarks import train_staged_finalist_budget_values as training
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import PROBE_DEPTH, score_joint_opening_finalists, search_opening_probes
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


CAP = staged.same.short.CAPS[staged.BASELINE]
EARLY, LATE = "40", "120"
CONTROL, FROZEN, JOINT, CONSENSUS = "current_joint", "frozen_120", "fitted_40_frozen_120", "fitted_agreement"
CHALLENGERS = (JOINT, CONSENSUS)
SETTINGS = {
    "cap": CAP, "stages": [int(EARLY), int(LATE)], "width": staged.WIDTH, "fallback_nodes": FALLBACK_NODES,
    "methods": [CONTROL, FROZEN, *CHALLENGERS], "fitting": {**training.SETTINGS, "probe_to_cap": {EARLY: CAP, LATE: CAP},
                                                           "later_promotion": "keep_all_three"},
    "consensus": "override_current_joint_only_if_both_fitted_readouts_rank_the_same_finalist_first",
    "selection": "retain_all_historical_control_wins_then_maximize_added_wins",
    "observation_gate": "retain_all_routed_control_wins_and_add_a_win",
}


def _measure(source, rows, archived, output, *, audit):
    if rows.keys() != {row["seed"] for row in archived}:
        raise ValueError("the fixed-cap candidate and baseline deal inventories differ")
    groups = {}
    for count, case in enumerate(archived, 1):
        seed = case["seed"]
        board = FreeCellGame(seed=seed)
        moves = board.generate_legal_moves()
        baseline = case["methods"][staged.BASELINE]
        actual = [row["index"] for row in rows[seed]]
        if actual != [item["opening_index"] for item in baseline["probes"]["second_attempts"]]:
            raise ValueError(f"unexpected finalist inventory for {seed}")
        groups[seed] = []
        for row in rows[seed]:
            index = row["index"]
            move = moves[index - 1]
            child = board.clone()
            if row["move"] != move_to_dict(move) or not child.apply_move(move):
                raise ValueError(f"the recorded opening is no longer legal for {seed}/{index}")
            if audit:
                _, queue = solve_with_continuation(child, int(LATE), PROBE_DEPTH, collapse_symmetries=True)
                if queue is None:
                    raise ValueError(f"the {LATE}-node snapshot did not leave a queue for {seed}/{index}")
                result = queue.resume(CAP)
            else:
                result = solve(child, CAP, PROBE_DEPTH, collapse_symmetries=True)
            outcome = _result_fields(result)
            bound = row["outcomes"][str(min(labels.CAPS))]
            if result.solved:
                _check_result(result, bound)
                read_file_reference(source, bound["trace"])
                trace = output / labels.scan._move_trace(seed, index, str(CAP))
                outcome = _result(result, trace, output, seed, CAP, PROBE_DEPTH, prefix=(move,))
            if baseline["probes"]["selected_index"] == index:
                previous = baseline["outcome"]
                if previous["node_limit"] != CAP or any(outcome[key] != previous[key] for key in (
                    "solved", "reason", "expanded_nodes", "generated_nodes", "explored_nodes", "max_frontier",
                )):
                    raise ValueError(f"the current control returned a different fixed-cap result for {seed}/{index}")
            groups[seed].append({**row, "outcomes": {**row["outcomes"], str(CAP): outcome}})
        if count % 25 == 0 or count == len(archived):
            print(f"measured 910-node labels for {count}/{len(archived)} deals", file=sys.stderr, flush=True)
    return groups


def _folds(groups, excluded):
    if groups.keys() & set(excluded):
        raise ValueError("historical calibration overlaps an observed or reserved deal")
    counts = {seed: sum(row["outcomes"][str(CAP)]["solved"] for row in rows) for seed, rows in groups.items()}
    pairs = {seed: wins * (staged.WIDTH - wins) for seed, wins in counts.items()}
    ordered = sorted(groups, key=lambda seed: (-pairs[seed], seed))
    return [{"fold": i + 1, "validation_seeds": sorted(ordered[i::labels.FOLDS]),
             "training_seeds": sorted(set(groups) - set(ordered[i::labels.FOLDS])),
             "validation_pairs": sum(pairs[seed] for seed in ordered[i::labels.FOLDS])} for i in range(labels.FOLDS)]


def _score_vectors(positions, old_early, frozen_late, fitted_early=None, fitted_late=None):
    control = score_joint_opening_finalists(positions, old_early, frozen_late)
    scores = {CONTROL: control, FROZEN: frozen_late}
    if fitted_early is not None:
        early_first = min(range(len(positions)), key=lambda i: (-fitted_early[i], positions[i]))
        late_first = min(range(len(positions)), key=lambda i: (-fitted_late[i], positions[i]))
        scores[JOINT] = score_joint_opening_finalists(positions, fitted_early, frozen_late)
        scores[CONSENSUS] = fitted_early if early_first == late_first else control
    return scores


def _predict(rows, inputs, heads, seed, archived, torch):
    positions = [row["probe_order"] for row in rows]
    current_early = [row["snapshots"][EARLY]["learned_value"] for row in rows]
    frozen_late = [row["snapshots"][LATE]["frozen_value"] for row in rows]
    with torch.inference_mode():
        fitted = [heads[stage](data[seed]["features"][stage]).flatten().tolist() for stage, data in inputs.items()] if heads else []
    if any(not isfinite(score) for vector in fitted for score in vector):
        raise ValueError(f"the fitted readouts returned a nonfinite score for {seed}")
    scores = _score_vectors(positions, current_early, frozen_late, *fitted)
    return {**_choices(rows, positions, scores, archived), "fitted_scores": dict(zip((EARLY, LATE), fitted))}


def _choices(rows, positions, scores, archived):
    winners = [i for i, row in enumerate(rows) if row["outcomes"][str(CAP)]["solved"]]
    pairs = [(i, j) for i in winners for j in range(len(rows)) if j not in winners]
    methods = {}
    for name, values in scores.items():
        choice = min(range(len(rows)), key=lambda i: (-values[i], positions[i]))
        methods[name] = {"selected": rows[choice]["index"], "solved": choice in winners,
                         "correct_pairs": sum(values[i] > values[j] for i, j in pairs),
                         "tied_pairs": sum(values[i] == values[j] for i, j in pairs)}
    if methods[CONTROL]["selected"] != archived["methods"][staged.BASELINE]["probes"]["selected_index"]:
        raise ValueError(f"the existing 40/120 joint scores did not reproduce the current selection for {archived['seed']}")
    return {"winning_indices": [rows[i]["index"] for i in winners], "pairs": len(pairs), "methods": methods}


def _summary(predictions, archived):
    rows = [row for row in predictions.values() if row["pairs"]]
    pairs = sum(row["pairs"] for row in rows)
    route_model = staged.same.short.routes.MODEL
    wins, routed = {}, {}
    for method in next(iter(predictions.values()))["methods"]:
        wins[method] = {seed for seed, row in predictions.items() if row["methods"][method]["solved"]}
        routed[method] = {case["seed"] for case in archived if (case["seed"] in wins[method] if case["route"] == route_model
                                                              else case["continued_root_solved"])}
    summaries = {}
    for method in wins:
        summaries[method] = {"wins": sorted(wins[method]), "added": sorted(wins[method] - wins[CONTROL]),
                             "lost": sorted(wins[CONTROL] - wins[method]),
                             "routed_added": sorted(routed[method] - routed[CONTROL]),
                             "routed_lost": sorted(routed[CONTROL] - routed[method]),
                             "correct_pairs": sum(row["methods"][method]["correct_pairs"] for row in rows),
                             "deal_equal_pair_accuracy": (sum((row["methods"][method]["correct_pairs"] +
                                                              0.5 * row["methods"][method]["tied_pairs"]) / row["pairs"]
                                                             for row in rows) / len(rows) if rows else None)}
    recoverable = {seed for seed, row in predictions.items() if row["winning_indices"]}
    return {"pairs": pairs, "deals_with_pairs": len(rows),
            "recoverable": sorted(recoverable), "missed_by_current": sorted(recoverable - wins[CONTROL]), "methods": summaries}


def _section(groups, archived, inputs, heads, torch):
    return {case["seed"]: _predict(groups[case["seed"]], inputs, heads, case["seed"], case, torch) for case in archived}


def _run(verification, encoder, output, *, audit=False, audit_heads=None):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(training.TRAINING_SEED)
    target = output / "comparison.json"
    source, report, archive, model, overlap, refs = training._inputs(verification, encoder, target)
    initial = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    partitions = report["partitions"]
    historical = archive["historical"]["cases"]
    excluded = set(report["reserved_validation_deals"]) | {row["seed"] for name in staged.GROUPS[1:] for row in partitions[name]["cases"]}
    output.mkdir(parents=True, exist_ok=False)
    history = _measure(source, training._partition(source, partitions["historical"]), historical, output, audit=audit)
    folds = _folds(history, excluded)
    ready = all(row["validation_pairs"] for row in folds)
    features = {stage: training._fit_inputs(history, model, stage, torch, cap=CAP) for stage in (EARLY, LATE)}

    def fit(seeds):
        return {stage: training._fit(model.state_value, data, seeds, stage, training.METHOD, torch)
                for stage, data in features.items()}

    predictions, heads = {}, {}
    if ready:
        for fold in folds:
            held_out = set(fold["validation_seeds"])
            folded = fit(fold["training_seeds"])
            scored = _section(history, [row for row in historical if row["seed"] in held_out], features, folded, torch)
            if predictions.keys() & scored.keys() or sum(row["pairs"] for row in scored.values()) != fold["validation_pairs"]:
                raise ValueError("the historical held-out decisions overlap or differ from the fixed pairs")
            predictions.update(scored)
            if audit_heads is not None:
                weights = {stage: training._coefficients(head) for stage, head in folded.items()}
                audit_heads.update(dict.fromkeys(held_out, weights))
        heads = fit(list(history))
    else:
        predictions = _section(history, historical, features, {}, torch)
    if predictions.keys() != history.keys():
        raise ValueError("historical predictions did not cover all deals exactly once")
    summary = _summary(predictions, historical)
    methods = summary["methods"]
    eligible = [method for method in CHALLENGERS if method in methods and methods[method]["added"] and not methods[method]["lost"]]
    chosen = min(eligible, default=CONTROL, key=lambda method: -len(methods[method]["added"]))
    lock = output / "readouts.json"
    write_json(lock, {"encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"], "training_seeds": list(history) if ready else [],
                      "settings": SETTINGS, "training_ready": ready, "selected": chosen, "eligible": eligible,
                      "folds": folds, "history": summary,
                      "stages": {stage: training._coefficients(head) for stage, head in heads.items()}})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {chosen} on the historical 910-node labels; opening observed partitions", file=sys.stderr, flush=True)
    outcomes = {"historical": history}
    sections = {"historical": {"summary": summary, "predictions": predictions}}
    for name in staged.GROUPS[1:]:
        cases = archive[name]["cases"]
        rows = _measure(source, training._partition(source, partitions[name]), cases, output, audit=audit)
        data = {stage: training._fit_inputs(rows, model, stage, torch, cap=CAP) for stage in features}
        scored = _section(rows, cases, data, heads, torch)
        outcomes[name] = rows
        sections[name] = {"summary": _summary(scored, cases), "predictions": scored}
    if any(not torch.equal(value, initial[name]) for name, value in model.state_dict().items()):
        raise ValueError("the frozen encoder or original readout changed")
    fixed = output / "outcomes.json"
    write_json(fixed, {name: {seed: {row["index"]: row["outcomes"][str(CAP)] for row in rows} for seed, rows in group.items()}
                       for name, group in outcomes.items()})
    refs["outcomes"] = _reference(fixed, fixed.read_bytes(), target)
    observed = [sections[name]["summary"]["methods"][chosen] for name in staged.GROUPS[1:]]
    qualifies = any(info["routed_added"] for info in observed) and not any(info["routed_lost"] for info in observed)
    return {"settings": SETTINGS, "inputs": refs, "partitions": sections, "selected": chosen,
            "existing_readout_history_overlap": overlap, "qualifies_for_fresh_validation": qualifies,
            "reserved_validation_deals": report["reserved_validation_deals"]}


def _live_trial(choices, runtime, weights, method, shortlist, panel, predicted, outcomes):
    _, model, previous = runtime
    value, torch, _ = model
    fitted = {stage: (torch.tensor([row["weight"]], dtype=torch.float32), torch.tensor([row["bias"]], dtype=torch.float32))
              for stage, row in weights.items()}
    promote, _ = staged.same._scorers(staged.same.JOINT, model, previous, {})
    observed = {}

    def early(pending):
        nodes = [attempt.pending for attempt in pending]
        if fitted:
            observed[EARLY] = score_pending_openings_with_readout(nodes, value, torch, fitted[EARLY])
        return score_pending_openings_with_readout(nodes, value, torch, previous)

    def score(budget, nodes):
        if budget == int(LATE) and fitted:
            observed[LATE] = score_pending_openings_with_readout(nodes, value, torch, fitted[LATE])
        return score_pending_openings(nodes, value, torch)

    def combine(positions, earlier, later):
        return _score_vectors(positions, earlier, later, observed.get(EARLY), observed.get(LATE))[method]

    search = search_opening_probes((choice.board for choice in choices), score, advance=staged.WIDTH,
                                   second_probe_nodes=int(LATE), finalist_score_at=int(EARLY), promote_finalists=promote,
                                   finalist_scorer=early, combine_finalist_scores=combine)
    if (search.phase, search.limit, search.spent) != ("continuation", CAP, FALLBACK_NODES):
        raise ValueError("live 910-node scoring changed the continuation budget")
    index = choices[search.chosen].index
    if (shortlist != [choice.index for choice in choices] or panel != [choices[attempt.position].index for attempt in search.second]
            or index != predicted):
        raise ValueError(f"live 910-node scoring chose {index}, expected {predicted} for {method}")
    _check_result(search.result, outcomes[str(index)])
    costs = {attempt.position: attempt.result.expanded_nodes for attempt in (*search.first, *search.second)}
    costs[search.chosen] = search.result.expanded_nodes
    if sum(costs.values()) != search.expanded or search.expanded > search.spent:
        raise ValueError("live finalist expansions disagree with the shared budget")
    return search.result.solved


def _audit_live(comparison, report, lock, fixed, fold_weights):
    source, payload = read_file_reference(comparison, report["inputs"]["labels"])
    label_report = json.loads(payload)
    proof, _ = read_file_reference(source, label_report["inputs"]["staged_comparison"]["verification"])
    groups, _, _ = labels._cases(proof, comparison)
    winners, counts = defaultdict(int), defaultdict(int)
    for name, (runtime, cases) in groups.items():
        routing = runtime[0]
        for count, case in enumerate(cases, 1):
            seed = case["seed"]
            choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
            baseline = case["methods"][staged.BASELINE]["probes"]
            shortlist, panel = baseline["shortlist"], [row["opening_index"] for row in baseline["second_attempts"]]
            predictions = report["partitions"][name]["predictions"][str(seed)]["methods"]
            weights = fold_weights.get(seed, {}) if name == "historical" else lock["stages"]
            for method in ((CONTROL, *CHALLENGERS) if weights else (CONTROL,)):
                solved = _live_trial(choices, runtime, weights, method, shortlist, panel, predictions[method]["selected"], fixed[name][str(seed)])
                counts[method] += 1
                winners[method] += solved
            if count % 25 == 0 or count == len(cases):
                print(f"checked live 910-node finalist decisions for {count}/{len(cases)} {name} deals", file=sys.stderr, flush=True)
    return {method: {"trials": count, "winning_paths": winners[method]} for method, count in counts.items()}


def _paths(folder):
    return {path.relative_to(folder) for path in folder.rglob("*.json") if path.name != "verification.json"}


def _verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    report = json.loads(raw)
    if same_file_path(comparison, reproduction) or reproduction.read_bytes() != raw:
        raise ValueError("expected a separate byte-identical 910-node comparison")
    proof, _ = read_file_reference(comparison, report["inputs"]["label_verification"])
    encoder, _ = read_file_reference(comparison, report["inputs"]["encoder_manifest"])
    lock_path, lock_raw = read_file_reference(comparison, report["inputs"]["selection"])
    fixed_path, fixed_raw = read_file_reference(comparison, report["inputs"]["outcomes"])
    fold_weights = {}
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        directory = Path(location) / "audit"
        rebuilt = _run(proof, encoder, directory, audit=True, audit_heads=fold_weights)
        new_target = directory / comparison.name
        local_files = {"selection": lock_path, "outcomes": fixed_path}
        for name, ref in rebuilt["inputs"].items():
            path, payload = read_file_reference(new_target, ref)
            rebuilt["inputs"][name] = _reference(local_files.get(name, path), payload, comparison)
        write_json(new_target, rebuilt)
        paths = _paths(directory)
        if paths != _paths(comparison.parent) or paths != _paths(reproduction.parent):
            raise ValueError("the 910-node artifact inventories differ")
        for path in paths:
            primary, copy = comparison.parent / path, reproduction.parent / path
            if same_file_path(primary, copy) or primary.read_bytes() != (directory / path).read_bytes() or primary.read_bytes() != copy.read_bytes():
                raise ValueError(f"fixed outcomes, weights, or traces differ for {path}")
    lock, fixed = json.loads(lock_raw), json.loads(fixed_raw)
    trials = _audit_live(comparison, report, lock, fixed, fold_weights)
    return {"report": _reference(comparison, raw, target), "byte_identical_files": len(paths),
            "fixed_results_reproduced": sum(len(rows) for group in fixed.values() for rows in group.values()),
            "winning_traces_exact_replayed": sum(path.parts[0] == "traces" for path in paths),
            "out_of_fold_decisions_reproduced": len(fold_weights), "lock_reproduced_before_observation": True,
            "live_opening_branches": trials, "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--encoder-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is not None) != (args.encoder_manifest is not None):
        parser.error("--encoder-manifest is required with --verification only")
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            report = _run(args.verification.resolve(), args.encoder_manifest.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"current-budget finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
