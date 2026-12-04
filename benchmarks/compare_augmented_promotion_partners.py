"""Train both promotion partners at 20 nodes, then keep the terminal schedule fixed."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_augmented_finalist_readouts as augmented
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks import train_narrow_window_third_promotion as old_training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import (FIRST_PROBE_NODES, PROBE_DEPTH, score_joint_opening_finalists,
                                  score_opening_promotion, search_opening_probes)
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


collection, change, current, staged = augmented.collection, augmented.change, augmented.current, augmented.staged
training = change.training
STAGE, CAP = str(FIRST_PROBE_NODES), collection.CAP
CONTROL, FITTED, JOINT = "current_partners", "paired_partners", "joint_partners"
METHODS = (CONTROL, FITTED, JOINT)
DATASET = "new_promotion_pauses.jsonl"
SETTINGS = {"training": "eight_candidates_on_each_training_deal_excluding_frozen_leader_from_pair_loss",
            "methods": list(METHODS), "first_probe": int(STAGE), "terminal_probe": 120, "terminal_cap": CAP,
            "fallback_nodes": FALLBACK_NODES, "promotion_width": staged.WIDTH, "frozen_leader_protected": True,
            "terminal_score": "current_joint_40_and_120", "training_folds": "verified_augmented_deal_folds",
            "fit": {key: training.SETTINGS[key] for key in ("loss", "epochs", "optimizer", "learning_rate", "weight_decay",
                                                            "training_seed", "pairwise_weighting")},
            "history_gate": "retain_all_control_coverage_and_wins_in_both_cohorts_then_add_a_win",
            "observation_gate": "retain_all_actual_control_wins_and_add_one"}


def _inputs(proof, target):
    source, previous, evidence = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    if (previous["settings"] != augmented.SETTINGS or receipt["matched_folds_reproduced"] != 4
            or receipt["matched_scope_predictions_reproduced"] != 522 or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified augmented finalist deal folds")
    label_proof, _ = read_file_reference(source, previous["inputs"]["verified_new_labels"]["verification"])
    (expansion, old_report, _, _, _, _, _, value, torch, frozen, refs, groups, _, cases, excluded) = augmented._inputs(label_proof, target)
    if excluded or previous["folds"] != augmented._folds(expansion["folds"], augmented.expanded._stats(groups[augmented.NEW])[1]):
        raise ValueError("the augmented release omitted a recent deal or changed the fold inventory")
    old_comp, _ = read_file_reference(source, previous["inputs"]["prior_pause_change_comparison"]["report"])
    expansion_path, _ = read_file_reference(old_comp, old_report["inputs"]["expanded_training"]["report"])
    old_proof, _ = read_file_reference(expansion_path, expansion["inputs"]["extended_labels"]["verification"])
    old_labels, metadata, _, _, _, old_refs = old_training._inputs(old_proof, target)
    inherited = old_training._partition_labels(old_labels, metadata["fit"]["label_sources"], metadata["fit"])
    label_path, raw = read_file_reference(source, previous["inputs"]["verified_new_labels"]["report"])
    label_report = json.loads(raw)
    staged_proof, _ = read_file_reference(label_path, label_report["inputs"]["staged_comparison"]["verification"])
    archived, reserved, staged_refs = current.labels._cases(staged_proof, target)
    runtimes = {name: pair[0] for name, pair in archived.items()}
    runtimes[augmented.NEW] = runtimes[staged.GROUPS[-1]]
    if sorted(reserved) != previous["reserved_validation_deals"]:
        raise ValueError("the new promotion study changed the independent reservation")
    return previous["folds"], groups, cases, inherited, archived, runtimes, reserved, value.model, torch, frozen, {
        "augmented_comparison": evidence, **refs, **old_refs, **staged_refs,
    }


def _choices(seed, runtime):
    return staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *runtime[0]._opening_models())


def _capture(seed, choices, runtime, *, audit, capture_terminal=False):
    value, torch, heads = runtime[1]
    snapshots = collection.snapshots
    rows, pending = [], []
    for position, choice in enumerate(choices):
        if capture_terminal:
            observations, terminal = snapshots._measure_pauses(choice.board, fixed=audit, stages=(int(STAGE),), cap=CAP)
            node, source, first = observations[0]
        else:
            observed = []
            first, _ = solve_with_continuation(choice.board, int(STAGE), PROBE_DEPTH, collapse_symmetries=True,
                                               on_pause=observed.append, pause_frontier_limit=1)
            node, source = snapshots.paused_opening_node(first, observed)
            if audit and solve(choice.board, int(STAGE), PROBE_DEPTH, collapse_symmetries=True) != first:
                raise ValueError(f"independent first probe differs for {seed}/{choice.index}")
        row = {"seed": seed, "index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class,
               "probe_order": position + 1, "probes": {STAGE: _result_fields(first)},
               "snapshots": {STAGE: snapshots._snapshot(snapshots._pending_record(node, source), node, first)}}
        if capture_terminal:
            row["outcomes"] = {str(CAP): _result_fields(terminal)}
        if node is not None:
            pending.append((position, node))
        rows.append(row)
    snapshots._assign_values(rows, pending, STAGE, value, torch)
    scores = score_pending_openings_with_readout([node for _, node in pending], value, torch, heads[STAGE])
    for (position, _), score in zip(pending, scores, strict=True):
        rows[position]["snapshots"][STAGE]["learned_value"] = score
    return rows


def _bind(pauses, known):
    if len(pauses) != len(known) or len(pauses) != collection.OPENING_CANDIDATE_LIMIT:
        raise ValueError("every captured position must map back to the verified eight-candidate shortlist")
    rows = []
    for pause, label in zip(pauses, known, strict=True):
        if any(pause[key] != label[key] for key in ("seed", "index", "move", "symmetry_class", "probe_order")):
            raise ValueError("a 20-node sample changed the candidate's coordinate or equivalence class")
        terminal = {key: item for key, item in label["outcomes"][str(CAP)].items() if key != "trace"}
        if "outcome" in pause and terminal != {key: item for key, item in pause["outcome"].items() if key != "trace"}:
            raise ValueError("the older 20-node candidate changed its verified 910-node outcome")
        rows.append({**pause, "outcomes": {str(CAP): terminal}})
    return rows


def _partners(group, baseline):
    probes = baseline["probes"]
    frozen = [(row["index"], row["snapshots"][STAGE]["frozen_value"]) for row in group if row["snapshots"][STAGE] is not None]
    if ([row["index"] for row in group] != probes["shortlist"] or len(frozen) != len(group)
            or len(probes["second_attempts"]) != staged.WIDTH):
        raise ValueError("expected eight pending first probes and three verified promoted queues")
    for (index, value), attempt, row in zip(frozen, probes["first_attempts"], group, strict=True):
        if (index != attempt["opening_index"] or not isclose(value, attempt["score"], abs_tol=1e-6, rel_tol=0)
                or row["probes"][STAGE]["expanded_nodes"] != attempt["expanded_nodes"]
                or row["snapshots"][STAGE]["source"] != attempt["pause_source"]):
            raise ValueError("the sampled card state differs from the original frozen first probe")
    lead = max(frozen, key=lambda entry: entry[1])[0]
    if lead != probes["second_attempts"][0]["opening_index"]:
        raise ValueError("training must protect the original frozen leader")
    return [row for row in group if row["index"] != lead]


def _trial_search(choices, runtime, method, coefficients, *, finalists=None):
    _, (value, torch, heads), readout = runtime
    if method == CONTROL or finalists is not None:
        positions = None
        if finalists is not None:
            by_index = {choice.index: index for index, choice in enumerate(choices)}
            positions = [by_index[index] for index in finalists]
        run = ranks._search(runtime[1], readout, {}, second_probe_nodes=120, promoted_positions=positions)
    else:
        weights = (torch.tensor([coefficients["weight"]], dtype=torch.float32), torch.tensor([coefficients["bias"]], dtype=torch.float32))

        def promote(ranked, width):
            ordered = sorted(ranked, key=lambda item: item.position)
            nodes = [item.pending for item in ordered]
            fitted = score_pending_openings_with_readout(nodes, value, torch, weights)
            if method == JOINT and len(ranked) > 1:
                old = score_pending_openings_with_readout(nodes, value, torch, heads[STAGE])
                leader = ranked[0].position
                entries = [(item.position, a, b) for item, a, b in zip(ordered, old, fitted, strict=True) if item.position != leader]
                positions, existing, learned = zip(*entries, strict=True)
                joint = dict(zip(positions, score_joint_opening_finalists(positions, existing, learned), strict=True))
                fitted = [joint.get(item.position, 0.0) for item in ordered]
            picks, _ = score_opening_promotion(ranked, width, lambda _nodes: fitted, preserve_frozen_leader=True)
            return picks

        def early(pending):
            return score_pending_openings_with_readout([entry.pending for entry in pending], value, torch, readout)

        def run(boards, score):
            return search_opening_probes(boards, score, advance=staged.WIDTH, promote_finalists=promote, finalist_scorer=early,
                                         second_probe_nodes=120, finalist_score_at=40, combine_finalist_scores=score_joint_opening_finalists)

    return run((choice.board for choice in choices), lambda _stage, pending: score_pending_openings(pending, value, torch))


def _trial(choices, runtime, method, coefficients, outcomes, *, finalists=None):
    search = _trial_search(choices, runtime, method, coefficients, finalists=finalists)
    probes = collection.splits._describe_probes(choices, search)
    finalists = [item["opening_index"] for item in probes["second_attempts"]]
    selected = probes["selected_index"]
    if search.phase == "continuation":
        if (search.limit, search.spent) != (CAP, FALLBACK_NODES) or len(finalists) != staged.WIDTH:
            raise ValueError("changing the partners changed the shared continuation budget")
        _check_result(search.result, outcomes[selected])
    elif search.result is not None and search.result.solved:
        _check_result(search.result, outcomes[selected])
    costs = {attempt.position: attempt.result.expanded_nodes for attempt in (*search.first, *search.second)}
    if search.chosen is not None:
        costs[search.chosen] = search.result.expanded_nodes
    if sum(costs.values()) != search.expanded or search.expanded > search.spent or search.spent > FALLBACK_NODES:
        raise ValueError("the promoted searches did not account for the shared fallback budget")
    return {"finalists": finalists, "selected": selected, "phase": search.phase, "limit": search.limit,
            "allocated": search.spent, "expanded": search.expanded,
            "outcome": None if search.result is None else _result_fields(search.result)}


def _row(case, rows, runtime, weights):
    seed = case["seed"]
    choices = _choices(seed, runtime)
    baseline = case["methods"][staged.BASELINE]
    if [choice.index for choice in choices] != baseline["probes"]["shortlist"]:
        raise ValueError(f"the trial changed the eight opening representatives for {seed}")
    outcomes = {row["index"]: row["outcomes"][str(CAP)] for row in rows}
    winners = {index for index, outcome in outcomes.items() if outcome["solved"]}
    partners = _partners(rows, baseline)
    original = [entry["opening_index"] for entry in baseline["probes"]["second_attempts"]]
    frozen_rank = [row["index"] for row in sorted(rows, key=lambda row: -row["snapshots"][STAGE]["frozen_value"])]
    old_rank = [row["index"] for row in sorted(partners, key=lambda row: -row["snapshots"][STAGE]["learned_value"])]
    methods = {method: _trial(choices, runtime, method, weights, outcomes) for method in METHODS}
    base = methods[CONTROL]
    if (base["finalists"] != original or base["selected"] != baseline["probes"]["selected_index"]
            or (base["outcome"] or {}).get("solved", False) != baseline["outcome"]["solved"]
            or base["phase"] != baseline["outcome"]["opening_probe_phase"]
            or any(method["finalists"][0] != original[0] for method in methods.values() if method["finalists"])):
        raise ValueError(f"the control did not reproduce the archived search and locked leader for {seed}")
    for trial in methods.values():
        trial["covered"] = sorted(winners.intersection(trial["finalists"]))
    return {"seed": seed, "route": case["route"], "continued_root_solved": case["continued_root_solved"],
            "frozen_ranking": frozen_rank, "current_partner_ranking": old_rank, "winning_indices": sorted(winners), "methods": methods}


def _summary(rows, *, methods=METHODS):
    coverage, wins, routed = {}, {}, {}
    for method in methods:
        coverage[method] = {row["seed"] for row in rows if row["methods"][method]["covered"]}
        wins[method] = {row["seed"] for row in rows if (row["methods"][method]["outcome"] or {}).get("solved")}
        routed[method] = {row["seed"] for row in rows if (row["seed"] in wins[method] if row["route"] == "model_branch"
                                                      else row["continued_root_solved"])}
    return {method: {"covered": sorted(coverage[method]), "added_coverage": sorted(coverage[method] - coverage[CONTROL]),
                     "lost_coverage": sorted(coverage[CONTROL] - coverage[method]), "wins": sorted(wins[method]),
                     "added_wins": sorted(wins[method] - wins[CONTROL]), "lost_wins": sorted(wins[CONTROL] - wins[method]),
                     "routed_added": sorted(routed[method] - routed[CONTROL]), "routed_lost": sorted(routed[CONTROL] - routed[method])}
            for method in methods}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    folds, known, cases, inherited, archived, runtimes, reserved, model, torch, frozen, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows, additions = {}, []
    for name, cohort in cases.items():
        rows[name] = {}
        for case in cohort:
            seed = case["seed"]
            if name == augmented.HISTORICAL:
                pauses = inherited[seed]
            else:
                pauses = _capture(seed, _choices(seed, runtimes[name]), runtimes[name], audit=audit)
                additions.extend(pauses)
            rows[name][seed] = _bind(pauses, known[name][seed])
    dataset = output / DATASET
    write_jsonl(dataset, additions)
    refs["new_20_node_labels"] = _reference(dataset, dataset.read_bytes(), target)
    training_groups = {case["seed"]: _partners(rows[name][case["seed"]], case["methods"][staged.BASELINE])
                       for name, cohort in cases.items() for case in cohort}
    encoded = training._fit_inputs(training_groups, model, STAGE, torch, cap=CAP)
    if set(training_groups) & ({case["seed"] for name, (_, cohort) in archived.items() if name != augmented.HISTORICAL for case in cohort} | set(reserved)):
        raise ValueError("partner training included an observed or reserved deal")

    def fit(seeds):
        return training._coefficients(training._fit(model.state_value, encoded, seeds, STAGE, training.METHOD, torch))

    weights = {}
    for fold in folds:
        included = fold["historical_training"] + fold["new_training"]
        held = fold["historical_validation"] + fold["new_validation"]
        if set(held) & (set(included) | weights.keys()) or set(held + included) != training_groups.keys():
            raise ValueError("the new partner head is not fitted on isolated deal sets")
        weights.update(dict.fromkeys(held, fit(included)))
    sections = {}
    for name, subset in cases.items():
        predictions = []
        for count, case in enumerate(subset, 1):
            seed = case["seed"]
            predictions.append(_row(case, rows[name][seed], runtimes[name], weights[seed]))
            if count % 25 == 0 or count == len(subset):
                print(f"replayed all partner policies on {count}/{len(subset)} {name} deals", file=sys.stderr, flush=True)
        sections[name] = {"cases": predictions, "summary": _summary(predictions)}
    eligible = []
    for method in (FITTED, JOINT):
        results = [group["summary"][method] for group in sections.values()]
        if not any(row["lost_wins"] or row["lost_coverage"] for row in results) and any(row["added_wins"] for row in results):
            eligible.append(method)
    selected = min(eligible, default=CONTROL, key=lambda method: -sum(len(group["summary"][method]["added_wins"]) for group in sections.values()))
    fitted = fit(list(training_groups))
    lock = output / "readouts.json"
    write_json(lock, {"selected": selected, "eligible": eligible, "training_seeds": list(training_groups),
                      "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"], "coefficients": fitted, "folds": folds})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {selected}; opening observed deals", file=sys.stderr, flush=True)
    observed = {}
    for name in staged.GROUPS[1:]:
        runtime, cohort = archived[name]
        results = []
        for count, case in enumerate(cohort, 1):
            seed = case["seed"]
            measured = _capture(seed, _choices(seed, runtime), runtime, audit=audit, capture_terminal=True)
            results.append(_row(case, measured, runtime, fitted))
            if count % 25 == 0 or count == len(cohort):
                print(f"replayed all partner policies on {count}/{len(cohort)} {name} deals", file=sys.stderr, flush=True)
        observed[name] = {"cases": results, "summary": _summary(results)}
    promotion_pairs = {}
    for name, group in rows.items():
        sums = Counter(sum(row["outcomes"][str(CAP)]["solved"] for row in training_groups[seed]) for seed in group)
        promotion_pairs[name] = {"deals_with_pairs": sum(count for wins, count in sums.items() if 0 < wins < 7),
                                 "pairs": sum(wins * (7 - wins) * count for wins, count in sums.items())}
    actual = [cohort["summary"][selected] for cohort in observed.values()]
    if any(not torch.equal(param, frozen[name]) for name, param in model.state_dict().items()):
        raise ValueError("partner fitting changed the frozen model")
    return {"inputs": refs, "settings": SETTINGS, "folds": folds, "new_snapshots": len(additions), "promotion_pairs": promotion_pairs,
            "folds_out": sections, "observed": observed, "selected": selected,
            "qualifies_for_fresh_validation": any(row["routed_added"] for row in actual) and not any(row["routed_lost"] for row in actual),
            "reserved_validation_deals": reserved}


def _verify(comparison, copy, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, copy) or copy.read_bytes() != raw:
        raise ValueError("expected a separate byte-identical partner comparison")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["augmented_comparison"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        folder = Path(location)
        rebuilt = _run(proof, folder, audit=True)
        write_json(folder / comparison.name, rebuilt)
        for name in (comparison.name, "readouts.json", DATASET):
            actual = comparison.parent / name
            other = copy if name == comparison.name else copy.with_name(name)
            if same_file_path(actual, other) or actual.read_bytes() != other.read_bytes() or actual.read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"the independent pause capture and branch searches changed {name}")
    cohorts = {**report["folds_out"], **report["observed"]}
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "new_fixed_probe_results_reproduced": report["new_snapshots"], "matched_folds_reproduced": len(report["folds"]),
            "actual_branches_reproduced": {name: len(group["cases"]) * len(METHODS) for name, group in cohorts.items()},
            "lock_reproduced_before_observation": True, "reserved_deals_used": False}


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
            target = comparison
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"augmented promotion partner comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
