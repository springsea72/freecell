"""Train and validate a separate finalist readout for each executable probe budget."""

import argparse
from collections import defaultdict
import json
from math import isclose, isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_staged_finalist_budget_labels as labels
from benchmarks import compare_staged_finalist_scores as staged
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.train_opening_pause_budget_values import SETTINGS as FIT_SETTINGS, TRAINING_SEED, _fit
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch, load_checkpoint
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import score_joint_opening_finalists, search_opening_probes
from policy_features import state_to_features


CAPS = {str(staged.EARLIER): staged.same.CAP, **{str(depth): staged.CAPS[key] for key, depth in staged.METHODS.items()}}
METHOD = "within_deal_pairwise"
FROZEN, PREVIOUS, FITTED, JOINT = "frozen", "previous_learned", "paired_fitted", "previous_joint"
SETTINGS = {
    "probe_to_cap": CAPS, "loss": METHOD, "initial_head": FIT_SETTINGS["initial_head"],
    **{key: FIT_SETTINGS[key] for key in ("optimizer", "epochs", "learning_rate", "weight_decay", "training_seed", "pairwise_weighting")},
    "later_promotion": "previous_joint_top_two_at_40", "tie_break": "shortlist_order",
    "historical_gate": "retain_every_baseline_model_win_and_add_one",
    "historical_preference": "more_out_of_fold_finalist_wins_then_shallower_probe",
    "observation_gate": "retain_every_baseline_routed_win_and_add_one",
}


def _inputs(verification, encoder_manifest, target):
    proof_raw, encoder_raw = verification.read_bytes(), encoder_manifest.read_bytes()
    proof, encoder = json.loads(proof_raw), json.loads(encoder_raw)
    source, raw = read_file_reference(verification, proof["report"])
    report = json.loads(raw)
    counts = {name: len(group["cases"]) for name, group in report["partitions"].items()}
    observed = set().union(*(set(row["seed"] for row in report["partitions"][name]["cases"]) for name in staged.GROUPS[1:]))
    reserved = set(staged.fresh_audit.holdout.RESERVED)
    history = report["partitions"]["historical"]["cases"]
    historical = {row["seed"] for row in history}
    expected = sum(counts.values()) * len(CAPS) * staged.WIDTH
    if (report["settings"] != labels.SETTINGS or counts != dict(zip(staged.GROUPS, (199, 38, 28, 11), strict=True))
            or len(observed) != sum(counts.values()) - len(history) or historical & (observed | reserved) or observed & reserved
            or report["reserved_validation_deals"] != sorted(reserved)
            or report["fold_plan"] != labels._fold_plan(history, observed | reserved) or not report["fold_plan"]["ready"]
            or proof["seed_folds_verified"] != labels.FOLDS or proof["snapshots_reproduced"] != expected
            or proof["terminal_labels_reproduced"] != expected
            or any(proof[key] is not True for key in ("summary_independently_recounted", "byte_identical_reproduction",
                                                     "reservation_disjointness_verified"))):
        raise ValueError("expected verified three-candidate labels with nonoverlapping deal folds and observations")
    checkpoint_ref = encoder["checkpoints"]["shared_encoder"]
    digest = CHECKPOINT_DIGESTS["shared_encoder"]
    if checkpoint_ref["sha256"] != digest:
        raise ValueError("expected the frozen shared state encoder")
    _check_model_splits(encoder_manifest, encoder_raw, historical | observed | reserved)
    checkpoint, checkpoint_raw = read_file_reference(encoder_manifest, checkpoint_ref)
    value, _ = load_checkpoint(checkpoint, "cpu", expected_sha256=digest)
    if any(value.metadata["data_split"][key] != seeds for key, seeds in checkpoint_ref["data_split"].items()):
        raise ValueError("checkpoint split differs from the frozen manifest")
    previous, prior_raw = read_file_reference(source, report["inputs"]["locked_40_readout"])
    prior = json.loads(prior_raw)
    prior_training = set(prior["training_seeds"])
    if prior["encoder_sha256"] != digest or prior_training & (observed | reserved):
        raise ValueError("previous learned reference is incompatible or overlaps observation deals")
    archive, archive_raw = read_file_reference(source, report["inputs"]["staged_comparison"]["report"])
    archived = json.loads(archive_raw)
    if archived["settings"] != staged.SETTINGS:
        raise ValueError("label archive changed the operational staged settings")
    refs = {name: _reference(path, payload, target) for name, path, payload in (
        ("labels", source, raw), ("label_verification", verification, proof_raw), ("staged_comparison", archive, archive_raw),
        ("previous_readouts", previous, prior_raw), ("encoder_manifest", encoder_manifest, encoder_raw),
        ("encoder_checkpoint", checkpoint, checkpoint_raw),
    )}
    return source, report, archived, value.model, sorted(prior_training & historical), refs


def _partition(source, partition):
    _, raw = read_file_reference(source, partition["labels"])
    groups = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        groups[row["seed"]].append(row)
    if (sum(map(len, groups.values())) != partition["candidates"]
            or labels._summary(groups.values()) != {key: value for key, value in partition.items() if key != "labels"}):
        raise ValueError("candidate ordering and budget outcomes differ from the verified partition")
    for seed, rows in groups.items():
        if (len(rows) != staged.WIDTH or [row["promotion_order"] for row in rows] != list(range(1, staged.WIDTH + 1))
                or any(row["snapshots"][stage] is None or row["probes"][stage]["reason"] != "max_nodes_exceeded"
                       for row in rows for stage in CAPS)):
            raise ValueError(f"seed {seed} must have three pending finalists at each probe")
    return groups


def _fit_inputs(groups, model, stage, torch, *, cap=None):
    cap = str(CAPS[stage] if cap is None else cap)
    deals = {}
    for seed, rows in groups.items():
        snapshots = [row["snapshots"][stage] for row in rows]
        features = torch.tensor([state_to_features(snap["state"]) for snap in snapshots], dtype=torch.float32)
        with torch.no_grad():
            encoded = model.state_encoder(features)
            scores = model.state_value(encoded).flatten().tolist()
        if any(not isclose(score, snap["frozen_value"], abs_tol=1e-6, rel_tol=0)
               for score, snap in zip(scores, snapshots, strict=True)):
            raise ValueError(f"the frozen model did not reproduce the {stage}-node scores for {seed}")
        deals[seed] = {"rows": [{**row, "outcome": row["outcomes"][cap]} for row in rows], "features": {stage: encoded}}
    return deals


def _choices(rows, stage, scores):
    positions = [row["probe_order"] for row in rows]

    def order(values):
        return sorted(range(len(rows)), key=lambda i: (-values[i], positions[i]))

    early_frozen, early_learned = ([row["snapshots"]["40"][key] for row in rows]
                                   for key in ("frozen_value", "learned_value"))
    joint = score_joint_opening_finalists(positions, early_learned, early_frozen)
    available = list(range(len(rows))) if stage == str(staged.EARLIER) else order(joint)[:staged.FINALISTS]
    if stage == str(staged.EARLIER):
        scores[JOINT] = joint
    winners = [i for i, row in enumerate(rows) if row["outcome"]["solved"]]
    pairs = [(i, j) for i in winners for j in range(len(rows)) if j not in winners]
    decisions = {}
    for method, values in scores.items():
        rank = order(values)
        choice = next(i for i in rank if i in available)
        decisions[method] = {"rank": [rows[i]["index"] for i in rank], "selected": rows[choice]["index"],
                             "solved": choice in winners, "correct": sum(values[i] > values[j] for i, j in pairs),
                             "ties": sum(values[i] == values[j] for i, j in pairs)}
    return {"advanced": [rows[i]["index"] for i in available], "winners": [rows[i]["index"] for i in winners],
            "pair_count": len(pairs), "fitted_scores": scores[FITTED], "methods": decisions}


def _predict(head, deal, stage, torch):
    rows = deal["rows"]
    with torch.inference_mode():
        fitted = head(deal["features"][stage]).flatten().tolist()
    if not all(map(isfinite, fitted)):
        raise ValueError("the paired readout returned a nonfinite score")
    return _choices(rows, stage, {FROZEN: [row["snapshots"][stage]["frozen_value"] for row in rows],
                                  PREVIOUS: [row["snapshots"][stage]["learned_value"] for row in rows], FITTED: fitted})


def _summary(records, archived, stage):
    # The prior staged arms used the same promotion and frozen terminal score.
    frozen_arm = next((name for name, depth in staged.METHODS.items() if str(depth) == stage), None)
    if records.keys() != {row["seed"] for row in archived}:
        raise ValueError("predictions do not cover the exact archived deal partition")
    model_route = staged.same.short.routes.MODEL
    baseline, baseline_routed = set(), set()
    for row in archived:
        seed = row["seed"]
        base = row["methods"][staged.BASELINE]["outcome"]["solved"]
        if base:
            baseline.add(seed)
        routed_base = base if row["route"] == model_route else row["continued_root_solved"]
        if routed_base:
            baseline_routed.add(seed)
        if frozen_arm is not None:
            arm = row["methods"][frozen_arm]
            projected = records[seed]["methods"][FROZEN]
            if (projected["selected"], projected["solved"], records[seed]["advanced"]) != (
                arm["probes"]["selected_index"], arm["outcome"]["solved"],
                [attempt["opening_index"] for attempt in arm["probes"]["second_attempts"]],
            ):
                raise ValueError(f"the frozen control did not reproduce the staged branch for {seed}")
    pair_rows = [row for row in records.values() if row["pair_count"]]
    summary = {}
    for method in next(iter(records.values()))["methods"]:
        wins = {seed for seed, row in records.items() if row["methods"][method]["solved"]}
        routed = {row["seed"] for row in archived if (row["seed"] in wins if row["route"] == model_route
                                                     else row["continued_root_solved"])}
        correct = sum(row["methods"][method]["correct"] for row in pair_rows)
        ties = sum(row["methods"][method]["ties"] for row in pair_rows)
        accuracy = sum((row["methods"][method]["correct"] + 0.5 * row["methods"][method]["ties"]) / row["pair_count"]
                       for row in pair_rows) / len(pair_rows)
        summary[method] = {"correct_pairs": correct, "tied_pairs": ties, "deal_equal_pair_accuracy": accuracy,
                           "wins": sorted(wins), "added": sorted(wins - baseline), "lost": sorted(baseline - wins),
                           "routed_wins": sorted(routed), "routed_added": sorted(routed - baseline_routed),
                           "routed_lost": sorted(baseline_routed - routed)}
    return {"deals_with_pairs": len(pair_rows), "pairs": sum(row["pair_count"] for row in pair_rows), "methods": summary}


def _coefficients(head):
    return {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item()}


def _run(verification, encoder_manifest, output, *, audit_folds=None):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    target = output / "comparison.json"
    source, report, archive, model, prior_overlap, refs = _inputs(verification, encoder_manifest, target)
    partitions, folds = report["partitions"], report["fold_plan"]["folds"]
    initial = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    history = _partition(source, partitions["historical"])
    historical, heads = {}, {}
    for stage in CAPS:
        deals = _fit_inputs(history, model, stage, torch)
        predictions = {}
        for fold in folds:
            head = _fit(model.state_value, deals, fold["training_seeds"], stage, METHOD, torch)
            validation = {seed: _predict(head, deals[seed], stage, torch) for seed in fold["validation_seeds"]}
            expected_pairs = fold["validation_pairs"][str(CAPS[stage])]
            if predictions.keys() & validation.keys() or sum(row["pair_count"] for row in validation.values()) != expected_pairs:
                raise ValueError("out-of-fold decisions repeat a seed or disagree with the planned pair count")
            predictions.update(validation)
            if audit_folds is not None:
                audit_folds[stage].update(dict.fromkeys(validation, _coefficients(head)))
        historical[stage] = {"decisions": predictions, "summary": _summary(predictions, archive["historical"]["cases"], stage)}
        heads[stage] = _fit(model.state_value, deals, list(deals), stage, METHOD, torch)
    fitted = {stage: result["summary"]["methods"][FITTED] for stage, result in historical.items()}
    eligible = [stage for stage in CAPS if fitted[stage]["added"] and not fitted[stage]["lost"]]
    selected = min(eligible, default=None, key=lambda stage: (-len(fitted[stage]["wins"]), int(stage)))
    locked = {"version": 1, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"], "settings": SETTINGS,
              "training_seeds": list(history), "selected_stage": selected, "eligible_stages": eligible,
              "historical_summary": {stage: row["summary"] for stage, row in historical.items()},
              "stages": {stage: _coefficients(head) for stage, head in heads.items()}}
    output.mkdir(parents=True, exist_ok=False)
    locked_path = output / "readouts.json"
    write_json(locked_path, locked)
    refs["locked_readouts"] = _reference(locked_path, locked_path.read_bytes(), target)
    print(f"locked historical stage {selected}; opening the observation labels", file=sys.stderr, flush=True)

    observed = {}
    for name in staged.GROUPS[1:]:
        rows = _partition(source, partitions[name])
        observed[name] = {}
        for stage, head in heads.items():
            deals = _fit_inputs(rows, model, stage, torch)
            predictions = {seed: _predict(head, deal, stage, torch) for seed, deal in deals.items()}
            observed[name][stage] = {"decisions": predictions, "summary": _summary(predictions, archive[name]["cases"], stage)}
    actual = [] if selected is None else [arms[selected]["summary"]["methods"][FITTED] for arms in observed.values()]
    qualifies = any(item["routed_added"] for item in actual) and not any(item["routed_lost"] for item in actual)
    if any(not torch.equal(parameter, initial[name]) for name, parameter in model.state_dict().items()):
        raise ValueError("a fit modified the frozen model")
    return {"inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)}, "folds": folds,
            "previous_learned_historical_overlap": prior_overlap, "historical": historical, "observed": observed,
            "selected_stage": selected, "qualifies_for_fresh_validation": qualifies,
            "reserved_validation_deals": report["reserved_validation_deals"]}


def _audit_branch(choices, runtime, stage, weights, decision, shortlisted, expected):
    _, model, previous = runtime
    value, torch, _ = model
    fitted = (torch.tensor([weights["weight"]], dtype=torch.float32), torch.tensor([weights["bias"]], dtype=torch.float32))
    promote, intermediate = staged.same._scorers(staged.same.JOINT, model, previous, {})
    options = {}
    later = int(stage) != staged.EARLIER
    if later:
        options = {"finalist_score_at": staged.EARLIER, "intermediate_advance": staged.WIDTH,
                   "intermediate_scorer": intermediate}

    def score(budget, nodes):
        if budget == int(stage):
            return score_pending_openings_with_readout(nodes, value, torch, fitted)
        return score_pending_openings(nodes, value, torch)

    search = search_opening_probes((choice.board for choice in choices), score, second_probe_nodes=int(stage),
                                   advance=staged.FINALISTS if later else staged.WIDTH, promote_finalists=promote, **options)
    if (search.phase, search.limit, search.spent) != ("continuation", CAPS[stage], FALLBACK_NODES):
        raise ValueError(f"the live {stage}-node branch did not apply the archived continuation budget")
    actual = [choices[attempt.position].index for attempt in search.second]
    if (actual != decision["advanced"] or [choice.index for choice in choices] != shortlisted
            or choices[search.chosen].index != decision["methods"][FITTED]["selected"]):
        raise ValueError(f"the live {stage}-node branch disagrees with the projected promotion or final move")
    _check_result(search.result, expected)
    costs = {attempt.position: attempt.result.expanded_nodes for attempt in (*search.first, *search.intermediate, *search.second)}
    costs[search.chosen] = search.result.expanded_nodes
    if sum(costs.values()) != search.expanded or search.expanded > search.spent:
        raise ValueError("live finalist expansions exceed the shared budget or disagree with the branch accounting")
    return search.result.solved


def _audit_branches(report, comparison, folds, locked):
    source, payload = read_file_reference(comparison, report["inputs"]["labels"])
    label_report = json.loads(payload)
    proof, _ = read_file_reference(source, label_report["inputs"]["staged_comparison"]["verification"])
    groups, _, _ = labels._cases(proof, comparison)
    sections = {"historical": report["historical"], **report["observed"]}
    checked = {stage: {"branches": 0, "winning_paths": 0} for stage in CAPS}
    for name, (runtime, cases) in groups.items():
        rows = _partition(source, label_report["partitions"][name])
        routing = runtime[0]
        for count, case in enumerate(cases, 1):
            seed = case["seed"]
            choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
            shortlisted = case["methods"][staged.BASELINE]["probes"]["shortlist"]
            candidates = {row["index"]: row for row in rows[seed]}
            for stage, cap in CAPS.items():
                weights = folds[stage][seed] if name == "historical" else locked[stage]
                decision = sections[name][stage]["decisions"][str(seed)]
                selected = candidates[decision["methods"][FITTED]["selected"]]
                won = _audit_branch(choices, runtime, stage, weights, decision, shortlisted, selected["outcomes"][str(cap)])
                checked[stage]["branches"] += 1
                checked[stage]["winning_paths"] += won
            if count % 25 == 0 or count == len(cases):
                print(f"replayed three fitted branches for {count}/{len(cases)} {name} deals", file=sys.stderr, flush=True)
    return checked


def _verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two separate byte-identical training reports")
    report = json.loads(raw)
    ref = report["inputs"]["locked_readouts"]
    primary, primary_raw = read_file_reference(comparison, ref)
    other, _ = read_file_reference(reproduction, ref)
    if same_file_path(primary, other):
        raise ValueError("expected separate readout lock files")
    verification, _ = read_file_reference(comparison, report["inputs"]["label_verification"])
    manifest, _ = read_file_reference(comparison, report["inputs"]["encoder_manifest"])
    folds = defaultdict(dict)
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        directory = Path(location) / "fit"
        rebuilt = _run(verification, manifest, directory, audit_folds=folds)
        temporary_report = directory / "comparison.json"
        rebuilt["inputs"] = {name: _reference(*read_file_reference(temporary_report, source), comparison)
                             for name, source in rebuilt["inputs"].items() if name != "locked_readouts"}
        rebuilt["inputs"]["locked_readouts"] = _reference(primary, (directory / primary.name).read_bytes(), comparison)
        write_json(temporary_report, rebuilt)
        if temporary_report.read_bytes() != raw or (directory / primary.name).read_bytes() != primary_raw:
            raise ValueError("independent fitting changed the predictions, selected stage or coefficients")
    branches = _audit_branches(report, comparison, folds, json.loads(primary_raw)["stages"])
    stages = list(CAPS)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "readouts": _reference(primary, primary_raw, target), "lock_reproduced_before_observation": True,
            "training_folds_reproduced": len(stages) * len(report["folds"]),
            "fold_predictions_reproduced": sum(len(report["historical"][stage]["decisions"]) for stage in stages),
            "observation_predictions_reproduced": sum(len(group[stage]["decisions"]) for group in report["observed"].values() for stage in stages),
            "live_branches_reproduced": branches, "reserved_deals_used": False}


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
            data = _run(args.verification.resolve(), args.encoder_manifest.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"staged finalist readout fitting failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
