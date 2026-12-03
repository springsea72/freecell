"""Fit a route preference from card states paused at the existing first-stage limit."""

import argparse
from collections import Counter
import json
from math import isfinite, nextafter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_peak_routed_training_deals as peak
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import INITIAL_DEPTH, pending_head
from learned_policy import _import_torch, load_checkpoint
from opening_fusion import state_dict_from_key
from policy_features import state_to_features
from solver import FoundationStats, solve, solve_with_continuation


CURRENT, CONTINUE, MODEL = peak.CURRENT, peak.CONTINUE, peak.MODEL
OLD, NEW = peak.OLD, peak.NEW
INCUMBENT, STATS, QUEUE = "current_window", "stats_readout", "queue_readout"
CANDIDATES = (STATS, QUEUE)
COUNT, EPOCHS, LR, PENALTY = 4, 80, 0.02, 0.10
DATASET = "queue_snapshots.jsonl"
SETTINGS = {"first_stage_nodes": peak.FIRST, "total_nodes": peak.TOTAL, "incumbent": peak.BASELINE, "partners": CURRENT,
            "frontier_prefix": COUNT, "state_summary": "mean_shared_frozen_state_encoding",
            "stats": ["peak_age", "peak_foundation_cards"], "training": "route_exclusive_deals_only",
            "loss": "class_balanced_binary_logistic_with_l2_on_standardized_coordinates",
            "optimizer": "Adam", "epochs": EPOCHS, "learning_rate": LR, "l2": PENALTY,
            "override": "fit_absolute_score_margin_on_training_deals_only_and_keep_every_incumbent_win",
            "historical_gate": "add_a_win_and_retain_all_incumbent_wins_in_both_cohorts",
            "observation_gate": "add_a_win_and_retain_all_actual_observation_wins"}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    if (report["settings"] != peak.SETTINGS or receipt["historical_root_replays"] != 199
            or receipt["live_held_out_model_branches_reproduced"] != 783 or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified historical and additional dual-route label set")
    new_path, new_raw = read_file_reference(source, report["inputs"]["new_routes"]["report"])
    routes = json.loads(new_raw)
    promotion_path, promotion_raw = read_file_reference(new_path, routes["inputs"]["verified_promotion"]["report"])
    folds = json.loads(promotion_raw)["folds"]
    if [f["fold"] for f in folds] != [f["fold"] for f in report["held_out"]["folds"]]:
        raise ValueError("the preserved route results use a different deal split")
    labels_path, labels_raw = read_file_reference(new_path, routes["inputs"]["new_deal_labels"])
    manifest_path, manifest_raw = read_file_reference(labels_path, json.loads(labels_raw)["inputs"]["frozen_manifest"])
    checkpoint_ref = json.loads(manifest_raw)["checkpoints"]["shared_encoder"]
    digest = CHECKPOINT_DIGESTS["shared_encoder"]
    if checkpoint_ref["sha256"] != digest or report["reserved_validation_deals"] != routes["reserved_validation_deals"]:
        raise ValueError("the model reference or held-out reservation changed")
    checkpoint, raw = read_file_reference(manifest_path, checkpoint_ref)
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(123)
    value, _ = load_checkpoint(checkpoint, "cpu", expected_sha256=digest)
    prior = {name: group["cases"] for name, group in routes["observed"].items()}
    return report, prior, folds, value.model, torch, {"verified_routes": reference,
                                                       "promotion_folds": _reference(promotion_path, promotion_raw, target),
                                                       "encoder_checkpoint": _reference(checkpoint, raw, target)}


def _capture(row, *, audit):
    seed = row["seed"]
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    first, queue = solve_with_continuation(board, peak.FIRST, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                           on_pause=pauses.append, pause_frontier_limit=None if audit else COUNT)
    if (queue is None or len(pauses) != 1 or first.expanded_nodes != row["first_stage_expanded"]
            or stats.peak_cards != row["peak_cards"] or first.expanded_nodes - stats.first_peak_expansion != row["peak_age"]):
        raise ValueError(f"the 3,750-node root pause did not match verified routing data on {seed}")
    if audit and solve(board, peak.FIRST, INITIAL_DEPTH, collapse_symmetries=True) != first:
        raise ValueError(f"the first pause is not equivalent to a from-root capped solve on {seed}")
    return _pause_record(seed, first, stats, pauses[0])


def _pause_record(seed, first, stats, pause):
    pending = pending_head(pause)[:COUNT] or (pause.active,)
    return {"seed": seed, "peak_age": first.expanded_nodes - stats.first_peak_expansion,
            "peak_cards": stats.peak_cards, "expanded_nodes": first.expanded_nodes,
            "during_expansion": pause.during_expansion,
            "positions": [{"node_id": node.node_id, "depth": node.depth, "state": state_dict_from_key(node.state_key)} for node in pending]}


def _features(rows, model, torch, *, audit, snapshots):
    captured = [_capture(row, audit=audit) for row in rows]
    snapshots.extend(captured)
    return _encode_snapshots(captured, model, torch)


def _encode_snapshots(snapshots, model, torch):
    result = {name: {} for name in CANDIDATES}
    for snap in snapshots:
        stats = [snap["peak_age"] / peak.FIRST, (snap["peak_cards"] or 0) / 52]
        features = torch.tensor([state_to_features(node["state"]) for node in snap["positions"]], dtype=torch.float32)
        with torch.inference_mode():
            encoding = model.state_encoder(features).mean(dim=0).tolist()
        result[STATS][snap["seed"]] = stats
        result[QUEUE][snap["seed"]] = stats + encoding
    return result


def _truth(row):
    root = row["root"]["solved"]
    model = (row["model"][CURRENT]["outcome"] or {}).get("solved", False)
    if root == model:
        return None
    return CONTINUE if root else MODEL


def _fit(rows, features, torch):
    exclusive = [(row["seed"], label) for row in rows if (label := _truth(row)) is not None]
    if {label for _, label in exclusive} != {CONTINUE, MODEL}:
        raise ValueError("each route fit requires both kinds of exclusive victory in its own training split")
    inputs = torch.tensor([features[seed] for seed, _ in exclusive], dtype=torch.float32)
    target = torch.tensor([label == CONTINUE for _, label in exclusive], dtype=torch.float32)
    center = inputs.mean(dim=0)
    scale = inputs.std(dim=0, unbiased=False).clamp_min(1e-3)
    normalized = (inputs - center) / scale
    weights = torch.where(target == 1, 0.5 / target.sum(), 0.5 / (1 - target).sum())
    head = torch.nn.Linear(inputs.shape[1], 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.Adam(head.parameters(), lr=LR)
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        logits = head(normalized).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, weight=weights, reduction="sum")
        loss = loss + PENALTY * head.weight.square().sum()
        loss.backward()
        optimizer.step()
    return head.eval(), center, scale


def _scores(head, rows, features, torch):
    linear, center, scale = head
    with torch.inference_mode():
        batch = torch.tensor([features[row["seed"]] for row in rows], dtype=torch.float32)
        logits = linear((batch - center) / scale).flatten().tolist()
    if not all(map(isfinite, logits)):
        raise ValueError("the fitted route preference contains nonfinite scores")
    return dict(zip((row["seed"] for row in rows), logits, strict=True))


def _from_score(row, score, margin):
    baseline = peak._decision(row, peak.BASELINE)
    if margin is None or abs(score) < margin or score == 0:
        return baseline
    if score > 0:
        return CONTINUE, row["root"]["solved"]
    return MODEL, (row["model"][CURRENT]["outcome"] or {}).get("solved", False)


def _choose_margin(rows, scores, *, decide=_from_score):
    margins = {0.0, *(nextafter(abs(value), float("inf")) for value in scores.values() if value)}
    qualified = []
    for margin in sorted(margins):
        predictions = {row["seed"]: decide(row, scores[row["seed"]], margin) for row in rows}
        result = peak._summary(rows, predictions)
        if result["added"] and not result["lost"]:
            qualified.append((-len(result["added"]), len(result["route_changes"]), -margin))
    return -min(qualified)[2] if qualified else None


def _fit_rules(rows, features, torch, *, methods=CANDIDATES):
    fits = {}
    for name in methods:
        head = _fit(rows, features[name], torch)
        margin = _choose_margin(rows, _scores(head, rows, features[name], torch))
        fits[name] = head, margin
    return fits


def _predict(rows, fits, features, rule, torch):
    scores = {name: _scores(head, rows, features[name], torch) for name, (head, _) in fits.items()}
    records = {}
    for row in rows:
        seed = row["seed"]
        choices = {INCUMBENT: peak._decision(row, peak.BASELINE),
                   **{name: peak._decision(row, params) for name, params in rule.items()}}
        for name, (_, margin) in fits.items():
            choices[name] = _from_score(row, scores[name][seed], margin)
        records[seed] = {"seed": seed, "truth": _truth(row), "scores": {name: values[seed] for name, values in scores.items()},
                         "decisions": {name: {"route": route, "solved": won} for name, (route, won) in choices.items()}}
    return records


def _summary(rows, records):
    summary = {}
    for name in (INCUMBENT, peak.AGE, peak.PEAK, *CANDIDATES):
        decisions = {seed: (row["decisions"][name]["route"], row["decisions"][name]["solved"]) for seed, row in records.items()}
        summary[name] = peak._summary(rows, decisions)
    for name in CANDIDATES:
        by_class = {route: [row for row in records.values() if row["truth"] == route] for route in (CONTINUE, MODEL)}
        summary[name]["ungated_correct"] = {route: sum((row["scores"][name] > 0 if route == CONTINUE else row["scores"][name] < 0)
                                                       for row in entries) for route, entries in by_class.items()}
        summary[name]["exclusive_deals"] = {route: len(entries) for route, entries in by_class.items()}
    return summary


def _export(fit):
    (head, center, scale), margin = fit
    return {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item(),
            "center": center.tolist(), "scale": scale.tolist(), "margin": margin}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    previous, observations, folds, model, torch, refs = _inputs(proof, target)
    groups = previous["held_out"]["cases"]
    training = [row for name in (OLD, NEW) for row in groups[name]]
    seeds = {row["seed"] for row in training}
    seen = {row["seed"] for rows in observations.values() for row in rows}
    reserved = previous["reserved_validation_deals"]
    if len(seeds) != 261 or len(seen) != 77 or seeds & (seen | set(reserved)) or seen & set(reserved):
        raise ValueError("training, observation and reserved deals are not disjoint")
    frozen = {name: parameter.detach().clone() for name, parameter in model.state_dict().items()}
    snapshots = []
    features = _features(training, model, torch, audit=audit, snapshots=snapshots)
    print(f"captured ordered pending states for {len(training)} training deals", file=sys.stderr, flush=True)
    predictions, fold_details = {}, []
    for fold in folds:
        included = set(fold["historical_training"] + fold["new_training"])
        held = set(fold["historical_validation"] + fold["new_validation"])
        if included & held or (included | held) != seeds or held & predictions.keys():
            raise ValueError("a deal crossed its training and validation fold")
        fitted_on = [row for row in training if row["seed"] in included]
        tested = [row for row in training if row["seed"] in held]
        fits = _fit_rules(fitted_on, features, torch)
        windows = peak._fit_routes(fitted_on, methods=(CURRENT,))
        predictions.update(_predict(tested, fits, features, windows, torch))
        fold_details.append({"fold": fold["fold"], "margins": {name: fit[1] for name, fit in fits.items()}, "windows": windows,
                             "training_exclusive_counts": dict(Counter(label for row in fitted_on if (label := _truth(row)) is not None))})
    if predictions.keys() != seeds:
        raise ValueError("the fitted route predictions did not cover every historical seed once")
    summaries = {name: _summary(rows, {row["seed"]: predictions[row["seed"]] for row in rows}) for name, rows in groups.items()}
    eligible = [name for name in CANDIDATES if not any(summary[name]["lost"] for summary in summaries.values())
                and any(summary[name]["added"] for summary in summaries.values())]
    chosen = min(eligible, default=INCUMBENT, key=lambda name: -sum(len(summary[name]["added"]) for summary in summaries.values()))
    fits = _fit_rules(training, features, torch)
    windows = peak._fit_routes(training, methods=(CURRENT,))
    output.mkdir(parents=True, exist_ok=audit)
    lock = output / "readouts.json"
    write_json(lock, {"chosen": chosen, "eligible": eligible, "readouts": {name: _export(fit) for name, fit in fits.items()}, "windows": windows})
    refs["selection"] = _reference(lock, lock.read_bytes(), target)
    print(f"locked {chosen} before capturing or scoring observation states", file=sys.stderr, flush=True)
    observed = {}
    for key, rows in observations.items():
        encoded = _features(rows, model, torch, audit=audit, snapshots=snapshots)
        records = _predict(rows, fits, encoded, windows, torch)
        observed[key] = {"cases": records, "summary": _summary(rows, records)}
        print(f"captured and scored {len(rows)} held observation pauses for {key}", file=sys.stderr, flush=True)
    dataset = output / DATASET
    write_jsonl(dataset, snapshots)
    refs["snapshots"] = _reference(dataset, dataset.read_bytes(), target)
    if any(not torch.equal(parameter, frozen[name]) for name, parameter in model.state_dict().items()):
        raise ValueError("the route training modified the frozen encoder")
    actual = [group["summary"][chosen] for group in observed.values()]
    return {"settings": SETTINGS, "inputs": refs, "folds": fold_details,
            "out_of_fold": {"cases": predictions, "summary": summaries}, "observed": observed, "selected": chosen,
            "training_pauses": len(training), "observation_pauses": len(seen),
            "captured_positions": sum(len(snap["positions"]) for snap in snapshots), "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": chosen != INCUMBENT and any(result["added"] for result in actual)
            and not any(result["lost"] for result in actual)}


def _audit_switches(comparison, report):
    path, raw = read_file_reference(comparison, report["inputs"]["verified_routes"]["report"])
    paired = json.loads(raw)
    recent_proof, _ = read_file_reference(path, paired["inputs"]["new_routes"]["verification"])
    older, data, _ = peak._inputs(recent_proof, comparison)
    runtimes = data[5]
    archived = {row["seed"]: (name, row) for name, section in paired["held_out"]["cases"].items() for row in section}
    archived.update({row["seed"]: (name, row) for name, group in older["observed"].items() for row in group["cases"]})
    cases = list(report["out_of_fold"]["cases"].values()) + [row for group in report["observed"].values() for row in group["cases"].values()]
    audited = Counter()
    for row in cases:
        seed = row["seed"]
        changed = [(name, decision) for name, decision in row["decisions"].items()
                   if decision["route"] != row["decisions"][INCUMBENT]["route"]]
        if not changed:
            continue
        group, archived_row = archived[seed]
        route = changed[0][1]["route"]
        if route == CONTINUE:
            actual = solve(FreeCellGame(seed=seed), peak.TOTAL, INITIAL_DEPTH, collapse_symmetries=True)
            _check_result(actual, archived_row["root"])
            solved = actual.solved
        else:
            runtime = runtimes[group]
            model = archived_row["model"][CURRENT]
            live = peak.promotion._trial(peak.promotion._choices(seed, runtime), runtime, CURRENT, {}, {model["selected"]: model["outcome"]})
            if live["selected"] != model["selected"] or live["outcome"] != model["outcome"] or live["finalists"] != model["finalists"]:
                raise ValueError(f"the fixed model branch changed during route verification on {seed}")
            solved = live["outcome"]["solved"]
        for name, decision in changed:
            if decision != {"route": route, "solved": solved}:
                raise ValueError(f"the changed route for {name} on {seed} did not reproduce")
            audited[name] += 1
    return dict(audited)


def _verify(comparison, copy, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, copy) or raw != copy.read_bytes():
        raise ValueError("expected separate byte-identical route reports")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_routes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        folder = Path(location)
        rebuilt = _run(proof, folder, audit=True)
        write_json(folder / comparison.name, rebuilt)
        for name in (comparison.name, DATASET, "readouts.json"):
            primary = comparison.parent / name
            twin = copy if name == comparison.name else copy.with_name(name)
            if same_file_path(primary, twin) or primary.read_bytes() != twin.read_bytes() or primary.read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"independent full-frontier captures or folds changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "lock_reproduced_before_observation": True, "matched_folds": len(saved["folds"]),
            "training_pauses_reproduced": saved["training_pauses"], "observation_pauses_reproduced": saved["observation_pauses"],
            "ordered_pending_positions_reproduced": saved["captured_positions"],
            "live_changed_routes_reproduced": _audit_switches(comparison, saved), "reserved_deals_used": False}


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
            if any(same_file_path(target, item) for item in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paused queue route preference failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
