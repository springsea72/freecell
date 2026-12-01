"""Train budget-specific value readouts with four folds grouped by FreeCell deal."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.build_opening_budget_labels import BUDGETS, RANGES, SETTINGS as LABEL_SETTINGS, VERSION
from benchmarks.calibrate_opening_fusion_route import _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
from opening_fusion import fuse_classes, opening_class_ranks, rank_classes
from policy_features import STATE_REMAINING_MOVES_IDX, state_to_features
from trace_io import move_to_dict


EPOCHS = (10, 40)
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.01
TRAINING_SEED = 123
SELECTORS = ("value", "fusion_action", "fusion_value")
FROZEN = ("frozen_value", "frozen_fusion")


def _load_inputs(verification, target):
    proof_raw = verification.read_bytes()
    proof = json.loads(proof_raw)
    manifest_path, raw = read_file_reference(verification, proof["manifest"])
    manifest = json.loads(raw)
    ranges = {name: list(span) for name, span in RANGES.items()}
    if (manifest["version"] != VERSION or manifest["settings"] != LABEL_SETTINGS or manifest["ranges"] != ranges
            or proof["deals"] != 109 or not proof["partition_seed_disjointness_verified"]
            or not proof["byte_identical_reproduction"] or proof["reserved_deals_excluded"] != 50):
        raise ValueError("the verified dataset does not match the budget training split")
    linked = partial(_linked_archive, target=target, summary_key=SUMMARY_KEY)
    selector_path, selector, selector_refs = linked(manifest_path, manifest["inputs"]["selectors"])
    archived = {row["seed"]: row for row in selector["cases"] if not row["first_solved"]}
    if (len(archived) != 109 or [row["seed"] for row in selector["cases"]] != list(range(4651, 5051))):
        raise ValueError("the selector archive does not match the labeled deals")
    frozen_path, frozen_raw = read_file_reference(selector_path, selector["inputs"]["frozen_models"]["frozen_manifest"])
    _check_model_splits(frozen_path, frozen_raw, set(range(4651, 5101)))
    frozen = json.loads(frozen_raw)
    value = action = None
    checkpoints = {}
    for name, expected in CHECKPOINT_DIGESTS.items():
        ref = frozen["checkpoints"][name]
        checkpoint = frozen_path.parent / ref["path"]
        if ref["sha256"] != expected or checkpoint.stat().st_size != ref["size_bytes"]:
            raise ValueError("the checkpoint does not match the frozen scorer")
        bundle, _ = load_checkpoint(checkpoint, "cpu", expected_sha256=expected)
        if any(bundle.metadata["data_split"][key] != seeds for key, seeds in ref["data_split"].items()):
            raise ValueError("the checkpoint uses a different training split")
        if name == "shared_encoder":
            value = bundle
        else:
            action = prepare_legal_move_scorer(bundle, "cpu")
        checkpoints[name] = {**ref, "path": _reference(checkpoint, checkpoint.read_bytes(), target)["path"]}
    refs = {"dataset_manifest": _reference(manifest_path, raw, target),
            "dataset_verification": _reference(verification, proof_raw, target), "selector_archive": selector_refs,
            "frozen_manifest": _reference(frozen_path, frozen_raw, target), "checkpoints": checkpoints}
    return manifest_path, manifest, archived, value, action, refs


def _load_partition(name, manifest_path, manifest, archived, value, scorer, torch):
    partition = manifest["partitions"][name]
    path, _ = read_file_reference(manifest_path, partition["file"])
    rows = defaultdict(list)
    for record in iter_jsonl(path, expected_sha256=partition["file"]["sha256"]):
        rows[record["seed"]].append(record)
    start, end = RANGES[name]
    if (list(rows) != partition["seeds"] or list(rows) != [seed for seed in archived if start <= seed <= end]
            or sum(map(len, rows.values())) != partition["coordinates"]):
        raise ValueError(f"invalid deal coverage for {name}")
    deals = {}
    for seed, records in rows.items():
        board = FreeCellGame(seed=seed)
        legal = board.generate_legal_moves()
        if [(r["opening_index"], r["opening_move"]) for r in records] != list(enumerate(map(move_to_dict, legal), 1)):
            raise ValueError(f"seed {seed}: malformed opening coordinates")
        _, groups, _, action, frozen_value = opening_class_ranks(board, legal, value, scorer, torch)
        order = fuse_classes(action, frozen_value)
        if ([r["symmetry_class"] for r in records] != groups or order != archived[seed]["fused_order"]
                or order[0]["action_representative_index"] != archived[seed]["selected"]["fusion_first_action"]):
            raise ValueError(f"seed {seed}: frozen class ranks differ from the archive")
        features = torch.tensor([state_to_features(row["state"]) for row in records], dtype=torch.float32)
        features[:, STATE_REMAINING_MOVES_IDX] = 0
        with torch.no_grad():
            encodings = value.model.state_encoder(features)
            fixed_scores = value.model.state_value(encodings).flatten().tolist()
        if rank_classes(fixed_scores, groups) != frozen_value:
            raise ValueError(f"seed {seed}: encoded value does not reproduce the frozen ranking")
        weights = Counter(groups)
        deals[seed] = {"rows": records, "groups": groups, "action": action, "features": encodings,
                       "weights": torch.tensor([1 / (len(weights) * weights[group]) for group in groups]),
                       "frozen_value": next(index for rank, index in frozen_value.values() if rank == 1),
                       "frozen_fusion": order[0]["action_representative_index"],
                       "branch_start": archived[seed]["branch_start_expanded"],
                       "original_combo": archived[seed]["original_combo"], "fixed_window": archived[seed]["fixed_window"]}
    return deals


def _winners(deal, budget):
    return [row["opening_index"] for row in deal["rows"] if row["outcomes"][str(budget)]["solved"]]


def _folds(deals):
    low, high = BUDGETS
    cases = sorted(deals)
    first = [seed for seed in cases if _winners(deals[seed], low)]
    second = [seed for seed in cases if seed not in first and _winners(deals[seed], high)]
    rest = [seed for seed in cases if seed not in first and seed not in second]
    if len(first) != 4:
        raise ValueError("the four lower-budget positive deals do not match the training design")
    validation = [sorted((first + second + rest)[index::4]) for index in range(4)]
    return [{"fold": index, "training_seeds": sorted(set(cases) - set(check)), "validation_seeds": check}
            for index, check in enumerate(validation, 1)]


def _fit(initial, deals, seeds, budget, epochs, torch):
    features = torch.cat([deals[seed]["features"] for seed in seeds])
    labels = torch.tensor([float(row["outcomes"][str(budget)]["solved"]) for seed in seeds for row in deals[seed]["rows"]])
    weights = torch.cat([deals[seed]["weights"] for seed in seeds])
    positive = weights[labels == 1].sum()
    negative = weights[labels == 0].sum()
    if not positive > 0 or not negative > 0:
        raise ValueError("training fold must have positive and negative weighted examples")
    weights = torch.where(labels == 1, weights / (2 * positive), weights / (2 * negative))
    head = deepcopy(initial)
    optimizer = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = head(features).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, weight=weights, reduction="sum")
        loss.backward()
        optimizer.step()
    if all(torch.equal(current, frozen) for current, frozen in zip(head.parameters(), initial.parameters(), strict=True)):
        raise ValueError("the budget readout did not learn")
    return head.eval()


def _score(head, deal, torch):
    with torch.inference_mode():
        values = head(deal["features"]).flatten()
        if not torch.isfinite(values).all():
            raise ValueError("the budget readout returned a nonfinite score")
        scores = values.tolist()
    ranked = rank_classes(scores, deal["groups"])
    top = next(index for rank, index in ranked.values() if rank == 1)
    fused = fuse_classes(deal["action"], ranked)[0]
    return scores, {"value": top, "fusion_action": fused["action_representative_index"],
                    "fusion_value": fused["value_representative_index"]}


def _record(deal, budget, index):
    winning = _winners(deal, budget)
    chosen = deal["rows"][index - 1]
    outcome = chosen["outcomes"][str(budget)]
    group = chosen["symmetry_class"]
    return {"index": index, "class": group, "solved": outcome["solved"], "expanded_nodes": outcome["expanded_nodes"],
            "class_has_win": any(deal["groups"][idx - 1] == group for idx in winning)}


def _summarize(deals, choices):
    winners = [seed for seed, row in choices.items() if row["solved"]]
    return {"deals": len(choices), "wins": len(winners), "winning_seeds": winners,
            "class_hits": [seed for seed, row in choices.items() if row["class_has_win"]],
            "missed_within_class": [seed for seed, row in choices.items() if row["class_has_win"] and not row["solved"]],
            "branch_wins": [seed for seed in winners if deals[seed]["branch_start"] is not None],
            "expanded_nodes": sum(row["expanded_nodes"] for row in choices.values())}


def _frozen(deals, budget):
    return {name: {seed: _record(deal, budget, deal[name]) for seed, deal in deals.items()} for name in FROZEN}


def _train_budget(initial, deals, folds, budget, torch):
    baseline = _frozen(deals, budget)
    predicted = {epochs: {} for epochs in EPOCHS}
    for fold in folds:
        for epochs in EPOCHS:
            head = _fit(initial, deals, fold["training_seeds"], budget, epochs, torch)
            for seed in fold["validation_seeds"]:
                scores, choices = _score(head, deals[seed], torch)
                predicted[epochs][seed] = {"scores": scores, "choices": {name: _record(deals[seed], budget, index)
                                                                     for name, index in choices.items()}}
    results = {}
    for epochs, records in predicted.items():
        if records.keys() != deals.keys():
            raise ValueError("out-of-fold predictions do not cover every training deal")
        results[epochs] = {name: _summarize(deals, {seed: records[seed]["choices"][name] for seed in deals}) for name in SELECTORS}
    best = min(((epochs, name) for epochs in EPOCHS for name in SELECTORS), key=lambda pair: (
        -results[pair[0]][pair[1]]["wins"], -len(results[pair[0]][pair[1]]["class_hits"]),
        results[pair[0]][pair[1]]["expanded_nodes"], pair[0], SELECTORS.index(pair[1])))
    head = _fit(initial, deals, sorted(deals), budget, best[0], torch)
    return head, {"frozen_choices": baseline, "predictions": predicted, "summary_by_epochs": results,
                  "frozen_summary": {name: _summarize(deals, choices) for name, choices in baseline.items()},
                  "selected_epochs": best[0], "selected_selector": best[1]}


def _review(head, deals, budget, selector, torch):
    frozen = _frozen(deals, budget)
    decisions = {}
    for seed, deal in deals.items():
        scores, choices = _score(head, deal, torch)
        decisions[seed] = {"scores": scores, "selected": _record(deal, budget, choices[selector])}
    methods = {**frozen, "learned": {seed: row["selected"] for seed, row in decisions.items()}}
    summary = {name: _summarize(deals, choices) for name, choices in methods.items()}
    learned = set(summary["learned"]["winning_seeds"])
    paired = {name: {"baseline_only_seeds": sorted(set(summary[name]["winning_seeds"]) - learned),
                     "learned_only_seeds": sorted(learned - set(summary[name]["winning_seeds"]))} for name in FROZEN}
    return {"summary": summary, "paired": paired, "frozen_choices": frozen, "predictions": decisions}


def _combined(review, deals):
    chosen = {seed: row["selected"] for seed, row in review["predictions"].items()}

    def scores(name):
        return ({seed for seed, deal in deals.items() if deal[name]["solved"]},
                sum(deal[name]["expanded_nodes"] for deal in deals.values()))

    learned, expanded = set(), 0
    for seed, deal in deals.items():
        prefix = deal["branch_start"]
        decision = deal["original_combo"] if prefix is None else chosen[seed]
        expanded += decision["expanded_nodes"] + (prefix or 0)
        if decision["solved"]:
            learned.add(seed)
    output = {}
    for name in ("original_combo", "fixed_window"):
        base, nodes = scores(name)
        output[name] = {"baseline_wins": len(base), "learned_wins": len(learned), "baseline_only_seeds": sorted(base - learned),
                        "learned_only_seeds": sorted(learned - base), "expanded_nodes_delta": expanded - nodes}
    return output


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    target = output / "comparison.json"
    manifest_path, manifest, archived, value, action, refs = _load_inputs(verification, target)
    load = partial(_load_partition, manifest_path=manifest_path, manifest=manifest, archived=archived, value=value,
                   scorer=action, torch=torch)
    training = load("training")
    folds = _folds(training)
    initial = value.model.state_value
    original = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    heads, calibration = {}, {}
    for budget in BUDGETS:
        heads[budget], calibration[budget] = _train_budget(initial, training, folds, budget, torch)
        print(f"frozen selection for {budget} nodes", file=sys.stderr, flush=True)
    review_data = load("review")
    if training.keys() & review_data.keys() or len(training) != 38 or len(review_data) != 71:
        raise ValueError("training and review deals overlap or are incomplete")
    reviews = {budget: _review(heads[budget], review_data, budget, calibration[budget]["selected_selector"], torch) for budget in BUDGETS}
    if any(not torch.equal(tensor, original[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("training modified the frozen checkpoint")
    weights = {budget: {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item(),
                        "selector": calibration[budget]["selected_selector"], "epochs": calibration[budget]["selected_epochs"]}
               for budget, head in heads.items()}
    output.mkdir(parents=True, exist_ok=False)
    head_file = output / "readouts.json"
    write_json(head_file, {"version": 1, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"], "training_seeds": sorted(training),
                           "budgets": weights})
    # The 291 first-stage wins common to every arm in the source are outside the labeled subset.
    return {"inputs": refs, "settings": {"epochs": list(EPOCHS), "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                "training_seed": TRAINING_SEED, "optimizer": "Adam", "loss": "deal_and_class_weighted_balanced_binary_cross_entropy",
                "decision_order": ["wins_descending", "class_hits_descending", "expanded_nodes_ascending", "epochs_ascending", "selector_order"],
                "selectors": list(SELECTORS), "pytorch_version": str(torch.__version__)},
            "folds": folds, "training_seeds": list(training), "review_seeds": list(review_data), "ranges": RANGES,
            "readouts": _reference(head_file, head_file.read_bytes(), target), "calibration": calibration, "review": reviews,
            "review_combination_first_stage_misses": _combined(reviews[BUDGETS[0]], review_data)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the two-budget label dataset")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening budget value training failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
