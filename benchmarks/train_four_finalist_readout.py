"""Fit and audit a grouped linear readout for four 30-node finalists."""

import argparse
from collections import defaultdict
from copy import deepcopy
from functools import partial
import json
from math import isclose, isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_four_finalist_pause_labels as dataset
from benchmarks import compare_finalist_frontier_scores as historical
from benchmarks import compare_paired_finalist_frontier as finalists
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_matched_opening_finalist_holdout import _probes
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.train_matched_finalist_readout import _coefficients, _folds, _manifest
from benchmarks.train_opening_finalist_readouts import PAIRED
from benchmarks.train_opening_pause_budget_values import SETTINGS as FIT_SETTINGS, TRAINING_SEED, _fit
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import opening_probe_candidates, score_pending_openings, state_dict_from_key
from opening_probe_search import PROBE_DEPTH, search_opening_probes
from policy_features import state_to_features
from solver import solve
from trace_io import move_to_dict


SINGLE, MEAN = finalists.METHODS
METHODS = (SINGLE, MEAN, PAIRED)
STAGE = str(dataset.SECOND_NODES)
SETTINGS = {
    **{key: FIT_SETTINGS[key] for key in ("epochs", "learning_rate", "weight_decay", "training_seed", "optimizer",
                                         "initial_head", "pairwise_weighting", "folds")},
    "probe_caps": dataset.SETTINGS["probe_caps"], "finalists": dataset.ADVANCE, "label_cap": dataset.CAP, "feature_stage": int(STAGE),
    "methods": list(METHODS), "tie_break": "original_shortlist_order", "stratification": "seed_groups_by_mixed_outcomes",
    "fitting_partition": "fit", "review_after_freeze": True,
}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    fit, review = [report["partitions"][name]["deals"] for name in dataset.PARTITIONS]
    if (report["settings"] != dataset.SETTINGS or report["reserved_validation_deals"] != dataset.RESERVED
            or len(fit) != 49 or len(review) != 25 or fit != sorted(set(fit)) or review != sorted(set(review))
            or set(fit) & set(review) or set(fit + review) & set(dataset.RESERVED)
            or proof["pause_labels_exact_reconstructed"] != 296 or proof["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the verified disjoint four-finalist label partitions")
    # Establish routing from the fitting archive without opening any review labels.
    fit_proof, _ = read_file_reference(source, report["inputs"]["fit_finalists"]["verification"])
    fit_path, fit_report, _ = _archive(fit_proof, target, summary_key="summary_independently_recounted")
    older, _ = read_file_reference(fit_path, fit_report["inputs"]["promotion_holdouts"]["verification"])
    cases, contexts, _ = historical._inputs(older, fit_path)
    routing = contexts[0]
    weight_path, weight_bytes = read_file_reference(source, report["inputs"]["frozen_value_checkpoint"])
    if [case["seed"] for _, case, _ in cases] != fit or not same_file_path(weight_path, routing.value_checkpoint):
        raise ValueError("the fitting seed inventory or frozen encoder differs from the accepted archive")
    return source, report["partitions"], routing, {"labels": evidence,
            "frozen_value_checkpoint": _reference(weight_path, weight_bytes, target)}


def _partition(source, part, value, torch, *, name):
    path, _ = read_file_reference(source, part["labels"])
    labels = list(iter_jsonl(path, expected_sha256=part["labels"]["sha256"]))
    if dataset._summary(labels) != part["summary"]:
        raise ValueError("partition counts or same-deal pairs differ from verification")
    groups = defaultdict(list)
    for label in labels:
        groups[label["seed"]].append(label)
    if list(groups) != part["deals"] or [row["seed"] for row in part["cases"]] != part["deals"]:
        raise ValueError("the finalist partition did not preserve its deal order")
    result = {}
    for row in part["cases"]:
        seed, rows = row["seed"], groups[row["seed"]]
        if (len(rows) != dataset.ADVANCE or [label["index"] for label in rows] != [p["opening_index"] for p in row["second_attempts"]]
                or any(label["snapshot"] is None for label in rows)):
            raise ValueError(f"seed {seed}: expected four actual paused finalist labels in promotion order")
        features = torch.tensor([state_to_features(label["snapshot"]["state"]) for label in rows], dtype=torch.float32)
        with torch.no_grad():
            encoded = value.model.state_encoder(features)
            scores = value.model.state_value(encoded).flatten().tolist()
        if any(not isclose(score, label["frozen_value"], abs_tol=1e-6) for score, label in zip(scores, rows, strict=True)):
            raise ValueError(f"seed {seed}: frozen scores differ from the verified label states")
        result[seed] = {"rows": rows, "features": {STAGE: encoded}, "source": name, "schedule": row}
    return result


def _finalist_trial(choices, old, labels, score, *, pause_scorers=None):
    indices = [choice.index for choice in choices]
    trial = search_opening_probes((choice.board for choice in choices), score, advance=dataset.ADVANCE,
                                  second_probe_nodes=dataset.SECOND_NODES, pause_scorers=pause_scorers)
    if (trial.phase, trial.spent, trial.limit, len(trial.second)) != ("continuation", FALLBACK_NODES, dataset.CAP, dataset.ADVANCE):
        raise ValueError("a readout changed the fixed four-finalist budget or continuation phase")
    first, second = _probes(choices, trial.first), _probes(choices, trial.second)
    if (first != old["first_attempts"] or
            [{**probe, "score": archived["score"]} for probe, archived in zip(second, old["second_attempts"], strict=True)] != old["second_attempts"]):
        raise ValueError("a readout changed the first probe, finalist order or pause counts")
    if any(probe.pending is None or state_dict_from_key(probe.pending.state_key) != labels[indices[probe.position]]["snapshot"]["state"]
           for probe in trial.second):
        raise ValueError("a readout scored a different live queue position from its verified label")
    return trial, second


def _score_head(nodes, encoder, head, torch):
    features = torch.tensor([state_to_features(state_dict_from_key(node.state_key)) for node in nodes], dtype=torch.float32)
    with torch.inference_mode():
        scores = head(encoder(features)).flatten().tolist()
    if not all(map(isfinite, scores)):
        raise ValueError("the fitted readout produced a nonfinite score")
    return scores


def _evaluate_case(source, seed, deal, models, head, target):
    value, action, torch = models
    board = FreeCellGame(seed=seed)
    choices = opening_probe_candidates(board, value, action, torch)
    indices = [choice.index for choice in choices]
    old = deal["schedule"]
    if indices != old["shortlist"]:
        raise ValueError("the four-finalist shortlist differs from the real labeled search")
    labels = {row["index"]: row for row in deal["rows"]}

    def frozen(_stage, nodes):
        return score_pending_openings(nodes, value, torch)

    def learned(stage, nodes):
        if stage != dataset.SECOND_NODES:
            return frozen(stage, nodes)
        return _score_head(nodes, value.model.state_encoder, head, torch)

    methods = {}
    for method in METHODS:
        samples = []
        pause_scorers = {dataset.SECOND_NODES: partial(finalists._finalist_samples, model=value, torch=torch, records=samples)} if method == MEAN else None
        trial, second = _finalist_trial(choices, old, labels, learned if method == PAIRED else frozen, pause_scorers=pause_scorers)
        chosen = choices[trial.chosen].index
        if method == SINGLE and (second, chosen, trial.expanded) != (old["second_attempts"], old["selected_index"], old["branch_expanded_nodes"]):
            raise ValueError("the archived single-board control did not reproduce")
        outcome = labels[chosen]["outcome"]
        _check_result(trial.result, outcome)
        if outcome["solved"]:
            outcome = {**outcome, "trace": _reference(*read_file_reference(source, outcome["trace"]), target)}
        methods[method] = {"selected_index": chosen, "scored_boards": sum(map(len, samples)) if method == MEAN else len(second),
                           "scores": {str(entry["opening_index"]): entry["score"] for entry in second},
                           "branch_expanded_nodes": trial.expanded, "outcome": outcome}
    return {"seed": seed, "promoted_indices": list(labels), "methods": methods}


def _evaluate(source, seeds, deals, models, head, target):
    return [_evaluate_case(source, seed, deals[seed], models, head, target) for seed in seeds]


def _summary(rows):
    methods = {method: {
        "winning_seeds": [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]],
        "branch_expanded_nodes": sum(row["methods"][method]["branch_expanded_nodes"] for row in rows),
        "scored_boards": sum(row["methods"][method]["scored_boards"] for row in rows),
    } for method in METHODS}
    pairs = {}
    for name in (SINGLE, MEAN):
        current, baseline = methods[PAIRED], methods[name]
        wins, base = set(current["winning_seeds"]), set(baseline["winning_seeds"])
        pairs[name] = {"added_wins": sorted(wins - base), "lost_wins": sorted(base - wins),
                       "expanded_nodes_delta": current["branch_expanded_nodes"] - baseline["branch_expanded_nodes"]}
    return {"methods": methods, "learned_vs": pairs}


def _check_review_controls(source, rows, target):
    labels = json.loads(source.read_bytes())
    proof, _ = read_file_reference(source, labels["inputs"]["review_finalists"]["verification"])
    _, previous, _ = _archive(proof, target, summary_key="summary_independently_recounted")
    for row, old in zip(rows, previous["cases"], strict=True):
        if row["seed"] != old["seed"]:
            raise ValueError("the review case differs from the independently established controls")
        for name in (SINGLE, MEAN):
            arm, expected = row["methods"][name], old["four_at_30"][name]
            scores = {str(entry["opening_index"]): entry["score"] for entry in expected["second_attempts"]}
            if (arm["selected_index"], arm["branch_expanded_nodes"], arm["outcome"]["solved"], arm["scored_boards"], arm["scores"]) != (
                    expected["selected_index"], expected["branch_expanded_nodes"], expected["outcome"]["solved"],
                    expected["scored_boards"]["selection"], scores):
                raise ValueError("a frozen review control differs from its verified scores or result")


def _load_head(initial, weights, torch):
    head = deepcopy(initial).eval()
    with torch.no_grad():
        head.weight.copy_(torch.tensor([weights["weight"]], dtype=head.weight.dtype))
        head.bias.copy_(torch.tensor([weights["bias"]], dtype=head.bias.dtype))
    return head


def run(verification, target, *, checking=False):
    source, partitions, routing, refs = _inputs(verification, target)
    models = routing._opening_models()
    value, _, torch = models
    torch.manual_seed(TRAINING_SEED)
    original = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    fit = _partition(source, partitions["fit"], value, torch, name="fit")
    manifest = _manifest(fit)
    folds = _folds(manifest)
    seeds, mixed = set(fit), {row["seed"] for row in manifest if row["pairs"]}
    evaluated, heads = {}, []
    for fold in folds:
        training, validation = set(fold["training_seeds"]), set(fold["validation_seeds"])
        if training & validation or training | validation != seeds or validation.intersection(evaluated):
            raise ValueError("the fold repeats or leaks a fitting deal")
        fold["validation_mixed_deals"] = len(mixed & validation)
        head = _fit(value.model.state_value, fit, fold["training_seeds"], STAGE, PAIRED, torch)
        heads.append({"fold": fold["fold"], **_coefficients(head)})
        for row in _evaluate(source, fold["validation_seeds"], fit, models, head, target):
            evaluated[row["seed"]] = {**row, "fold": fold["fold"]}
        print(f"replayed fold {fold['fold']}/{len(folds)} with real finalist queues", file=sys.stderr, flush=True)
    if evaluated.keys() != seeds:
        raise ValueError("out-of-fold results did not cover the fitting set exactly once")
    final = _fit(value.model.state_value, fit, list(fit), STAGE, PAIRED, torch)
    weight_file = target.parent / "readout.json"
    exported = {"version": 1, "encoder_sha256": refs["frozen_value_checkpoint"]["sha256"], "stage": int(STAGE),
                "label_cap": dataset.CAP, "finalist_slots": dataset.ADVANCE, "method": PAIRED,
                "training_seeds": list(fit), "fold_heads": heads, "final": _coefficients(final)}
    if not checking:
        write_json(weight_file, exported)
    frozen_bytes = weight_file.read_bytes()
    weights = json.loads(frozen_bytes)
    if weights != exported:
        raise ValueError("the persisted readout differs from the deterministic fit")
    head = _load_head(value.model.state_value, weights["final"], torch)
    print("froze the full fitting head; now opening the separate review labels", file=sys.stderr, flush=True)
    review = _partition(source, partitions["review"], value, torch, name="review")
    review_rows = _evaluate(source, list(review), review, models, head, target)
    _check_review_controls(source, review_rows, target)
    if any(not torch.equal(tensor, original[key]) for key, tensor in value.model.state_dict().items()):
        raise ValueError("training or evaluation modified the frozen checkpoint")
    fit_rows = [evaluated[seed] for seed in fit]
    return {"inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)}, "fit_manifest": manifest, "folds": folds,
            "reserved_validation_deals": dataset.RESERVED, "readout": _reference(weight_file, frozen_bytes, target),
            "fit_out_of_fold": {"cases": fit_rows, "summary": _summary(fit_rows)},
            "review": {"cases": review_rows, "summary": _summary(review_rows)}}


def _audit_queues(report, comparison, *, sections=("fit_out_of_fold", "review"), cap=dataset.CAP):
    queues, traces = 0, set()
    for name in sections:
        for row in report[name]["cases"]:
            board = FreeCellGame(seed=row["seed"])
            legal = board.generate_legal_moves()
            fixed = {}
            for result in row["methods"].values():
                index, outcome = result["selected_index"], result["outcome"]
                move = legal[index - 1]
                if index not in fixed:
                    child = board.clone()
                    if not child.apply_move(move):
                        raise ValueError("a selected coordinate is illegal")
                    fixed[index] = solve(child, cap, PROBE_DEPTH, collapse_symmetries=True)
                _check_result(fixed[index], outcome)
                if outcome["solved"]:
                    trace, payload = read_file_reference(comparison, outcome["trace"])
                    if trace.resolve() not in traces:
                        if json.loads(payload)["moves"] != [move_to_dict(move), *outcome["moves"]]:
                            raise ValueError("a selected trace has different moves")
                        _replay_winner(trace, row["seed"], cap, 1,
                                       {**outcome, "opening": move_to_dict(move), "path_length": len(outcome["moves"]) + 1})
                        traces.add(trace.resolve())
            queues += len(fixed)
    return queues, len(traces)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical readout comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["labels"]["verification"])
    weight_path, weights = read_file_reference(comparison, report["readout"])
    copy, copy_bytes = read_file_reference(reproduction, report["readout"])
    if same_file_path(weight_path, copy) or weights != copy_bytes or report != run(verification, comparison, checking=True):
        raise ValueError("independent fitting, frozen weights or live scores differ")
    queues, traces = _audit_queues(report, comparison)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "frozen_checkpoint_verified": True, "fold_heads_reproduced": len(report["folds"]),
            "out_of_fold_trials_reproduced": len(report["fit_out_of_fold"]["cases"]) * len(METHODS),
            "frozen_review_trials_reproduced": len(report["review"]["cases"]) * len(METHODS),
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": traces}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified fit and review 30-node label partitions")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            args.output_dir.mkdir(parents=True, exist_ok=False)
            result = run(args.verification, target)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"four-finalist readout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
