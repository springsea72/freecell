"""Fit a fixed two-finalist readout with deal-grouped folds and a separate review."""

import argparse
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_matched_finalist_pause_labels as historical
from benchmarks import build_two_finalist_pause_labels as recent
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import train_four_finalist_readout as readout
from benchmarks import train_matched_finalist_readout as matched
from benchmarks import train_opening_pause_budget_values as training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json
from game_model import FreeCellGame
from opening_fusion import state_dict_from_key
from opening_probe_search import ADVANCE, SECOND_PROBE_NODES
from policy_features import state_to_features


SINGLE, PAIRED = FROZEN, "within_deal_pairwise"
STAGE = str(SECOND_PROBE_NODES)
SETTINGS = {**{key: training.SETTINGS[key] for key in ("epochs", "learning_rate", "weight_decay", "training_seed", "optimizer",
                                                      "initial_head", "pairwise_weighting", "folds")},
            "probe_caps": recent.SETTINGS["probe_caps"], "label_cap": recent.CAP, "feature_stage": SECOND_PROBE_NODES,
            "finalist_slots": ADVANCE, "methods": [SINGLE, PAIRED], "tie_break": "original_shortlist_order",
            "stratification": "deal_and_mixed_outcomes_by_source", "review_after_freeze": True}


def _inputs(new_proof, old_proof, target):
    source, new, current = _archive(new_proof, target, summary_key="summary_independently_recounted")
    proof = json.loads(new_proof.read_bytes())
    paired, _ = read_file_reference(source, new["inputs"]["paired_route_values"]["verification"])
    _, routing, groups, refs = recent._inputs(paired, source)
    fit, review = (new["partitions"][name]["deals"] for name in recent.PARTITIONS)
    if (new["inputs"] != refs or new["settings"] != recent.SETTINGS or new["source_deals"] != recent.DEALS
            or new["reserved_validation_deals"] != recent.RESERVED or set(new["partitions"]) != set(recent.PARTITIONS)
            or any(new["partitions"][name]["deals"] != [seed for seed, _ in group] for name, group in groups.items())
            or proof["byte_identical_reproduction"] is not True or proof["reservation_disjointness_verified"] is not True
            or proof["archived_model_trials_reproduced"] != len(fit + review)
            or proof["pause_labels_exact_reconstructed"] != ADVANCE * len(fit + review)):
        raise ValueError("expected the verified fit and review labels at the fixed two-finalist budget")
    old_source, old, older = _archive(old_proof, target, summary_key="summary_independently_recounted")
    old_receipt = json.loads(old_proof.read_bytes())
    older_terminal, _ = read_file_reference(old_source, old["inputs"]["latest_holdout"]["verification"])
    old_cases, contexts, old_refs = historical._inputs(older_terminal, old_source)
    old_seeds = [row["seed"] for _, row in old_cases]
    checkpoint_names = ("value_checkpoint", "action_checkpoint")
    if (old["inputs"] != old_refs or old["settings"] != historical.SETTINGS or old["deals"] != old_seeds
            or [row["seed"] for row in old["cases"]] != old_seeds
            or old_receipt["byte_identical_reproduction"] is not True or old_receipt["reservation_disjointness_verified"] is not True
            or old_receipt["archived_selected_outcomes_checked"] != 2 * len(old_seeds)
            or old_receipt["pause_labels_exact_reconstructed"] != old["summary"]["groups"]["union"]["labels"]
            or any(not same_file_path(getattr(routing, name), getattr(contexts[FROZEN], name)) for name in checkpoint_names)
            or old_seeds + fit + review != sorted(set(old_seeds + fit + review))
            or set(old_seeds + fit + review).intersection(recent.RESERVED)):
        raise ValueError("the historical labels overlap or use different frozen models")
    return (old_source, old, old_cases), (source, new["partitions"]), routing, {
        "historical_labels": older, "new_labels": current,
        "frozen_value_checkpoint": _reference(routing.value_checkpoint, routing.value_checkpoint.read_bytes(), target),
    }


def _encode(seed, labels, scores, value, torch):
    if len(labels) != ADVANCE or any(label["snapshot"] is None for label in labels):
        raise ValueError(f"deal {seed}: expected two actual finalist states")
    features = torch.tensor([state_to_features(label["snapshot"]["state"]) for label in labels], dtype=torch.float32)
    with torch.no_grad():
        encoded = value.model.state_encoder(features)
        frozen = value.model.state_value(encoded).flatten().tolist()
    if any(not isclose(actual, expected, abs_tol=1e-6) for actual, expected in zip(frozen, scores, strict=True)):
        raise ValueError(f"deal {seed}: the snapshot scores disagree with the frozen model")
    return {STAGE: encoded}


def _legacy_data(source, report, cases, value, torch):
    path, _ = read_file_reference(source, report["labels"])
    labels = list(iter_jsonl(path, expected_sha256=report["labels"]["sha256"]))
    if report["summary"] != historical._summary(labels):
        raise ValueError("the historical finalist label summary changed")
    grouped = defaultdict(list)
    for label in labels:
        if FROZEN in label["nominations"]:
            grouped[label["seed"]].append(label)
    if set(grouped) != set(report["deals"]):
        raise ValueError("the historical dataset is missing a frozen first-stage deal")
    result = {}
    for (_, terminal), row in zip(cases, report["cases"], strict=True):
        seed = row["seed"]
        rows = sorted(grouped[seed], key=lambda label: label["nominations"][FROZEN]["promotion_rank"])
        if ([label["index"] for label in rows] != row["methods"][FROZEN]["promoted_indices"]
                or [label["nominations"][FROZEN]["promotion_rank"] for label in rows] != list(range(1, ADVANCE + 1))):
            raise ValueError("the labels are not in the historical frozen promotion order")
        scores = [label["nominations"][FROZEN]["frozen_value"] for label in rows]
        result[seed] = {"rows": rows, "features": _encode(seed, rows, scores, value, torch), "source": "historical",
                        "label_source": source, "schedule": row, "terminal": terminal}
    return result


def _new_data(source, part, value, torch, *, name):
    path, _ = read_file_reference(source, part["labels"])
    labels = list(iter_jsonl(path, expected_sha256=part["labels"]["sha256"]))
    if part["summary"] != recent.labels._summary(labels):
        raise ValueError("the new partition counts or within-deal pairs differ")
    grouped = defaultdict(list)
    for label in labels:
        grouped[label["seed"]].append(label)
    result = {}
    if list(grouped) != part["deals"] or [row["seed"] for row in part["cases"]] != part["deals"]:
        raise ValueError("the new partition changed its deal order")
    for row in part["cases"]:
        seed = row["seed"]
        rows = grouped[seed]
        if [label["index"] for label in rows] != [p["opening_index"] for p in row["second_attempts"]]:
            raise ValueError("the new labels differ from the actual promotion order")
        scores = [label["frozen_value"] for label in rows]
        result[seed] = {"rows": rows, "features": _encode(seed, rows, scores, value, torch), "source": name,
                        "label_source": source, "schedule": row}
    return result


def _check_control(deal, live, choices, search, probes):
    row = deal["schedule"]
    if deal["source"] == "historical":
        terminal = deal["terminal"]
        _check_primary(live, terminal["route"], terminal["first_stage"], terminal["methods"][FROZEN])
        historical._check_probe_archive(terminal, FROZEN, probes["shortlist"], search,
                                        {key: value for key, value in probes.items() if key != "shortlist"})
        old = row["methods"][FROZEN]
        if (old["promoted_indices"] != [choices[probe.position].index for probe in search.second]
                or old["selected_index"] != probes["selected_index"] or old["branch_expanded_nodes"] != search.expanded):
            raise ValueError("the historical frozen model chose a different finalist or search budget")
    else:
        if (any(row[key] != value for key, value in probes.items())
                or row["first_stage"] != splits._first_stage(live.first, live.peak_foundation_cards, live.first_peak_expansion)
                or row["first_stage_expanded_nodes"] != live.first.expanded_nodes
                or row["selected_outcome"] != splits._opening_outcome(live.opening_branch, live.first.expanded_nodes)):
            raise ValueError("the recent frozen model differs from its verified finalist plan or result")


def _evaluate_case(seed, deal, routing, value, head, torch, target, *, max_frozen_gap=None):
    board, methods = FreeCellGame(seed=seed), {}
    labels = {label["index"]: label for label in deal["rows"]}
    probes = None
    for method, scorer in ((SINGLE, None), (PAIRED, head)):
        live, choices, trial = matched._probe(board, routing, scorer, value.model.state_encoder, torch,
                                             should_continue=routes.DECISIONS[routes.MODEL], max_frozen_gap=max_frozen_gap)
        measured = splits._describe_probes(choices, trial)
        if method == SINGLE:
            _check_control(deal, live, choices, trial, measured)
            probes = measured
        elif (measured["shortlist"] != probes["shortlist"] or measured["first_attempts"] != probes["first_attempts"]
                or [{**candidate, "score": original["score"]} for candidate, original in
                    zip(measured["second_attempts"], probes["second_attempts"], strict=True)] != probes["second_attempts"]):
            raise ValueError("the final readout changed the first probes, promotions or pause metrics")
        promoted = [choices[probe.position].index for probe in trial.second]
        if promoted != list(labels) or any(state_dict_from_key(probe.pending.state_key) != labels[index]["snapshot"]["state"]
                                           for index, probe in zip(promoted, trial.second, strict=True)):
            raise ValueError("the evaluated queue positions differ from the verified finalist label states")
        chosen = choices[trial.chosen].index
        outcome = labels[chosen]["outcome"]
        _check_result(trial.result, outcome)
        if outcome["solved"]:
            outcome = {**outcome, "trace": _reference(*read_file_reference(deal["label_source"], outcome["trace"]), target)}
        methods[method] = {"selected_index": chosen, "scores": {str(p["opening_index"]): p["score"] for p in measured["second_attempts"]},
                           "branch_expanded_nodes": trial.expanded, "outcome": outcome}
    return {"seed": seed, "source": deal["source"], "promoted_indices": list(labels), "methods": methods}


def _summary(rows):
    methods = {method: {"winning_seeds": [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]],
                        "branch_expanded_nodes": sum(row["methods"][method]["branch_expanded_nodes"] for row in rows)}
               for method in (SINGLE, PAIRED)}
    base, fitted = methods[SINGLE], methods[PAIRED]
    return {"methods": methods, "learned_vs_frozen": {**_paired(set(fitted["winning_seeds"]), set(base["winning_seeds"])),
            "expanded_nodes_delta": fitted["branch_expanded_nodes"] - base["branch_expanded_nodes"],
            "changed_opening_seeds": [row["seed"] for row in rows if row["methods"][SINGLE]["selected_index"] != row["methods"][PAIRED]["selected_index"]]}}


def run(verification, historical_proof, target, *, checking=False):
    old, (source, partitions), routing, refs = _inputs(verification, historical_proof, target)
    value, _, torch = routing._opening_models()
    torch.manual_seed(training.TRAINING_SEED)
    frozen = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    fit = {**_legacy_data(*old, value, torch), **_new_data(source, partitions["fit"], value, torch, name="fit")}
    manifest = matched._manifest(fit)
    folds = matched._folds(manifest)
    evaluated, heads = {}, []
    for fold in folds:
        train, validation = set(fold["training_seeds"]), set(fold["validation_seeds"])
        if train & validation or train | validation != set(fit) or validation.intersection(evaluated):
            raise ValueError("a training fold repeats or leaks a deal")
        fold["validation_pairs_by_source"] = {name: sum(row["pairs"] for row in manifest
                                                       if row["seed"] in validation and row["source"] == name) for name in ("historical", "fit")}
        head = training._fit(value.model.state_value, fit, fold["training_seeds"], STAGE, PAIRED, torch)
        heads.append({"fold": fold["fold"], **matched._coefficients(head)})
        for seed in fold["validation_seeds"]:
            evaluated[seed] = {**_evaluate_case(seed, fit[seed], routing, value, head, torch, target), "fold": fold["fold"]}
        print(f"replayed fold {fold['fold']}/{len(folds)} with the two actual finalist queues", file=sys.stderr, flush=True)
    if evaluated.keys() != fit.keys():
        raise ValueError("out-of-fold results do not cover each fit deal exactly once")
    final = training._fit(value.model.state_value, fit, list(fit), STAGE, PAIRED, torch)
    exported = {"version": 1, "encoder_sha256": refs["frozen_value_checkpoint"]["sha256"], "stage": SECOND_PROBE_NODES,
                "label_cap": recent.CAP, "finalist_slots": ADVANCE, "method": PAIRED, "training_seeds": list(fit),
                "fold_heads": heads, "final": matched._coefficients(final)}
    weights = target.parent / "readout.json"
    if not checking:
        write_json(weights, exported)
    payload = weights.read_bytes()
    if json.loads(payload) != exported:
        raise ValueError("the stored frozen readout differs from the deterministic fit")
    head = readout._load_head(value.model.state_value, exported["final"], torch)
    print("froze the full fitting head; now opening the separate review labels", file=sys.stderr, flush=True)
    review = _new_data(source, partitions["review"], value, torch, name="review")
    review_rows = [_evaluate_case(seed, deal, routing, value, head, torch, target) for seed, deal in review.items()]
    if any(not torch.equal(tensor, frozen[key]) for key, tensor in value.model.state_dict().items()):
        raise ValueError("training or scoring modified the frozen checkpoint")
    fit_rows = [evaluated[seed] for seed in fit]
    return {"inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)},
            "fit_manifest": manifest, "folds": folds, "reserved_validation_deals": recent.RESERVED,
            "readout": _reference(weights, payload, target), "fit_out_of_fold": {"cases": fit_rows, "summary": _summary(fit_rows)},
            "review": {"cases": review_rows, "summary": _summary(review_rows), "label_summary": partitions["review"]["summary"]}}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical finalist readout comparisons")
    report = json.loads(raw)
    current, older = (read_file_reference(comparison, report["inputs"][name]["verification"])[0]
                      for name in ("new_labels", "historical_labels"))
    path, payload = read_file_reference(comparison, report["readout"])
    copy, copy_payload = read_file_reference(reproduction, report["readout"])
    if same_file_path(path, copy) or payload != copy_payload or report != run(current, older, comparison, checking=True):
        raise ValueError("independent fitting, frozen weights or live finalist evaluations differ")
    queues, traces = readout._audit_queues(report, comparison, cap=recent.CAP)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "frozen_checkpoint_verified": True, "fold_heads_reproduced": len(report["folds"]),
            "out_of_fold_trials_reproduced": len(report["fit_out_of_fold"]["cases"]) * 2,
            "frozen_review_trials_reproduced": len(report["review"]["cases"]) * 2,
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": traces, "byte_identical_files": 2}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, nargs=2, metavar=("NEW_LABELS", "HISTORICAL_LABELS"))
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            target = comparison
            result = run(*args.verification, target)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"two-finalist readout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
