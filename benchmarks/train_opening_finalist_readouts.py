"""Fit final-choice readouts on the queues actually promoted to the 50-node stage."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_finalist_scores import (
    ADVANCES, CAPS, CONTROL, RESERVED, SETTINGS as SCORE_SETTINGS, _inputs as _score_inputs,
    _summary as _score_summary, _without_value,
)
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.train_opening_pause_budget_values import EPOCHS, SETTINGS as FIT_SETTINGS, TRAINING_SEED, _fit
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import score_pending_openings, state_dict_from_key
from opening_probe_search import PROBE_DEPTH, SECOND_PROBE_NODES
from policy_features import state_to_features


PAIRED = "within_deal_pairwise"
STAGE = str(SECOND_PROBE_NODES)
METHODS = (CONTROL, PAIRED)
SETTINGS = {**{key: FIT_SETTINGS[key] for key in ("epochs", "learning_rate", "weight_decay", "training_seed", "optimizer",
                                                 "initial_head", "pairwise_weighting", "folds")},
            "opening": SCORE_SETTINGS["opening"], "methods": list(METHODS), "feature_stage": SECOND_PROBE_NODES,
            "fold_stratification": "round_robin_by_mixed_outcome_in_each_promotion_group",
            "training_examples": "actual_finalists_at_50_nodes", "tie_break": SCORE_SETTINGS["tie_break"]}


def _inputs(verification, target, torch):
    source, scores, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    count_proof, _ = read_file_reference(source, scores["inputs"]["finalist_counts"]["verification"])
    _, rows, value, scorer, upstream = _score_inputs(count_proof, target, torch)
    cases = scores["cases"]
    deals = [row["seed"] for row in rows]
    if (scores["settings"] != SCORE_SETTINGS or scores["deals"] != deals or [row["seed"] for row in cases] != deals
            or scores["summary"] != _score_summary(cases) or scores["reserved_validation_deals"] != RESERVED
            or set(deals).intersection(RESERVED) or len(deals) != len(set(deals))
            or proof["reserved_validation_deals_used"] is not False or proof["byte_identical_reproduction"] is not True
            or proof["counts"]["baseline_trials_verified"] != len(deals) * len(ADVANCES)):
        raise ValueError("the source is not the verified final score comparison")
    actual = {key: _reference(*read_file_reference(source, ref), target)
              for key, ref in scores["inputs"]["finalist_counts"].items()}
    if actual != upstream["finalist_counts"]:
        raise ValueError("the final score comparison refers to a different finalist count archive")
    return source, rows, cases, value, scorer, {"finalist_scores": refs, **upstream}


def _search(choices, row, name, value, torch, head=None):
    archived = row["methods"][name]
    encoded = None

    def score(stage, nodes):
        nonlocal encoded
        if stage != SECOND_PROBE_NODES:
            return score_pending_openings(nodes, value, torch)
        features = torch.tensor([state_to_features(state_dict_from_key(node.state_key)) for node in nodes], dtype=torch.float32)
        with torch.inference_mode():
            encoded = value.model.state_encoder(features)
            if head is not None:
                return head(encoded).flatten().tolist()
        return score_pending_openings(nodes, value, torch)

    trial, result, selected = _search_two_stage(choices, value, torch, score_nodes=score, advance=ADVANCES[name])
    if (trial["phase"] != "continuation" or trial["selected_limit"] != CAPS[name] or trial["total_node_limit"] != FALLBACK_NODES
            or trial["first_attempts"] != row["first_attempts"]
            or list(map(_without_value, trial["second_attempts"])) != list(map(_without_value, archived["second_attempts"]))
            or encoded is None or len(encoded) != ADVANCES[name]):
        raise ValueError("the final choice did not use the verified probes and budget")
    scores = {entry["index"]: entry["pending"]["value"] for entry in trial["second_attempts"]}
    order = {entry["index"]: index for index, (entry, _, _) in enumerate(choices)}
    ranked = sorted(scores, key=lambda index: (-scores[index], order[index]))
    if not all(map(isfinite, scores.values())) or ranked[0] != trial["selected_index"] or choices[selected][0]["index"] != ranked[0]:
        raise ValueError("the final score order did not select the live queue")
    _check_result(result, row["fixed_cap_searches"][name][str(ranked[0])])
    return trial, result, selected, encoded, {"selected_index": ranked[0], "selection_order": ranked,
                                             "final_scores": scores, "branch_expanded_nodes": trial["branch_expanded_nodes"]}


def _collect(source, rows, cases, value, scorer, torch, target):
    datasets = {name: {} for name in ADVANCES}
    choices = {}
    for row, old in zip(rows, cases, strict=True):
        seed = row["seed"]
        shortlist = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
        if [identity for identity, _, _ in shortlist] != row["shortlist"]:
            raise ValueError(f"seed {seed}: the live shortlist changed")
        choices[seed] = shortlist
        for name in ADVANCES:
            trial, result, _, encoded, frozen = _search(shortlist, row, name, value, torch)
            archived = old["advances"][name]["methods"][CONTROL]
            archived_fields = {**archived, "final_scores": {int(index): score for index, score in archived["final_scores"].items()}}
            if any(archived_fields[key] != field for key, field in frozen.items()):
                raise ValueError(f"seed {seed}: the live frozen choice changed")
            _check_result(result, archived["outcome"])
            outcome = archived["outcome"].copy()
            if result.solved:
                outcome["trace"] = _reference(*read_file_reference(source, outcome["trace"]), target)
            records = [{"index": entry["index"], "outcome": row["fixed_cap_searches"][name][str(entry["index"])]}
                       for entry in trial["second_attempts"]]
            if [entry["index"] for entry in records if entry["outcome"]["solved"]] != old["advances"][name]["winning_finalists"]:
                raise ValueError(f"seed {seed}: the finalist labels changed")
            # Clone outside inference mode so the fixed features can be saved by autograd.
            datasets[name][seed] = {"rows": records, "features": {STAGE: encoded.clone()},
                                    "frozen": {**frozen, "outcome": outcome}}
    return datasets, choices


def _pair_count(deal):
    wins = sum(row["outcome"]["solved"] for row in deal["rows"])
    return wins * (len(deal["rows"]) - wins)


def _folds(datasets, seeds):
    strata = {}
    for seed in seeds:
        signature = tuple(_pair_count(deals[seed]) > 0 for deals in datasets.values())
        strata.setdefault(signature, []).append(seed)
    stratified = [seed for signature in sorted(strata, reverse=True) for seed in strata[signature]]
    folds = []
    for i in range(SETTINGS["folds"]):
        validation = sorted(stratified[i::SETTINGS["folds"]])
        training = sorted(set(seeds).difference(validation))
        mixed = {name: [seed for seed in validation if _pair_count(deals[seed])]
                 for name, deals in datasets.items()}
        if any(not subset or not any(_pair_count(datasets[name][seed]) for seed in training) for name, subset in mixed.items()):
            raise ValueError("each fold needs mixed finalist outcomes on both sides")
        folds.append({"fold": i + 1, "training_seeds": training, "validation_seeds": validation, "validation_mixed_seeds": mixed})
    return folds


def _predict(row, name, choices, deal, value, torch, head, output):
    _, result, chosen, fresh, choice = _search(choices, row, name, value, torch, head)
    with torch.inference_mode():
        predicted = head(deal["features"][STAGE]).flatten().tolist()
    if not torch.equal(fresh, deal["features"][STAGE]) or predicted != list(choice["final_scores"].values()):
        raise ValueError("the learned scores on live finalist queues differ from the held-out features")
    seed = row["seed"]
    trace = output / "traces" / f"seed_{seed:06d}" / f"{name}.json"
    return {**choice, "outcome": _result(result, trace, output, seed, CAPS[name], PROBE_DEPTH, prefix=(choices[chosen][1],))}


def _summary(rows):
    summary = {}
    for name in ADVANCES:
        cases = [(case["seed"], case["advances"][name]) for case in rows]
        control = {seed for seed, case in cases if case["methods"][CONTROL]["outcome"]["solved"]}
        metrics = {"mixed_seeds": [seed for seed, case in cases if case["win_loss_pairs"]],
                   "pairs": sum(case["win_loss_pairs"] for _, case in cases), "methods": {}}
        for method in METHODS:
            allowed = [(seed, case["methods"][method]) for seed, case in cases]
            winners = {seed for seed, decision in allowed if decision["outcome"]["solved"]}
            metrics["methods"][method] = {"winning_seeds": sorted(winners), "added_wins": sorted(winners - control),
                "lost_wins": sorted(control - winners), "branch_expanded_nodes": sum(d["branch_expanded_nodes"] for _, d in allowed)}
        summary[name] = metrics
    return {"deals": len(rows), "advances": summary}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    target = output / "comparison.json"
    source, rows, cases, value, scorer, refs = _inputs(verification, target, torch)
    frozen = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    seeds = [row["seed"] for row in rows]
    datasets, choices = _collect(source, rows, cases, value, scorer, torch, target)
    folds = _folds(datasets, seeds)
    by_seed = {row["seed"]: row for row in rows}
    out_of_fold = {}
    output.mkdir(parents=True, exist_ok=False)
    for fold in folds:
        for seed in fold["validation_seeds"]:
            out_of_fold[seed] = {"seed": seed, "fold": fold["fold"], "advances": {}}
        for name, deals in datasets.items():
            head = _fit(value.model.state_value, deals, fold["training_seeds"], STAGE, PAIRED, torch)
            for seed in fold["validation_seeds"]:
                predicted = _predict(by_seed[seed], name, choices[seed], deals[seed], value, torch, head, output)
                out_of_fold[seed]["advances"][name] = {"win_loss_pairs": _pair_count(deals[seed]),
                    "methods": {CONTROL: deals[seed]["frozen"], PAIRED: predicted}}
        print(f"verified finalist fold {fold['fold']}/{len(folds)}", file=sys.stderr, flush=True)
    if out_of_fold.keys() != by_seed.keys():
        raise ValueError("the folds did not cover each historical deal")

    heads = {name: _fit(value.model.state_value, deals, seeds, STAGE, PAIRED, torch) for name, deals in datasets.items()}
    if any(not torch.equal(tensor, frozen[name]) for name, tensor in value.model.state_dict().items()):
        raise ValueError("training changed the frozen encoder or its original heads")
    readout = output / "readouts.json"
    write_json(readout, {"version": 1, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"], "training_seeds": seeds,
                         "method": PAIRED, "epochs": EPOCHS, "stage": SECOND_PROBE_NODES, "final_caps": CAPS,
                         "heads": {name: {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item()}
                                   for name, head in heads.items()}})
    ordered = [out_of_fold[seed] for seed in seeds]
    return {"inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)}, "deals": seeds,
            "reserved_validation_deals": RESERVED, "folds": folds, "cases": ordered, "summary": _summary(ordered),
            "readouts": _reference(readout, readout.read_bytes(), target)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the final score comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening finalist readout training failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
