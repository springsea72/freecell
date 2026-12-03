"""Replay equal-weight terminal rank sums on fixed four-finalist queues."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import train_four_finalist_readout as readout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_fusion import opening_probe_candidates, score_pending_openings


FUSIONS = {"single_plus_readout": readout.SINGLE, "mean_plus_readout": readout.MEAN}
METHODS = (*readout.METHODS, *FUSIONS)
SETTINGS = {"probe_caps": readout.SETTINGS["probe_caps"], "finalists": readout.SETTINGS["finalists"],
            "label_cap": readout.SETTINGS["label_cap"], "tie_break": readout.SETTINGS["tie_break"],
            "methods": list(METHODS), "fusion_components": {name: [control, readout.PAIRED] for name, control in FUSIONS.items()},
            "aggregation": "sum_of_per_deal_ranks", "reuse_frozen_heads": True}


def _inputs(verification, target):
    previous, trained, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    proof, _ = read_file_reference(previous, trained["inputs"]["labels"]["verification"])
    source, partitions, routing, refs = readout._inputs(proof, target)
    path, raw = read_file_reference(previous, trained["readout"])
    weights = json.loads(raw)
    fit, review = [partitions[n]["deals"] for n in ("fit", "review")]
    folds = {row["fold"]: row for row in trained["folds"]}
    heads = {row["fold"]: row for row in weights["fold_heads"]}
    if (trained["reserved_validation_deals"] != readout.dataset.RESERVED or weights["training_seeds"] != fit
            or weights["encoder_sha256"] != refs["frozen_value_checkpoint"]["sha256"]
            or weights["stage"] != int(readout.STAGE) or weights["label_cap"] != readout.dataset.CAP
            or weights["finalist_slots"] != readout.dataset.ADVANCE or weights["method"] != readout.PAIRED
            or receipt["reservation_disjointness_verified"] is not True or receipt["frozen_checkpoint_verified"] is not True
            or receipt["fold_heads_reproduced"] != len(folds) or set(heads) != set(folds)
            or receipt["out_of_fold_trials_reproduced"] != len(fit) * len(readout.METHODS)
            or receipt["frozen_review_trials_reproduced"] != len(review) * len(readout.METHODS)
            or [row["seed"] for row in trained["fit_out_of_fold"]["cases"]] != fit
            or [row["seed"] for row in trained["review"]["cases"]] != review):
        raise ValueError("the fold heads, seed lists or frozen readout differ from the verified training run")
    validation = [seed for fold in folds.values() for seed in fold["validation_seeds"]]
    if (sorted(validation) != fit or any(set(fold["training_seeds"]) != set(fit) - set(fold["validation_seeds"])
                                         for fold in folds.values())
            or any(row["seed"] not in folds[row["fold"]]["validation_seeds"] for row in trained["fit_out_of_fold"]["cases"])):
        raise ValueError("a fold head was assigned a fitted, external or repeated validation deal")
    return previous, source, trained, partitions, routing, weights, {
        "training_comparison": evidence, "readout": _reference(path, raw, target), **refs}


def _rank_sum(indices, left, right, shortlist):
    keys = [str(index) for index in indices]
    if left.keys() != set(keys) or right.keys() != set(keys):
        raise ValueError("the component scores cover different surviving finalists")
    order = {str(index): rank for rank, index in enumerate(shortlist)}
    sums = dict.fromkeys(keys, 0)
    for scores in (left, right):
        ranked = sorted(keys, key=lambda index: (-scores[index], order[index]))
        for rank, index in enumerate(ranked, 1):
            sums[index] += rank
    return sums


def _rebased(source, outcome, target):
    if "trace" not in outcome:
        return outcome
    return {**outcome, "trace": _reference(*read_file_reference(source, outcome["trace"]), target)}


def _case(previous, source, old, deal, models, head, target):
    seed = old["seed"]
    control = readout._evaluate_case(source, seed, deal, models, head, target)
    expected = {name: {**arm, "outcome": _rebased(previous, arm["outcome"], target)} for name, arm in old["methods"].items()}
    if control != {"seed": seed, "promoted_indices": old["promoted_indices"], "methods": expected}:
        raise ValueError("a fixed-head component differs from the verified single, mean or learned trial")
    value, action, torch = models
    choices = opening_probe_candidates(FreeCellGame(seed=seed), value, action, torch)
    shortlist = deal["schedule"]["shortlist"]
    labels = {row["index"]: row for row in deal["rows"]}
    promoted = list(labels)
    if [choice.index for choice in choices] != shortlist or promoted != control["promoted_indices"]:
        raise ValueError("the fused trials changed the original shortlist or finalist inventory")
    methods = control["methods"]
    for name, component in FUSIONS.items():
        left, right = methods[component], methods[readout.PAIRED]
        scores = _rank_sum(promoted, left["scores"], right["scores"], shortlist)

        def score(stage, nodes):
            if stage != readout.dataset.SECOND_NODES:
                return score_pending_openings(nodes, value, torch)
            if len(nodes) != len(promoted):
                raise ValueError("the real finalist search produced a different number of scores")
            return [-scores[str(index)] for index in promoted]

        trial, second = readout._finalist_trial(choices, deal["schedule"], labels, score)
        chosen = choices[trial.chosen].index
        if chosen != min(promoted, key=lambda index: (scores[str(index)], shortlist.index(index))):
            raise ValueError("the live ranked selector chose a different coordinate from the tie rule")
        outcome = labels[chosen]["outcome"]
        _check_result(trial.result, outcome)
        methods[name] = {"selected_index": chosen, "rank_sums": scores,
                         "scored_boards": left["scored_boards"] + right["scored_boards"],
                         "branch_expanded_nodes": trial.expanded, "outcome": _rebased(source, outcome, target)}
    return {**control, **({"fold": old["fold"]} if "fold" in old else {})}


def _summary(rows):
    methods = {name: {
        "winning_seeds": [row["seed"] for row in rows if row["methods"][name]["outcome"]["solved"]],
        "branch_expanded_nodes": sum(row["methods"][name]["branch_expanded_nodes"] for row in rows),
        "scored_boards": sum(row["methods"][name]["scored_boards"] for row in rows),
    } for name in METHODS}
    pairs = {}
    for name in FUSIONS:
        candidate = methods[name]
        pairs[name] = {base: {
            "added_wins": sorted(set(candidate["winning_seeds"]) - set(methods[base]["winning_seeds"])),
            "lost_wins": sorted(set(methods[base]["winning_seeds"]) - set(candidate["winning_seeds"])),
            "expanded_nodes_delta": candidate["branch_expanded_nodes"] - methods[base]["branch_expanded_nodes"],
        } for base in readout.METHODS}
    return {"methods": methods, "fusions_vs": pairs}


def run(verification, target):
    previous, source, trained, partitions, routing, weights, refs = _inputs(verification, target)
    models = routing._opening_models()
    value, _, torch = models
    fold_heads = {entry["fold"]: readout._load_head(value.model.state_value, entry, torch) for entry in weights["fold_heads"]}
    full = readout._load_head(value.model.state_value, weights["final"], torch)
    sections = {}
    for name, part in (("fit_out_of_fold", "fit"), ("review", "review")):
        deals = readout._partition(source, partitions[part], value, torch, name=part)
        rows = [_case(previous, source, old, deals[old["seed"]], models, fold_heads[old["fold"]] if part == "fit" else full, target)
                for old in trained[name]["cases"]]
        sections[name] = {"cases": rows, "summary": _summary(rows)}
        print(f"replayed fixed score components and rank sums on {len(rows)} {name} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "reserved_validation_deals": readout.dataset.RESERVED,
            "folds": trained["folds"], **sections}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical rank-fusion comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["training_comparison"]["verification"])
    if report != run(proof, comparison):
        raise ValueError("the replayed frozen scores, ranks or selected results differ")
    queues, traces = readout._audit_queues(report, comparison)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "original_component_trials_reproduced": sum(len(report[key]["cases"]) for key in ("fit_out_of_fold", "review")) * len(readout.METHODS),
            "out_of_fold_rank_trials_reproduced": len(report["fit_out_of_fold"]["cases"]) * len(FUSIONS),
            "frozen_review_rank_trials_reproduced": len(report["review"]["cases"]) * len(FUSIONS),
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": traces}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified four-finalist linear readout comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            if args.output_dir.exists():
                raise FileExistsError(args.output_dir)
            result = run(args.verification, target)
            args.output_dir.mkdir(parents=True, exist_ok=False)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"four-finalist rank fusion failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
