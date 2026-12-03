"""Select a final-readout override margin inside each outer deal fold."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import train_four_finalist_readout as frozen_readout
from benchmarks import train_matched_finalist_readout as matched
from benchmarks import train_opening_pause_budget_values as training
from benchmarks import train_two_finalist_readout as finalists
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


SINGLE, PAIRED = finalists.SINGLE, finalists.PAIRED
GATES = {"frozen": None, "0.005": 0.005, "0.01": 0.01, "0.02": 0.02, "0.04": 0.04, "0.08": 0.08}
RESERVED = finalists.recent.RESERVED
SETTINGS = {"fitting": finalists.SETTINGS, "gates": GATES, "gap": "best_frozen_score_minus_other_score",
            "comparison": "at_most_gate", "inner_folds": finalists.SETTINGS["folds"],
            "selection_order": ["fewest_lost_wins", "most_added_wins", "fewest_expanded_nodes", "most_conservative_gate"]}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    current, older = (read_file_reference(source, report["inputs"][key]["verification"])[0]
                      for key in ("new_labels", "historical_labels"))
    old, new, routing, refs = finalists._inputs(current, older, source)
    path, raw = read_file_reference(source, report["readout"])
    weights = json.loads(raw)
    fit, review = (report[name] for name in ("fit_out_of_fold", "review"))
    if (report["inputs"] != refs or {key: value for key, value in report["settings"].items() if key != "torch_version"} != finalists.SETTINGS
            or report["reserved_validation_deals"] != RESERVED or fit["summary"] != finalists._summary(fit["cases"])
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["frozen_checkpoint_verified"] is not True or receipt["fold_heads_reproduced"] != len(report["folds"])
            or receipt["out_of_fold_trials_reproduced"] != 2 * len(fit["cases"])
            or receipt["frozen_review_trials_reproduced"] != 2 * len(review["cases"])
            or weights["encoder_sha256"] != refs["frozen_value_checkpoint"]["sha256"]
            or (weights["stage"], weights["label_cap"], weights["finalist_slots"], weights["method"]) != (
                finalists.SETTINGS["feature_stage"], finalists.SETTINGS["label_cap"], finalists.SETTINGS["finalist_slots"], PAIRED)):
        raise ValueError("expected verified frozen readouts with the same fit, review and unused reservation")
    return old, new, routing, report, weights, {"ungated_readout": evidence, "weights": _reference(path, raw, target)}


def _gap(frozen):
    scores = sorted(frozen["scores"].values())
    if len(scores) != 2:
        raise ValueError("the score gate requires exactly two finalist scores")
    return scores[1] - scores[0]


def _permits(gate, frozen):
    threshold = GATES[gate]
    return threshold is not None and _gap(frozen) <= threshold


def _head_choice(deal, head, torch):
    with torch.inference_mode():
        scores = head(deal["features"][finalists.STAGE]).flatten().tolist()
    order = {index: rank for rank, index in enumerate(deal["schedule"]["shortlist"])}
    return max(zip(deal["rows"], scores, strict=True), key=lambda item: (item[1], -order[item[0]["index"]]))[0]


def _grid(rows):
    measured = {}
    for gate in GATES:
        choices = []
        for row in rows:
            frozen = row["methods"][SINGLE]
            permitted = _permits(gate, frozen)
            chosen = row["methods"][PAIRED] if permitted else frozen
            choices.append({"seed": row["seed"], "methods": {SINGLE: frozen, PAIRED: chosen}})
        result = finalists._summary(choices)
        measured[gate] = {"summary": result, "eligible_seeds": [row["seed"] for row in rows if _permits(gate, row["methods"][SINGLE])]}
    return measured


def _pick(grid):
    def key(gate):
        result = grid[gate]["summary"]["learned_vs_frozen"]
        return (len(result["control_only"]), -len(result["candidate_only"]), result["expanded_nodes_delta"], list(GATES).index(gate))

    return min(grid, key=key)


def _inner(outer, manifest, fit, archived, value, torch):
    permitted_seeds = set(outer["training_seeds"])
    held_out = set(outer["validation_seeds"])
    folds = matched._folds([row for row in manifest if row["seed"] in permitted_seeds])
    rows = {}
    for fold in folds:
        train, validation = set(fold["training_seeds"]), set(fold["validation_seeds"])
        if train & validation or train | validation != permitted_seeds or (train | validation).intersection(held_out) or validation.intersection(rows):
            raise ValueError("an inner fold uses the outer validation set or repeats a deal")
        head = training._fit(value.model.state_value, fit, fold["training_seeds"], finalists.STAGE, PAIRED, torch)
        encoded = json.dumps(matched._coefficients(head), sort_keys=True).encode()
        fold["readout_sha256"] = sha256(encoded).hexdigest()
        for seed in fold["validation_seeds"]:
            frozen = archived[seed]["methods"][SINGLE]
            chosen = _head_choice(fit[seed], head, torch)
            outcome = chosen["outcome"]
            branch_expanded = frozen["branch_expanded_nodes"] - frozen["outcome"]["expanded_nodes"] + outcome["expanded_nodes"]
            rows[seed] = {"seed": seed, "methods": {SINGLE: frozen, PAIRED: {
                "selected_index": chosen["index"], "outcome": outcome, "branch_expanded_nodes": branch_expanded}}}
    if rows.keys() != permitted_seeds:
        raise ValueError("inner validation does not cover the outer training deals exactly once")
    grid = _grid([rows[seed] for seed in sorted(rows)])
    return {"fold": outer["fold"], "inner_folds": folds, "gates": grid, "selected_gate": _pick(grid)}


def _rebase_trial(arm, source, target):
    outcome = arm["outcome"]
    if outcome["solved"]:
        outcome = {**outcome, "trace": _reference(*read_file_reference(source, outcome["trace"]), target)}
    return {**arm, "outcome": outcome}


def _evaluate(seed, deal, old, routing, value, head, torch, gate, source, target):
    frozen = old["methods"][SINGLE]
    permitted = _permits(gate, frozen)
    live = finalists._evaluate_case(seed, deal, routing, value, head if GATES[gate] is not None else None, torch, target,
                                    max_frozen_gap=GATES[gate])
    expected = old["methods"][PAIRED] if permitted else frozen
    if (live["promoted_indices"] != old["promoted_indices"] or live["source"] != old["source"]
            or live["methods"][SINGLE] != _rebase_trial(frozen, source, target)
            or live["methods"][PAIRED] != _rebase_trial(expected, source, target)):
        raise ValueError("live guarded scoring changed the archived fixed-budget choices or outcomes")
    return {**live, "gate": gate, "frozen_gap": _gap(frozen), "learning_permitted": permitted}


def _section(rows):
    return {"cases": rows, "summary": finalists._summary(rows), "learning_permitted_seeds": [row["seed"] for row in rows if row["learning_permitted"]]}


def run(verification, target):
    old, (new_source, parts), routing, report, weights, refs = _inputs(verification, target)
    source, _ = read_file_reference(target, refs["ungated_readout"]["report"])
    value, _, torch = routing._opening_models()
    torch.manual_seed(training.TRAINING_SEED)
    checkpoint = {name: tensor.detach().clone() for name, tensor in value.model.state_dict().items()}
    fit = {**finalists._legacy_data(*old, value, torch), **finalists._new_data(new_source, parts["fit"], value, torch, name="fit")}
    manifest = matched._manifest(fit)
    outer = matched._folds(manifest)
    old_folds = report["folds"]
    if (report["fit_manifest"] != manifest or list(fit) != weights["training_seeds"]
            or outer != [{key: row[key] for key in ("fold", "training_seeds", "validation_seeds")} for row in old_folds]
            or [entry["fold"] for entry in weights["fold_heads"]] != [fold["fold"] for fold in outer]):
        raise ValueError("the fit inventory or original outer fold assignments changed")
    raw_fit = {row["seed"]: row for row in report["fit_out_of_fold"]["cases"]}
    if list(raw_fit) != list(fit):
        raise ValueError("the source predictions do not cover the fitting deals exactly")
    calibration, evaluated = [], {}
    for fold, parameters in zip(outer, weights["fold_heads"], strict=True):
        result = _inner(fold, manifest, fit, raw_fit, value, torch)
        calibration.append(result)
        head = frozen_readout._load_head(value.model.state_value, parameters, torch)
        for seed in fold["validation_seeds"]:
            if raw_fit[seed]["fold"] != fold["fold"] or seed in evaluated:
                raise ValueError("an outer validation deal moved folds or was evaluated twice")
            row = _evaluate(seed, fit[seed], raw_fit[seed], routing, value, head, torch, result["selected_gate"], source, target)
            evaluated[seed] = {**row, "fold": fold["fold"]}
        print(f"selected gate {result['selected_gate']} inside fold {fold['fold']} and replayed its outer deals", file=sys.stderr, flush=True)
    final_grid = _grid(list(raw_fit.values()))
    gate = _pick(final_grid)
    fixed_head = frozen_readout._load_head(value.model.state_value, weights["final"], torch)
    print(f"froze gate {gate} from fit-only out-of-fold predictions; now opening the separate review labels", file=sys.stderr, flush=True)
    review = finalists._new_data(new_source, parts["review"], value, torch, name="review")
    raw_review = {row["seed"]: row for row in report["review"]["cases"]}
    if list(review) != list(raw_review) or set(review) & set(fit) or set(review).intersection(RESERVED):
        raise ValueError("the frozen review overlaps fitting data or differs from the archived review order")
    review_rows = [_evaluate(seed, deal, raw_review[seed], routing, value, fixed_head, torch, gate, source, target)
                   for seed, deal in review.items()]
    if any(not torch.equal(tensor, checkpoint[key]) for key, tensor in value.model.state_dict().items()):
        raise ValueError("calibration or evaluation modified the frozen base model")
    return {"inputs": refs, "settings": SETTINGS, "reserved_validation_deals": RESERVED, "outer_calibrations": calibration,
            "fit_out_of_fold": _section([evaluated[seed] for seed in fit]), "final_fit_grid": final_grid, "final_gate": gate,
            "review": {**_section(review_rows), "label_summary": parts["review"]["summary"]}}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical gated readout reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["ungated_readout"]["verification"])
    if report != run(proof, comparison):
        raise ValueError("independent nested calibration, gate choice or live evaluation differs")
    queues, traces = frozen_readout._audit_queues(report, comparison, cap=finalists.SETTINGS["label_cap"])
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "inner_heads_reproduced": sum(len(fold["inner_folds"]) for fold in report["outer_calibrations"]),
            "outer_gate_trials_reproduced": len(report["fit_out_of_fold"]["cases"]) * 2,
            "frozen_review_trials_reproduced": len(report["review"]["cases"]) * 2,
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": traces}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified ungated two-finalist readout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            target = comparison
            result = run(args.verification, target)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"two-finalist score gate calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
