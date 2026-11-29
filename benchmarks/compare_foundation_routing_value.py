"""Compare the two frozen value-loss settings on the 100-deal report's model branches."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_foundation_routing_holdout import _record, _settings, _summarize
from benchmarks.compare_foundation_routing_pooled import _check_outcome
from benchmarks.compare_initial_fallback_holdout import _load_frozen
from benchmarks.time_initial_branch_search import _ranked_branch
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, FOUNDATION_CONTINUATION_THRESHOLD, INITIAL_DEPTH
from learned_policy import _import_torch
from learned_policy_eval import _reranked_score
from solver import solve
from trace_io import move_to_dict


CONTROL, VALUE = MODELS = ("original_no_value", "original_value")
DEALS = list(range(3851, 3951))
MATCHED_TRAINING_FIELDS = (
    "batch_size", "comparison_datasets", "comparison_loss_weight", "comparison_samples", "device", "epochs",
    "hidden_size", "lr", "model_type", "progress_loss_weight", "samples", "supervision", "train_samples",
    "validation_samples", "validation_seed_file", "winning_set_loss_weight",
)


def _load_inputs(pooled_verification, training_verification, target):
    pooled_path, pooled, pooled_refs = _verified_report(pooled_verification, target)
    reserved, scorers, checkpoints, manifest, training_proof = _load_frozen(training_verification, target)
    models = {name: checkpoints[name] for name in MODELS}
    _, manifest_data = read_file_reference(target, manifest)
    manifest_path = target.parent / manifest["path"]
    design = json.loads(manifest_data)
    _, evidence_data = read_file_reference(manifest_path, design["inputs"]["search_evidence"])
    split = json.loads(evidence_data)["split"]
    used_deals = set(reserved) | set(split["training_seeds"]) | set().union(*split["prior_seeds"].values())
    for checkpoint in models.values():
        used_deals.update(set().union(*checkpoint["data_split"].values()))

    if (pooled["deals"] != DEALS or [row["seed"] for row in pooled["cases"]] != DEALS
            or pooled["rule"]["threshold"] != FOUNDATION_CONTINUATION_THRESHOLD
            or pooled["settings"] != _settings(pooled["settings"]["pytorch_version"])
            or pooled["summary"] != _summarize(pooled["cases"])
            or pooled["checkpoint"]["sha256"] != models[CONTROL]["sha256"]
            or pooled["inputs"]["frozen"]["training_manifest"]["sha256"] != manifest["sha256"]
            or used_deals.intersection(DEALS)):
        raise ValueError("pooled comparison differs from the frozen model or overlaps training and validation deals")

    training_runs = [json.loads(read_file_reference(target, models[name]["training"])[1]) for name in MODELS]
    before, after = training_runs
    split_fields = ("train_seeds", "comparison_train_seeds", "validation_seeds")
    if (any(before[key] != after[key] for key in MATCHED_TRAINING_FIELDS)
            or any(before["data_split"][key] != after["data_split"][key] for key in split_fields)
            or before["value_draws"] != 0 or after["value_draws"] <= 0
            or models[CONTROL]["value_loss_weight"] != 0 or models[VALUE]["value_loss_weight"] != 0.1):
        raise ValueError("original model pair differs from the matched value-loss ablation")

    return pooled_path, pooled, scorers, models, {
        "pooled": pooled_refs, "training_manifest": manifest, "training_verification": training_proof,
    }


def _select(board, legal, scorer):
    scored = []

    def capture(game, moves, *, state_key):
        scored.extend(scorer(game, moves, state_key=state_key))
        if [move for move, _ in scored] != legal or any(not isfinite(score) for _, score in scored):
            raise ValueError("model scores do not match the legal moves in generation order")
        return scored

    move, child = _ranked_branch(board, capture, 2)
    return move, child, dict(scored)


def _measure(row, pooled_path, scorers, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    legal = board.generate_legal_moves()
    first_expanded = row["first_stage_expanded_nodes"]
    methods, scores, children = {}, {}, {}
    for name in MODELS:
        move, child, scores[name] = _select(board, legal, scorers[name])
        children[name] = symmetric_state_key(child.state_key())
        result = solve(child, max_nodes=FALLBACK_NODES, max_depth=INITIAL_DEPTH - 1, collapse_symmetries=True)
        methods[name] = _record(seed, name, "model_branch", result, output, FALLBACK_NODES,
                                opening=move, earlier_expanded=first_expanded)
    archived = row["methods"]["foundation_routed"]
    actual = methods[CONTROL]
    if (actual["opening_move"] != archived["opening_move"]
            or actual["total_expanded_nodes"] != archived["total_expanded_nodes"]):
        raise ValueError("control opening or cumulative expansion count differs from the pooled report")
    _check_outcome(actual["outcome"], archived["outcome"], output, pooled_path)

    actions = [{"move": move_to_dict(move), "raw_scores": {name: scores[name][move] for name in MODELS},
                "combined_scores": {name: _reranked_score(board, move, scores[name][move]) for name in MODELS}}
               for move in legal]
    return {"seed": seed, "first_stage_expanded_nodes": first_expanded,
            "peak_foundation_cards": row["peak_foundation_cards"], "actions": actions, "methods": methods,
            "selected_symmetry_class_changed": children[CONTROL] != children[VALUE]}


def _paired(rows, *, total):
    methods = {}
    for name in MODELS:
        methods[name] = {
            "solved_seeds": [seed for seed, arms in rows if arms[name]["outcome"]["solved"]],
            "expanded_nodes": sum(arms[name]["total_expanded_nodes"] if total else arms[name]["outcome"]["expanded_nodes"]
                                  for _, arms in rows),
        }
    control_wins, value_wins = (set(methods[name]["solved_seeds"]) for name in MODELS)
    return {"deals": len(rows), "methods": methods,
            "control_only_seeds": sorted(control_wins - value_wins), "value_only_seeds": sorted(value_wins - control_wins),
            "solved_delta": len(value_wins) - len(control_wins),
            "expanded_nodes_delta": methods[VALUE]["expanded_nodes"] - methods[CONTROL]["expanded_nodes"]}


def _summarize_scores(rows):
    changed_raw = [row["seed"] for row in rows if any(action["raw_scores"][CONTROL] != action["raw_scores"][VALUE]
                                                    for action in row["actions"])]
    actions = [action for row in rows for action in row["actions"]]
    return {
        "legal_actions": len(actions), "deals_with_raw_score_changes": changed_raw,
        "changed_raw_scores": sum(action["raw_scores"][CONTROL] != action["raw_scores"][VALUE] for action in actions),
        "changed_combined_scores": sum(action["combined_scores"][CONTROL] != action["combined_scores"][VALUE]
                                       for action in actions),
        "selected_move_changed_seeds": [row["seed"] for row in rows
                                        if row["methods"][CONTROL]["opening_move"] != row["methods"][VALUE]["opening_move"]],
        "selected_symmetry_class_changed_seeds": [row["seed"] for row in rows if row["selected_symmetry_class_changed"]],
    }


def run(pooled_verification, training_verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    pooled_path, pooled, scorers, models, inputs = _load_inputs(
        pooled_verification, training_verification, output / "comparison.json",
    )
    selected = [row for row in pooled["cases"] if row["methods"]["foundation_routed"]["route"] == "model_branch"]
    if (len(selected) != 31
            or any(row["first_stage_solved"] or row["peak_foundation_cards"] >= FOUNDATION_CONTINUATION_THRESHOLD
                   for row in selected)):
        raise ValueError("expected the 31 original model-branch decisions under the frozen rule")
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for row in selected:
        try:
            cases.append(_measure(row, pooled_path, scorers, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc

    by_seed = {row["seed"]: row["methods"] for row in cases}
    full = []
    for row in pooled["cases"]:
        seed = row["seed"]
        original = row["methods"]["foundation_routed"]
        full.append((seed, by_seed.get(seed, {CONTROL: original, VALUE: original})))
    summary = {
        "scores": _summarize_scores(cases), "model_branches": _paired(list(by_seed.items()), total=False),
        "pooled": _paired(full, total=True),
        "batches": [_paired(full[:50], total=True), _paired(full[50:], total=True)],
    }
    if (summary["pooled"]["methods"][CONTROL]["solved_seeds"]
            != pooled["summary"]["methods"]["foundation_routed"]["solved_seeds"]
            or summary["pooled"]["methods"][CONTROL]["expanded_nodes"]
            != pooled["summary"]["methods"]["foundation_routed"]["expanded_nodes"]):
        raise ValueError("paired control differs from the full frozen-rule comparison")
    return {"inputs": inputs, "checkpoints": models, "deals": DEALS,
            "settings": {**_settings(str(torch.__version__)), "fallback_rank": 2, "fallback_depth": INITIAL_DEPTH - 1},
            "rule": pooled["rule"], "model_branch_deals": list(by_seed), "cases": cases, "summary": summary}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-verification", type=Path, required=True)
    parser.add_argument("--training-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.pooled_verification, args.training_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"value-loss comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
