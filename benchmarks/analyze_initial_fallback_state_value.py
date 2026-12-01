"""Compare successor state values with the frozen model's opening action scores."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks.analyze_initial_fallback_holdout import _rank_in_order
from benchmarks.analyze_initial_fallback_value_holdout import _diagnose_ranking
from benchmarks.rank_divergent_successors import _check_split
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from learned_policy import MODEL_TYPE, _import_torch, load_checkpoint, prepare_legal_move_scorer, state_value_scores_from_output
from learned_policy_eval import _reranked_score
from policy_features import MOVE_FEATURE_SIZE, state_to_features
from trace_io import move_from_dict


CHECKPOINT = "original_value"
METHODS = ("action_combined", "successor_value")
PAIR_FIELDS = ("wins_higher", "ties", "losses_higher")


def _load_inputs(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, data = read_file_reference(verification, proof["report"])
    report = json.loads(data)
    _, previous = read_file_reference(source, report["inputs"]["comparison"])
    holdout = json.loads(previous)
    rows = report["cases"]
    deals = [row["seed"] for row in rows]
    failures = [row["seed"] for row in holdout["cases"] if not row["first_stage"]["solved"]]
    if (deals != report["deals"] or deals != failures or proof["deals"] != len(deals)
            or not proof["byte_identical_reproduction"] or not proof["independently_recounted_summary"]
            or proof["independent_opening_searches"] != sum(len(row["successors"]) for row in rows)
            or proof["winning_traces_verified"] != sum(len(row["solving_indices"]) for row in rows)
            or report["settings"]["nodes_per_successor"] != 1250
            or report["settings"]["model_scoring"] != "combined"):
        raise ValueError("successors do not match the verified opening outcomes")
    archived = report["checkpoints"][CHECKPOINT]
    prior = holdout["checkpoints"][CHECKPOINT]
    fields = ("sha256", "size_bytes", "value_loss_weight", "data_split")
    if any(archived[key] != prior[key] for key in fields) or archived["value_loss_weight"] != 0.1:
        raise ValueError("value checkpoint differs from the verified action comparison")
    path = source.parent / archived["path"]
    if path.stat().st_size != archived["size_bytes"]:
        raise ValueError("value checkpoint size changed")
    torch = _import_torch()
    torch.set_num_threads(1)
    bundle, digest = load_checkpoint(path, device="cpu", expected_sha256=archived["sha256"])
    split = _check_split(bundle.metadata, 123, set(holdout["deals"]))
    if (bundle.metadata["model_type"] != MODEL_TYPE or bundle.metadata["value_loss_weight"] != 0.1
            or split != archived["data_split"]):
        raise ValueError("value checkpoint metadata does not match the verified comparison")
    model = {"path": manifest_file_reference(path, target), "sha256": digest, "size_bytes": archived["size_bytes"],
             "value_loss_weight": 0.1, "data_split": split}
    return rows, bundle, torch, {
        "checkpoint": model, "successors": _reference(source, data, target),
        "verification": _reference(verification, proof_data, target),
    }


def _successor_values(children, bundle, torch):
    inputs = torch.tensor(
        [state_to_features(state_to_dict(child)) + [0.0] * MOVE_FEATURE_SIZE for child in children],
        dtype=torch.float32, device=bundle.device,
    )
    with torch.inference_mode():
        scores = state_value_scores_from_output(bundle.model(inputs))
        if scores is None:
            raise ValueError("checkpoint does not produce state values")
        values = scores.cpu().tolist()
    if len(values) != len(children) or any(not isfinite(value) for value in values):
        raise ValueError("checkpoint returned invalid successor state values")
    return values


def _pairwise(indices, scores, winning):
    wins = [scores[index] for index in indices if index in winning]
    losses = [scores[index] for index in indices if index not in winning]
    higher = ties = lower = 0
    for good in wins:
        for bad in losses:
            higher += good > bad
            ties += good == bad
            lower += good < bad
    return dict(zip(PAIR_FIELDS, (higher, ties, lower), strict=True))


def _scored_ranking(successors, scores, winning):
    order = sorted(scores, key=scores.__getitem__, reverse=True)
    result = _diagnose_ranking(_rank_in_order(successors, order), winning)
    retained = [row["index"] for row in result["ranks"] if row["deduplicated_rank"] is not None]
    return {**result, "pairs_by_coordinate": _pairwise(order, scores, winning),
            "pairs_by_representative": _pairwise(retained, scores, winning)}


def _measure(case, bundle, scorer, torch):
    result = _measure_rankings(case, bundle, scorer, torch)
    archived = case["rankings"][CHECKPOINT]
    if any(result["rankings"]["action_combined"][key] != expected for key, expected in archived.items()):
        raise ValueError("action ranking differs from the verified frozen-model ranking")
    return result


def _measure_rankings(case, bundle, scorer, torch):
    board = FreeCellGame(seed=case["seed"])
    legal = board.generate_legal_moves()
    successors = case["successors"]
    if [move_from_dict(row["move"]) for row in successors] != legal:
        raise ValueError("archived coordinates differ from the legal openings")
    classes, children = {}, []
    for index, (move, row) in enumerate(zip(legal, successors, strict=True), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError("archived opening is illegal")
        identity = symmetric_state_key(child.state_key())
        group = classes.setdefault(identity, len(classes) + 1)
        if row["index"] != index or row["symmetry_class"] != group:
            raise ValueError("archived symmetry classes differ from the live openings")
        children.append(child)

    winning = {row["index"] for row in successors if row["outcome"]["solved"]}
    if sorted(winning) != case["solving_indices"]:
        raise ValueError("archived winning indices differ from their outcomes")
    raw = scorer(board, legal, state_key=board.state_key())
    if [move for move, _ in raw] != legal or any(not isfinite(score) for _, score in raw):
        raise ValueError("action scorer did not return every legal opening in order")
    action_scores = [_reranked_score(board, move, score) for move, score in raw]
    values = _successor_values(children, bundle, torch)
    scores = {method: dict(enumerate(numbers, 1)) for method, numbers in zip(METHODS, (action_scores, values), strict=True)}
    rankings = {method: _scored_ranking(successors, score, winning) for method, score in scores.items()}
    candidates = [{"index": row["index"], "move": row["move"], "symmetry_class": row["symmetry_class"],
                   "solved": row["index"] in winning, "action_score": raw[row["index"] - 1][1],
                   "combined_score": action_scores[row["index"] - 1], "successor_value": values[row["index"] - 1]}
                  for row in successors]
    group_by_index = {row["index"]: row["symmetry_class"] for row in successors}
    mixed = []
    for group in case["mixed_symmetry_classes"]:
        representatives = {
            method: next(row["index"] for row in result["ranks"] if row["deduplicated_rank"] is not None
                         and group_by_index[row["index"]] == group)
            for method, result in rankings.items()
        }
        mixed.append({"symmetry_class": group,
                      "winning_indices": sorted(index for index in winning if group_by_index[index] == group),
                      "representatives": {method: {"index": index, "solved": index in winning}
                                          for method, index in representatives.items()}})
    return {"seed": case["seed"], "solving_indices": sorted(winning), "candidates": candidates,
            "rankings": rankings, "mixed_symmetry_classes": mixed}


def _pairwise_summary(rankings, field):
    totals = {key: sum(rank[field][key] for rank in rankings) for key in PAIR_FIELDS}
    total = sum(totals.values())
    per_deal = []
    for rank in rankings:
        pairs = rank[field]
        count = sum(pairs.values())
        if count:
            per_deal.append((pairs["wins_higher"] + 0.5 * pairs["ties"]) / count)
    return {**totals, "pairs": total,
            "pair_weighted_agreement": (totals["wins_higher"] + 0.5 * totals["ties"]) / total if total else None,
            "mean_deal_agreement": sum(per_deal) / len(per_deal) if per_deal else None,
            "deals_with_comparable_pairs": len(per_deal)}


def _summarize(rows):
    recoverable = [row for row in rows if row["solving_indices"]]
    methods = {}
    for method in METHODS:
        rankings = [row["rankings"][method] for row in rows]
        methods[method] = {
            "coordinate_second_wins": [row["seed"] for row in rows if row["rankings"][method]["second_coordinate_solved"]],
            "deduplicated_second_wins": [row["seed"] for row in rows if row["rankings"][method]["selected_solved"]],
            "no_winning_representative_seeds": [
                row["seed"] for row in recoverable if row["rankings"][method]["first_deduplicated_win_rank"] is None],
            "pairs_by_coordinate": _pairwise_summary(rankings, "pairs_by_coordinate"),
            "pairs_by_representative": _pairwise_summary(rankings, "pairs_by_representative"),
        }
    return {
        "deals": len(rows), "openings": sum(len(row["candidates"]) for row in rows),
        "winning_openings": sum(len(row["solving_indices"]) for row in rows),
        "recoverable_seeds": [row["seed"] for row in recoverable],
        "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
        "methods": methods,
    }


def run(verification, target):
    cases, bundle, torch, inputs = _load_inputs(verification, target)
    scorer = prepare_legal_move_scorer(bundle)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(case, bundle, scorer, torch))
        except (IndexError, KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    return {
        "inputs": inputs,
        "settings": {"action_scoring": "combined", "successor_scoring": "state_value_output",
                     "label_node_budget": 1250, "tie_order": "legal_move_order",
                     "pytorch_version": str(torch.__version__), "torch_threads": 1},
        "cases": rows, "summary": _summarize(rows),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists")
        write_json(args.output, run(args.verification, args.output))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening state value analysis failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
