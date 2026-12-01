"""Test frozen action and successor value rankings on reserved deals 4351–4400."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_initial_fallback_state_value import CHECKPOINT, _successor_values
from benchmarks.compare_initial_fallback_holdout import _load_frozen, _search_selected_deal, _summarize
from benchmarks.compare_initial_fallback_value_holdout import _previous_evaluations
from benchmarks.time_initial_branch_search import _ranked_branch
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, distinct_successors, ranked_successors,
)
from learned_policy import _import_torch, load_checkpoint
from solver import DEFAULT_SEARCH_PRIORITY


DEALS = list(range(4351, 4401))
PREVIOUS_COHORT = "initial_fallback_value_holdout_4301_4350"
STAGED_METHODS = ("heuristic", "action_first", "action_second", "value_first", "value_second")
METHODS = ("direct", *STAGED_METHODS)
PAIRS = {
    "value_at_first": ("action_first", "value_first"),
    "value_at_second": ("action_second", "value_second"),
    "second_for_action": ("action_first", "action_second"),
    "second_for_value": ("value_first", "value_second"),
}


def _load_inputs(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    diagnosis_path, diagnosis_data = read_file_reference(verification, proof["report"])
    diagnosis = json.loads(diagnosis_data)
    archive_root = verification.parent.parent
    previous, sources = _previous_evaluations(archive_root, target)
    previous_proof_path = archive_root / PREVIOUS_COHORT / "verification.json"
    previous_proof_data = previous_proof_path.read_bytes()
    prior_path, prior_data = read_file_reference(previous_proof_path, json.loads(previous_proof_data)["report"])
    prior = json.loads(prior_data)
    previous_deals = list(range(4301, 4351))
    if prior["deals"] != previous_deals or [row["seed"] for row in prior["cases"]] != previous_deals:
        raise ValueError("the verified 4301–4350 comparison has a different deal list")
    previous.update(previous_deals)
    if previous != set(range(3751, 4351)) or previous.intersection(DEALS):
        raise ValueError("new deals overlap earlier evaluations or the prior archive is incomplete")
    sources[PREVIOUS_COHORT] = {"report": _reference(prior_path, prior_data, target),
                                "verification": _reference(previous_proof_path, previous_proof_data, target)}

    training_proof, _ = read_file_reference(prior_path, prior["training_verification"])
    _, scorers, checkpoints, manifest, training = _load_frozen(
        training_proof, target, model_names=(CHECKPOINT,), evaluation_deals=DEALS,
    )
    frozen = checkpoints[CHECKPOINT]
    diagnosed = diagnosis["inputs"]["checkpoint"]
    fields = ("sha256", "size_bytes", "value_loss_weight", "data_split")
    if any(frozen[field] != archived[field]
           for archived in (diagnosed, prior["checkpoints"][CHECKPOINT]) for field in fields):
        raise ValueError("frozen checkpoint differs from the preceding comparison or diagnosis")
    bundle, _ = load_checkpoint(target.parent / frozen["path"], "cpu", expected_sha256=frozen["sha256"])
    return scorers[CHECKPOINT], bundle, {
        "training_manifest": manifest, "training_verification": training,
        "checkpoint": frozen, "prior_evaluations": sources, "prior_archived_deal_count": len(previous),
        "diagnosis": _reference(diagnosis_path, diagnosis_data, target),
        "diagnosis_verification": _reference(verification, proof_data, target),
    }


def _choose_branches(board, action_scorer, bundle, torch):
    yield "heuristic", _ranked_branch(board, None, 2)
    action = ranked_successors(board, action_scorer)
    yield "action_first", next(action)
    yield "action_second", next(action)

    legal = board.generate_legal_moves()
    children = []
    for move in legal:
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError("generated opening move is illegal")
        children.append(child)
    values = _successor_values(children, bundle, torch)
    order = sorted(range(len(legal)), key=values.__getitem__, reverse=True)
    value = distinct_successors(board, (legal[index] for index in order))
    yield "value_first", next(value)
    yield "value_second", next(value)


def run(verification, output_dir):
    target = output_dir / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    action_scorer, bundle, sources = _load_inputs(verification, target)

    def choose_branches(board):
        return _choose_branches(board, action_scorer, bundle, torch)

    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_search_selected_deal(seed, output_dir, STAGED_METHODS, choose_branches))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {
        "inputs": sources, "deals": DEALS,
        "settings": {
            "direct_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
            "nodes_per_fallback": FALLBACK_NODES, "direct_depth": INITIAL_DEPTH, "fallback_depth": INITIAL_DEPTH - 1,
            "heuristic_rank": 2, "action_scoring": "combined", "action_ranks": [1, 2],
            "value_scoring": "successor_state_value", "value_ranks": [1, 2], "value_ties": "legal_move_order",
            "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
            "pytorch_version": str(torch.__version__), "torch_threads": 1,
        },
        "summary": _summarize(rows, methods=METHODS, pairs=PAIRS), "cases": rows,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"initial fallback state value holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
