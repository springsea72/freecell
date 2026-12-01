"""Test the fixed 100-node continuation split on new deals 4501–4550."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_initial_opening_value_holdouts import _load_inputs as _load_verified_holdouts
from benchmarks.compare_initial_branches import _search
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_initial_opening_value_holdout import (
    SEARCH_SETTINGS, TRAINING_SEED, _opening_children, _ranked_value_successors,
)
from benchmarks.rank_divergent_successors import _check_split
from benchmarks.time_initial_branch_search import _ranked_branch
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, second_successor
from learned_policy import _import_torch
from solver import solve_with_continuation
from trace_io import move_to_dict


DEALS = list(range(4501, 4551))
CONTINUATION_NODES = 100
BRANCH_NODES = FALLBACK_NODES - CONTINUATION_NODES
CONTINUATION_LIMIT = FIRST_STAGE_NODES + CONTINUATION_NODES
SCHEDULES = {
    "heuristic_full": ("heuristic", FALLBACK_NODES), "value_full": ("value", FALLBACK_NODES),
    "heuristic_split": ("heuristic", BRANCH_NODES), "value_split": ("value", BRANCH_NODES),
}
METHODS = ("direct", *SCHEDULES)
PAIRS = {
    "heuristic_split_vs_full": ("heuristic_full", "heuristic_split"),
    "value_split_vs_full": ("value_full", "value_split"),
    "value_vs_heuristic_full": ("heuristic_full", "value_full"),
    "value_vs_heuristic_split": ("heuristic_split", "value_split"),
}


def _load_inputs(verification, target, torch):
    limits_path, limits, inputs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    candidate = next((row for row in proof["posthoc_continuation_100_then_1150"]
                      if row["opening_method"] == "shared_encoder_value_second"), None)
    if (candidate is None or candidate["continuation_nodes"] != CONTINUATION_NODES or candidate["opening_nodes"] != BRANCH_NODES
            or not proof["summary_independently_recounted"] or proof["winning_paths"] != 34
            or limits["settings"]["first_stage_nodes"] != FIRST_STAGE_NODES or limits["settings"]["opening_nodes"] != FALLBACK_NODES):
        raise ValueError("the source node-limit investigation does not verify the planned split")
    scan_path, scan_data = read_file_reference(limits_path, limits["inputs"]["opening_scan"]["report"])
    scan_proof, receipt = read_file_reference(limits_path, limits["inputs"]["opening_scan"]["verification"])
    checked_scan, checked_data = read_file_reference(scan_proof, json.loads(receipt)["report"])
    if scan_path.resolve() != checked_scan.resolve() or scan_data != checked_data:
        raise ValueError("node-limit and opening-scan evidence disagree")

    scan = json.loads(scan_data)
    second_proof, _ = read_file_reference(scan_path, scan["inputs"]["second_verification"])
    cohorts, bundles, sources = _load_verified_holdouts(second_proof, target, torch)
    for label, (path, _) in zip(("first", "second"), cohorts, strict=True):
        linked, data = read_file_reference(limits_path, limits["inputs"]["comparisons"][label]["report"])
        if linked.resolve() != path.resolve() or _reference(linked, data, target) != sources[f"{label}_comparison"]:
            raise ValueError("node limits and paired holdout use different evaluation reports")

    manifest_path, manifest_data = read_file_reference(scan_path, scan["inputs"]["frozen_manifest"])
    if _reference(manifest_path, manifest_data, target) != sources["frozen_manifest"]:
        raise ValueError("the archived opening rankings use a different frozen manifest")
    manifest = json.loads(manifest_data)
    prior = set(range(3751, 4401))
    for path, _ in cohorts:
        previous = set(json.loads(path.read_bytes())["deals"])
        if prior.intersection(previous):
            raise ValueError("archived evaluation cohorts overlap")
        prior.update(previous)
    evaluation = set(DEALS)
    if (manifest["prior_archived_deals_verified"] != 650 or prior != set(range(3751, 4501))
            or len(evaluation) != 50 or evaluation.intersection(prior)):
        raise ValueError("planned deals overlap earlier evaluations or archive coverage is incomplete")
    for bundle in bundles.values():
        _check_split(bundle.metadata, TRAINING_SEED, evaluation)
    data_manifest, data = read_file_reference(manifest_path, manifest["inputs"]["dataset_manifest"])
    _, evidence = read_file_reference(data_manifest, json.loads(data)["inputs"]["search_evidence"])
    split = json.loads(evidence)["split"]
    earlier = set(split["training_seeds"]) | set().union(*split["prior_seeds"].values())
    if evaluation.intersection(earlier | set(manifest["training"]["training_seeds"])):
        raise ValueError("planned deals overlap training or calibration evidence")
    return bundles["shared_encoder"], len(prior), {**sources, "node_limits": inputs}


def _method(route, outcome, *, index=None, previous_nodes=0):
    return {"route": route, "solved": outcome["solved"], "expanded_nodes": previous_nodes + outcome["expanded_nodes"],
            "fallback_index": index}


def _measure(seed, model, output, torch):
    board = FreeCellGame(seed=seed)
    storage = output / "traces" / f"seed_{seed:06d}"
    direct = _search(seed, board, FIRST_STAGE_NODES + FALLBACK_NODES, INITIAL_DEPTH, storage / "direct.json", output)
    first_result, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    first = _result(first_result, storage / "first_stage.json", output, seed, FIRST_STAGE_NODES)
    row = {"seed": seed, "direct": direct, "first_stage": first, "continuation": None,
           "selected_indices": {}, "branches": [], "methods": {"direct": _method("direct", direct)}}
    methods = row["methods"]
    if first_result.solved:
        methods.update({name: _method("first_stage", first) for name in SCHEDULES})
        return row

    continued_result = first_result if queue is None else queue.resume(CONTINUATION_LIMIT)
    continued = _result(continued_result, storage / "continuation.json", output, seed, CONTINUATION_LIMIT)
    row["continuation"] = continued
    legal = board.generate_legal_moves()
    choices = _ranked_value_successors(board, legal, _opening_children(board, legal), model, torch)
    value = second_successor(choices)
    if value is None:
        raise ValueError("deal has fewer than two distinct opening successors")
    selections = {"heuristic": _ranked_branch(board, None, 2), "value": value}
    row["selected_indices"] = {key: legal.index(move) + 1 for key, (move, _) in selections.items()}
    branches = {}
    for name, (selector, budget) in SCHEDULES.items():
        split = budget == BRANCH_NODES
        if split and continued_result.solved:
            methods[name] = _method("continuation", continued)
            continue
        index = row["selected_indices"][selector]
        cache_key = index, budget
        if cache_key not in branches:
            move, child = selections[selector]
            outcome = _search(seed, child, budget, INITIAL_DEPTH - 1, storage / f"move_{index:03d}_{budget}.json",
                              output, prefix=(move,))
            branches[cache_key] = {"index": index, "node_limit": budget, "move": move_to_dict(move), "outcome": outcome}
        methods[name] = _method("opening", branches[cache_key]["outcome"], index=index,
                                previous_nodes=(continued if split else first)["expanded_nodes"])
    row["branches"] = list(branches.values())
    return row


def run(verification, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, previous, sources = _load_inputs(verification, target, torch)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for seed in DEALS:
        try:
            cases.append(_measure(seed, model, output, torch))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(cases) % 10 == 0:
            print(f"compared {len(cases)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    summary = _summarize(cases, methods=METHODS, pairs=PAIRS)
    attempted = [case for case in cases if case["continuation"] is not None]
    summary["continuation"] = {
        "attempted_seeds": [case["seed"] for case in attempted],
        "solved_seeds": [case["seed"] for case in attempted if case["continuation"]["solved"]],
        "additional_expanded_nodes": sum(case["continuation"]["expanded_nodes"] - case["first_stage"]["expanded_nodes"]
                                         for case in attempted),
    }
    return {"inputs": sources, "prior_archived_deals_verified": previous, "deals": DEALS,
            "settings": {**SEARCH_SETTINGS, "continuation_nodes": CONTINUATION_NODES, "continuation_limit": CONTINUATION_LIMIT,
                         "split_branch_nodes": BRANCH_NODES, "opening_rank": 2, "value_model": "shared_encoder"},
            "summary": summary, "cases": cases}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the node-limit investigation")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening continuation holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
