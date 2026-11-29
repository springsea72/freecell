"""Compare frozen opening ranks 2 and 7 prospectively on new deals 3951–4000."""

import argparse
from itertools import islice
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_foundation_routing_holdout import TOTAL_NODES, _record, _settings, _summarize
from benchmarks.compare_foundation_routing_pooled import _same_references
from benchmarks.compare_foundation_routing_value import CONTROL, MODELS
from benchmarks.compare_initial_fallback_holdout import _load_frozen
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_fallback_foundation import _load_rule
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, FOUNDATION_CONTINUATION_THRESHOLD, INITIAL_DEPTH,
    ranked_successors, solve_staged_initial,
)
from learned_policy import _import_torch
from solver import FoundationStats, solve, solve_with_continuation


DEALS = list(range(3951, 4001))
RANKS = (2, 7)
SELECTORS = {f"{model}_rank_{rank}": (model, rank) for model in MODELS for rank in RANKS}
METHODS = ("direct", "heuristic_staged", *SELECTORS)


def _linked_report(source, references, target):
    proof, _ = read_file_reference(source, references["verification"])
    path, report, resolved = _verified_report(proof, target)
    if not _same_references(references, resolved):
        raise ValueError("linked report does not match its verification")
    return path, report, resolved


def _load_inputs(calibration, diagnostic, target):
    old_deals, rule, _, control, frozen = _load_rule(calibration, target, extra_evaluation_deals=DEALS)
    diagnostic_path, prior_diagnostic, diagnostic_refs = _verified_report(diagnostic, target)
    value_path, value, value_refs = _linked_report(diagnostic_path, prior_diagnostic["inputs"]["value_comparison"], target)
    _, pooled, pooled_refs = _linked_report(value_path, value["inputs"]["pooled"], target)
    training, _ = read_file_reference(value_path, value["inputs"]["training_verification"])
    _, scorers, checkpoints, manifest, training_ref = _load_frozen(training, target)
    models = {name: checkpoints[name] for name in MODELS}
    historical = set(old_deals) | set(value["deals"]) | set(pooled["deals"]) | set(prior_diagnostic["deals"])
    for model in models.values():
        historical.update(set().union(*model["data_split"].values()))

    prior_settings = prior_diagnostic["settings"]
    if (historical.intersection(DEALS) or len(pooled["deals"]) != 100 or len(prior_diagnostic["deals"]) != 30
            or pooled["deals"] != value["deals"] or not set(prior_diagnostic["deals"]) <= set(pooled["deals"])
            or not _same_references(prior_diagnostic["inputs"]["pooled"], pooled_refs)
            or not _same_references(pooled["inputs"]["frozen"], frozen)
            or rule != pooled["rule"] or rule != value["rule"] or rule["threshold"] != FOUNDATION_CONTINUATION_THRESHOLD
            or manifest["sha256"] != frozen["training_manifest"]["sha256"]
            or control["sha256"] != models[CONTROL]["sha256"]
            or any(models[name]["sha256"] != value["checkpoints"][name]["sha256"] for name in MODELS)
            or prior_settings["fallback_rank"] != RANKS[0] or prior_settings["nodes_per_successor"] != FALLBACK_NODES
            or prior_settings["successor_depth"] != INITIAL_DEPTH - 1
            or prior_settings["model_scoring"] != "combined" or not prior_settings["collapse_symmetries"]):
        raise ValueError("prospective deals overlap prior sources or the frozen diagnostic settings changed")
    return rule, scorers, models, {"frozen": frozen, "diagnostic": diagnostic_refs, "value_comparison": value_refs,
                                   "pooled": pooled_refs, "training_verification": training_ref}


def _rank_branches(seed, board, first, scorers, output):
    choices = {}
    for model in MODELS:
        ranked = list(islice(ranked_successors(board, scorers[model]), RANKS[-1]))
        if len(ranked) < RANKS[-1]:
            raise ValueError(f"{model} has fewer than {RANKS[-1]} distinct legal successors")
        choices[model] = ranked

    indices = {move: index for index, move in enumerate(board.generate_legal_moves(), 1)}
    records = {}
    results = {}
    for name, (model, rank) in SELECTORS.items():
        move, child = choices[model][rank - 1]
        if move not in records:
            measured = solve(child, FALLBACK_NODES, INITIAL_DEPTH - 1, collapse_symmetries=True)
            records[move] = _record(seed, f"routed_move_{indices[move]:03d}", "model_branch", measured, output,
                                    FALLBACK_NODES, opening=move, earlier_expanded=first.expanded_nodes)
        results[name] = records[move]
    return results


def _measure(seed, scorers, output):
    board = FreeCellGame(seed=seed)
    direct = solve(board, TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats)
    peak = stats.peak_cards
    heuristic_first, move, branch = solve_staged_initial(board)
    if heuristic_first != first:
        raise ValueError("heuristic and routed searches have different first-stage results")

    methods = {"direct": _record(seed, "direct", "direct", direct, output, TOTAL_NODES)}
    if branch is None:
        methods["heuristic_staged"] = _record(seed, "heuristic_staged", "first_stage", first, output, FIRST_STAGE_NODES)
    else:
        methods["heuristic_staged"] = _record(
            seed, "heuristic_staged", "heuristic_branch", branch, output, FALLBACK_NODES,
            opening=move, earlier_expanded=first.expanded_nodes,
        )

    if first.solved or queue is None:
        routed = _record(seed, "routed_first_stage", "first_stage", first, output, FIRST_STAGE_NODES)
        methods.update(dict.fromkeys(SELECTORS, routed))
    elif peak is not None and peak >= FOUNDATION_CONTINUATION_THRESHOLD:
        continued = queue.resume(TOTAL_NODES)
        if continued != direct:
            raise ValueError("continuation differs from direct search")
        routed = _record(seed, "routed_continuation", "continuation", continued, output, TOTAL_NODES)
        methods.update(dict.fromkeys(SELECTORS, routed))
    else:
        del queue
        methods.update(_rank_branches(seed, board, first, scorers, output))
    return {"seed": seed, "first_stage_solved": first.solved, "first_stage_expanded_nodes": first.expanded_nodes,
            "peak_foundation_cards": peak, "methods": methods}


def run(calibration, diagnostic, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    rule, scorers, models, inputs = _load_inputs(calibration, diagnostic, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, scorers, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    summary = _summarize(rows, method_names=METHODS, routed_method=f"{CONTROL}_rank_2")
    return {"deals": DEALS, "inputs": inputs, "checkpoints": models, "rule": rule, "cases": rows, "summary": summary,
            "settings": {**_settings(str(torch.__version__)), "fallback_depth": INITIAL_DEPTH - 1,
                         "model_selectors": {name: {"model": model, "rank": rank} for name, (model, rank) in SELECTORS.items()}}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--diagnostic-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.calibration_verification, args.diagnostic_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError, StopIteration) as exc:
        print(f"prospective rank comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
