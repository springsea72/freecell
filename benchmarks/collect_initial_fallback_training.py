"""Collect fixed-budget opening successor outcomes for a training-only deal range."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import file_fingerprint, manifest_file_reference
from benchmarks.compare_initial_branches import _search
from benchmarks.rank_divergent_successors import _checkpoint_specs
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _load_expected
from benchmarks.verify_initial_single_branch_comparison import _reference
from compare_policy import SPLIT_FIELDS
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, heuristic_successors, second_successor
from solver import DEFAULT_SEARCH_PRIORITY


def _verify_split(diagnostic_path, training, holdout, target):
    diagnostic_data = diagnostic_path.read_bytes()
    diagnostic = json.loads(diagnostic_data)
    confirmation, _ = _read_reference(diagnostic_path, diagnostic["confirmation"])
    proof_path, proof_data = _read_reference(diagnostic_path, diagnostic["verification"])
    proof = json.loads(proof_data)
    verified_confirmation, _ = _read_reference(proof_path, proof["previous_confirmation"])
    previous, _, _, _ = _load_expected(confirmation)
    comparison_path, comparison_data = _read_reference(proof_path, proof["comparison"])
    comparison = json.loads(comparison_data)
    recent = comparison["deals"]
    diagnostic_deals = set(previous) | set(recent)
    if (verified_confirmation.resolve() != confirmation.resolve() or recent != [row["seed"] for row in proof["cases"]]
            or len(diagnostic_deals) != diagnostic["summary"]["total_deals"]):
        raise ValueError("diagnostic source reports have inconsistent deal sets")
    baseline_path, baseline_data = _read_reference(comparison_path, comparison["baseline_report"])
    archive_path, archive_data = _read_reference(baseline_path, json.loads(baseline_data)["source_archive"])
    archive = json.loads(archive_data)
    specs, evaluations, _ = _checkpoint_specs(archive_path, archive, archive["groups"])
    historical_evaluation = set().union(*evaluations.values())
    if {(int(seed), arm) for seed, arms in proof["checkpoints"].items() for arm in arms} != specs.keys():
        raise ValueError("verified checkpoints do not match the historical archive")

    prior = {field: set() for field in SPLIT_FIELDS}
    checkpoints = []
    for (seed, arm), (path, digest) in sorted(specs.items()):
        expected = proof["checkpoints"][str(seed)][arm]
        if (path != (proof_path.parent / expected["path"]).resolve() or digest != expected["sha256"]
                or digest != file_fingerprint(path)[1]):
            raise ValueError(f"checkpoint changed for {seed}, {arm}")
        split = expected["data_split"]
        for field in SPLIT_FIELDS:
            if not isinstance(split[field], list) or any(type(deal) is not int for deal in split[field]):
                raise ValueError(f"invalid archived checkpoint split for {seed}, {arm}, {field}")
            prior[field].update(split[field])
        checkpoints.append({"training_seed": seed, "arm": arm,
                            "path": manifest_file_reference(path, target), "sha256": digest})
    reserved = {"diagnostic_seeds": sorted(diagnostic_deals), "historical_evaluation_seeds": sorted(historical_evaluation),
                **{field: sorted(deals) for field, deals in prior.items()}}
    used = set().union(*reserved.values())
    if set(training) & set(holdout) or (set(training) | set(holdout)) & used:
        raise ValueError("new training or holdout deals overlap another split")
    return {"training_seeds": training, "reserved_holdout_seeds": holdout, "prior_seeds": reserved,
            "checkpoints": checkpoints, "diagnostic": _reference(diagnostic_path, diagnostic_data, target),
            "split_proof": _reference(proof_path, proof_data, target)}


def _collect_case(seed, output_dir):
    board = FreeCellGame(seed=seed)
    trace = output_dir / "traces" / f"seed_{seed:06d}" / "first_stage.json"
    first = _search(seed, board, FIRST_STAGE_NODES, INITIAL_DEPTH, trace, output_dir)
    fallback = None
    if not first["solved"]:
        legal = board.generate_legal_moves()
        fallback = _measure_successors(seed, board, legal, output_dir)
        choice = second_successor(heuristic_successors(board))
        fallback["heuristic_index"] = legal.index(choice[0]) + 1 if choice is not None else None
    return {"seed": seed, "first_stage": first, "fallback": fallback}


def _summarize(cases):
    failures = [row for row in cases if row["fallback"] is not None]
    outcomes = [row["fallback"] for row in failures]
    return {"sampled_deals": len(cases), "first_stage_wins": len(cases) - len(failures),
            "first_stage_failures": len(failures), "legal_successors": sum(len(row["successors"]) for row in outcomes),
            "winning_successors": sum(len(row["solving_indices"]) for row in outcomes),
            "recoverable_seeds": [row["seed"] for row in failures if row["fallback"]["solving_indices"]],
            "comparison_seeds": [row["seed"] for row in failures if 0 < len(row["fallback"]["solving_indices"])
                                 < len(row["fallback"]["successors"])],
            "heuristic_wins": [row["seed"] for row in failures if row["fallback"]["heuristic_index"]
                               in row["fallback"]["solving_indices"]],
            "symmetry_classes": sum(row["symmetry_classes"] for row in outcomes),
            "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in outcomes),
            "mixed_symmetry_seeds": [row["seed"] for row in failures if row["fallback"]["mixed_symmetry_classes"]]}


def run(diagnostic, training, holdout, output_dir):
    target = output_dir / "evidence.json"
    split = _verify_split(diagnostic, training, holdout, target)
    output_dir.mkdir(parents=True, exist_ok=False)
    cases = []
    for index, seed in enumerate(training, 1):
        try:
            cases.append(_collect_case(seed, output_dir))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if index % 10 == 0:
            print(f"collected {index}/{len(training)} training deals", file=sys.stderr, flush=True)
    return {"split": split, "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                                         "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY},
            "summary": _summarize(cases), "cases": cases}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True, help="verified initial fallback sweep report")
    parser.add_argument("--training-range", nargs=2, type=int, metavar=("FIRST", "LAST"), required=True)
    parser.add_argument("--holdout-range", nargs=2, type=int, metavar=("FIRST", "LAST"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    training = list(range(args.training_range[0], args.training_range[1] + 1))
    holdout = list(range(args.holdout_range[0], args.holdout_range[1] + 1))
    if not training or not holdout:
        parser.error("both ranges must contain at least one deal")
    target = args.output_dir / "evidence.json"
    try:
        write_json(target, run(args.diagnostic, training, holdout, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"initial fallback training collection failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
