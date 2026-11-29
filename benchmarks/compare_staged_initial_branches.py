"""Compare staged initial-board searches with an equal-budget direct-search report."""

import argparse
import json
import sys
from pathlib import Path

from artifact_integrity import manifest_file_reference
from benchmarks.compare_heuristic_branches import BRANCH_BUDGET, BRANCH_DEPTH
from benchmarks.compare_initial_branches import _measure_branches, _search
from benchmarks.policy_divergence_search import MAX_DEPTH, STAGED_BRANCH_BUDGET, STAGED_DIRECT_BUDGET, STAGED_TOTAL_BUDGET
from benchmarks.rank_divergent_successors import _checkpoint_specs, _fingerprint, _load_scorers, _paired
from benchmarks.search_all_divergent_successors import _read_reference
from compare_policy import ARMS
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from learned_policy import _import_torch
from solver import DEFAULT_SEARCH_PRIORITY


def _validate_choices(fallback, baseline, training_seeds):
    if fallback["heuristic"]["indices"] != baseline["heuristic"]["indices"]:
        raise ValueError("heuristic branch choices differ from the baseline")
    for training in training_seeds:
        current = fallback["choices_by_training_seed"][training]["combined"]
        expected = baseline["choices_by_training_seed"][str(training)]["combined"]
        if any(current[arm]["indices"] != expected[arm]["indices"] for arm in ARMS):
            raise ValueError(f"model branch choices differ from the baseline for training seed {training}")
    prior_branches = {branch["index"]: branch for branch in baseline["successors"]}
    for branch in fallback["successors"]:
        prior = prior_branches[branch["index"]]
        if any(branch[key] != prior[key] for key in ("move", "symmetry_class")):
            raise ValueError("selected branch does not match the archived move or coordinates")


def _measure_deal(baseline, training_seeds, scorers, output_dir, *, first_budget=STAGED_DIRECT_BUDGET):
    seed = baseline["seed"]
    board = FreeCellGame(seed=seed)
    storage = output_dir / "traces" / f"seed_{seed:06d}"
    first = _search(seed, board, first_budget, MAX_DEPTH, storage / "first_stage.json", output_dir)
    fallback = None
    if not first["solved"]:
        fallback = _measure_branches(
            seed, board, training_seeds, scorers, output_dir, budget=STAGED_BRANCH_BUDGET, scoring=("combined",),
        )
        _validate_choices(fallback, baseline, training_seeds)
    direct = {key: baseline["direct"][key] for key in ("solved", "expanded_nodes")}
    return {"seed": seed, "baseline_direct": direct, "first_stage": first, "fallback": fallback}


def _totals(outcomes):
    return {"solved": sum(row["solved"] for row in outcomes), "expanded_nodes": sum(row["expanded_nodes"] for row in outcomes)}


def _summarize_strategy(cases, select):
    rows = []
    for row in cases:
        first = row["first_stage"]
        fallback = select(row["fallback"]) if row["fallback"] is not None else None
        outcome = _totals([first, fallback] if fallback is not None else [first])
        outcome["solved"] = bool(outcome["solved"])
        rows.append({"seed": row["seed"], "baseline_direct": row["baseline_direct"], "outcome": outcome, "fallback": fallback})
    fallbacks = [row["fallback"] for row in rows if row["fallback"] is not None]
    return {
        **_totals([row["outcome"] for row in rows]),
        "fallback": {"attempted": len(fallbacks), **_totals(fallbacks), "solved_seeds": [
            row["seed"] for row in rows if row["fallback"] and row["fallback"]["solved"]
        ]},
        "coverage_vs_direct": _paired(rows, lambda row: row["baseline_direct"], lambda row: row["outcome"]),
        "direct_only_seeds": [row["seed"] for row in rows if row["baseline_direct"]["solved"] and not row["outcome"]["solved"]],
        "staged_only_seeds": [row["seed"] for row in rows if row["outcome"]["solved"] and not row["baseline_direct"]["solved"]],
    }


def _ranked_branch_outcome(fallback, choice, rank):
    if rank is None:
        return choice
    indices = choice["indices"]
    if len(indices) < rank:
        return None
    index = indices[rank - 1]
    return next(branch["outcome"] for branch in fallback["successors"] if branch["index"] == index)


def _summarize_policies(cases, training_seeds, *, rank=None):
    return {
        "heuristic": _summarize_strategy(cases, lambda fallback: _ranked_branch_outcome(fallback, fallback["heuristic"], rank)),
        "by_training_seed": {training: {arm: _summarize_strategy(
            cases, lambda fallback: _ranked_branch_outcome(
                fallback, fallback["choices_by_training_seed"][training]["combined"][arm], rank,
            ),
        ) for arm in ARMS} for training in training_seeds},
    }


def _summarize(cases, training_seeds, *, single_branch=False):
    summary = {
        "deals": len(cases), "baseline_direct": _totals([row["baseline_direct"] for row in cases]),
        "first_stage": {**_totals([row["first_stage"] for row in cases]),
                        "solved_seeds": [row["seed"] for row in cases if row["first_stage"]["solved"]]},
    }
    if single_branch:
        summary["by_fallback_rank"] = {rank: _summarize_policies(cases, training_seeds, rank=rank) for rank in (1, 2)}
    else:
        summary.update(_summarize_policies(cases, training_seeds))
    return summary


def run(comparison_path, output_dir, *, single_branch=False):
    payload = comparison_path.read_bytes()
    baseline = json.loads(payload)
    settings = {"direct_nodes": STAGED_TOTAL_BUDGET, "direct_depth": MAX_DEPTH, "nodes_per_branch": BRANCH_BUDGET,
                "branch_depth": BRANCH_DEPTH, "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}
    if any(baseline["settings"].get(key) != value for key, value in settings.items()):
        raise ValueError("incompatible initial comparison search settings")
    seeds = baseline["deals"]
    if (not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds)
            or [row["seed"] for row in baseline["cases"]] != seeds):
        raise ValueError("baseline cases do not match their unique deal seeds")
    archive_path, archive_payload = _read_reference(comparison_path, baseline["source_archive"])
    archive = json.loads(archive_payload)
    specs, evaluations, _ = _checkpoint_specs(archive_path, archive, archive["groups"])
    torch = _import_torch()
    torch.set_num_threads(1)
    target = output_dir / "comparison.json"
    scorers, checkpoints = _load_scorers(specs, {seed: prior | set(seeds) for seed, prior in evaluations.items()}, target)
    training_seeds = sorted(checkpoints)
    if set(baseline["checkpoints"]) != {str(seed) for seed in training_seeds}:
        raise ValueError("baseline uses a different set of training seeds")
    for seed in training_seeds:
        for arm in ARMS:
            if checkpoints[seed][arm]["sha256"] != baseline["checkpoints"][str(seed)][arm]["sha256"]:
                raise ValueError(f"baseline checkpoint differs for {seed}, {arm}")
    direct_totals = _totals([row["direct"] for row in baseline["cases"]])
    if direct_totals != baseline["summary"]["direct"]:
        raise ValueError("baseline direct-search counts disagree with its cases")

    output_dir.mkdir(parents=True, exist_ok=False)
    first_budget = STAGED_TOTAL_BUDGET - STAGED_BRANCH_BUDGET if single_branch else STAGED_DIRECT_BUDGET
    cases = [_measure_deal(row, training_seeds, scorers, output_dir, first_budget=first_budget) for row in baseline["cases"]]
    run_settings = {"total_nodes": STAGED_TOTAL_BUDGET, "first_stage_nodes": first_budget, "first_stage_depth": MAX_DEPTH,
                    "nodes_per_branch": STAGED_BRANCH_BUDGET, "branch_depth": BRANCH_DEPTH,
                    "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True,
                    "model_scoring": "combined", "device": "cpu", "pytorch_version": str(torch.__version__),
                    "pytorch_threads": torch.get_num_threads()}
    if single_branch:
        run_settings.update(fallback_branches_per_strategy=1, fallback_ranks=[1, 2])
    return {
        "baseline_report": {"path": manifest_file_reference(comparison_path, target), **_fingerprint(payload)},
        "settings": run_settings, "checkpoints": checkpoints, "deals": seeds, "cases": cases,
        "summary": _summarize(cases, training_seeds, single_branch=single_branch),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True, help="Report from compare_initial_branches")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the comparison and traces")
    parser.add_argument("--single-branch", action="store_true", help="Use 3,750 first-stage nodes and compare fallback ranks separately")
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.comparison, args.output_dir, single_branch=args.single_branch))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"staged initial comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
