"""Evaluate the frozen foundation threshold on its unused 50 deals."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.calibrate_initial_fallback_foundation import CONTINUATION, MODEL, VALIDATION_DEALS, _load_cases
from benchmarks.compare_initial_fallback_budget import _observed, _result
from benchmarks.compare_initial_fallback_holdout import _load_frozen
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.time_initial_branch_search import _ranked_branch
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


ROUTING = "foundation_threshold"
METHODS = (CONTINUATION, MODEL, ROUTING)
TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES


def _load_rule(verification, target, *, extra_evaluation_deals=()):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    calibration_path, calibration_data = _read_reference(verification, proof["report"])
    calibration = json.loads(calibration_data)
    deals = list(VALIDATION_DEALS)
    rule = calibration["rule"]
    expected = {"signal": "peak_foundation_cards_among_first_stage_expansions", "threshold": 30,
                "at_or_above": CONTINUATION, "below": MODEL,
                "selection_order": ["most_solved", "fewest_extra_expanded_nodes", "highest_threshold"]}
    if (rule != expected or calibration["selected"]["threshold"] != rule["threshold"]
            or proof["threshold"] != rule["threshold"] or calibration["validation_deals"] != deals
            or proof["reserved_validation_deals_used"] or not proof["byte_identical_reproduction"]
            or proof["verified_thresholds"] != 54 or proof["verified_peak_counts"] != 28):
        raise ValueError("verification does not establish the frozen threshold on unused deals")
    budget_proof, _ = _read_reference(calibration_path, calibration["inputs"]["verification"])
    budget_path, cases, digest, budget_refs = _load_cases(budget_proof, target)
    if (budget_refs["comparison"]["sha256"] != calibration["inputs"]["comparison"]["sha256"]
            or digest != calibration["model_checkpoint_sha256"]
            or [case["seed"] for (_, case, _), _ in cases] != [case["seed"] for case in calibration["cases"]]):
        raise ValueError("calibration archive and model digest do not match the verified cases")

    budget = json.loads(budget_path.read_bytes())
    historical = set()
    reports = []
    for batch in budget["sources"]:
        path, data = _read_reference(budget_path, batch["report"])
        archive = json.loads(data)
        historical.update(archive["deals"])
        reports.append((path, archive))
    before, holdout = reports[0]
    frozen, _ = _read_reference(before, holdout["training_verification"])
    reserved, scorers, checkpoints, manifest, _ = _load_frozen(frozen, target)
    training_path, manifest_data = _read_reference(before, holdout["training_manifest"])
    training = json.loads(manifest_data)
    _, evidence_data = _read_reference(training_path, training["inputs"]["search_evidence"])
    split = json.loads(evidence_data)["split"]
    historical.update(reserved)
    historical.update(split["training_seeds"])
    historical.update(set().union(*split["prior_seeds"].values()))
    checkpoint = checkpoints[MODEL]
    historical.update(set().union(*checkpoint["data_split"].values()))
    if (set(deals) & historical or checkpoint["sha256"] != digest
            or manifest["sha256"] != holdout["training_manifest"]["sha256"]):
        raise ValueError("evaluation deals overlap or the frozen checkpoint changed")
    if set(extra_evaluation_deals) & (historical | set(deals)):
        raise ValueError("additional evaluation deals overlap the frozen search history")
    return deals, rule, scorers[MODEL], checkpoint, {
        "calibration": _reference(calibration_path, calibration_data, target),
        "calibration_verification": _reference(verification, proof_data, target), "training_manifest": manifest,
    }


def _measure(seed, threshold, scorer, output_dir):
    board = FreeCellGame(seed=seed)
    storage = output_dir / "traces" / f"seed_{seed:06d}"
    first, continuation = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    first_outcome = _result(first, storage / "first_stage.json", output_dir, seed, FIRST_STAGE_NODES)
    common = {"solved": first.solved, "expanded_nodes": first.expanded_nodes}
    if first.solved:
        return {"seed": seed, "first_stage": first_outcome, "selected": "first_stage",
                "methods": {method: common for method in METHODS}}
    if continuation is None:
        raise ValueError("failed first stage did not preserve its search queue")
    observed, states = _observed(board, FIRST_STAGE_NODES)
    if observed != first:
        raise ValueError("observed search differs from the resumable first stage")
    peak = max(sum(len(pile) for pile in state[2]) for state in states)
    resumed = continuation.resume(TOTAL_NODES)
    direct = solve(board, TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    if resumed != direct:
        raise ValueError("original queue continuation differs from direct search")
    continued = _result(resumed, storage / "continuation.json", output_dir, seed, TOTAL_NODES)
    move, child = _ranked_branch(board, scorer, 2)
    index = board.generate_legal_moves().index(move) + 1
    branch = solve(child, FALLBACK_NODES, INITIAL_DEPTH - 1, collapse_symmetries=True)
    branch_outcome = _result(branch, storage / f"move_{index:03d}.json", output_dir, seed, FALLBACK_NODES, INITIAL_DEPTH - 1, prefix=(move,))
    selected = CONTINUATION if peak >= threshold else MODEL
    methods = {CONTINUATION: {"solved": resumed.solved, "expanded_nodes": resumed.expanded_nodes},
               MODEL: {"solved": branch.solved, "expanded_nodes": first.expanded_nodes + branch.expanded_nodes}}
    return {"seed": seed, "first_stage": first_outcome, "peak_foundation_cards": peak, "selected": selected,
            "continuation": continued, "model_branch": {"index": index, "move": move_to_dict(move), "outcome": branch_outcome},
            "methods": {**methods, ROUTING: methods[selected]}}


def _summarize(rows):
    first = [row for row in rows if row["first_stage"]["solved"]]
    failed = [row for row in rows if not row["first_stage"]["solved"]]
    results = {method: {"solved_seeds": [row["seed"] for row in rows if row["methods"][method]["solved"]],
                        "recovered_seeds": [row["seed"] for row in failed if row["methods"][method]["solved"]],
                        "expanded_nodes": sum(row["methods"][method]["expanded_nodes"] for row in rows),
                        "extra_expanded_nodes": sum(row["methods"][method]["expanded_nodes"] - row["first_stage"]["expanded_nodes"] for row in failed)}
               for method in METHODS}
    routed = set(results[ROUTING]["solved_seeds"])
    paired = {}
    for method in (CONTINUATION, MODEL):
        baseline = set(results[method]["solved_seeds"])
        paired[method] = {"only_routing_seeds": sorted(routed - baseline), "only_baseline_seeds": sorted(baseline - routed),
                          "expanded_nodes_delta": results[ROUTING]["expanded_nodes"] - results[method]["expanded_nodes"]}
    return {"deals": len(rows), "first_stage_solved": len(first), "failed_first_stage": len(failed),
            "routed_to_continuation": [row["seed"] for row in failed if row["selected"] == CONTINUATION],
            "methods": results, "paired": paired}


def run(verification, output_dir):
    target = output_dir / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    deals, rule, scorer, checkpoint, inputs = _load_rule(verification, target)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_measure(seed, rule["threshold"], scorer, output_dir))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    return {"deals": deals, "rule": rule, "inputs": inputs, "checkpoint": checkpoint,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "additional_nodes": FALLBACK_NODES,
                         "depth": INITIAL_DEPTH, "branch_depth": INITIAL_DEPTH - 1, "fallback_rank": 2,
                         "collapse_symmetries": True, "model_scoring": "combined", "torch_threads": 1,
                         "pytorch_version": str(torch.__version__)}, "summary": _summarize(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.calibration_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"foundation holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
