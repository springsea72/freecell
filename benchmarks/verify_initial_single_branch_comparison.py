"""Rerun a fresh single-branch comparison and recount its predeclared methods."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference
from benchmarks.rank_divergent_successors import _checkpoint_specs, _fingerprint, _load_scorers
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.time_initial_branch_search import METHODS, _check_result, _load_expected, _second_branch
from compare_policy import ARMS
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict, trace_search_start_step, verify_trace


DIRECT_NODES = FIRST_STAGE_NODES + FALLBACK_NODES


def _reference(path, payload, target):
    return {"path": manifest_file_reference(path, target), **_fingerprint(payload)}


def _verify_search(report_path, expected, seed, board, budget, depth, counts, stage, prefix=()):
    actual = solve(board, max_nodes=budget, max_depth=depth, collapse_symmetries=True)
    _check_result(actual, expected)
    counts[stage] += 1
    if not actual.solved:
        if "trace" in expected:
            raise ValueError(f"unsolved {stage} has a winning trace")
        return
    _, payload = _read_reference(report_path, expected["trace"])
    trace = json.loads(payload)
    moves = [*prefix, *expected["moves"]]
    fields = {"seed": seed, "max_nodes": budget, "max_depth": depth, "collapse_symmetries": True,
              "reason": actual.reason, "moves": moves}
    stats = {key: getattr(actual, key) for key in ("explored_nodes", "generated_nodes", "max_frontier")}
    stats["path_length"] = len(moves)
    if (any(trace.get(key) != value for key, value in fields.items()) or trace["stats"] != stats
            or trace.get("search_priority", DEFAULT_SEARCH_PRIORITY) != DEFAULT_SEARCH_PRIORITY
            or trace_search_start_step(trace, len(moves)) != len(prefix) or not verify_trace(trace)):
        raise ValueError(f"archived {stage} trace differs from the independently reproduced win")
    counts[f"{stage}_traces"] += 1


def _branch_index(fallback, method, training):
    choice = (fallback["heuristic"] if method == "heuristic"
              else fallback["choices_by_training_seed"][str(training)]["combined"][method])
    return choice["indices"][1]


def _case_result(case, training):
    first = case["first_stage"]
    methods = {"direct": {**case["baseline_direct"], "fallback_index": None}}
    fallback = case["fallback"]
    by_index = {row["index"]: row["outcome"] for row in fallback["successors"]} if fallback else {}
    for method in METHODS[1:]:
        index = None if first["solved"] else _branch_index(fallback, method, training)
        last = first if index is None else by_index[index]
        extra = 0 if index is None else last["expanded_nodes"]
        methods[method] = {"solved": last["solved"], "expanded_nodes": first["expanded_nodes"] + extra,
                           "fallback_index": index}
    return {"seed": case["seed"], "first_stage_solved": first["solved"], "methods": methods}


def _summary(rows):
    wins = {method: {row["seed"] for row in rows if row["methods"][method]["solved"]} for method in METHODS}
    direct = wins["direct"]
    methods = {method: {"solved": len(seeds), "expanded_nodes": sum(row["methods"][method]["expanded_nodes"] for row in rows),
                        "staged_only_seeds": sorted(seeds - direct), "direct_only_seeds": sorted(direct - seeds)}
               for method, seeds in wins.items()}
    control, candidate = (wins[arm] for arm in ARMS)
    return {"deals": len(rows), "first_stage_solved": sum(row["first_stage_solved"] for row in rows), "methods": methods,
            "control_only_seeds": sorted(control - candidate), "candidate_only_seeds": sorted(candidate - control),
            "model_branch_disagreement_seeds": [row["seed"] for row in rows
                                               if row["methods"]["control"]["fallback_index"]
                                               != row["methods"]["candidate"]["fallback_index"]]}


def _verify_case(path, baseline_path, case, direct, training, scorers, counts):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    if case["baseline_direct"] != {key: direct[key] for key in ("solved", "expanded_nodes")}:
        raise ValueError("direct-search result differs from baseline report")
    _verify_search(baseline_path, direct, seed, board, DIRECT_NODES, INITIAL_DEPTH, counts, "direct")
    first = case["first_stage"]
    _verify_search(path, first, seed, board, FIRST_STAGE_NODES, INITIAL_DEPTH, counts, "first_stage")
    fallback = case["fallback"]
    if (fallback is None) != first["solved"]:
        raise ValueError("fallback availability differs from first-stage result")
    if fallback is None:
        return
    legal = board.generate_legal_moves()
    branches = {row["index"]: row for row in fallback["successors"]}
    if len(legal) != fallback["legal_moves"] or len(branches) != len(fallback["successors"]):
        raise ValueError("fallback branches do not match legal moves or contain repeated indices")
    for method in METHODS[1:]:
        move, _ = _second_branch(board, scorers.get((training, method)))
        index = _branch_index(fallback, method, training)
        if legal.index(move) + 1 != index or move_to_dict(move) != branches[index]["move"]:
            raise ValueError(f"{method} chose a different second legal successor")
        counts["fallback_choices"] += 1
    for index, branch in branches.items():
        child = board.clone()
        if not 1 <= index <= len(legal) or move_to_dict(legal[index - 1]) != branch["move"] or not child.apply_move(legal[index - 1]):
            raise ValueError(f"fallback branch {index} has an invalid move")
        _verify_search(path, branch["outcome"], seed, child, FALLBACK_NODES, INITIAL_DEPTH - 1,
                       counts, "fallback", prefix=(branch["move"],))


def run(path, confirmation_path, target):
    previous, training, fixed_pair, confirmation_digest = _load_expected(confirmation_path)
    payload = path.read_bytes()
    report = json.loads(payload)
    baseline_path, baseline_payload = _read_reference(path, report["baseline_report"])
    baseline = json.loads(baseline_payload)
    archive_path, archive_payload = _read_reference(baseline_path, baseline["source_archive"])
    archive = json.loads(archive_payload)
    specs, evaluated, _ = _checkpoint_specs(archive_path, archive, archive["groups"])
    seeds = report["deals"]
    new_deals = set(seeds)
    settings = {"total_nodes": DIRECT_NODES, "first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                "nodes_per_branch": FALLBACK_NODES, "branch_depth": INITIAL_DEPTH - 1, "fallback_branches_per_strategy": 1,
                "fallback_ranks": [1, 2], "model_scoring": "combined", "search_priority": DEFAULT_SEARCH_PRIORITY,
                "collapse_symmetries": True, "device": "cpu"}
    if (not seeds or any(type(seed) is not int for seed in seeds) or len(new_deals) != len(seeds)
            or new_deals.intersection(previous) or new_deals.intersection(set().union(*evaluated.values()))
            or baseline["deals"] != seeds
            or [row["seed"] for row in report["cases"]] != seeds or [row["seed"] for row in baseline["cases"]] != seeds
            or any(report["settings"].get(k) != v for k, v in settings.items())):
        raise ValueError("new report does not match the single-branch settings or contains overlapping or invalid deals")
    torch = _import_torch()
    torch.set_num_threads(1)
    holdout = new_deals | set(previous)
    scorers, checkpoints = _load_scorers(specs, {seed: deals | holdout for seed, deals in evaluated.items()}, target)
    if any(specs[training, arm] != fixed_pair[arm] for arm in ARMS):
        raise ValueError("the predeclared model pair changed")
    for training_seed, arms in checkpoints.items():
        for arm, actual in arms.items():
            expected = report["checkpoints"][str(training_seed)][arm]
            fields = ("sha256", "data_split", "value_loss_weight")
            if (any(actual[key] != expected[key] for key in fields)
                    or (path.parent / expected["path"]).resolve() != specs[training_seed, arm][0]):
                raise ValueError(f"checkpoint metadata differs from the report for {training_seed}, {arm}")
    counts = Counter()
    rows = []
    for case, old in zip(report["cases"], baseline["cases"], strict=True):
        try:
            _verify_case(path, baseline_path, case, old["direct"], training, scorers, counts)
            rows.append(_case_result(case, training))
        except (ValueError, OSError, KeyError, IndexError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    batch = _summary(rows)
    archived_rank = report["summary"]["by_fallback_rank"]["2"]
    expected_totals = {"direct": report["summary"]["baseline_direct"], "heuristic": archived_rank["heuristic"],
                       **archived_rank["by_training_seed"][str(training)]}
    for method, expected in expected_totals.items():
        keys = ("solved", "expanded_nodes")
        if method != "direct":
            keys += ("staged_only_seeds", "direct_only_seeds")
        if any(batch["methods"][method][key] != expected[key] for key in keys):
            raise ValueError(f"recounted {method} results differ from report summary")
    prior_rows = [_case_result(case, training) for _, case in sorted(previous.items())]
    return {"comparison": _reference(path, payload, target),
            "previous_confirmation": {"path": manifest_file_reference(confirmation_path, target), **confirmation_digest},
            "training_seed": training, "checkpoints": checkpoints, "independent_checks": dict(counts),
            "batch": batch, "pooled": _summary([*prior_rows, *rows]), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--previous-confirmation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        result = run(args.comparison, args.previous_confirmation, target)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(target, result)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"comparison verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
