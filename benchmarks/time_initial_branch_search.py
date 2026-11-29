"""Time the four predeclared initial-board strategies against verified outcomes."""

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict
from math import ceil
from pathlib import Path
from statistics import median
from time import get_clock_info, perf_counter_ns

from artifact_integrity import manifest_file_reference
from benchmarks.compare_heuristic_branches import BRANCH_DEPTH, _distinct_heuristic_successors, _distinct_successors
from benchmarks.policy_divergence_search import MAX_DEPTH, STAGED_BRANCH_BUDGET, STAGED_TOTAL_BUDGET
from benchmarks.rank_divergent_successors import _check_split, _fingerprint
from benchmarks.search_all_divergent_successors import _read_reference
from compare_policy import ARMS
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
from learned_policy_eval import _ranked_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


METHODS = ("direct", "heuristic", *ARMS)
FIRST_STAGE_BUDGET = STAGED_TOTAL_BUDGET - STAGED_BRANCH_BUDGET
ROUNDS = len(METHODS)


def _load_expected(confirmation_path):
    payload = confirmation_path.read_bytes()
    confirmation = json.loads(payload)
    design = confirmation["predeclared_comparison"]
    training_seed = design["training_seed"]
    if design["fallback_rank"] != 2 or set(design["selecting"]) != set(METHODS[1:]):
        raise ValueError("unexpected confirmation strategy selection")
    cases = {}
    specs = {}
    for batch in confirmation["batches"]:
        path, report_payload = _read_reference(confirmation_path, batch["report"])
        verification_path, verification_payload = _read_reference(confirmation_path, batch["verification"])
        verified_path, _ = _read_reference(verification_path, json.loads(verification_payload)["report"])
        report = json.loads(report_payload)
        expected_settings = {"first_stage_nodes": FIRST_STAGE_BUDGET, "first_stage_depth": MAX_DEPTH,
                             "nodes_per_branch": STAGED_BRANCH_BUDGET, "branch_depth": BRANCH_DEPTH,
                             "fallback_branches_per_strategy": 1, "fallback_ranks": [1, 2], "model_scoring": "combined",
                             "total_nodes": STAGED_TOTAL_BUDGET, "collapse_symmetries": True,
                             "search_priority": DEFAULT_SEARCH_PRIORITY}
        if path.resolve() != verified_path.resolve() or any(report["settings"].get(k) != v for k, v in expected_settings.items()):
            raise ValueError("verification or single-branch settings do not match the source report")
        _, baseline_payload = _read_reference(path, report["baseline_report"])
        baseline = json.loads(baseline_payload)
        if (report["deals"] != baseline["deals"] or report["deals"] != list(range(batch["seeds"][0], batch["seeds"][1] + 1))
                or [row["seed"] for row in report["cases"]] != report["deals"]
                or [row["seed"] for row in baseline["cases"]] != report["deals"]):
            raise ValueError("timing cases do not match their recorded deals")
        for arm in ARMS:
            ref = report["checkpoints"][str(training_seed)][arm]
            spec = (path.parent / ref["path"]).resolve(), ref["sha256"]
            if specs.setdefault(arm, spec) != spec:
                raise ValueError(f"checkpoint differs across source batches: {arm}")
        for row, old in zip(report["cases"], baseline["cases"], strict=True):
            if row["seed"] in cases:
                raise ValueError(f"repeated timing deal {row['seed']}")
            cases[row["seed"]] = {**row, "direct": old["direct"]}
    if not cases:
        raise ValueError("confirmation contains no timing deals")
    return cases, training_seed, specs, _fingerprint(payload)


def _second_branch(board, scorer):
    if scorer is None:
        choices = _distinct_heuristic_successors(board)
    else:
        ranked = _ranked_moves(
            board, None, None, "combined", legal_moves=board.generate_legal_moves(),
            score_moves=scorer, game_key=board.state_key(),
        )
        choices = _distinct_successors(board, ranked)
    next(choices, None)
    choice = next(choices, None)
    if choice is None:
        raise ValueError("timing deal has fewer than two distinct legal successors")
    return choice


def _trial(seed, method, scorer):
    started = perf_counter_ns()
    board = FreeCellGame(seed=seed)
    budget = STAGED_TOTAL_BUDGET if method == "direct" else FIRST_STAGE_BUDGET
    first = solve(board, max_nodes=budget, max_depth=MAX_DEPTH, collapse_symmetries=True)
    first_done = perf_counter_ns()
    if method == "direct" or first.solved:
        return (first, None, None), {"first_ns": first_done - started, "selection_ns": 0, "fallback_ns": 0,
                                     "total_ns": first_done - started}
    move, child = _second_branch(board, scorer)
    selected = perf_counter_ns()
    fallback = solve(child, max_nodes=STAGED_BRANCH_BUDGET, max_depth=BRANCH_DEPTH, collapse_symmetries=True)
    finished = perf_counter_ns()
    return (first, move, fallback), {"first_ns": first_done - started, "selection_ns": selected - first_done,
                                    "fallback_ns": finished - selected, "total_ns": finished - started}


def _check_result(actual, expected):
    fields = {**asdict(actual), "moves": list(map(move_to_dict, actual.moves))}
    if fields != {key: value for key, value in expected.items() if key != "trace"}:
        raise ValueError("search path or counts differ from the accepted report")


def _validate_trial(case, training_seed, method, actual):
    first, move, fallback = actual
    _check_result(first, case["direct"] if method == "direct" else case["first_stage"])
    if method == "direct" or first.solved:
        if move is not None or fallback is not None:
            raise ValueError("extra branch search after a completed strategy")
        return first.solved, first.expanded_nodes
    archive = case["fallback"]
    choice = archive["heuristic"] if method == "heuristic" else archive["choices_by_training_seed"][str(training_seed)]["combined"][method]
    index = choice["indices"][1]
    expected = next(row for row in archive["successors"] if row["index"] == index)
    if move_to_dict(move) != expected["move"]:
        raise ValueError("fallback move differs from the accepted report")
    _check_result(fallback, expected["outcome"])
    return fallback.solved, first.expanded_nodes + fallback.expanded_nodes


def _summarize(rounds):
    result = {}
    for method in METHODS:
        rows = [[sample for case in round_ for sample in case["samples"] if sample["method"] == method] for round_ in rounds]
        durations = sorted(sample["total_ns"] for pass_ in rows for sample in pass_)
        totals = [sum(sample["total_ns"] for sample in pass_) for pass_ in rows]
        result[method] = {"round_totals_ns": totals, "median_round_ns": median(totals),
                          "median_deal_ns": median(durations), "p95_deal_ns": durations[ceil(0.95 * len(durations)) - 1],
                          "solved_per_round": [sum(s["solved"] for s in pass_) for pass_ in rows],
                          "expanded_nodes_per_round": [sum(s["expanded_nodes"] for s in pass_) for pass_ in rows]}
    return result


def run(confirmation_path, target):
    cases, training_seed, specs, fingerprint = _load_expected(confirmation_path)
    started = perf_counter_ns()
    torch = _import_torch()
    torch.set_num_threads(1)
    torch_init_ns = perf_counter_ns() - started
    scorers, loads = {}, {}
    for arm, (path, digest) in specs.items():
        started = perf_counter_ns()
        bundle, _ = load_checkpoint(path, "cpu", expected_sha256=digest)
        scorers[arm] = prepare_legal_move_scorer(bundle, "cpu")
        elapsed = perf_counter_ns() - started
        _check_split(bundle.metadata, training_seed, set(cases))
        loads[arm] = {"elapsed_ns": elapsed, "path": manifest_file_reference(path, target), "sha256": digest}

    seeds = sorted(cases)
    warmup = []
    for solved in (True, False):
        example = next((seed for seed in seeds if cases[seed]["first_stage"]["solved"] is solved), None)
        if example is not None:
            warmup.append(example)
    for method in METHODS:
        for seed in warmup:
            actual, _ = _trial(seed, method, scorers.get(method))
            _validate_trial(cases[seed], training_seed, method, actual)

    rounds = []
    for round_index in range(ROUNDS):
        pass_ = []
        for index, seed in enumerate(seeds):
            offset = (round_index + index) % len(METHODS)
            samples = []
            for method in METHODS[offset:] + METHODS[:offset]:
                actual, timing = _trial(seed, method, scorers.get(method))
                try:
                    solved, expanded = _validate_trial(cases[seed], training_seed, method, actual)
                except ValueError as exc:
                    raise ValueError(f"seed {seed}, {method}: {exc}") from exc
                samples.append({"method": method, **timing, "solved": solved, "expanded_nodes": expanded})
            pass_.append({"seed": seed, "samples": samples})
        rounds.append(pass_)
        print(f"validated timing round {round_index + 1}/{ROUNDS}", file=sys.stderr, flush=True)
    return {
        "confirmation": {"path": manifest_file_reference(confirmation_path, target), **fingerprint},
        "environment": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                        "python": platform.python_version(), "pytorch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
                        "clock_resolution_seconds": get_clock_info("perf_counter").resolution},
        "setup": {"pytorch_initialization_ns": torch_init_ns, "checkpoint_loads": loads, "excluded_warmup_seeds": warmup},
        "training_seed": training_seed, "deals": seeds, "rounds": rounds, "summary": _summarize(rounds),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path, required=True, help="Three-batch confirmation with verified outcomes")
    parser.add_argument("--output-dir", type=Path, required=True, help="New report directory")
    args = parser.parse_args(argv)
    target = args.output_dir / "timings.json"
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(target, run(args.confirmation, target))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"timing comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
