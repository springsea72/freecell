"""Time repeated model-branch solves through the real desktop worker."""

import argparse
import json
from pathlib import Path
import platform
from queue import SimpleQueue
from statistics import median
import sys
from threading import Event
from time import perf_counter_ns
from unittest.mock import patch

from artifact_integrity import read_file_reference
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS, FusionRouting, load_fusion_routing
from game_model import FreeCellGame
from gui import GameGUI
from initial_branch_search import FIRST_STAGE_NODES
import learned_policy
from replay import SEARCH_COUNT_FIELDS
from trace_io import move_to_dict, moves_from_trace


MODES = {"fusion_first": "fusion_tail", "frozen_both": "fusion_two_stage"}
CASES = [(seed, method) for seed in (5763, 5764) for method in MODES]
ROUNDS = 6


class ReloadingFusionRouting(FusionRouting):
    """Use the previous per-branch checkpoint loading path as the timing control."""

    def _opening_models(self):
        torch = learned_policy._import_torch()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        action, _ = learned_policy.load_checkpoint(self.action_checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["frozen"])
        value, _ = learned_policy.load_checkpoint(self.value_checkpoint, "cpu", expected_sha256=CHECKPOINT_DIGESTS["shared_encoder"])
        return value, learned_policy.prepare_legal_move_scorer(action), torch


def _trial(routing, row, method, source):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    start_key = board.state_key()
    queue, cancelled = SimpleQueue(), Event()
    original = routing._opening_models
    setup = []

    def record_setup(_routing):
        start = perf_counter_ns()
        models = original()
        setup.append(perf_counter_ns() - start)
        return models

    with (patch.object(learned_policy, "load_model", wraps=learned_policy.load_model) as load,
          patch.object(type(routing), "_opening_models", record_setup)):
        start = perf_counter_ns()
        GameGUI._solve_worker(board, cancelled, queue, FIRST_STAGE_NODES, initial_mode=MODES[method], fusion_routing=routing)
        duration = perf_counter_ns() - start
    result, continuation, error = queue.get_nowait()
    if error or continuation is not None or result is None or board.state_key() != start_key:
        raise ValueError(f"desktop worker failed or changed the board for {seed}: {error}")

    expected = row["methods"][method]
    branch = result.opening_branch
    outcome = result.result
    progress = {"first_stage_reason": result.first.reason, "peak_foundation_cards": str(result.peak_foundation_cards),
                "first_peak_expansion": str(result.first_peak_expansion)}
    total = result.first.expanded_nodes + (branch.expanded_nodes if branch is not None else outcome.expanded_nodes)
    if (result.route != "model_branch" or row["route"] != result.route or progress != row["first_stage"]
            or len(setup) != 1 or result.opening_move is None or move_to_dict(result.opening_move) != expected["opening"]
            or expected["search_start_step"] != 1 or total != expected["total_expanded_nodes"]
            or any(getattr(outcome, key) != expected[key] for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved"))):
        raise ValueError(f"desktop worker results differ from the terminal archive for {seed} {method}")
    if method == "frozen_both" and (branch is None or (branch.phase, branch.node_limit, branch.selected_limit) != (
            expected["opening_probe_phase"], expected["opening_nodes_allocated"], expected["selected_opening_nodes"])):
        raise ValueError(f"desktop worker used a different probe allocation for {seed}")
    if outcome.solved:
        _, data = read_file_reference(source, expected["trace"])
        trace = json.loads(data)
        if [result.opening_move, *outcome.moves] != moves_from_trace(trace):
            raise ValueError(f"desktop worker followed a different winning path for {seed}")
    return {"seed": seed, "method": method, "solved": outcome.solved, "expanded_nodes": total, "worker_wall_ns": duration,
            "model_setup_wall_ns": setup[0], "checkpoint_loads": load.call_count}


def _aggregate(rounds):
    summary = {}
    for mode in ("reload", "reuse"):
        entries = [entry for runs in rounds for entry in runs["sessions"][mode]]
        repeated = [entry for runs in rounds for entry in runs["sessions"][mode][1:]]
        summary[mode] = {"worker_runs": len(entries), "checkpoint_loads": sum(entry["checkpoint_loads"] for entry in entries),
                         "repeat_worker_runs": len(repeated), "repeat_checkpoint_loads": sum(entry["checkpoint_loads"] for entry in repeated),
                         "repeat_worker_median_wall_ns": median(entry["worker_wall_ns"] for entry in repeated),
                         "repeat_model_setup_median_wall_ns": median(entry["model_setup_wall_ns"] for entry in repeated)}
    return summary


def run(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, data = read_file_reference(verification, proof["report"])
    comparison = json.loads(data)
    if (comparison["deals"] != list(range(5751, 5801)) or proof["confirmed_cli_runs"] != 100
            or proof["summary_independently_recounted"] is not True or proof["byte_identical_reproduction"] is not True):
        raise ValueError("timing requires the verified 5751–5800 terminal archive")
    window, _ = read_file_reference(source, comparison["inputs"]["window_verification"])
    routing = load_fusion_routing(window)
    args = routing.action_checkpoint, routing.value_checkpoint, routing.input_paths
    rows = {row["seed"]: row for row in comparison["cases"]}
    modes = {"reload": ReloadingFusionRouting, "reuse": FusionRouting}
    for mode in modes.values():
        seed, method = CASES[0]
        _trial(mode(*args), rows[seed], method, source)

    rounds = []
    for i in range(ROUNDS):
        offset = i % len(CASES)
        schedule = CASES[offset:] + CASES[:offset]
        order = list(modes) if i % 2 == 0 else list(reversed(modes))
        sessions = {}
        for mode in order:
            instance = modes[mode](*args)
            samples = [_trial(instance, rows[seed], method, source) for seed, method in schedule]
            expected_loads = [2] * len(samples) if mode == "reload" else [2, *([0] * (len(samples) - 1))]
            if [row["checkpoint_loads"] for row in samples] != expected_loads:
                raise ValueError("checkpoint deserializations do not match the session schedule")
            sessions[mode] = samples
        rounds.append({"round": i + 1, "mode_order": order, "sessions": sessions})
    return {"terminal_verification": _reference(verification, proof_data, target), "cases": CASES, "rounds": rounds,
            "platform": platform.platform(), "python_version": platform.python_version(),
            "torch_version": str(learned_policy._import_torch().__version__), "summary": _aggregate(rounds)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-verification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.terminal_verification, args.output))
    except (KeyError, OSError, RuntimeError, ValueError, ModuleNotFoundError) as exc:
        print(f"fusion cache timing failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
