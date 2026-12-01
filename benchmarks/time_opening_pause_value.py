"""Time three verified opening strategies without archive work inside the trials."""

import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import get_clock_info, perf_counter_ns, process_time_ns

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pause_value_holdout import SETTINGS, _score_nodes, _summary
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import solve_tail_progress_initial
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
from opening_fusion import first_fused_opening
from trace_io import move_to_dict


METHODS = ("fusion_first", "frozen_both", "learned_20")
ORDERS = tuple(permutations(METHODS))
METRICS = ("cpu_ns", "wall_ns")


def _clock():
    return process_time_ns(), perf_counter_ns()


def _elapsed(start, end):
    return {name: b - a for name, a, b in zip(METRICS, start, end, strict=True)}


def _archive_inputs(verification, target):
    path, new, new_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    first_path, first, first_refs = _linked_archive(path, new["inputs"]["first_holdout"], target, summary_key=SUMMARY_KEY)
    rows = first["cases"] + new["cases"]
    proof = json.loads(verification.read_bytes())
    if (first["settings"] != SETTINGS or new["settings"] != SETTINGS or first["deals"] != list(range(5601, 5651))
            or new["deals"] != list(range(5651, 5701)) or new["pooled_deals"] != list(range(5601, 5701))
            or [row["seed"] for row in rows] != new["pooled_deals"]
            or new["pooled_summary"] != _summary(rows) or not proof["pooled_summary_independently_recounted"]
            or proof["pooled_deals"] != len(rows) or new["primary_candidate"] != "learned_20"):
        raise ValueError("archive does not match the verified hundred-deal comparison")
    frozen_path, frozen_raw = read_file_reference(path, new["inputs"]["frozen_manifest"])
    readout_path, readout_raw = read_file_reference(path, new["inputs"]["readouts"])
    if (read_file_reference(first_path, first["inputs"]["frozen_manifest"])[1] != frozen_raw
            or read_file_reference(first_path, first["inputs"]["readouts"])[1] != readout_raw):
        raise ValueError("the two cohorts used different models")
    frozen, readouts = json.loads(frozen_raw), json.loads(readout_raw)
    checkpoints = {}
    for name, digest in CHECKPOINT_DIGESTS.items():
        ref = frozen["checkpoints"][name]
        source = frozen_path.parent / ref["path"]
        if ref["sha256"] != digest or source.stat().st_size != ref["size_bytes"]:
            raise ValueError(f"invalid frozen checkpoint {name}")
        checkpoints[name] = source
    if readouts["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"] or set(readouts["stages"]) != {"20", "50"}:
        raise ValueError("the pause readouts do not belong to the frozen encoder")
    return rows, checkpoints, readouts, {"replication": new_refs, "first_holdout": first_refs,
            "frozen_manifest": _reference(frozen_path, frozen_raw, target), "readouts": _reference(readout_path, readout_raw, target)}


def _trial(case, method, value, scorer, heads, torch):
    branch_started = opening_done = None
    choices = None
    pending_cost = dict.fromkeys(METRICS, 0)

    def open_branch(board):
        nonlocal branch_started, opening_done, choices
        branch_started = _clock()
        if method == "fusion_first":
            selection = first_fused_opening(board, value, scorer, torch)
        else:
            choices = _shortlist(board, value, scorer, torch)
            selection = None
        opening_done = _clock()
        return selection

    def score(stage, nodes):
        started = _clock()
        mode = "learned" if method == "learned_20" and stage == 20 else "frozen"
        scores = _score_nodes(mode, stage, nodes, value, heads, torch)
        for name, duration in _elapsed(started, _clock()).items():
            pending_cost[name] += duration
        return scores

    begin = _clock()
    board = FreeCellGame(seed=case["seed"])
    initial = solve_tail_progress_initial(board, opening_selector=open_branch, tail_expansions=CANDIDATE_WINDOW)
    staged = None
    outcome = initial.result
    if choices is not None:
        staged, outcome, _ = _search_two_stage(choices, value, torch, score_nodes=score)
    finish = _clock()
    route = "model_branch" if choices is not None else initial.route
    phases = {"root_and_routing": _elapsed(begin, branch_started or finish),
              "opening_ranking": dict.fromkeys(METRICS, 0), "branch_search": dict.fromkeys(METRICS, 0)}
    if branch_started is not None:
        phases["opening_ranking"] = _elapsed(branch_started, opening_done)
        phases["branch_search"] = _elapsed(opening_done, finish)
    recorded = case["primary"]
    expected = case["methods"][method]
    _check_result(initial.first, case["first_stage"])
    if (route != recorded["route"] or (initial.peak_foundation_cards, initial.first_peak_expansion)
            != (case["peak_foundation_cards"], case["first_peak_expansion"])):
        raise ValueError("the root search or route differs from the verified archive")
    if staged is not None:
        if any(expected[k] != item for k, item in staged.items()):
            raise ValueError("the staged probes or selected queue differ from the verified archive")
        if outcome is not None:
            _check_result(outcome, expected["outcome"])
        expanded = initial.first.expanded_nodes + staged["branch_expanded_nodes"]
    else:
        _check_result(outcome, recorded["outcome"])
        if initial.opening_move is not None and move_to_dict(initial.opening_move) != recorded["opening"]:
            raise ValueError("the fusion opening differs from the verified archive")
        expanded = outcome.expanded_nodes + (initial.first.expanded_nodes if initial.opening_move is not None else 0)
    solved = outcome is not None and outcome.solved
    if (solved, expanded) != (expected["solved"], expected["total_expanded_nodes"]):
        raise ValueError("the timed search differs in solved status or total expansions")
    return {"method": method, "route": route, "solved": solved, "expanded_nodes": expanded,
            "elapsed": _elapsed(begin, finish), "phases": phases, "pending_scoring_within_branch": pending_cost}


def _aggregate(rounds, triggered):
    fields = ("elapsed", "root_and_routing", "opening_ranking", "branch_search", "pending_scoring_within_branch")
    result = {}
    for name, seeds in (("all", None), ("triggered", triggered)):
        selected = [[row for row in group if seeds is None or row["seed"] in seeds] for group in rounds]
        totals = []
        for group in selected:
            methods = {m: {field: dict.fromkeys(METRICS, 0) for field in fields} for m in METHODS}
            for row in group:
                for sample in row["samples"]:
                    total = methods[sample["method"]]
                    for field in fields:
                        durations = sample[field] if field in sample else sample["phases"][field]
                        for metric, ns in durations.items():
                            total[field][metric] += ns
            totals.append(methods)
        result[name] = {"round_totals": totals,
                        "medians": {m: {field: {metric: median(r[m][field][metric] for r in totals) for metric in METRICS}
                                       for field in fields} for m in METHODS},
                        "paired_elapsed_delta_vs_fusion": {m: {metric: median(
                            r[m]["elapsed"][metric] - r["fusion_first"]["elapsed"][metric] for r in totals)
                            for metric in METRICS} for m in METHODS[1:]}}
    return result


def run(verification, output):
    cases, paths, readouts, refs = _archive_inputs(verification, output / "timings.json")
    output.mkdir(parents=True, exist_ok=False)
    startup = {}
    started = _clock()
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    startup["torch_import_and_configuration"] = _elapsed(started, _clock())
    started = _clock()
    action, _ = load_checkpoint(paths["frozen"], "cpu", expected_sha256=CHECKPOINT_DIGESTS["frozen"])
    value, _ = load_checkpoint(paths["shared_encoder"], "cpu", expected_sha256=CHECKPOINT_DIGESTS["shared_encoder"])
    startup["checkpoint_loads"] = _elapsed(started, _clock())
    started = _clock()
    scorer = prepare_legal_move_scorer(action, "cpu")
    heads = {int(stage): (torch.tensor([item["weight"]], dtype=torch.float32),
                          torch.tensor([item["bias"]], dtype=torch.float32)) for stage, item in readouts["stages"].items()}
    startup["prepare_scorer_and_readout"] = _elapsed(started, _clock())

    warmup = [next(row for row in cases if row["primary"]["route"] == route)
              for route in ("first_stage", "continuation", "model_branch")]
    warm = [{"seed": row["seed"], "samples": [_trial(row, method, value, scorer, heads, torch) for method in METHODS]}
            for row in warmup]
    rounds = []
    for iteration in range(len(ORDERS)):
        samples = []
        for index, row in enumerate(cases):
            order = ORDERS[(iteration + index) % len(ORDERS)]
            try:
                samples.append({"seed": row["seed"], "samples": [_trial(row, m, value, scorer, heads, torch) for m in order]})
            except ValueError as exc:
                raise ValueError(f"seed {row['seed']}: {exc}") from exc
        rounds.append(samples)
        print(f"verified timing round {iteration + 1}/{len(ORDERS)}", file=sys.stderr, flush=True)
    triggered = {row["seed"] for row in cases if row["primary"]["route"] == "model_branch"}
    return {"inputs": refs, "strategy_settings": SETTINGS, "methods": list(METHODS), "deals": [row["seed"] for row in cases],
            "triggered_seeds": sorted(triggered), "timed_trials": len(ORDERS) * len(METHODS) * len(cases),
            "environment": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                            "python": platform.python_version(), "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
                            "process_clock_resolution": get_clock_info("process_time").resolution,
                            "wall_clock_resolution": get_clock_info("perf_counter").resolution},
            "scope": "deal_creation_through_final_search_excluding_archive_checks_and_trace_serialization",
            "startup": startup, "warmup": warm, "rounds": rounds, "summary": _aggregate(rounds, triggered)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "timings.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pause-value timing failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
