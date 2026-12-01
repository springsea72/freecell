"""Compare frozen queue selection methods on the reserved deals 5351–5400."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_opening_retry_holdout import _record_primary
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_probe_queue_selectors import (
    SETTINGS as CALIBRATION_SETTINGS, _add_pending_scores, _choose, _start_probe, _summary as _calibration_summary,
)
from benchmarks.compare_opening_shortlist_probe_holdout import (
    DEALS as PREVIOUS_DEALS, DEPTH, MAX_CANDIDATES, PROBE_NODES, SETTINGS as PREVIOUS_SETTINGS,
    _load_inputs as _load_previous, _shortlist, _summary as _previous_summary,
)
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW, _routed
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import first_fused_opening
from solver import solve


DEALS = list(range(5351, 5401))
PROBE_METHODS = ("foundation_peak", "pending_value")
METHODS = ("fusion_first", *PROBE_METHODS)
SETTINGS = {
    "methods": list(METHODS), "branch_nodes": FALLBACK_NODES, "probe_nodes": PROBE_NODES,
    "candidate_limit": MAX_CANDIDATES, "branch_depth": DEPTH, "tail_expansions": CANDIDATE_WINDOW,
    "collapse_symmetries": True, "search_priority": "default",
    "shortlist_order": PREVIOUS_SETTINGS["shortlist_order"], "foundation_order": PREVIOUS_SETTINGS["resume_order"],
    "pending_state": CALIBRATION_SETTINGS["pending_state"], "pending_value_tie": CALIBRATION_SETTINGS["pending_value_tie"],
}


def _load_inputs(verification, target, torch):
    path, calibrated, calibration_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    cases, diagnostics = calibrated["cases"], calibrated["diagnostics"]
    review = [row["seed"] for row in cases]
    if (calibrated["settings"] != CALIBRATION_SETTINGS or calibrated["summary"] != _calibration_summary(cases)
            or review != calibrated["deals"] or review != sorted(set(review)) or len(review) != proof["deals"] or len(review) != 71
            or [row["seed"] for row in diagnostics] != CALIBRATION_SETTINGS["diagnostic_seeds_excluded"]
            or proof["diagnostic_deals_excluded"] != CALIBRATION_SETTINGS["diagnostic_seeds_excluded"]
            or proof["counts_independently_verified"]["state_values"] != sum(len(row["candidates"]) for row in cases + diagnostics)
            or not (calibrated["summary"]["selected_method"] == proof["selected_method"] == "pending_value")):
        raise ValueError("the calibration does not match the frozen pending-value selection")

    previous_path, previous, previous_refs = _linked_archive(path, calibrated["inputs"]["shortlist_holdout"],
                                                             target, summary_key=SUMMARY_KEY)
    _, previous_raw = read_file_reference(target, previous_refs["verification"])
    previous_count = previous["prior_archived_deals_verified"]
    historical = set(range(3751, 3751 + previous_count)) | set(PREVIOUS_DEALS)
    evaluation = set(DEALS)
    if (previous["settings"] != PREVIOUS_SETTINGS or previous["deals"] != PREVIOUS_DEALS
            or [row["seed"] for row in previous["cases"]] != PREVIOUS_DEALS
            or previous["summary"] != _previous_summary(previous["cases"])
            or json.loads(previous_raw)["prior_archived_deals_verified"] != previous_count
            or historical != set(range(3751, 5351)) or not set(review) <= historical
            or len(DEALS) != len(evaluation) or len(DEALS) != 50 or evaluation & historical):
        raise ValueError("new deals overlap historical evaluations or the previous archive is incomplete")

    frozen, frozen_raw = read_file_reference(path, calibrated["inputs"]["frozen_manifest"])
    if read_file_reference(previous_path, previous["inputs"]["frozen_manifest"])[1] != frozen_raw:
        raise ValueError("the calibration and previous holdout used different model manifests")
    _check_model_splits(frozen, frozen_raw, evaluation)
    old_holdout, old_raw = read_file_reference(previous_path, previous["inputs"]["holdout"]["report"])
    report = json.loads(old_raw)
    value_proof, _ = read_file_reference(old_holdout, report["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(value_proof, target, evaluation, _reference(frozen, frozen_raw, target))
    if DEALS != list(range(5351, 5401)):
        raise ValueError("expected the reserved 5351–5400 deals in increasing seed order")

    diagnosis, _ = read_file_reference(previous_path, previous["inputs"]["opening_diagnosis"]["verification"])
    value, scorer, _, earlier_count, refs = _load_previous(diagnosis, target, torch)
    if earlier_count != previous_count or refs["frozen_manifest"] != _reference(frozen, frozen_raw, target):
        raise ValueError("the live models differ from the frozen calibration")
    for name, ref in previous["inputs"].items():
        rebased = (_reference(*read_file_reference(previous_path, ref), target) if name == "frozen_manifest" else
                   {key: _reference(*read_file_reference(previous_path, link), target) for key, link in ref.items()})
        if rebased != refs[name]:
            raise ValueError("the previous holdout uses different source evidence")
    return value, scorer, len(historical), {**refs, "shortlist_holdout": previous_refs, "calibration": calibration_refs}


def _live(seed, method, choices, value, torch, output, *, probe_nodes=PROBE_NODES, trace_name=None):
    attempts, queues, pending = [], [], []
    for identity, _, child in choices:
        record, result, queue, node = _start_probe(identity, child, probe_nodes=probe_nodes)
        attempts.append(record)
        queues.append((result, queue))
        if result.solved:
            break
        if node is not None:
            pending.append((len(attempts) - 1, node))

    if method == "pending_value" and not attempts[-1]["probe"]["solved"]:
        _add_pending_scores(attempts, pending, value, torch)
    picked = _choose(attempts, (method,))[method]
    limit, outcome, selected, phase = None, None, None, "exhausted"
    expanded = sum(row["probe"]["expanded_nodes"] for row in attempts)
    total_budget = len(attempts) * probe_nodes
    if picked is not None:
        selected = attempts[picked]["index"]
        before, queue = queues[picked]
        limit, result, phase = probe_nodes, before, "probe_win"
        if queue is not None:
            limit = FALLBACK_NODES - probe_nodes * (len(attempts) - 1)
            result, phase = queue.resume(limit), "continuation"
        expanded += result.expanded_nodes - before.expanded_nodes
        total_budget += limit - probe_nodes
        trace = output / "traces" / f"seed_{seed:06d}" / f"{trace_name or method}.json"
        outcome = _result(result, trace, output, seed, limit, DEPTH, prefix=(choices[picked][1],))
    if total_budget > FALLBACK_NODES:
        raise ValueError("the live probes exceeded the branch budget")
    return {"phase": phase, "attempts": attempts, "selected_index": selected, "selected_limit": limit,
            "branch_expanded_nodes": expanded, "total_node_limit": total_budget,
            "solved": outcome is not None and outcome["solved"], "outcome": outcome}


def _coverage(seed, choices, live, output):
    cap = FALLBACK_NODES - (len(choices) - 1) * PROBE_NODES
    results = []
    for identity, move, child in choices:
        result = solve(child, cap, DEPTH, collapse_symmetries=True)
        for trial in live.values():
            if trial["selected_index"] == identity["index"]:
                _check_result(result, trial["outcome"])
        trace = output / "traces" / f"seed_{seed:06d}" / f"coverage_{identity['index']:03d}.json"
        results.append({**identity, "outcome": _result(result, trace, output, seed, cap, DEPTH, prefix=(move,))})
    return {"limit": cap, "candidates": results,
            "winning_indices": [trial["index"] for trial in results if trial["outcome"]["solved"]]}


def _measure(seed, value, scorer, torch, output):
    board = FreeCellGame(seed=seed)
    primary, calls = _routed(board, lambda game: first_fused_opening(game, value, scorer, torch), CANDIDATE_WINDOW)
    row = _record_primary(seed, primary, calls, output)
    baseline = {"solved": primary.result.solved, "total_expanded_nodes": row["primary"]["total_expanded_nodes"]}
    methods, coverage = {"fusion_first": baseline}, None
    if primary.route == "model_branch":
        choices = _shortlist(board, value, scorer, torch)
        if choices[0][1] != primary.opening_move:
            raise ValueError("the shortlist did not start with the frozen fusion representative")
        probes = {name: _live(seed, name, choices, value, torch, output) for name in PROBE_METHODS}
        for foundation, scored in zip(probes["foundation_peak"]["attempts"], probes["pending_value"]["attempts"], strict=True):
            pending = scored["pending"]
            unscored = {**scored, "pending": None if pending is None else {key: val for key, val in pending.items() if key != "value"}}
            if foundation != unscored:
                raise ValueError("the two probe methods used different starting queues")
        coverage = _coverage(seed, choices, probes, output)
        for name, trial in probes.items():
            methods[name] = {**trial, "total_expanded_nodes": primary.first.expanded_nodes + trial["branch_expanded_nodes"]}
    else:
        methods.update(dict.fromkeys(PROBE_METHODS, baseline))
    return {**row, "methods": methods, "coverage": coverage}


def _summary(rows):
    triggered = [row for row in rows if row["coverage"] is not None]
    covered = {row["seed"] for row in triggered if row["coverage"]["winning_indices"]}
    wins = {name: {row["seed"] for row in rows if row["methods"][name]["solved"]} for name in METHODS}
    return {
        "triggered_seeds": [row["seed"] for row in triggered], "covered_seeds": sorted(covered),
        "winning_candidate_coordinates": sum(len(row["coverage"]["winning_indices"]) for row in triggered),
        "methods": {name: {"winning_seeds": sorted(wins[name]),
                           "triggered_wins": [row["seed"] for row in triggered if row["methods"][name]["solved"]],
                           "covered_misses": sorted(covered - wins[name]),
                           "total_expanded_nodes": sum(row["methods"][name]["total_expanded_nodes"] for row in rows),
                           "branch_expanded_nodes": sum(row["methods"][name]["total_expanded_nodes"] -
                                                        row["first_stage"]["expanded_nodes"] for row in triggered)}
                    for name in METHODS},
        "pairs": {f"{a}_vs_{b}": {"first_only": sorted(wins[a] - wins[b]), "second_only": sorted(wins[b] - wins[a])}
                  for a, b in (("pending_value", "fusion_first"), ("pending_value", "foundation_peak"),
                               ("foundation_peak", "fusion_first"))},
    }


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, earlier, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": earlier,
            "summary": _summary(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the queue-selection calibration")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pending-value holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
