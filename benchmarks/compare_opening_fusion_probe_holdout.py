"""Evaluate the frozen peak gate and continuation probe on reserved deals 5001–5050."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_queue_routes_holdout import _check_routed
from benchmarks.compare_opening_tail_window_holdout import (
    CANDIDATE as WINDOW, CANDIDATE_WINDOW, SETTINGS as WINDOW_SETTINGS, _routed, _summarize_windows,
)
from benchmarks.replicate_opening_tail_window_holdout import DEALS as SECOND_DEALS, _load_inputs as _load_frozen_models
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, Move
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from learned_policy import _import_torch
from opening_fusion import first_fused_opening
from solver import FoundationStats, SearchContinuation, SolveResult, solve, solve_with_continuation
from trace_io import move_to_dict


DEALS = list(range(5001, 5051))
PEAK_FLOOR = 14
PROBE_NODES = 250
TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
PROBE_LIMIT = FIRST_STAGE_NODES + PROBE_NODES
BRANCH_LIMIT = FALLBACK_NODES - PROBE_NODES
CANDIDATE = "peak_floor_or_probe_growth"
METHODS = ("direct", "fusion_first", WINDOW, CANDIDATE)
PAIRS = {f"candidate_vs_{name}": (name, CANDIDATE) for name in METHODS[1:-1]}
SETTINGS = {**WINDOW_SETTINGS, "candidate": CANDIDATE, "direct_peak_floor": PEAK_FLOOR,
            "probe_nodes": PROBE_NODES, "branch_limit_after_probe": BRANCH_LIMIT}


def _load_inputs(verification, target, torch):
    source, probes, probe_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    challenge = proof["post_hoc_candidate"]
    if (proof["deals"] != 350 or proof["independent_queue_probe_searches"] != 194
            or [case["seed"] for case in probes["cases"]] != list(range(4651, 5001))
            or (challenge["direct_peak_floor"], challenge["probe_nodes"], challenge["branch_nodes_after_probe"])
            != (PEAK_FLOOR, PROBE_NODES, BRANCH_LIMIT)):
        raise ValueError("the verified probe archive does not match the frozen candidate")
    peak_path, peak, peak_refs = _linked_archive(source, probes["inputs"]["peak_floor_calibration"], target,
                                               summary_key=SUMMARY_KEY)
    second_path, second, second_refs = _linked_archive(peak_path, peak["inputs"]["second_holdout"], target,
                                                      summary_key=SUMMARY_KEY)
    first_proof, _ = read_file_reference(second_path, second["inputs"]["first_comparison"]["verification"])
    first, value, scorer, historical_count, frozen = _load_frozen_models(first_proof, target, torch)
    previous = second["cases"]
    if (second["deals"] != SECOND_DEALS or [case["seed"] for case in previous] != SECOND_DEALS
            or second["settings"] != WINDOW_SETTINGS or second["summary"] != _summarize_windows(previous)
            or second["pooled_summary"] != _summarize_windows(first + previous)
            or second["prior_archived_deals_verified"] != historical_count
            or second["selected_window"] != CANDIDATE_WINDOW):
        raise ValueError("the second holdout does not match the frozen comparisons")
    for key in ("first_comparison", "window_calibration", "previous_comparison"):
        refs = {name: _reference(*read_file_reference(second_path, ref), target) for name, ref in second["inputs"][key].items()}
        if refs != frozen[key]:
            raise ValueError("the second holdout uses a different verified comparison")
    manifest, raw = read_file_reference(second_path, second["inputs"]["frozen_manifest"])
    if _reference(manifest, raw, target) != frozen["frozen_manifest"]:
        raise ValueError("the second holdout used different frozen models")
    historical = set(range(3751, 3751 + historical_count)) | set(SECOND_DEALS)
    evaluation = set(DEALS)
    if historical != set(range(3751, 5001)) or len(DEALS) != 50 or len(evaluation) != 50 or evaluation & historical:
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    _check_model_splits(manifest, raw, evaluation)
    return value, scorer, len(historical), {**frozen, "second_comparison": second_refs,
                                           "peak_floor_calibration": peak_refs, "short_probes": probe_refs}


@dataclass(frozen=True)
class Trial:
    route: str
    first: SolveResult
    result: SolveResult
    first_peak: int
    first_peak_expansion: int
    probe: SolveResult | None = None
    probe_peak: int | None = None
    probe_peak_expansion: int | None = None
    opening: Move | None = None


def _candidate(board, select_opening):
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats)
    peak, peak_at = stats.peak_cards, stats.first_peak_expansion
    if first.solved or queue is None:
        return Trial("first_stage", first, first, peak, peak_at)
    if peak >= PEAK_FLOOR and tail_peak_improved(peak, peak_at, first.expanded_nodes, tail_expansions=CANDIDATE_WINDOW):
        return Trial("direct_continuation", first, queue.resume(TOTAL_NODES), peak, peak_at)
    probe = queue.resume(PROBE_LIMIT)
    probe_peak, probe_at = stats.peak_cards, stats.first_peak_expansion
    if probe.solved:
        return Trial("probe_win", first, probe, peak, peak_at, probe, probe_peak, probe_at)
    if probe_peak > peak and probe.reason == "max_nodes_exceeded":
        return Trial("probe_continuation", first, queue.resume(TOTAL_NODES), peak, peak_at, probe, probe_peak, probe_at)
    opening, child = select_opening(board)
    result = solve(child, BRANCH_LIMIT, INITIAL_DEPTH - 1, collapse_symmetries=True)
    return Trial("probe_opening", first, result, peak, peak_at, probe, probe_peak, probe_at, opening)


def _record_candidate(row, board, selector, output):
    choose = Mock(wraps=selector)
    with (
        patch(f"{__name__}.solve_with_continuation", wraps=solve_with_continuation) as first_call,
        patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume_call,
        patch(f"{__name__}.solve", wraps=solve) as branch_call,
    ):
        run = _candidate(board, choose)
    _check_result(run.first, row["first_stage"])
    switched = run.route == "probe_opening"
    probe_limits = [PROBE_LIMIT] if run.probe is not None else []
    if run.route in ("direct_continuation", "probe_continuation"):
        probe_limits.append(TOTAL_NODES)
    if (first_call.call_count != 1 or first_call.call_args.args != (board, FIRST_STAGE_NODES, INITIAL_DEPTH)
            or [call.args[1] for call in resume_call.call_args_list] != probe_limits
            or choose.call_count != int(switched) or branch_call.call_count != int(switched)):
        raise ValueError("candidate made unexpected queue, branch or scoring calls")

    route_limit = {"first_stage": FIRST_STAGE_NODES, "probe_win": PROBE_LIMIT,
                   "direct_continuation": TOTAL_NODES, "probe_continuation": TOTAL_NODES, "probe_opening": BRANCH_LIMIT}[run.route]
    queue_result = run.probe if switched else run.result
    queue_limit = PROBE_LIMIT if switched else route_limit
    queue_admitted = queue_result.generated_nodes + 1
    branch_admitted = run.result.generated_nodes + 1 if switched else 0
    if (queue_admitted > queue_limit or branch_admitted > (BRANCH_LIMIT if switched else 0)
            or queue_limit + (BRANCH_LIMIT if switched else 0) > TOTAL_NODES):
        raise ValueError("candidate exceeded its admitted-node budget")
    index = None
    if switched:
        index = board.generate_legal_moves().index(run.opening) + 1
        archived = row["branches"][0]
        if (index != row["methods"]["fusion_first"]["fallback_index"] or move_to_dict(run.opening) != archived["move"]
                or branch_call.call_args.args[1:] != (BRANCH_LIMIT, INITIAL_DEPTH - 1)):
            raise ValueError("candidate searched a different opening or budget")
        if run.result.solved:
            _check_result(run.result, archived["outcome"])
    else:
        _check_result(run.result, row["first_stage"] if run.route == "first_stage" else row["direct"])
    depth = INITIAL_DEPTH - int(switched)
    storage = output / "traces" / f"seed_{row['seed']:06d}" / "candidate.json"
    outcome = _result(run.result, storage, output, row["seed"], route_limit, depth,
                      prefix=(run.opening,) if switched else ())
    probe = None if run.probe is None else {**asdict(run.probe), "moves": [move_to_dict(move) for move in run.probe.moves],
                                          "peak": run.probe_peak, "peak_expansion": run.probe_peak_expansion}
    decisions = {"route": run.route, "fallback_index": index, "solved": run.result.solved,
                 "expanded_nodes": run.result.expanded_nodes + (queue_result.expanded_nodes if switched else 0)}
    evidence = {"first_stage_peak": run.first_peak, "first_peak_expansion": run.first_peak_expansion,
                "probe": probe, "outcome": outcome, "queue_limit": queue_limit, "queue_admitted": queue_admitted,
                "branch_limit": BRANCH_LIMIT if switched else 0, "branch_admitted": branch_admitted,
                "calls": {"first": 1, "resume_limits": probe_limits, "branch": int(switched), "selector": int(switched)}}
    return decisions, evidence


def _measure(seed, selector, output):
    row = _search_selected_deal(seed, output, ("fusion_first",), lambda board: (("fusion_first", selector(board)),))
    board = FreeCellGame(seed=seed)
    baseline, calls = _routed(board, selector, CANDIDATE_WINDOW)
    row["methods"][WINDOW] = _check_routed(baseline, row, "fusion_first", "model_branch", tail_expansions=CANDIDATE_WINDOW)
    row["methods"][CANDIDATE], candidate = _record_candidate(row, board, selector, output)
    if (candidate["first_stage_peak"], candidate["first_peak_expansion"]) != (baseline.peak_foundation_cards,
                                                                          baseline.first_peak_expansion):
        raise ValueError("candidate and baseline measured different first-stage peaks")
    return {**row, "baseline_calls": calls, "candidate_evidence": candidate}


def _measure_batch(deals, value, scorer, output, torch):
    output.mkdir(parents=True, exist_ok=False)

    def select_opening(board):
        return first_fused_opening(board, value, scorer, torch)

    rows = []
    for seed in deals:
        try:
            rows.append(_measure(seed, select_opening, output))
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    return rows


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, history, inputs = _load_inputs(verification, output / "comparison.json", torch)
    rows = _measure_batch(DEALS, value, scorer, output, torch)
    return {"inputs": inputs, "prior_archived_deals_verified": history, "settings": SETTINGS, "deals": DEALS,
            "summary": _summarize(rows, methods=METHODS, pairs=PAIRS), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4651–5000 probe comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening fusion probe holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
