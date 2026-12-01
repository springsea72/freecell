"""Test a fusion-opening retry after a missed original queue on deals 5101–5150."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from unittest.mock import Mock

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_fusion_probe_holdout import METHODS, PAIRS, SETTINGS as PROBE_SETTINGS, TOTAL_NODES, WINDOW
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW, _routed
from benchmarks.replicate_opening_fusion_probe_holdout import (
    DEALS as PREVIOUS_DEALS, FIRST_DEALS, _check_value_exclusions, _load_inputs as _load_models,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from opening_fusion import first_fused_opening
from solver import DEFAULT_SEARCH_PRIORITY, INTERACTIVE_RETRY_MAX_NODES, solve
from trace_io import move_to_dict


DEALS = list(range(5101, 5151))
RETRY_NAMES = ("fusion_opening", "default_restart")
SETTINGS = {"tail_expansions": CANDIDATE_WINDOW, "first_stage_nodes": FIRST_STAGE_NODES, "primary_limit": TOTAL_NODES,
            "root_depth": INITIAL_DEPTH, "opening_depth": INITIAL_DEPTH - 1, "collapse_symmetries": True,
            "search_priority": DEFAULT_SEARCH_PRIORITY, "retry_trigger": ["continuation", "max_nodes_exceeded"],
            "retry_budgets": dict(zip(RETRY_NAMES, (FALLBACK_NODES, INTERACTIVE_RETRY_MAX_NODES), strict=True))}


def _historical_pilot(rows):
    eligible = [row for row in rows if row["methods"][WINDOW]["route"] == "continuation"
                and row["direct"]["reason"] == "max_nodes_exceeded"]
    return {"deals": len(rows), "eligible_seeds": [row["seed"] for row in eligible],
            "fusion_retry_winning_seeds": [row["seed"] for row in eligible if row["methods"]["fusion_first"]["solved"]]}


def _load_inputs(verification, target, torch):
    source, second, second_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    first_path, first, first_refs = _linked_archive(source, second["inputs"]["first_probe_comparison"], target,
                                                   summary_key=SUMMARY_KEY)
    first_verification, _ = read_file_reference(target, first_refs["verification"])
    value_verification, _ = read_file_reference(source, second["inputs"]["budget_value_exclusions"]["verification"])
    previous, value, scorer, earlier, model_refs = _load_models(first_verification, value_verification, target, torch)
    pooled = previous + second["cases"]
    if (first["cases"] != previous or second["settings"] != PROBE_SETTINGS or second["deals"] != PREVIOUS_DEALS
            or [row["seed"] for row in pooled] != FIRST_DEALS + PREVIOUS_DEALS
            or second["summary"] != _summarize(second["cases"], methods=METHODS, pairs=PAIRS)
            or second["pooled_deals"] != FIRST_DEALS + PREVIOUS_DEALS
            or second["pooled_summary"] != _summarize(pooled, methods=METHODS, pairs=PAIRS)
            or proof["prior_archived_deals_verified"] != earlier or second["prior_archived_deals_verified"] != earlier
            or not proof["pooled_summary_independently_recounted"] or not (second["selected"] == proof["selected"] == WINDOW)):
        raise ValueError("the prior comparisons do not establish the frozen window and deal history")
    for key, ref in second["inputs"].items():
        rebased = (_reference(*read_file_reference(source, ref), target) if key == "frozen_manifest" else
                   {label: _reference(*read_file_reference(source, link), target) for label, link in ref.items()})
        if rebased != model_refs[key]:
            raise ValueError("the prior comparison uses different verified inputs")
    historical = set(range(3751, 3751 + earlier)) | set(PREVIOUS_DEALS)
    evaluation = set(DEALS)
    if historical != set(range(3751, 5101)) or len(DEALS) != 50 or len(evaluation) != 50 or historical & evaluation:
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    frozen, raw = read_file_reference(first_path, first["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    _check_value_exclusions(value_verification, target, evaluation, model_refs["frozen_manifest"])
    if DEALS != list(range(5101, 5151)):
        raise ValueError("expected the reserved retry deals in increasing seed order")
    return value, scorer, len(historical), _historical_pilot(pooled), {**model_refs, "second_probe_comparison": second_refs}


def _record_primary(seed, baseline, calls, output):
    stage, outcome = baseline.first, baseline.result
    opening = baseline.opening_move
    prefix = (opening,) if opening is not None else ()
    primary_cap = {"first_stage": FIRST_STAGE_NODES, "continuation": TOTAL_NODES, "model_branch": FALLBACK_NODES}[baseline.route]
    storage = output / "traces" / f"seed_{seed:06d}"
    primary = {"route": baseline.route, "outcome": _result(outcome, storage / "primary.json", output, seed, primary_cap,
                                                          INITIAL_DEPTH - len(prefix), prefix=prefix),
               "opening": None if opening is None else move_to_dict(opening), "limit": primary_cap,
               "total_expanded_nodes": outcome.expanded_nodes + (stage.expanded_nodes if prefix else 0), "calls": calls}
    first = {**asdict(stage), "moves": list(map(move_to_dict, stage.moves))}
    return {"seed": seed, "first_stage": first, "peak_foundation_cards": baseline.peak_foundation_cards,
            "first_peak_expansion": baseline.first_peak_expansion, "primary": primary}


def _measure(seed, select_opening, output):
    board = FreeCellGame(seed=seed)
    baseline, calls = _routed(board, select_opening, CANDIDATE_WINDOW)
    row = _record_primary(seed, baseline, calls, output)
    outcome = baseline.result
    storage = output / "traces" / f"seed_{seed:06d}"
    retries = {}
    if baseline.route == "continuation" and outcome.reason == "max_nodes_exceeded":
        if outcome.solved or outcome.generated_nodes + 1 != TOTAL_NODES:
            raise ValueError("retry trigger did not consume the original queue's node budget")
        choose = Mock(wraps=select_opening)
        move, child = choose(board)
        fusion = solve(child, FALLBACK_NODES, INITIAL_DEPTH - 1, collapse_symmetries=True)
        default = solve(board, INTERACTIVE_RETRY_MAX_NODES, INITIAL_DEPTH, collapse_symmetries=True)
        for name, result, budget, start, selections in (
            ("fusion_opening", fusion, FALLBACK_NODES, (move,), choose.call_count),
            ("default_restart", default, INTERACTIVE_RETRY_MAX_NODES, (), 0),
        ):
            depth = INITIAL_DEPTH - len(start)
            if result.generated_nodes + 1 > budget or selections != len(start):
                raise ValueError("a retry exceeded its node budget or selected an unexpected opening")
            retries[name] = {"limit": budget, "depth": depth, "opening": move_to_dict(move) if start else None,
                             "outcome": _result(result, storage / f"{name}.json", output, seed, budget, depth, prefix=start),
                             "selector_calls": selections, "extra_expanded_nodes": result.expanded_nodes,
                             "total_expanded_nodes": outcome.expanded_nodes + result.expanded_nodes}
    return {**row, "retries": retries}


def _summary(rows):
    eligible = [row for row in rows if row["retries"]]
    initial = [row["seed"] for row in rows if row["primary"]["outcome"]["solved"]]
    before = sum(row["primary"]["total_expanded_nodes"] for row in rows)
    arms = {}
    for name in RETRY_NAMES:
        wins = [row["seed"] for row in eligible if row["retries"][name]["outcome"]["solved"]]
        extra = sum(row["retries"][name]["extra_expanded_nodes"] for row in eligible)
        arms[name] = {"additional_wins": wins, "solved": len(initial) + len(wins), "extra_expanded_nodes": extra,
                      "total_expanded_nodes": before + extra}
    f, d = (set(arms[name]["additional_wins"]) for name in RETRY_NAMES)
    return {"deals": len(rows), "primary_solved_seeds": initial, "primary_expanded_nodes": before,
            "eligible_seeds": [row["seed"] for row in eligible], "retries": arms,
            "head_to_head": {"fusion_only_seeds": sorted(f - d), "default_only_seeds": sorted(d - f),
                             "both_solved_seeds": sorted(f & d), "neither_solved": len(eligible) - len(f | d)}}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, history, pilot, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)

    def select_opening(board):
        return first_fused_opening(board, value, scorer, torch)

    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, select_opening, output))
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": history,
            "historical_pilot": pilot, "summary": _summary(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5051–5100 combination holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"fusion opening retry comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
