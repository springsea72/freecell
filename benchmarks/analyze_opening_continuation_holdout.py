"""Search all openings at both branch limits on the verified 4501–4550 misses."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_initial_fallback_state_value import _pairwise_summary, _scored_ranking, _successor_values
from benchmarks.analyze_initial_opening_value_holdouts import _mixed_representatives
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_initial_opening_value_holdout import SEARCH_SETTINGS, _opening_children
from benchmarks.compare_opening_continuation_holdout import (
    BRANCH_NODES, CONTINUATION_LIMIT, CONTINUATION_NODES, DEALS, METHODS, PAIRS, _load_inputs as _load_holdout_inputs,
)
from benchmarks.measure_initial_opening_node_limits import _measure_path
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
from learned_policy_eval import _rerank_adjustment
from solver import solve


BUDGETS = (BRANCH_NODES, FALLBACK_NODES)
RANKINGS = ("heuristic", "frozen_action_combined", "shared_encoder_value")


def _load_inputs(verification, target, torch):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, report_data = read_file_reference(verification, proof["report"])
    report = json.loads(report_data)
    expected = {**SEARCH_SETTINGS, "continuation_nodes": CONTINUATION_NODES, "continuation_limit": CONTINUATION_LIMIT,
                "split_branch_nodes": BRANCH_NODES, "opening_rank": 2, "value_model": "shared_encoder"}
    cases = report["cases"]
    misses = [row for row in cases if not row["first_stage"]["solved"]]
    branches = sum(len(row["branches"]) for row in misses)
    if (report["deals"] != DEALS or [row["seed"] for row in cases] != DEALS or report["settings"] != expected
            or proof["deals"] != len(DEALS) or not proof["summary_recounted"] or not proof["byte_identical_reproduction"]
            or len(misses) != proof["resumed_continuations_matched"] or len(misses) != 16
            or branches != 64 or branches != proof["unique_fallback_searches"]
            or [row["seed"] for row in misses if row["direct"]["solved"]] != [4536]):
        raise ValueError("archived holdout misses or search settings differ from the verified design")
    summary = _summarize(cases, methods=METHODS, pairs=PAIRS)
    if any(report["summary"].get(key) != value for key, value in summary.items()):
        raise ValueError("archived paired summary differs from its cases")

    limits_proof, _ = read_file_reference(source, report["inputs"]["node_limits"]["verification"])
    model, prior, archives = _load_holdout_inputs(limits_proof, target, torch)
    manifest, raw = read_file_reference(source, report["inputs"]["frozen_manifest"])
    if (_reference(manifest, raw, target) != archives["frozen_manifest"]
            or prior != report["prior_archived_deals_verified"] or prior != proof["prior_archived_deals_verified"]):
        raise ValueError("archive and frozen model differ from the verified holdout")
    original = json.loads(raw)["checkpoints"]["frozen"]
    baseline, _ = load_checkpoint(manifest.parent / original["path"], "cpu", expected_sha256=original["sha256"])
    return source, misses, model, prepare_legal_move_scorer(baseline), {
        "comparison": _reference(source, report_data, target), "verification": _reference(verification, proof_data, target),
        "frozen_manifest": _reference(manifest, raw, target), "node_limits": archives["node_limits"],
    }


def _check_archived_branches(source, archived, scans, output):
    by_branch = {(budget, row["index"]): row for budget in BUDGETS for row in scans[budget]["successors"]}
    keys = {(branch["node_limit"], branch["index"]) for branch in archived}
    if len(keys) != len(archived):
        raise ValueError("archived holdout has duplicate branch coordinates and budgets")
    for branch in archived:
        actual = by_branch[branch["node_limit"], branch["index"]]
        if branch["move"] != actual["move"]:
            raise ValueError("archived branch coordinates changed")
        _check_branch(branch["outcome"], actual["outcome"])
        if actual["outcome"]["solved"]:
            _, data = read_file_reference(source, branch["outcome"]["trace"])
            if (output / actual["outcome"]["trace"]["path"]).read_bytes() != data:
                raise ValueError("archived branch trace changed")


def _measure(source, case, model, scorer, output, torch):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    _check_result(solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True), case["first_stage"])
    _check_result(solve(board, CONTINUATION_LIMIT, INITIAL_DEPTH, collapse_symmetries=True), case["continuation"])
    legal = board.generate_legal_moves()
    children = _opening_children(board, legal)
    raw = scorer(board, legal, state_key=board.state_key())
    if [move for move, _ in raw] != legal or any(not isfinite(score) for _, score in raw):
        raise ValueError("action scorer returned invalid opening scores")
    adjustments = [_rerank_adjustment(board, move) for move in legal]
    scores = {"heuristic": adjustments,
              "frozen_action_combined": [score + bonus for (_, score), bonus in zip(raw, adjustments, strict=True)],
              "shared_encoder_value": _successor_values(children, model, torch)}
    scans = {budget: _measure_successors(seed, board, legal, output, budget=budget, trace_suffix=f"_{budget}")
             for budget in BUDGETS}
    _check_archived_branches(source, case["branches"], scans, output)
    for budget, entry in scans.items():
        winners = set(entry["solving_indices"])
        successors = entry["successors"]
        entry["rankings"] = {name: _scored_ranking(successors, dict(enumerate(values, 1)), winners)
                             for name, values in scores.items()}
        if (entry["rankings"]["heuristic"]["selected_index"] != case["selected_indices"]["heuristic"]
                or entry["rankings"]["shared_encoder_value"]["selected_index"] != case["selected_indices"]["value"]):
            raise ValueError(f"second-ranked opening differs from the archived selections at {budget}")
        entry["mixed_class_representatives"] = _mixed_representatives(
            successors, winners, entry["mixed_symmetry_classes"], entry["rankings"],
        )
    smaller, larger = [set(scans[budget]["solving_indices"]) for budget in BUDGETS]
    if smaller - larger:
        raise ValueError("a shorter branch search solved while a longer search did not")
    limit = _measure_path(source, case, output) if case["direct"]["solved"] else None
    return {"seed": seed, "scores": scores, "budgets": scans, "archived_branches_matched": len(case["branches"]),
            "winning_coordinates_lost_at_1150": sorted(larger - smaller), "direct_continuation_limit": limit}


def _summary(rows):
    budgets = {}
    for budget in BUDGETS:
        recoverable = [row["seed"] for row in rows if row["budgets"][budget]["solving_indices"]]
        ranked = {}
        for name in RANKINGS:
            ranks = {row["seed"]: row["budgets"][budget]["rankings"][name] for row in rows}
            ranked[name] = {"pairs_by_coordinate": _pairwise_summary(list(ranks.values()), "pairs_by_coordinate"),
                            "pairs_by_representative": _pairwise_summary(list(ranks.values()), "pairs_by_representative"),
                            "first_winning_representative_rank": {seed: ranks[seed]["first_deduplicated_win_rank"] for seed in recoverable},
                            "second_rank_wins": [seed for seed, item in ranks.items() if item["selected_solved"]]}
        budgets[budget] = {"winning_openings": sum(len(row["budgets"][budget]["solving_indices"]) for row in rows),
                           "recoverable_seeds": recoverable, "rankings": ranked}
    short, full = BUDGETS
    selected = set(budgets[full]["rankings"]["heuristic"]["second_rank_wins"])
    selected.update(budgets[full]["rankings"]["shared_encoder_value"]["second_rank_wins"])
    return {"first_stage_failures": len(rows), "legal_openings": sum(len(row["scores"]["heuristic"]) for row in rows),
            "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows), "budgets": budgets,
            "winning_coordinates_lost_at_1150": sum(len(row["winning_coordinates_lost_at_1150"]) for row in rows),
            "recoverable_seeds_lost_at_1150": sorted(set(budgets[full]["recoverable_seeds"]) - set(budgets[short]["recoverable_seeds"])),
            "missed_by_both_original_selectors": sorted(set(budgets[full]["recoverable_seeds"]) - selected),
            "direct_continuation_limits": {row["seed"]: row["direct_continuation_limit"]["minimum_winning_limit"]
                                           for row in rows if row["direct_continuation_limit"] is not None}}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, misses, model, scorer, inputs = _load_inputs(verification, output / "successors.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in misses:
        try:
            rows.append(_measure(source, case, model, scorer, output, torch))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        if len(rows) % 4 == 0:
            print(f"searched both opening budgets for {len(rows)}/{len(misses)} deals", file=sys.stderr, flush=True)
    return {"inputs": inputs, "deals": [row["seed"] for row in rows], "summary": _summary(rows), "cases": rows,
            "settings": {**SEARCH_SETTINGS, "opening_budgets": list(BUDGETS), "rankings": list(RANKINGS),
                         "pytorch_version": str(torch.__version__), "torch_threads": 1}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4501–4550 continuation holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening continuation analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
