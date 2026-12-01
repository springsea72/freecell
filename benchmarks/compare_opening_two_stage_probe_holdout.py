"""Compare 20→50-node probes with frozen baselines on deals 5551–5600."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_probe_budgets_holdout import (
    DEALS as FIRST_DEALS, METHODS as BASE_METHODS, SETTINGS as BASE_SETTINGS, _measure as _measure_baselines,
    _summary as _baseline_summary,
)
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.compare_opening_shortlist_probe_holdout import DEPTH, _shortlist
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.replicate_opening_probe_budgets import BATCHES, _load_inputs as _load_previous_inputs
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import score_pending_openings
from opening_probe_search import (
    ADVANCE, FIRST_PROBE_NODES as FIRST, SECOND_PROBE_NODES as SECOND, search_opening_probes,
)
from solver import solve


DEALS = list(range(5551, 5601))
DIAGNOSTIC_DEALS = (5309, 5340, 5458, 5528)
METHODS = (*BASE_METHODS, "two_stage")
SETTINGS = {**BASE_SETTINGS, "methods": list(METHODS), "diagnostic_seeds_excluded": list(DIAGNOSTIC_DEALS),
            "two_stage": {"first_limit": FIRST, "second_limit": SECOND, "advance": ADVANCE,
                          "tie": "original_probe_order", "stop_on_first_win": True}}


def _load_inputs(verification, target, torch):
    path, previous, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    first_path, first, first_refs = _linked_archive(path, previous["inputs"]["first_holdout"], target, summary_key=SUMMARY_KEY)
    rows, old = previous["cases"], first["cases"]
    first_proof, _ = read_file_reference(path, previous["inputs"]["first_holdout"]["verification"])
    new_prior = [seed for cohort in BATCHES.values() for seed in cohort]
    pooled = FIRST_DEALS + new_prior
    earlier = previous["prior_archived_deals_verified"]
    if (previous["settings"] != BASE_SETTINGS or previous["deals"] != new_prior
            or [row["seed"] for row in rows] != new_prior or previous["pooled_deals"] != pooled
            or previous["summary"] != _baseline_summary(rows) or previous["pooled_summary"] != _baseline_summary(old + rows)
            or not proof["pooled_summary_independently_recounted"] or proof["new_deals"] != len(rows)
            or proof["pooled_deals"] != len(pooled) or proof["prior_archived_deals_verified"] != earlier):
        raise ValueError("the verified pooled baselines do not match the fixed probe comparison")
    historical = set(range(3751, 3751 + earlier)) | set(new_prior)
    evaluation = set(DEALS)
    if (historical != set(range(3751, 5551)) or len(DEALS) != len(evaluation) or len(DEALS) != 50
            or historical & evaluation):
        raise ValueError("new deals overlap historical evaluations or the archive is incomplete")
    frozen, raw = read_file_reference(path, previous["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    old_path, old_raw = read_file_reference(first_path, first["inputs"]["later_holdout"]["report"])
    base_path, base_raw = read_file_reference(old_path, json.loads(old_raw)["inputs"]["holdout"]["report"])
    readouts, _ = read_file_reference(base_path, json.loads(base_raw)["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(readouts, target, evaluation, _reference(frozen, raw, target))
    if DEALS != list(range(5551, 5601)):
        raise ValueError("expected the reserved 5551–5600 deals in increasing order")

    value, scorer, verified, count, model_refs = _load_previous_inputs(first_proof, target, torch)
    if verified != old or count != earlier or first_refs != model_refs["first_holdout"] or set(previous["inputs"]) != set(model_refs):
        raise ValueError("the live baselines use different verified model inputs")

    def rebase(link):
        return _reference(*read_file_reference(path, link), target)

    for name, ref in previous["inputs"].items():
        actual = rebase(ref) if name == "frozen_manifest" else {key: rebase(link) for key, link in ref.items()}
        if actual != model_refs[name]:
            raise ValueError("the pooled results use different frozen sources")
    diagnostics = {row["seed"]: row for row in first["diagnostics"] + rows if row["seed"] in DIAGNOSTIC_DEALS}
    return value, scorer, diagnostics, len(historical), {**model_refs, "pooled_baselines": refs}


def _search_two_stage(choices, value, torch, *, score_nodes=None, pause_scorers=None, first_probe_nodes=FIRST,
                      second_probe_nodes=SECOND, advance=ADVANCE):
    def frozen_score(_stage, nodes):
        return score_pending_openings(nodes, value, torch)

    search = search_opening_probes((board for _, _, board in choices), score_nodes or frozen_score,
                                  pause_scorers=pause_scorers, first_probe_nodes=first_probe_nodes,
                                  second_probe_nodes=second_probe_nodes, advance=advance)

    def record(attempt):
        identity = choices[attempt.position][0]
        item = {"index": identity["index"]}
        if attempt.foundation_peak is not None:
            peak, first_peak = attempt.foundation_peak
            item.update(identity, peak=peak, first_peak_expansion=first_peak)
        pending = _pending_record(attempt.pending, attempt.source)
        if attempt.value is not None:
            pending["value"] = attempt.value
        return {**item, "probe": _result_fields(attempt.result), "pending": pending}

    chosen = search.chosen
    return ({"first_attempts": list(map(record, search.first)), "second_attempts": list(map(record, search.second)),
             "phase": search.phase, "selected_index": None if chosen is None else choices[chosen][0]["index"],
             "selected_limit": search.limit, "total_node_limit": search.spent, "branch_expanded_nodes": search.expanded,
             "solved": search.result is not None and search.result.solved}, search.result, chosen)


def _run_two_stage(seed, choices, value, torch, output, *, score_nodes=None, trace_name="two_stage",
                   first_probe_nodes=FIRST, second_probe_nodes=SECOND):
    trial, result, chosen = _search_two_stage(choices, value, torch, score_nodes=score_nodes,
                                             first_probe_nodes=first_probe_nodes, second_probe_nodes=second_probe_nodes)
    outcome = None
    if chosen is not None:
        _, move, board = choices[chosen]
        limit = trial["selected_limit"]
        if result != solve(board, limit, DEPTH, collapse_symmetries=True):
            raise ValueError("the selected queue did not reproduce at its cumulative node limit")
        trace = output / "traces" / f"seed_{seed:06d}" / f"{trace_name}.json"
        outcome = _result(result, trace, output, seed, limit, DEPTH, prefix=(move,))
    return {**trial, "outcome": outcome}


def _measure_staged(seed, value, scorer, torch, output):
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    trial = _run_two_stage(seed, choices, value, torch, output)
    nominal = FALLBACK_NODES - FIRST * (len(choices) - 1) - (SECOND - FIRST) * (min(ADVANCE, len(choices)) - 1)
    cap = trial["selected_limit"] if trial["phase"] == "continuation" else nominal
    candidates = []
    for identity, move, board in choices:
        result = solve(board, cap, DEPTH, collapse_symmetries=True)
        trace = output / "traces" / f"seed_{seed:06d}" / f"two_stage_coverage_{identity['index']:03d}.json"
        if identity["index"] == trial["selected_index"]:
            _check_result(result, trial["outcome"])
        candidates.append({**identity, "outcome": _result(result, trace, output, seed, cap, DEPTH, prefix=(move,))})
    winners = [row["index"] for row in candidates if row["outcome"]["solved"]]
    advanced = {row["index"] for row in trial["second_attempts"]}
    return trial, {"limit": cap, "candidates": candidates, "winning_indices": winners,
                   "advanced_winning_indices": [i for i in winners if i in advanced]}


def _measure(seed, value, scorer, torch, output):
    row = _measure_baselines(seed, value, scorer, torch, output)
    if row["coverage"] is None:
        row["methods"]["two_stage"] = row["methods"]["fusion_first"]
    else:
        trial, coverage = _measure_staged(seed, value, scorer, torch, output)
        trial["total_expanded_nodes"] = row["first_stage"]["expanded_nodes"] + trial["branch_expanded_nodes"]
        row["methods"]["two_stage"] = trial
        row["coverage"]["two_stage"] = coverage
    return row


def _diagnose(seed, archived, value, scorer, torch, output):
    trial, coverage = _measure_staged(seed, value, scorer, torch, output)
    if [r["index"] for r in coverage["candidates"]] != [r["index"] for r in archived["coverage"]["probe_20"]["candidates"]]:
        raise ValueError("the diagnostic shortlist changed")
    summary = {name: {k: archived["methods"][name][k] for k in ("selected_index", "selected_limit", "solved")}
               for name in ("probe_20", "probe_50")}
    return {"seed": seed, "archived_methods": summary, "two_stage": trial, "coverage": coverage}


def _summary(rows):
    base = _baseline_summary(rows)
    triggered = [row for row in rows if row["coverage"] is not None]
    wins = {row["seed"] for row in rows if row["methods"]["two_stage"]["solved"]}
    covered = [row["seed"] for row in triggered if row["coverage"]["two_stage"]["winning_indices"]]
    advanced = [row["seed"] for row in triggered if row["coverage"]["two_stage"]["advanced_winning_indices"]]
    base["methods"]["two_stage"] = {
        "winning_seeds": sorted(wins), "branch_wins": [row["seed"] for row in triggered if row["seed"] in wins],
        "expanded_nodes": sum(row["methods"]["two_stage"]["total_expanded_nodes"] for row in rows),
        "branch_expanded_nodes": sum(row["methods"]["two_stage"]["branch_expanded_nodes"] for row in triggered),
    }
    base["coverage"]["two_stage"] = {
        "covered_seeds": covered, "advanced_covered_seeds": advanced, "covered_misses": sorted(set(covered) - wins),
        "winning_coordinates": sum(len(row["coverage"]["two_stage"]["winning_indices"]) for row in triggered),
    }
    for name in BASE_METHODS:
        baseline = set(base["methods"][name]["winning_seeds"])
        base["pairs"][f"two_stage_vs_{name}"] = {"first_only": sorted(wins - baseline), "second_only": sorted(baseline - wins)}
    return base


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, known, earlier, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    diagnostics = [_diagnose(seed, known[seed], value, scorer, torch, output) for seed in DIAGNOSTIC_DEALS]
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": earlier,
            "summary": _summary(rows), "cases": rows, "diagnostics": diagnostics}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"two-stage opening probe holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
