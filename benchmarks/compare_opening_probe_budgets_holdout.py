"""Compare 50- and 20-node opening probes on the reserved deals 5401–5450."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_probe_holdout_successors import (
    SETTINGS as SCAN_SETTINGS, _inputs as _load_scan_inputs, _summary as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_opening_retry_holdout import _record_primary
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_pending_value_holdout import (
    DEALS as PRIOR_DEALS, SETTINGS as PRIOR_SETTINGS, _live,
)
from benchmarks.compare_opening_shortlist_probe_holdout import DEPTH, _shortlist
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW, _routed
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import first_fused_opening
from solver import solve


DEALS = list(range(5401, 5451))
DIAGNOSTIC_DEALS = (5309, 5340)
PROBES = {"probe_50": 50, "probe_20": 20}
METHODS = ("fusion_first", *PROBES)
SETTINGS = {
    **{name: PRIOR_SETTINGS[name] for name in ("branch_nodes", "candidate_limit", "branch_depth", "tail_expansions",
                                               "collapse_symmetries", "search_priority", "shortlist_order",
                                               "pending_state", "pending_value_tie")},
    "methods": list(METHODS), "probe_nodes": PROBES, "selector": "pending_value",
    "diagnostic_seeds_excluded": list(DIAGNOSTIC_DEALS),
}


def _load_inputs(verification, target, torch):
    path, scan, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    cases = scan["cases"]
    coordinates = scan["summary"]["legal_coordinates"]
    if (scan["settings"] != SCAN_SETTINGS or scan["deals"] != [row["seed"] for row in cases]
            or scan["summary"] != _scan_summary(cases) or len(cases) != proof["deals"] or len(cases) != 12
            or proof["same_coordinate_searches_by_budget"] != {"900": coordinates, "1250": coordinates}
            or scan["summary"]["by_budget"]["1250"]["recoverable_seeds"] != list(DIAGNOSTIC_DEALS)
            or scan["summary"]["by_budget"]["900"]["recoverable_seeds"]):
        raise ValueError("the two-budget scan does not match the verified source")
    prior_proof, _ = read_file_reference(path, scan["inputs"]["later_holdout"]["verification"])
    prior_path, prior_raw = read_file_reference(path, scan["inputs"]["later_holdout"]["report"])
    prior = json.loads(prior_raw)
    earlier = prior["prior_archived_deals_verified"]
    historical = set(range(3751, 3751 + earlier)) | set(PRIOR_DEALS)
    evaluation = set(DEALS)
    if (prior["deals"] != PRIOR_DEALS or historical != set(range(3751, 5401))
            or len(DEALS) != len(evaluation) or len(DEALS) != 50 or evaluation & historical):
        raise ValueError("new deals overlap historical evaluations or the previous archive is incomplete")
    frozen, raw = read_file_reference(path, scan["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    base_path, base_raw = read_file_reference(prior_path, prior["inputs"]["holdout"]["report"])
    readouts, _ = read_file_reference(base_path, json.loads(base_raw)["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(readouts, target, evaluation, _reference(frozen, raw, target))
    if DEALS != list(range(5401, 5451)):
        raise ValueError("expected the reserved 5401–5450 deals in increasing order")

    value, scorer, _, verified = _load_scan_inputs(prior_proof, target, torch)

    def rebase(link):
        return _reference(*read_file_reference(path, link), target)

    for name, ref in scan["inputs"].items():
        if (rebase(ref) if name == "frozen_manifest" else {key: rebase(link) for key, link in ref.items()}) != verified[name]:
            raise ValueError("the scan used different frozen models or input archives")
    known = {row["seed"]: row for row in cases if row["seed"] in DIAGNOSTIC_DEALS}
    if set(proof["confirmed_winning_limits"]) != {str(seed) for seed in known}:
        raise ValueError("missing winning limit checks for the diagnostic deals")
    for seed, evidence in proof["confirmed_winning_limits"].items():
        if (evidence["opening_index"] not in known[int(seed)]["shortlisted_wins_at_1250"]
                or not evidence["same_result_at_1110"] or evidence["winning_limit_checked"] > 1110):
            raise ValueError("the budget diagnostic does not match the verified winning coordinates")
    return value, scorer, known, len(historical), {**verified, "two_budget_scan": refs}


def _probe_methods(seed, choices, value, torch, output):
    methods, coverage = {}, {}
    for name, probe_nodes in PROBES.items():
        trial = _live(seed, "pending_value", choices, value, torch, output, probe_nodes=probe_nodes, trace_name=name)
        cap = FALLBACK_NODES - (len(choices) - 1) * probe_nodes
        measured = []
        for identity, move, child in choices:
            result = solve(child, cap, DEPTH, collapse_symmetries=True)
            path = output / "traces" / f"seed_{seed:06d}" / f"coverage_{cap}_move_{identity['index']:03d}.json"
            outcome = _result(result, path, output, seed, cap, DEPTH, prefix=(move,))
            if identity["index"] == trial["selected_index"]:
                _check_branch(trial["outcome"], outcome)
            measured.append({**identity, "outcome": outcome})
        methods[name] = trial
        coverage[name] = {"limit": cap, "candidates": measured,
                          "winning_indices": [row["index"] for row in measured if row["outcome"]["solved"]]}
    for low, high in zip(coverage["probe_50"]["candidates"], coverage["probe_20"]["candidates"], strict=True):
        if low["outcome"]["solved"]:
            _check_branch(low["outcome"], high["outcome"])
    return methods, coverage


def _measure(seed, value, scorer, torch, output):
    board = FreeCellGame(seed=seed)
    baseline, calls = _routed(board, lambda game: first_fused_opening(game, value, scorer, torch), CANDIDATE_WINDOW)
    row = _record_primary(seed, baseline, calls, output)
    shared = {"solved": baseline.result.solved, "total_expanded_nodes": row["primary"]["total_expanded_nodes"]}
    methods, coverage = {"fusion_first": shared}, None
    if baseline.route == "model_branch":
        choices = _shortlist(board, value, scorer, torch)
        if choices[0][1] != baseline.opening_move:
            raise ValueError("the shortlist does not start with the current fusion move")
        trials, coverage = _probe_methods(seed, choices, value, torch, output)
        for name, trial in trials.items():
            methods[name] = {**trial, "total_expanded_nodes": baseline.first.expanded_nodes + trial["branch_expanded_nodes"]}
    else:
        methods.update(dict.fromkeys(PROBES, shared))
    return {**row, "methods": methods, "coverage": coverage}


def _diagnose(seed, known, value, scorer, torch, output):
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    if [item for item, _, _ in choices] != known["shortlist"]:
        raise ValueError("the diagnostic shortlist changed")
    methods, coverage = _probe_methods(seed, choices, value, torch, output)
    if (coverage["probe_50"]["winning_indices"] != known["shortlisted_wins_at_900"]
            or coverage["probe_20"]["winning_indices"] != known["shortlisted_wins_at_1250"]):
        raise ValueError("the diagnostic no longer recovers the confirmed winning openings")
    for key, recorded in known["probe_trials"]["pending_value"].items():
        if key == "outcome" and recorded is not None:
            _check_branch(recorded, methods["probe_50"][key])
        elif recorded != methods["probe_50"][key]:
            raise ValueError("the historical 50-node probe changed")
    return {"seed": seed, "known_winning_indices": known["shortlisted_wins_at_1250"],
            "methods": methods, "coverage": coverage}


def _summary(rows):
    triggered = [row for row in rows if row["coverage"] is not None]
    wins = {name: {row["seed"] for row in rows if row["methods"][name]["solved"]} for name in METHODS}
    return {
        "triggered_seeds": [row["seed"] for row in triggered],
        "methods": {name: {"winning_seeds": sorted(wins[name]),
                           "branch_wins": [row["seed"] for row in triggered if row["methods"][name]["solved"]],
                           "expanded_nodes": sum(row["methods"][name]["total_expanded_nodes"] for row in rows),
                           "branch_expanded_nodes": sum(row["methods"][name]["total_expanded_nodes"] -
                                                        row["first_stage"]["expanded_nodes"] for row in triggered)}
                    for name in METHODS},
        "coverage": {name: {"covered_seeds": [row["seed"] for row in triggered if row["coverage"][name]["winning_indices"]],
                            "winning_coordinates": sum(len(row["coverage"][name]["winning_indices"]) for row in triggered),
                            "covered_misses": [row["seed"] for row in triggered if row["coverage"][name]["winning_indices"]
                                               and row["seed"] not in wins[name]]}
                     for name in PROBES},
        "pairs": {f"{a}_vs_{b}": {"first_only": sorted(wins[a] - wins[b]), "second_only": sorted(wins[b] - wins[a])}
                  for a, b in (("probe_20", "fusion_first"), ("probe_50", "fusion_first"), ("probe_20", "probe_50"))},
    }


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
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening probe-budget holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
