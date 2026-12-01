"""Compare three first-probe rankings on the 23 archived branch deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import (
    REDUCED, SETTINGS as SCAN_SETTINGS, _inputs as _scan_inputs, _summary as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pause_value_holdout import _load_inputs as _load_readouts, _score_nodes
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_probe_search import FIRST_PROBE_NODES


BASELINE = "frozen_20"
LEARNED = "learned_20"
FUSION = "rank_fusion_20"
METHODS = (BASELINE, LEARNED, FUSION)
RESERVED = list(range(5801, 5851))
SETTINGS = {
    **SCAN_SETTINGS["opening"], "methods": list(METHODS),
    "scores": {
        BASELINE: {"20": "frozen", "50": "frozen"},
        LEARNED: {"20": "learned", "50": "frozen"},
        FUSION: {"20": "equal_sum_of_frozen_and_learned_ranks", "50": "frozen"},
    },
    "first_stage_tie": "original_probe_order",
    "fusion_components": {"frozen": 1, "learned": 1},
    "selection_order": ["wins_descending", "lost_frozen_wins_ascending", "covered_deals_descending",
                        "branch_expanded_nodes_ascending", "method_order"],
}


def _inputs(verification, target, torch):
    path, scan, scan_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    cli_proof, _ = read_file_reference(path, scan["inputs"]["cli_holdout"]["verification"])
    _, archived, refs = _scan_inputs(cli_proof, target)
    source_deals = [row["seed"] for _, row in archived]
    rows = scan["cases"]
    if (scan["settings"] != SCAN_SETTINGS or scan["deals"] != source_deals
            or [row["seed"] for row in rows] != source_deals or len(rows) != 23
            or scan["summary"] != _scan_summary(rows) or proof["deals"] != len(rows)
            or proof["source_deals"] != 200 or proof["held_out_5801_5850_used"] is not False
            or set(source_deals).intersection(RESERVED)):
        raise ValueError("the source does not match the verified all-opening scan")
    for name, value in scan["inputs"].items():
        actual = (_reference(*read_file_reference(path, value), target) if "path" in value else
                  {key: _reference(*read_file_reference(path, ref), target) for key, ref in value.items()})
        if actual != refs[name]:
            raise ValueError(f"opening scan refers to a different archive: {name}")

    confirmation, record, _ = _linked_archive(path, scan["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    fit_proof, _ = read_file_reference(confirmation, record["inputs"]["fit"]["verification"])
    _, fit_raw = read_file_reference(confirmation, record["inputs"]["fit"]["report"])
    fit = json.loads(fit_raw)
    if (set(source_deals) | set(RESERVED)).intersection(fit["training_seeds"] + fit["review_seeds"]):
        raise ValueError("the comparison or reserved deals overlap the pause readout fit or review")
    value, scorer, heads, _, model_refs = _load_readouts(fit_proof, target, torch)
    readouts = _reference(*read_file_reference(confirmation, record["inputs"]["readouts"]), target)
    if (refs["frozen_manifest"] != model_refs["frozen_manifest"] or readouts != model_refs["readouts"]
            or model_refs["fit"]["report"] != _reference(*read_file_reference(confirmation, record["inputs"]["fit"]["report"]), target)):
        raise ValueError("the analysis uses different weights from the archived searches")
    return path, rows, {row["seed"]: row for _, row in archived}, value, scorer, heads, {
        "scan": scan_refs, "frozen_manifest": refs["frozen_manifest"], "fit": model_refs["fit"], "readouts": readouts,
    }


def _fused_ranks(frozen, learned):
    rank_sums = [0] * len(frozen)
    for scores in (frozen, learned):
        for rank, index in enumerate(sorted(range(len(scores)), key=lambda i: (-scores[i], i)), 1):
            rank_sums[index] += rank
    return [-rank for rank in rank_sums]


def _scorer(method, value, heads, torch):
    def score(stage, nodes):
        if stage != FIRST_PROBE_NODES or method == BASELINE:
            return _score_nodes("frozen", stage, nodes, value, heads, torch)
        learned = _score_nodes("learned", stage, nodes, value, heads, torch)
        if method == LEARNED:
            return learned
        return _fused_ranks(_score_nodes("frozen", stage, nodes, value, heads, torch), learned)
    return score


def _measure(path, row, original, value, scorer, heads, torch, target):
    seed = row["seed"]
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    if [c for c, _, _ in choices] != row["shortlist"]:
        raise ValueError("the opening shortlist differs from the full scan")
    covered = row["shortlisted_wins_at_1080"]
    coverage = {item["index"]: item["outcome"] for item in row["budgets"][str(REDUCED)]["successors"]}
    methods = {}
    for method in METHODS:
        trial, result, _ = _search_two_stage(choices, value, torch, score_nodes=_scorer(method, value, heads, torch))
        if (trial["phase"], trial["selected_limit"], trial["total_node_limit"]) != ("continuation", REDUCED, FALLBACK_NODES):
            raise ValueError("the ranking changed the archived allocation")
        if method == BASELINE and trial != row["two_stage"]:
            raise ValueError("the frozen ranking differs from the archived run")
        if method == LEARNED and "primary" in original:
            recorded = original["methods"][LEARNED]
            if any(recorded[key] != value for key, value in trial.items()):
                raise ValueError("the learned ranking differs from the archived run")
            _check_result(result, recorded["outcome"])
        outcome = coverage[trial["selected_index"]]
        _check_result(result, outcome)
        if outcome["solved"]:
            trace = _reference(*read_file_reference(path, outcome["trace"]), target)
            outcome = {**outcome, "trace": trace}
        advanced = {probe["index"] for probe in trial["second_attempts"]}
        methods[method] = {**trial, "outcome": outcome, "advanced_winning_indices": [i for i in covered if i in advanced]}
    return {"seed": seed, "shortlist": row["shortlist"], "shortlisted_winning_indices": covered,
            "first_stage_expanded_nodes": row["first_stage_expanded_nodes"], "methods": methods}


def _summary(rows):
    frozen_wins = {row["seed"] for row in rows if row["methods"][BASELINE]["solved"]}
    frozen_advanced = {row["seed"] for row in rows if row["methods"][BASELINE]["advanced_winning_indices"]}
    methods = {}
    for method in METHODS:
        wins = {row["seed"] for row in rows if row["methods"][method]["solved"]}
        advanced = {row["seed"] for row in rows if row["methods"][method]["advanced_winning_indices"]}
        methods[method] = {
            "winning_seeds": sorted(wins), "advanced_winning_seeds": sorted(advanced),
            "advanced_winning_coordinates": sum(len(row["methods"][method]["advanced_winning_indices"]) for row in rows),
            "added_wins": sorted(wins - frozen_wins), "lost_wins": sorted(frozen_wins - wins),
            "added_coverage": sorted(advanced - frozen_advanced), "lost_coverage": sorted(frozen_advanced - advanced),
            "advanced_but_not_selected": sorted(advanced - wins),
            "branch_expanded_nodes": sum(row["methods"][method]["branch_expanded_nodes"] for row in rows),
        }
    return {"deals": len(rows), "shortlist_winning_seeds": [r["seed"] for r in rows if r["shortlisted_winning_indices"]],
            "methods": methods}


def _select(summary):
    def key(method):
        row = summary["methods"][method]
        return (-len(row["winning_seeds"]), len(row["lost_wins"]), -len(row["advanced_winning_seeds"]),
                row["branch_expanded_nodes"])
    return min(METHODS, key=key)


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    target = output / "comparison.json"
    path, scan, original, value, scorer, heads, refs = _inputs(verification, target, torch)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for row in scan:
        try:
            cases.append(_measure(path, row, original[row["seed"]], value, scorer, heads, torch, target))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
    summary = _summary(cases)
    return {"inputs": refs, "settings": SETTINGS, "cases": cases, "deals": [row["seed"] for row in cases],
            "reserved_validation_deals": RESERVED, "summary": summary, "selected": _select(summary)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the all-opening scan")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"first-probe ranking comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
