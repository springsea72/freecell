"""Compare three first-probe scores within the actual 1,080-node final limit."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import REDUCED
from benchmarks.analyze_model_branch_successors import BUDGETS, RESERVED, SETTINGS as SCAN_SETTINGS
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_first_probe_rankings import BASELINE, METHODS, SETTINGS as SCORE_SETTINGS, _scorer, _summary as _rank_summary
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_pause_value_holdout import _load_inputs as _load_readouts
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.time_initial_branch_search import _check_result
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_probe_search import PROBE_DEPTH
from solver import solve


SETTINGS = {
    **SCAN_SETTINGS, "opening_budgets": [REDUCED], "search_every_legal_coordinate": False,
    "branch_budget": FALLBACK_NODES, "scores": SCORE_SETTINGS["scores"],
    "first_stage_tie": SCORE_SETTINGS["first_stage_tie"],
}


def _inputs(verification, fit_verification, target, torch):
    path, scan, scan_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = scan["cases"]
    deals = [row["seed"] for row in rows]
    if (scan["settings"] != SCAN_SETTINGS or deals != scan["deals"] or len(set(deals)) != len(deals) or len(deals) != 17
            or scan["source_deals"] != list(range(6901, 7051)) or set(deals) - set(scan["source_deals"])
            or scan["reserved_validation_deals"] != RESERVED or set(deals) & set(RESERVED)
            or proof["failed_model_branches"] != deals or proof["terminal_deals_checked"] != len(scan["source_deals"])
            or proof["reserved_validation_deals_used"] is not False):
        raise ValueError("expected the verified 17 failed model branches")
    window, _ = read_file_reference(path, scan["inputs"]["window"])
    for name, ref in scan["inputs"].items():
        if name != "window":
            read_file_reference(path, ref)
    traces = [entry["outcome"]["trace"] for row in rows for cap in BUDGETS
              for entry in row["budgets"][str(cap)]["successors"] if entry["outcome"]["solved"]]
    if (len(traces) != proof["exact_replayed_winning_traces"]
            or proof["fixed_budget_searches_reproduced"] != len(BUDGETS) * proof["legal_coordinates_checked"]):
        raise ValueError("the previous budget scan differs from its independent counts")
    for trace in traces:
        read_file_reference(path, trace)

    value, scorer, heads, _, refs = _load_readouts(fit_verification, target, torch)
    fit_path, fit_raw = read_file_reference(target, refs["fit"]["report"])
    fit = json.loads(fit_raw)
    training, review = set(fit["training_seeds"]), set(fit["review_seeds"])
    evaluation = set(scan["source_deals"]) | set(RESERVED)
    if training & review or evaluation.intersection(training | review):
        raise ValueError("the readout training, review, and evaluation deals are not isolated")
    manifest, manifest_raw = read_file_reference(target, refs["frozen_manifest"])
    _check_model_splits(manifest, manifest_raw, evaluation)
    fit_manifest, _ = read_file_reference(fit_path, fit["inputs"]["frozen_manifest"])
    routing = load_fusion_routing(window)
    if manifest.resolve() != fit_manifest.resolve() or all(manifest.resolve() != path.resolve() for path in routing.input_paths):
        raise ValueError("the verified scan and readout differ in frozen model provenance")
    splits = {"readout_training_deals": sorted(training), "readout_review_deals": sorted(review),
              "archived_evaluation_deals": scan["source_deals"], "reserved_validation_deals": RESERVED}
    return rows, (value, scorer, heads, torch), splits, {
        "scan": scan_refs, "fit": refs["fit"], "readouts": refs["readouts"],
        "label_manifest": refs["label_manifest"], "frozen_manifest": refs["frozen_manifest"],
    }


def _labels(row, choices, output):
    seed = row["seed"]
    wider = row["budgets"][str(BUDGETS[0])]["successors"]
    labels = []
    for identity, move, board in choices:
        index = identity["index"]
        higher = wider[index - 1]
        if any(higher[key] != identity[key] for key in ("index", "move", "symmetry_class")):
            raise ValueError("a fixed candidate differs from its previously measured coordinate")
        result = solve(board, REDUCED, PROBE_DEPTH, collapse_symmetries=True)
        path = output / "traces" / f"seed_{seed:06d}" / f"move_{index:03d}_nodes_{REDUCED}.json"
        outcome = _result(result, path, output, seed, REDUCED, PROBE_DEPTH, prefix=(move,))
        if result.solved:
            _check_branch(outcome, higher["outcome"])
        labels.append({**identity, "outcome": outcome})
    return labels


def _measure(row, models, output):
    value, scorer, heads, torch = models
    choices = _shortlist(FreeCellGame(seed=row["seed"]), value, scorer, torch)
    if [identity for identity, _, _ in choices] != row["shortlist"]:
        raise ValueError("the archived eight-candidate list changed")
    labels = _labels(row, choices, output)
    outcomes = {entry["index"]: entry["outcome"] for entry in labels}
    winning = [entry["index"] for entry in labels if entry["outcome"]["solved"]]
    methods = {}
    for method in METHODS:
        trial, result, _ = _search_two_stage(choices, value, torch, score_nodes=_scorer(method, value, heads, torch))
        if ((trial["phase"], trial["selected_limit"], trial["total_node_limit"]) != ("continuation", REDUCED, FALLBACK_NODES)
                or len(trial["first_attempts"]) != SCAN_SETTINGS["shortlist_size"]
                or len(trial["second_attempts"]) != SCAN_SETTINGS["finalist_slots"]):
            raise ValueError("the score comparison changed the fixed two-stage allocation")
        if method == BASELINE and trial != row["two_stage"]:
            raise ValueError("the live frozen baseline did not reproduce the archived probes")
        outcome = outcomes[trial["selected_index"]]
        _check_result(result, outcome)
        advanced = {entry["index"] for entry in trial["second_attempts"]}
        methods[method] = {**trial, "outcome": outcome, "advanced_winning_indices": [i for i in winning if i in advanced],
                           "total_expanded_nodes": row["first_stage_expanded_nodes"] + trial["branch_expanded_nodes"]}
    return {"seed": row["seed"], "shortlist": labels, "shortlisted_winning_indices": winning,
            "first_stage_expanded_nodes": row["first_stage_expanded_nodes"], "methods": methods}


def _summary(rows):
    summary = _rank_summary(rows)
    for method, data in summary["methods"].items():
        data["selected_winning_seeds"] = [row["seed"] for row in rows
                                        if row["methods"][method]["selected_index"] in row["shortlisted_winning_indices"]]
        if data["selected_winning_seeds"] != data["winning_seeds"]:
            raise ValueError("the fixed labels and live selected queue disagree")
        data["total_expanded_nodes"] = sum(row["methods"][method]["total_expanded_nodes"] for row in rows)
        data["extra_expanded_nodes_vs_frozen"] = data["branch_expanded_nodes"] - summary["methods"][BASELINE]["branch_expanded_nodes"]
    summary["fixed_budget_labels"] = sum(len(row["shortlist"]) for row in rows)
    summary["winning_coordinates"] = sum(len(row["shortlisted_winning_indices"]) for row in rows)
    summary["staged_searches"] = len(rows) * len(METHODS)
    return summary


def run(verification, fit_verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, models, splits, refs = _inputs(verification, fit_verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for row in rows:
        try:
            cases.append(_measure(row, models, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        print(f"checked {len(cases)}/{len(rows)} model branches (seed {row['seed']})", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "splits": splits, "deals": [row["seed"] for row in cases],
            "cases": cases, "summary": _summary(cases)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6901–7050 all-opening scan")
    parser.add_argument("--fit-verification", required=True, type=Path, help="verified original pause value readout fit")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.fit_verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"model-branch ranking comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
