"""Compare search priorities after the archived opening choice has been fixed."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_opening_probe_holdout_successors import _compare_outcome
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import BASELINE, CANDIDATE, _archived_case
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_promotion_priorities import (
    CAP, CONTROL as FROZEN, RESERVED, SETTINGS as PROMOTION_SETTINGS, _inputs as _promotion_inputs,
    _summary as _promotion_summary,
)
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.confirm_fusion_two_stage_cli_holdout import _inputs as _cli_inputs
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import PROBE_DEPTH
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, FoundationStats, solve


CAPS = {BASELINE: FALLBACK_NODES, CANDIDATE: CAP}
PRIORITIES = (DEFAULT_SEARCH_PRIORITY, BURIED_FIRST_SEARCH_PRIORITY)
SETTINGS = {"branch_caps": CAPS, "branch_depth": PROBE_DEPTH, "priorities": list(PRIORITIES),
            "collapse_symmetries": True, "coordinate_selection": "fixed_archived_fusion_and_frozen_choices"}


def _inputs(verification, target):
    source, promotion, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    scan_proof, _ = read_file_reference(source, promotion["inputs"]["full_scan"]["verification"])
    window, cohort, expected = _promotion_inputs(scan_proof, target)
    rows = promotion["cases"]
    deals = [row["seed"] for row in rows]
    if (_rebase_inputs(source, promotion["inputs"], target) != expected or promotion["settings"] != PROMOTION_SETTINGS
            or promotion["deals"] != deals or deals != [row["seed"] for _, row in cohort] or len(deals) != 60
            or promotion["summary"] != _promotion_summary(rows) or promotion["reserved_validation_deals"] != RESERVED
            or set(deals).intersection(RESERVED) or proof["reserved_validation_deals_used"] is not False
            or proof["counts"]["frozen_baseline_cases_verified"] != len(rows) or proof["byte_identical_reproduction"] is not True):
        raise ValueError("the 60 frozen opening choices do not match their verified archive")

    scan_path, scan, _ = _linked_archive(source, promotion["inputs"]["full_scan"], target, summary_key=SUMMARY_KEY)
    cli_source, cli, cli_refs = _linked_archive(scan_path, scan["inputs"]["cli_comparison"], target, summary_key=SUMMARY_KEY)
    holdout_source, holdout, holdout_refs = _linked_archive(source, promotion["inputs"]["holdout"], target, summary_key=SUMMARY_KEY)
    fitted, _ = read_file_reference(cli_source, cli["inputs"]["finalist_readouts"]["verification"])
    _, previous, _, _ = _cli_inputs(fitted, target)
    all_rows = previous + cli["cases"] + [_archived_case(row) for row in holdout["cases"]]
    triggers = [row for row in all_rows if row["route"] == "model_branch"]
    if [row["seed"] for row in all_rows] != list(range(5601, 6051)) or [row["seed"] for row in triggers] != deals:
        raise ValueError("the baseline comparisons do not cover the same 60 branch deals")
    detailed = {row["seed"]: (cli_source, row) for row in cli["cases"] if row["route"] == "model_branch"}
    detailed.update({row["seed"]: (holdout_source, row) for row in holdout["cases"] if row["primary"]["route"] == "model_branch"})
    return window, source, list(zip(rows, triggers, strict=True)), detailed, {
        "promotion": refs, "cli_confirmation": cli_refs, "holdout": holdout_refs,
        "window_verification": expected["window_verification"], "frozen_manifest": expected["frozen_manifest"],
    }


def _check_fusion_archive(output, detailed, first, move, outcome):
    source, archived = detailed
    if "route" in archived:
        expected = archived["methods"][BASELINE]
        _check_cli_outcome(source, output, expected, {"move": move, "outcome": outcome}, first.expanded_nodes,
                           total_expanded=outcome["expanded_nodes"])
    else:
        expected = archived["primary"]
        if move != expected["opening"] or expected["limit"] != FALLBACK_NODES:
            raise ValueError("the winning coordinates differ from the archived fusion branch")
        _compare_outcome(source, expected["outcome"], output, outcome)


def _measure(source, row, baseline, detailed, value, scorer, torch, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if first.reason != "max_nodes_exceeded" or tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes,
                                                                 tail_expansions=FUSION_TAIL_EXPANSIONS):
        raise ValueError("the deal no longer follows the archived model branch")
    choices = _shortlist(board, value, scorer, torch)
    if [item for item, _, _ in choices] != row["shortlist"]:
        raise ValueError("the frozen shortlist changed")
    by_index = {item["index"]: (item, move, child) for item, move, child in choices}
    staged = row["methods"][FROZEN]
    fixed = {BASELINE: choices[0], CANDIDATE: by_index[staged["selected_index"]]}
    probe_expanded = staged["branch_expanded_nodes"] - staged["outcome"]["expanded_nodes"]
    if probe_expanded < 0 or staged["selected_limit"] != CAP:
        raise ValueError("the baseline probe overhead or budget is invalid")

    methods = {}
    for method, (identity, move, child) in fixed.items():
        cap = CAPS[method]
        results = {}
        for priority in PRIORITIES:
            result = solve(child, cap, PROBE_DEPTH, collapse_symmetries=True, search_priority=priority)
            trace = output / "traces" / f"seed_{seed:06d}" / f"{method}_{priority}.json"
            outcome = _result(result, trace, output, seed, cap, PROBE_DEPTH, priority=priority, prefix=(move,))
            total = first.expanded_nodes + outcome["expanded_nodes"] + (probe_expanded if method == CANDIDATE else 0)
            results[priority] = {"outcome": outcome, "total_expanded_nodes": total}
            if priority == DEFAULT_SEARCH_PRIORITY:
                if any(baseline["methods"][method][key] != field for key, field in (("solved", result.solved), ("total_expanded_nodes", total))):
                    raise ValueError("the original branch no longer matches its verified result")
                if method == CANDIDATE:
                    _compare_outcome(source, staged["outcome"], output, outcome)
                elif detailed is not None:
                    _check_fusion_archive(output, detailed, first, identity["move"], outcome)
        methods[method] = {"opening": identity, "cap": cap, "probe_expanded_nodes": probe_expanded if method == CANDIDATE else 0,
                           "priorities": results}
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "methods": methods}


def _summary(rows):
    summary = {}
    for method in CAPS:
        by_priority = {}
        for priority in PRIORITIES:
            outcomes = [(row["seed"], row["methods"][method]["priorities"][priority]) for row in rows]
            by_priority[priority] = {
                "winning_seeds": [seed for seed, entry in outcomes if entry["outcome"]["solved"]],
                "branch_expanded_nodes": sum(entry["outcome"]["expanded_nodes"] for _, entry in outcomes),
                "total_expanded_nodes": sum(entry["total_expanded_nodes"] for _, entry in outcomes),
            }
        old, new = (set(by_priority[priority]["winning_seeds"]) for priority in PRIORITIES)
        summary[method] = {"priorities": by_priority, "added_wins": sorted(new - old), "lost_wins": sorted(old - new),
                           "common_wins": sorted(old & new)}
    return {"deals": len(rows), "methods": summary}


def run(verification, output):
    window, source, cases, detailed, refs = _inputs(verification, output / "comparison.json")
    value, scorer, torch = load_fusion_routing(window)._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, baseline in cases:
        try:
            rows.append(_measure(source, case, baseline, detailed.get(case["seed"]), value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the fixed opening promotion comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"selected opening search priority comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
