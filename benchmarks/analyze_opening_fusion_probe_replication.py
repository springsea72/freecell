"""Check both opening budgets on the second probe holdout and compare winning limits."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_fusion_probe_holdout import SCAN_SETTINGS, _measure_cases, _summary
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_opening_fusion_probe_holdout import CANDIDATE, METHODS, PAIRS, SETTINGS, WINDOW
from benchmarks.replicate_opening_fusion_probe_holdout import DEALS, FIRST_DEALS
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES


PROBE_CUTS = (0, 50, 100, 125, 175, 200, 250)


def _load_inputs(verification, first_scan, target):
    path, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    _, prior, prior_refs = _linked_archive(path, report["inputs"]["first_probe_comparison"], target, summary_key=SUMMARY_KEY)
    scan_path, scan, scan_refs = _archive(first_scan, target, summary_key=SUMMARY_KEY)
    linked_refs = {name: _reference(*read_file_reference(scan_path, ref), target) for name, ref in scan["inputs"].items()}
    prior_misses = [row["seed"] for row in prior["cases"] if not row["first_stage"]["solved"]]
    misses = [row for row in report["cases"] if not row["first_stage"]["solved"]]
    if (linked_refs != prior_refs or prior["deals"] != FIRST_DEALS or prior["settings"] != SETTINGS
            or scan["settings"] != SCAN_SETTINGS or scan["deals"] != prior_misses
            or [row["seed"] for row in scan["cases"]] != prior_misses or scan["summary"] != _summary(scan["cases"])):
        raise ValueError("the first-batch scan does not match the pooled comparison")
    if (report["deals"] != DEALS or [row["seed"] for row in report["cases"]] != DEALS or report["settings"] != SETTINGS
            or report["summary"] != _summarize(report["cases"], methods=METHODS, pairs=PAIRS)
            or report["pooled_deals"] != FIRST_DEALS + DEALS
            or report["pooled_summary"] != _summarize(prior["cases"] + report["cases"], methods=METHODS, pairs=PAIRS)
            or not proof["pooled_summary_independently_recounted"] or proof["baseline_calls_verified"] != len(DEALS)
            or proof["candidate_calls_and_budgets_verified"] != len(DEALS) or len(misses) != 15
            or proof["independent_opening_selections"] != len(misses) or proof["independent_reduced_openings"] != 14):
        raise ValueError("the verified second holdout has different deals, budgets or route coverage")
    return path, misses, scan["cases"], {"report": refs["report"], "verification": refs["verification"], "first_scan": scan_refs}


def _limits(previous_rows, rows):
    paths = {}
    for row in previous_rows + rows:
        data = {}
        if branch := row["fusion_first_limit"]:
            cap = branch["minimum_winning_limit"]
            data["fixed_opening"] = {"minimum_nodes": cap, "maximum_probe_nodes_before_switch": FALLBACK_NODES - cap}
        if root := row["continuation_limit"]:
            data["original_queue"] = {"minimum_nodes": root["minimum_winning_limit"],
                                      "minimum_additional_nodes": root["additional_node_limit"]}
        if data:
            paths[row["seed"]] = data
    splits = []
    for probe in PROBE_CUTS:
        branch = FALLBACK_NODES - probe
        splits.append({"probe_nodes": probe, "opening_nodes": branch,
                       "fixed_opening_wins_at_remaining_budget": [seed for seed, info in paths.items()
                           if "fixed_opening" in info and info["fixed_opening"]["minimum_nodes"] <= branch],
                       "original_queue_wins_during_probe": [seed for seed, info in paths.items()
                           if "original_queue" in info and info["original_queue"]["minimum_additional_nodes"] <= probe]})
    return {"paths": paths, "fixed_path_budget_splits": splits}


def _misses(rows):
    checked = []
    for row in rows:
        baseline, candidate = row["routes"][WINDOW], row["routes"][CANDIDATE]
        if not baseline["solved"] or candidate["solved"]:
            continue
        fixed_index = row["fusion"]["index"]
        checked.append({"seed": row["seed"], "baseline_route": baseline["route"], "candidate_route": candidate["route"],
                        "fixed_index": fixed_index,
                        "alternative_indices_1000": [index for index in row["reduced"]["solving_indices"] if index != fixed_index],
                        "alternative_indices_1250": [index for index in row["full"]["solving_indices"] if index != fixed_index]})
    return checked


def run(verification, first_scan, output):
    source, cases, previous_rows, refs = _load_inputs(verification, first_scan, output / "successors.json")
    rows = _measure_cases(source, cases, output)
    return {"inputs": refs, "deals": [row["seed"] for row in rows], "settings": SCAN_SETTINGS,
            "summary": _summary(rows), "cases": rows, "pooled_path_limits": _limits(previous_rows, rows),
            "second_batch_losses": _misses(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5051–5100 probe holdout")
    parser.add_argument("--first-scan", type=Path, required=True, help="verification of the 5001–5050 opening scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_json(args.output_dir / "successors.json", run(args.verification, args.first_scan, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening fusion probe replication analysis failed: {exc}", file=sys.stderr)
        return 1
    print(args.output_dir / "successors.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
