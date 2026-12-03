"""Scan every legal opening of the 8101–8200 model branches at two budgets."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_four_finalist_tie_holdout as holdout
from benchmarks import train_four_finalist_readout as readout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_probe_search import OPENING_CANDIDATE_LIMIT


METHODS = holdout.METHODS
SOURCE_DEALS = holdout.DEALS + holdout.RESERVED
RESERVED = holdout.NEXT_RESERVED
SETTINGS = {**scan.SETTINGS, "methods": list(METHODS)}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="pooled_summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    previous_proof, _ = read_file_reference(source, report["inputs"]["first_tie_holdout"]["verification"])
    routing, _, weights, count, splits, refs, deals, reserved, previous = holdout._plan(None, source, previous_proof)
    previous_source, first, first_receipt = previous
    combined = holdout._pooled(first, report)
    if (not holdout._report_matches(report, refs, count, splits, deals, reserved)
            or report["summary"] != holdout._summary(report["cases"], candidate=holdout.LEARNED, second_method=holdout.ORIGINAL)
            or report["coverage"] != holdout._coverage(report["cases"])
            or any(report[key] != value for key, value in combined.items()) or combined["pooled_deals"] != SOURCE_DEALS
            or reserved != RESERVED or receipt["pooled_deals_checked"] != len(SOURCE_DEALS)
            or receipt["reservation_disjointness_verified"] is not True or receipt["byte_identical_reproduction"] is not True
            or receipt["cli_controls_recorded"] != len(deals) or receipt["candidate_trials_recorded"] != 2 * len(deals)
            or any(first_receipt[key] != value for key, value in receipt["first_cohort_rechecked"].items())):
        raise ValueError("expected the verified independent hundred deals and their frozen routing")
    cohorts = ((previous_source, first, first_receipt), (source, report, receipt))
    branches = []
    for archive, batch, proof in cohorts:
        cohort = [row for row in batch["cases"] if row["route"] == "model_branch"]
        if proof["fixed_shortlist_searches_reproduced"] != len(cohort) * OPENING_CANDIDATE_LIMIT:
            raise ValueError("the original verification did not cover every model branch shortlist")
        for row in cohort:
            for outcome in row["methods"].values():
                if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                        outcome["opening_nodes_allocated"], outcome["search_start_step"]) != (
                            "continuation", int(scan.LOW), int(scan.LOW), int(scan.HIGH), 1):
                    raise ValueError("a model branch did not use the common terminal continuation budget")
            branches.append((archive, row))
    expected_queues = sum(proof["selected_queues_reproduced"] for _, _, proof in cohorts)
    return branches, routing, weights, expected_queues, {"holdout": evidence, "holdout_inputs": _references(source, refs, target)}


def run(verification, output):
    output = output.resolve()
    archived, _, _, _, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in archived:
        seed = row["seed"]
        try:
            successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, output)}
                          for move, child, identity in scan._coordinates(seed)]
            rows.append(scan._diagnose(source, row, successors, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        print(f"searched both budgets on {len(rows)}/{len(archived)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": SOURCE_DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": scan._summary(rows, methods=METHODS)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical scans")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["holdout"]["verification"])
    archived, routing, weights, expected_queues, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != SOURCE_DEALS
            or report["reserved_validation_deals"] != RESERVED):
        raise ValueError("the scan differs from its frozen inputs, settings or seeds")
    models = routing._opening_models()
    value, _, torch = models
    head = readout._load_head(value.model.state_value, weights, torch)
    traces, rows, queues = set(), [], 0
    for (source, old), row in zip(archived, report["cases"], strict=True):
        if old["seed"] != row["seed"]:
            raise ValueError("the scan changed the branch seed inventory")
        _, checked = holdout._audit_trial(old, routing, models, head)
        queues += checked
        scan._audit_coordinates(comparison, reproduction, row, traces)
        rebuilt = scan._diagnose(source, old, row["successors"], comparison.parent)
        if rebuilt != row:
            raise ValueError("the missed-stage diagnosis or branch cost differs")
        rows.append(rebuilt)
    summary = scan._summary(rows, methods=METHODS)
    if (queues != expected_queues or summary != report["summary"]
            or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independent outcomes, summary or trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "byte_identical_files": 1 + len(traces), "fixed_budget_outcomes_reproduced": summary["legal_coordinates"] * len(scan.BUDGETS),
            "selected_queues_reproduced": queues, "staged_terminal_outcomes_checked": len(rows) * len(METHODS),
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified independent 8101–8200 tie-rule holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "successors.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"four-finalist tie successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
