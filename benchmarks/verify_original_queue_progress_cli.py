"""Verify the released conditional original-queue extension against both holdouts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.validate_original_queue_gate import (
    FROZEN_RULE, REPLICATION_DEALS, RESERVED, SETTINGS, _check_pooled, _load_first_holdout, _summary, _winning_traces,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_extension_cli import EXTEND, EXTENSION_FIELD, _check_case, _check_rejections
from benchmarks.verify_opening_retry_split_cli import FLAG as SPLIT, SENTINEL, _invoke
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES


PROGRESS = "--extend-original-queue-on-progress"


def _inputs(verification, target):
    raw = verification.read_bytes()
    second = json.loads(raw)
    calibration, calibration_raw = read_file_reference(verification, second["inputs"]["calibration"])
    first, _ = read_file_reference(verification, second["inputs"]["first_holdout"])
    earlier, first_ref, prior_window = _load_first_holdout(first, calibration, target)
    window, window_raw = read_file_reference(verification, second["inputs"]["window"])
    window_ref = _reference(window, window_raw, target)
    rows = second["cases"]
    if (second["settings"] != SETTINGS or second["frozen_rule"] != FROZEN_RULE or window_ref != prior_window
            or second["deals"] != REPLICATION_DEALS or [row["seed"] for row in rows] != REPLICATION_DEALS
            or second["pooled_deals"] != RESERVED + REPLICATION_DEALS or second["historical_deals_verified"] != 2850
            or second["first_summary"] != _summary(earlier) or second["summary"] != _summary(rows)
            or second["pooled_summary"] != _summary(earlier + rows) or second["terminal_pairs_checked"] != len(rows)
            or second["fresh_extension_matches"] != len(second["summary"]["eligible_seeds"])
            or second["exact_replayed_winning_traces"] != len({ref["path"] for ref in _winning_traces(rows)})):
        raise ValueError("expected the verified hundred-deal comparison of the frozen rule")
    _check_pooled(second["first_summary"], second["summary"], second["pooled_summary"])
    routed, routed_raw = read_file_reference(calibration, json.loads(calibration_raw)["inputs"]["first_holdout"])
    split_case = next(row for row in json.loads(routed_raw)["cases"] if row["seed"] == 6471)
    if not split_case["stages"] or not split_case["combined"]["solved"] or split_case["original_queue_extension"] is not None:
        raise ValueError("the archived split-route compatibility case did not win")
    refs = {"first_holdout": first_ref, "second_holdout": _reference(verification, raw, target), "window": window_ref,
            "split_case_archive": _reference(routed, routed_raw, target)}
    return window, [(first, row) for row in earlier] + [(verification, row) for row in rows], (routed, split_case), refs


def _expected_progress(row):
    pause = row.get("pause")
    fields = {"policy": "progress"}
    if pause is not None:
        peak, age = pause["peak_foundation_cards"], pause["expansions_since_peak"]
        recent = peak > 0 and age < 2000
        near = any(node["foundation_cards"] >= peak - 1 and node["can_move_home"] for node in pause["pending_head"])
        if row["gate_passed"] != (recent or near):
            raise ValueError("the archived decision disagrees with its pause evidence")
        fields.update(peak_foundation_cards=peak, expansions_since_peak=age, recent_peak=recent,
                      pending_near_peak_home=near, progress_matched=row["gate_passed"])
    return fields


def _trial(row, outcome, *, extended, combined):
    trial = {**row, "original_queue_extension": None}
    if extended:
        trial["original_queue_extension"] = {"nodes_allocated": FALLBACK_NODES, "outcome": outcome,
                                              "extra_expanded_nodes": outcome["expanded_nodes"] - row["primary"]["expanded_nodes"]}
    if combined:
        trial.update(stages=[], combined=outcome)
    return trial


def _check_progress(window, source, row, outcome, path, target, *, combined=False):
    fields = _expected_progress(row)
    flags = (PROGRESS, SPLIT) if combined else (PROGRESS,)
    stats = {EXTENSION_FIELD + key: value for key, value in fields.items()}
    record = _check_case(window, source, row, "combined" if combined else "extension_only", path, target,
                         flags=flags, extra_fields=stats)
    if (record["total_expanded_nodes"], record["solved"]) != (outcome["total_expanded_nodes"], outcome["solved"]):
        raise ValueError("the conditional CLI changed the archived outcome")
    return {**record, "progress": fields}


def run(verification, target):
    window, rows, split, refs = _inputs(verification, target)
    results, combined, unconditional = [], [], []
    with TemporaryDirectory(dir=target.parent.parent) as folder:
        scratch = Path(folder)
        trace = scratch / "trace.json"
        for source, row in rows:
            expected = row["conditional_extend"]
            trial = _trial(row, expected, extended=row["gate_passed"], combined=False)
            results.append(_check_progress(window, source, trial, expected, trace, target))
            if row["seed"] in (6557, 6564, 6637, 6640):
                always = _trial(row, row["always_extend"], extended=row["pause"] is not None, combined=False)
                unconditional.append(_check_case(window, source, always, "extension_only", trace, target))
            if row["seed"] in (6557, 6564):
                trial = _trial(row, expected, extended=row["gate_passed"], combined=True)
                combined.append(_check_progress(window, source, trial, expected, trace, target, combined=True))
            if len(results) % 20 == 0:
                print(f"checked {len(results)}/{len(rows)} progress CLI runs", file=sys.stderr, flush=True)
        source, row = split
        combined.append(_check_progress(window, source, row, row["combined"], trace, target, combined=True))
        rejected = _check_rejections(window, scratch, flag=PROGRESS)
        trace.write_bytes(SENTINEL)
        result = _invoke("--seed", 6564, "--fusion-two-stage", window, EXTEND, PROGRESS, "--save-trace", trace)
        if result.returncode != 2 or result.stdout or not result.stderr or trace.read_bytes() != SENTINEL:
            raise ValueError("conflicting original-queue policies did not preserve the target")
        rejected.append("conflicting_extension_policies")
    return {"inputs": refs, "deals_checked": len(results), "exact_replayed_traces": sum(r["solved"] for r in results),
            "failed_outputs_preserved": sum(not r["solved"] for r in results),
            "total_expanded_nodes": sum(r["total_expanded_nodes"] for r in results),
            "original_queue_pauses": [r for r in results if "progress_matched" in r["progress"]],
            "combined_cases": combined, "unconditional_cases": unconditional, "rejected_without_output_changes": rejected}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6601–6650 pause-rule replication")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.verification, args.output))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original queue progress CLI verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
