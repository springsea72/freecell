"""Verify the selected-queue 700 CLI option against both frozen 50-deal cohorts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_selected_retry_budget import SHORT
from benchmarks.validate_selected_retry_budget import (
    _check_pooled, _inputs as _calibration_inputs, _load_first_holdout, _replication_plan, _summary, _winning_traces,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import FLAG as SPLIT, SENTINEL, _invoke
from benchmarks.verify_original_queue_extension_cli import EXTEND, EXTENSION_FIELD, _check_case, _check_rejections
from benchmarks.verify_original_queue_progress_cli import PROGRESS, _expected_progress, _check_progress, _trial
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_retry import RESUME_SELECTED


FLAG = "--resume-selected-opening-700"


def _inputs(verification, target):
    raw = verification.read_bytes()
    report = json.loads(raw)
    first, _ = read_file_reference(verification, report["inputs"]["first_holdout"])
    calibration, calibration_raw = read_file_reference(verification, report["inputs"]["calibration"])
    window, refs, plan = _calibration_inputs(calibration, target)
    previous, prior_ref = _load_first_holdout(first, target, refs, plan)
    latest = report["cases"]
    earlier, current, pooled = _summary(previous), _summary(latest), _summary(previous + latest)
    _check_pooled(earlier, current, pooled)
    window_source, window_raw = read_file_reference(verification, report["inputs"]["window"])
    if (report["holdout_plan"] != _replication_plan(calibration, window, plan, target)
            or report["settings"] != json.loads(calibration_raw)["settings"] or report["summary"] != current
            or report["first_summary"] != earlier or report["pooled_summary"] != pooled
            or [row["seed"] for row in previous + latest] != report["pooled_deals"]
            or report["pooled_deals"] != list(range(6751, 6851))
            or report["terminal_trials_checked"] != len(latest) * 2 or refs["window"] != _reference(window_source, window_raw, target)
            or report["exact_replayed_winning_traces"] != len(_winning_traces(latest))):
        raise ValueError("expected the verified hundred-deal 700-node comparison")
    for trace in _winning_traces(latest).values():
        read_file_reference(verification, trace)
    return window, [(first, row) for row in previous] + [(verification, row) for row in latest], pooled["methods"][SHORT], {
        **refs, "first_holdout": prior_ref, "second_holdout": _reference(verification, raw, target),
    }


def _selected(window, source, row, trace, target, *, original_flag=PROGRESS):
    extension = row["original_queue_extension"] if original_flag == EXTEND or (original_flag == PROGRESS and row["gate_passed"]) else None
    opening = row["opening_trials"].get(SHORT)
    if extension is not None and opening is not None:
        raise ValueError("the two retries acted on the same initial route")
    combined = extension["outcome"] if extension else opening["outcome"] if opening else row["primary"]
    trial = {**row, "combined": combined, "original_queue_extension": extension, "stages": []}
    if opening is not None:
        trial.update(opening)
    flags = (FLAG, original_flag) if original_flag is not None else (FLAG,)
    progress = {EXTENSION_FIELD + key: value for key, value in _expected_progress(row).items()} if original_flag == PROGRESS else None
    result = _check_case(window, source, trial, "combined", trace, target, flags=flags, extra_fields=progress, opening_policy=SHORT)
    result["opening_stages"] = result.pop("split_stages")
    return result


def _same_opening(calibration, target):
    archive = json.loads(calibration.read_bytes())
    reference = archive["inputs"]["cohorts"][1]
    source, raw = read_file_reference(calibration, reference)
    row = next(row for row in json.loads(raw)["cases"] if row["seed"] == 6365)
    proof = next(row for row in archive["cases"] if row["seed"] == 6365)
    stage = row["split"]["stages"][RESUME_SELECTED]
    solved = stage["outcome"]
    if not row["split"]["same_opening"] or not proof["same_opening"] or solved["solved"]:
        raise ValueError("expected 6365 to reuse its original selected queue")
    outcome = {key: value for key, value in solved.items() if key != "moves"}
    outcome.update(opening=stage["opening"], node_limit=stage["limit"], search_start_step=1, path_length=0,
                   total_expanded_nodes=stage["total_expanded_nodes"])
    opening = {"stages": proof["trials"][SHORT], "outcome": outcome, "additional_nodes_allocated": 1250,
               "extra_expanded_nodes": stage["extra_expanded_nodes"]}
    return source, {**row, "gate_passed": False, "original_queue_extension": None, "opening_trials": {SHORT: opening}}, _reference(source, raw, target)


def _check_conflicts(window, scratch):
    path = scratch / "protected_conflict.json"
    path.write_bytes(SENTINEL)
    for flags in ((SPLIT, FLAG), (FLAG, SPLIT)):
        result = _invoke("--seed", 6828, "--fusion-two-stage", window, *flags, "--save-trace", path)
        if (result.returncode != 2 or result.stdout or "not allowed with argument" not in result.stderr
                or any(flag not in result.stderr for flag in flags) or path.read_bytes() != SENTINEL):
            raise ValueError("the incompatible opening options did not preserve the existing trace")
    return True


def run(verification, target):
    window, rows, expected, refs = _inputs(verification, target)
    by_seed = {row["seed"]: (source, row) for source, row in rows}
    with TemporaryDirectory(dir=target.parent.parent) as folder:
        scratch = Path(folder)
        trace = scratch / "trace.json"
        cases = []
        for source, row in rows:
            record = _selected(window, source, row, trace, target)
            if record["solved"] != row["outcomes"][SHORT]["solved"] or record["total_expanded_nodes"] != row["outcomes"][SHORT]["total_expanded_nodes"]:
                raise ValueError("the CLI did not reproduce the frozen combined outcome")
            cases.append(record)
            if len(cases) % 20 == 0:
                print(f"checked the opt-in CLI on {len(cases)}/{len(rows)} deals", file=sys.stderr, flush=True)

        combined_report = json.loads(verification.read_bytes())
        calibration, _ = read_file_reference(verification, combined_report["inputs"]["calibration"])
        source, same, refs["same_opening_archive"] = _same_opening(calibration, target)
        same_opening = _selected(window, source, same, trace, target, original_flag=None)
        if same_opening["opening_stages"] != [RESUME_SELECTED] or same_opening["node_limit"] != 2330:
            raise ValueError("the same opening did not reuse the full 1,250-node allocation")
        original = _selected(window, *by_seed[6827], trace, target, original_flag=EXTEND)
        opening = _selected(window, *by_seed[6828], trace, target, original_flag=None)
        if not (original["solved"] and original["original_queue_extended"] and original["search_start_step"] == 0
                and opening["solved"] and opening["opening_stages"] == [RESUME_SELECTED] and opening["search_start_step"] == 1):
            raise ValueError("the standalone model retry or combined original queue did not solve")

        source, row = by_seed[6828]
        baseline = _check_case(window, source, row, "primary", trace, target)
        stock = row["opening_trials"]["split_700_550"]
        combined = {**_trial(row, stock["outcome"], extended=False, combined=True), **stock}
        split = _check_progress(window, source, combined, stock["outcome"], trace, target, combined=True)
        conflicts = _check_conflicts(window, scratch)
        rejections = _check_rejections(window, scratch, flag=FLAG)
    winners = [case["seed"] for case in cases if case["solved"]]
    total = sum(case["total_expanded_nodes"] for case in cases)
    if winners != expected["winning_seeds"] or total != expected["total_expanded_nodes"]:
        raise ValueError("the terminal results did not reproduce the frozen hundred-deal summary")
    return {"inputs": refs, "cases": cases, "deals_checked": len(cases), "winning_seeds": winners,
            "exact_replayed_traces": len(winners), "failed_outputs_preserved": len(cases) - len(winners),
            "total_expanded_nodes": total, "same_opening": same_opening, "complete_original_queue": original,
            "standalone_opening": opening, "prior_options": {"baseline": baseline, "split": split},
            "conflicting_opening_options_rejected": conflicts, "invalid_inputs_rejected": rejections}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6801–6850 selected-budget replication")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, run(args.verification, args.output))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"selected-opening 700 CLI verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
