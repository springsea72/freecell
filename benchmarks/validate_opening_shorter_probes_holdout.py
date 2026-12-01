"""Validate frozen 10/30 probes against the two production schedules on reserved deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pause_value_holdout import _measure, _summary
from benchmarks.compare_opening_shorter_probes import (
    RESERVED, SCHEDULES as HISTORICAL_SCHEDULES, SETTINGS as CALIBRATION_SETTINGS, _inputs as _calibration_inputs,
    _summary as _calibration_summary,
)
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation
from benchmarks.validate_opening_pause_extension_holdout import SETTINGS as PRIOR_SETTINGS
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing


DEALS = RESERVED.copy()
CONTROL, CANDIDATE = "frozen_both", "short_10_30"
SCHEDULES = {CONTROL: HISTORICAL_SCHEDULES["20_50"], CANDIDATE: HISTORICAL_SCHEDULES["10_30"]}
ARMS = {name: dict.fromkeys(probes, "frozen") for name, probes in SCHEDULES.items()}
SETTINGS = {**PRIOR_SETTINGS, "methods": ["fusion_first", *ARMS],
            "two_stage": {key: value for key, value in PRIOR_SETTINGS["two_stage"].items() if key not in ("first_limit", "second_limit")},
            "scores": {name: {str(stage): mode for stage, mode in scores.items()} for name, scores in ARMS.items()},
            "probe_schedules": {name: list(limits) for name, limits in SCHEDULES.items()}}


def _inputs(verification, target):
    source, calibration, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    cli_proof, _ = read_file_reference(source, calibration["inputs"]["cli_comparison"]["verification"])
    window, historical_cases, paired, upstream = _calibration_inputs(cli_proof, target)
    cases = calibration["cases"]
    seeds = calibration["deals"]
    if (calibration["settings"] != CALIBRATION_SETTINGS or calibration["reserved_validation_deals"] != RESERVED
            or seeds != [row["seed"] for row in cases] or seeds != [row["seed"] for _, row in historical_cases]
            or calibration["summary"] != _calibration_summary(cases, paired) or len(seeds) != 57
            or proof["reserved_validation_deals_used"] is not False or proof["byte_identical_reproduction"] is not True
            or proof["counts"]["selected_branches_checked"] != len(seeds) * len(HISTORICAL_SCHEDULES)):
        raise ValueError("the source does not match the verified short-probe calibration")
    actual = {name: (_reference(*read_file_reference(source, ref), target) if "path" in ref else
                     {key: _reference(*read_file_reference(source, link), target) for key, link in ref.items()})
              for name, ref in calibration["inputs"].items()}
    if actual != upstream:
        raise ValueError("the short-probe calibration refers to different baseline evidence")

    evaluation = set(DEALS)
    _, extension, _ = _linked_archive(source, calibration["inputs"]["extension_fit"], target, summary_key=SUMMARY_KEY)
    if evaluation.intersection(extension["training_seeds"] + extension["review_seeds"]):
        raise ValueError("the new deals overlap the extension readout's training or review")
    _, fit, _ = _linked_archive(source, calibration["inputs"]["finalist_readouts"], target, summary_key=SUMMARY_KEY)
    if evaluation.intersection(fit["deals"]):
        raise ValueError("the new deals overlap the finalist readout fit")

    cli_path, cli, _ = _linked_archive(source, calibration["inputs"]["cli_comparison"], target, summary_key=SUMMARY_KEY)
    terminal_path, terminal, _ = _linked_archive(cli_path, cli["inputs"]["previous_cli_replication"], target, summary_key=SUMMARY_KEY)
    first_path, first, _ = _linked_archive(terminal_path, terminal["inputs"]["previous_cli_holdout"], target, summary_key=SUMMARY_KEY)
    confirmed_path, confirmed, _ = _linked_archive(first_path, first["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    count = cli["prior_archived_deals_verified"] + len(cli["cases"])
    if count != 2250 or cli["pooled_deals"] != list(range(5601, 6001)):
        raise ValueError("the baseline does not cover all historical evaluation deals")
    _check_evaluation(confirmed_path, confirmed, target, DEALS, set(range(3751, 3751 + count)))
    if DEALS != RESERVED:
        raise ValueError("expected the reserved 6001–6050 deals in increasing order")
    return window, count, {"short_probe_calibration": refs, **upstream}


def run(verification, output):
    window, history, refs = _inputs(verification, output / "comparison.json")
    value, scorer, torch = load_fusion_routing(window)._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, {}, torch, output, arms=ARMS, probe_schedules=SCHEDULES))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "primary_candidate": CANDIDATE,
            "prior_archived_deals_verified": history, "cases": rows, "summary": _summary(rows, arms=ARMS)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the historical probe budget comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"short opening probe holdout failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
