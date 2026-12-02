"""Replicate the fixed 700/550 retry split on reserved deals 6351–6400."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.validate_opening_retry_split import (
    BASELINES, CANDIDATE, DEALS as FIRST_DEALS, SETTINGS, _inputs as _first_inputs, _measure, _summary,
)
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing


DEALS = list(range(6351, 6401))


def _inputs(verification, target):
    source, first, first_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    calibration, _ = read_file_reference(source, first["inputs"]["split_calibration"]["verification"])
    cases = first["cases"]
    summary = _summary(cases)
    controls = summary["controls"]["retries"]
    if (first["settings"] != SETTINGS or first["primary_candidate"] != CANDIDATE or first["deals"] != FIRST_DEALS
            or [row["seed"] for row in cases] != FIRST_DEALS or first["summary"] != summary
            or first["prior_archived_deals_verified"] != 2550 or receipt["prior_archived_deals_verified"] != 2550
            or receipt["reserved_deal_count"] != len(cases) or receipt["counts"]["primary_searches_checked"] != len(cases)
            or receipt["counts"]["split_outcomes_checked"] != len(summary["split"]["attempted_seeds"])
            or receipt["counts"]["control_outcomes_checked"] != {m: len(controls[m]["attempted_seeds"]) for m in BASELINES}):
        raise ValueError("the source is not the verified first 700/550 holdout")
    window, count, refs = _first_inputs(calibration, target, deals=DEALS, earlier_holdout=FIRST_DEALS)
    if count != 2600 or _rebase_inputs(source, first["inputs"], target) != refs:
        raise ValueError("the replication does not share the first holdout's verified rules and historical seeds")
    return window, count, source, cases, {"first_split_holdout": first_refs, **refs}


def _check_pooled(parts, pooled):
    controls = [part["controls"] for part in parts]
    if (pooled["controls"]["deals"] != sum(part["deals"] for part in controls)
            or pooled["controls"]["primary_solved_seeds"] != [seed for part in controls for seed in part["primary_solved_seeds"]]
            or pooled["controls"]["primary_expanded_nodes"] != sum(part["primary_expanded_nodes"] for part in controls)):
        raise ValueError("combined primary counts differ from the two cohorts")
    methods = [(pooled["split"], [part["split"] for part in parts])]
    methods.extend((pooled["controls"]["retries"][name], [part["retries"][name] for part in controls]) for name in BASELINES)
    for combined, entries in methods:
        for key in ("solved", "extra_expanded_nodes", "total_expanded_nodes"):
            if combined[key] != sum(entry[key] for entry in entries):
                raise ValueError("combined retry counts differ from the two cohorts")
        for key in ("attempted_seeds", "additional_wins"):
            if combined[key] != [seed for entry in entries for seed in entry[key]]:
                raise ValueError("combined retry seeds differ from the two cohorts")
    split = pooled["split"]
    cohorts = [part["split"] for part in parts]
    if split["additional_nodes_allocated"] != sum(entry["additional_nodes_allocated"] for entry in cohorts):
        raise ValueError("combined split allocation differs from the two cohorts")
    for key in ("same_opening_seeds", "fusion_fallback_seeds"):
        if split[key] != [seed for entry in cohorts for seed in entry[key]]:
            raise ValueError("combined split stages differ from the two cohorts")


def run(verification, output):
    window, count, _, first, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, window, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    summary, pooled = _summary(rows), _summary(first + rows)
    _check_pooled((_summary(first), summary), pooled)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "primary_candidate": CANDIDATE,
            "prior_archived_deals_verified": count, "cases": rows, "summary": summary,
            "pooled_deals": FIRST_DEALS + DEALS, "pooled_summary": pooled}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6301–6350 split holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"fixed retry split replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
