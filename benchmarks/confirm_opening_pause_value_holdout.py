"""Confirm the selected pause-value configuration on the reserved deals 5701–5750."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pause_value_holdout import (
    ARMS as ORIGINAL_ARMS, SETTINGS as ORIGINAL_SETTINGS, _measure, _summary,
)
from benchmarks.replicate_opening_pause_value_holdout import (
    DEALS as SECOND_DEALS, FIRST_DEALS, PRIMARY, _check_evaluation,
    _load_inputs as _load_replication, _primary_comparison,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(5701, 5751))
ARMS = {name: ORIGINAL_ARMS[name] for name in ("frozen_both", PRIMARY)}
METHODS = ("fusion_first", *ARMS)
SETTINGS = {
    **ORIGINAL_SETTINGS, "methods": list(METHODS),
    "scores": {name: ORIGINAL_SETTINGS["scores"][name] for name in ARMS},
}


def _load_inputs(verification, target, torch):
    path, second, second_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    _, first, _ = _linked_archive(path, second["inputs"]["first_holdout"], target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    first_rows, second_rows = first["cases"], second["cases"]
    pooled = first_rows + second_rows
    pooled_deals = [row["seed"] for row in pooled]
    history_size = second["prior_archived_deals_verified"]
    if (first["settings"] != ORIGINAL_SETTINGS or second["settings"] != ORIGINAL_SETTINGS
            or first["deals"] != FIRST_DEALS or second["deals"] != SECOND_DEALS
            or pooled_deals != FIRST_DEALS + SECOND_DEALS or second["pooled_deals"] != pooled_deals
            or second["summary"] != _summary(second_rows) or second["pooled_summary"] != _summary(pooled)
            or second["primary_candidate"] != PRIMARY or not proof["pooled_summary_independently_recounted"]
            or proof["pooled_deals"] != len(pooled) or proof["independent_primary_deals"] != len(SECOND_DEALS)
            or history_size != proof["prior_archived_deals_verified"] or history_size != 1900):
        raise ValueError("the archive does not match the verified two-batch comparison")

    historical = set(range(3751, 3751 + history_size)) | set(SECOND_DEALS)
    _check_evaluation(path, second, target, DEALS, historical)
    if DEALS != list(range(5701, 5751)):
        raise ValueError("expected the reserved 5701–5750 deals in increasing order")

    first_verification, _ = read_file_reference(path, second["inputs"]["first_holdout"]["verification"])
    value, scorer, heads, _, checked, model_refs = _load_replication(first_verification, target, torch)
    if checked != history_size or second["inputs"].keys() != model_refs.keys():
        raise ValueError("the confirmation used different input archives")
    for name, ref in second["inputs"].items():
        actual = (_reference(*read_file_reference(path, ref), target) if "path" in ref else
                  {key: _reference(*read_file_reference(path, link), target) for key, link in ref.items()})
        if actual != model_refs[name]:
            raise ValueError(f"the confirmation used a different archive: {name}")
    return value, scorer, heads, pooled, len(historical), {**model_refs, "replication": second_refs}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, heads, previous, earlier, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, heads, torch, output, arms=ARMS))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    pooled_rows = previous + rows
    summary, pooled = _summary(rows, arms=ARMS), _summary(pooled_rows, arms=ARMS)
    return {
        "inputs": refs, "settings": SETTINGS, "primary_candidate": PRIMARY, "deals": DEALS,
        "pooled_deals": [row["seed"] for row in pooled_rows], "prior_archived_deals_verified": earlier,
        "summary": summary, "pooled_summary": pooled, "primary_comparison": _primary_comparison(rows, summary),
        "pooled_primary_comparison": _primary_comparison(pooled_rows, pooled), "cases": rows,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 5651–5700 replication")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pause-value confirmation failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
