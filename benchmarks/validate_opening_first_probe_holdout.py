"""Validate the selected first-probe ranking on reserved deals 5801–5850."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_first_probe_rankings import (
    LEARNED, RESERVED, SETTINGS as RANKING_SETTINGS, _inputs as _ranking_inputs, _select, _summary as _ranking_summary,
)
from benchmarks.compare_opening_pause_value_holdout import _measure, _summary
from benchmarks.confirm_opening_pause_value_holdout import ARMS, METHODS, SETTINGS
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation, _primary_comparison
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = RESERVED


def _load_inputs(verification, target, torch):
    path, selection, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = selection["cases"]
    if (selection["settings"] != RANKING_SETTINGS or selection["reserved_validation_deals"] != RESERVED
            or [row["seed"] for row in rows] != selection["deals"] or len(rows) != 23
            or selection["summary"] != _ranking_summary(rows)
            or not (selection["selected"] == _select(selection["summary"]) == proof["selected"] == LEARNED)
            or proof["deals"] != len(rows) or proof["reserved_validation_deals_used"] is not False
            or proof["selection_independently_recounted"] is not True):
        raise ValueError("the source does not lock the learned first-probe ranking before the holdout")

    scan_path, scan, _ = _linked_archive(path, selection["inputs"]["scan"], target, summary_key=SUMMARY_KEY)
    _, cli, _ = _linked_archive(scan_path, scan["inputs"]["cli_holdout"], target, summary_key=SUMMARY_KEY)
    confirmation, archived, _ = _linked_archive(scan_path, scan["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    history_size = cli["prior_archived_deals_verified"] + len(cli["deals"])
    historical = set(range(3751, 3751 + history_size))
    if historical != set(range(3751, 5801)) or selection["deals"] != scan["deals"]:
        raise ValueError("the historical archive does not match the reserved cohort")
    _check_evaluation(confirmation, archived, target, DEALS, historical)
    if DEALS != RESERVED:
        raise ValueError("expected the reserved 5801–5850 deals in increasing order")

    scan_proof, _ = read_file_reference(path, selection["inputs"]["scan"]["verification"])
    _, _, _, value, scorer, heads, model_refs = _ranking_inputs(scan_proof, target, torch)
    if selection["inputs"].keys() != model_refs.keys():
        raise ValueError("the holdout used different archived inputs")
    for name, ref in selection["inputs"].items():
        actual = (_reference(*read_file_reference(path, ref), target) if "path" in ref else
                  {key: _reference(*read_file_reference(path, item), target) for key, item in ref.items()})
        if actual != model_refs[name]:
            raise ValueError(f"the holdout used a different archive: {name}")
    return value, scorer, heads, history_size, {"selection": refs, **model_refs}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, heads, earlier, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, heads, torch, output, arms=ARMS))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    summary = _summary(rows, arms=ARMS)
    return {
        "inputs": refs, "settings": SETTINGS, "deals": DEALS, "primary_candidate": LEARNED,
        "prior_archived_deals_verified": earlier, "summary": summary,
        "primary_comparison": _primary_comparison(rows, summary), "cases": rows,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the locked first-probe comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"first-probe holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
