"""Repeat the window comparison on 4951–5000 and pool the two independent batches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_tail_window_holdout import (
    BASELINE, CANDIDATE, CANDIDATE_WINDOW, DEALS as FIRST_DEALS, SETTINGS,
    _load_inputs as _load_frozen_models, _measure_batch, _summarize_windows,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import TAIL_EXPANSIONS
from learned_policy import _import_torch


DEALS = list(range(4951, 5001))


def _load_inputs(verification, target, torch):
    path, report, refs = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    cases = report["cases"]
    summary = _summarize_windows(cases)
    if (report["deals"] != FIRST_DEALS or [case["seed"] for case in cases] != FIRST_DEALS
            or report["settings"] != SETTINGS or report["summary"] != summary
            or proof["deals"] != len(cases) or proof["candidate_window"] != CANDIDATE_WINDOW
            or proof["routes"] != summary["routes"] or proof["single_route_executions_verified"] != len(cases) * 2
            or proof["independent_searches"] != 2 * len(cases) + summary["unique_fallback_searches"]):
        raise ValueError("the first holdout does not match the verified window comparison")

    calibration, _ = read_file_reference(path, report["inputs"]["window_calibration"]["verification"])
    value, scorer, earlier, inputs = _load_frozen_models(calibration, target, torch)
    for key in ("window_calibration", "previous_comparison"):
        for name, ref in report["inputs"][key].items():
            if _reference(*read_file_reference(path, ref), target) != inputs[key][name]:
                raise ValueError("the first holdout references a different verified archive")
    manifest, raw = read_file_reference(path, report["inputs"]["frozen_manifest"])
    if _reference(manifest, raw, target) != inputs["frozen_manifest"]:
        raise ValueError("the first holdout used a different frozen model")
    historical = set(range(3751, 3751 + earlier)) | set(FIRST_DEALS)
    evaluation = set(DEALS)
    if (report["prior_archived_deals_verified"] != earlier or proof["prior_archived_deals_verified"] != earlier
            or historical != set(range(3751, 4951)) or len(DEALS) != 50 or len(evaluation) != 50
            or evaluation.intersection(historical)):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    _check_model_splits(manifest, raw, evaluation)
    return cases, value, scorer, len(historical), {**inputs, "first_comparison": refs}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    first, value, scorer, previous, inputs = _load_inputs(verification, output / "comparison.json", torch)
    cases = _measure_batch(DEALS, value, scorer, output, torch)
    pooled = _summarize_windows([*first, *cases])
    by_window = {TAIL_EXPANSIONS: pooled["methods"][BASELINE], CANDIDATE_WINDOW: pooled["methods"][CANDIDATE]}
    chosen = min(by_window, key=lambda window: (-by_window[window]["solved"], by_window[window]["expanded_nodes"], window))
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS,
            "pooled_deals": FIRST_DEALS + DEALS, "settings": SETTINGS, "summary": _summarize_windows(cases),
            "pooled_summary": pooled, "selected_window": chosen,
            "window_selection_order": ["wins_descending", "expanded_nodes_ascending", "window_ascending"],
            "cases": cases}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4901–4950 window holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening tail window replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
