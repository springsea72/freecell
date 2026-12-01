"""Replicate the four pause-value combinations on deals 5651–5700."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_pause_value_holdout import (
    DEALS as FIRST_DEALS, METHODS, SETTINGS, _load_inputs as _load_first, _measure, _summary,
)
from benchmarks.replicate_opening_fusion_probe_holdout import _check_value_exclusions
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(5651, 5701))
PRIMARY = "learned_20"


def _load_inputs(verification, target, torch):
    path, first, first_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = first["cases"]
    if (first["settings"] != SETTINGS or first["deals"] != FIRST_DEALS or [row["seed"] for row in rows] != FIRST_DEALS
            or first["summary"] != _summary(rows) or proof["methods"] != list(METHODS)
            or proof["deals"] != len(rows) or proof["independent_primary_deals"] != len(rows)
            or proof["counts"]["actual_branches"] != len(first["summary"]["triggered_seeds"])):
        raise ValueError("the first holdout does not match the fixed scoring comparison")
    earlier = first["prior_archived_deals_verified"]
    historical = set(range(3751, 3751 + earlier)) | set(FIRST_DEALS)
    fitted, _ = read_file_reference(path, first["inputs"]["fit"]["verification"])
    if earlier != proof["prior_archived_deals_verified"] or historical != set(range(3751, 5651)):
        raise ValueError("the historical archive is incomplete")
    _check_evaluation(path, first, target, DEALS, historical)
    if DEALS != list(range(5651, 5701)):
        raise ValueError("expected the reserved 5651–5700 deals in increasing order")

    value, scorer, heads, checked, model_refs = _load_first(fitted, target, torch)
    if checked != earlier or set(first["inputs"]) != set(model_refs):
        raise ValueError("the input archive does not match the frozen comparison")

    def rebase(link):
        return _reference(*read_file_reference(path, link), target)

    for name, ref in first["inputs"].items():
        actual = rebase(ref) if "path" in ref else {key: rebase(link) for key, link in ref.items()}
        if actual != model_refs[name]:
            raise ValueError("the replication did not use the same frozen inputs")
    return value, scorer, heads, rows, len(historical), {**model_refs, "first_holdout": first_refs}


def _check_evaluation(path, report, target, deals, historical):
    evaluation = set(deals)
    _, fit_raw = read_file_reference(path, report["inputs"]["fit"]["report"])
    fit = json.loads(fit_raw)
    if evaluation & (set(fit["training_seeds"]) | set(fit["review_seeds"])):
        raise ValueError("the new deals overlap the readout training or review split")
    if len(deals) != 50 or len(evaluation) != 50 or evaluation & historical:
        raise ValueError("new deals overlap historical evaluations or have incomplete coverage")
    frozen, raw = read_file_reference(path, report["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, evaluation)
    later, later_raw = read_file_reference(path, report["inputs"]["later_holdout"]["report"])
    holdout, holdout_raw = read_file_reference(later, json.loads(later_raw)["inputs"]["holdout"]["report"])
    readouts, _ = read_file_reference(holdout, json.loads(holdout_raw)["inputs"]["budget_value_exclusions"]["verification"])
    _check_value_exclusions(readouts, target, evaluation, _reference(frozen, raw, target))


def _primary_comparison(rows, summary):
    pair = summary["pairs"][f"fusion_first_vs_{PRIMARY}"]
    triggered = [row for row in rows if row["coverage"] is not None]
    missed = [row for row in triggered if row["methods"][PRIMARY]["winning_indices"]
              and not row["methods"][PRIMARY]["solved"]]
    return {
        "added_wins": pair["second_only"], "lost_wins": pair["first_only"],
        "covered_but_not_advanced": [row["seed"] for row in missed if not row["methods"][PRIMARY]["advanced_winning_indices"]],
        "advanced_but_not_selected": [row["seed"] for row in missed if row["methods"][PRIMARY]["advanced_winning_indices"]],
        "baseline_only_without_shortlist_win": [row["seed"] for row in triggered
            if row["seed"] in pair["first_only"] and not row["methods"][PRIMARY]["winning_indices"]],
        "expanded_nodes_delta": summary["methods"][PRIMARY]["expanded_nodes"] - summary["methods"]["fusion_first"]["expanded_nodes"],
    }


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, heads, first, earlier, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, heads, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    summary, pooled = _summary(rows), _summary(first + rows)
    return {"inputs": refs, "settings": SETTINGS, "primary_candidate": PRIMARY, "deals": DEALS,
            "pooled_deals": FIRST_DEALS + DEALS, "prior_archived_deals_verified": earlier,
            "summary": summary, "pooled_summary": pooled,
            "primary_comparison": _primary_comparison(rows, summary),
            "pooled_primary_comparison": _primary_comparison(first + rows, pooled), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pause-value replication failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
