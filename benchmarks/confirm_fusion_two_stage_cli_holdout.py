"""Run the two released FreeCell fusion commands on reserved deals 5951–6000."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import SETTINGS, _archived_case, _measure_deals, _summary
from benchmarks.compare_opening_finalist_counts import SETTINGS as COUNT_SETTINGS, _summary as _count_summary
from benchmarks.compare_opening_pause_value_holdout import _summary as _holdout_summary
from benchmarks.replicate_fusion_two_stage_cli_holdout import DEALS as PRIOR_CLI_DEALS, _inputs as _replication_inputs
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation
from benchmarks.train_opening_finalist_readouts import (
    PAIRED, RESERVED, SETTINGS as FIT_SETTINGS, _summary as _fit_summary,
)
from benchmarks.validate_opening_pause_extension_holdout import (
    ARMS, DEALS as PRIOR_HOLDOUT_DEALS, SETTINGS as HOLDOUT_SETTINGS,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS


DEALS = RESERVED.copy()


def _inputs(verification, target):
    fit_path, fit, fit_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    exported, exported_raw = read_file_reference(fit_path, fit["readouts"])
    readouts = json.loads(exported_raw)
    if ({key: field for key, field in fit["settings"].items() if key != "torch_version"} != FIT_SETTINGS
            or fit["reserved_validation_deals"] != RESERVED or fit["summary"] != _fit_summary(fit["cases"])
            or fit["deals"] != [case["seed"] for case in fit["cases"]] or len(fit["deals"]) != 50
            or proof["reserved_validation_deals_used"] is not False or proof["fold_seed_disjointness_verified"] is not True
            or proof["counts"]["fit_seed_lists_verified"] != 10 or proof["byte_identical_reproduction"] is not True
            or readouts["training_seeds"] != fit["deals"] or readouts["method"] != PAIRED
            or readouts["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"]
            or _reference(*read_file_reference(verification, proof["readouts"]), target) != _reference(exported, exported_raw, target)):
        raise ValueError("the finalist fit does not match the verified archives and reserved range")

    count_path, counts, count_refs = _linked_archive(fit_path, fit["inputs"]["finalist_counts"], target, summary_key=SUMMARY_KEY)
    if (counts["settings"] != COUNT_SETTINGS or counts["deals"] != fit["deals"]
            or counts["deals"] != [case["seed"] for case in counts["cases"]] or counts["summary"] != _count_summary(counts["cases"])):
        raise ValueError("the finalist fit used different historical branch deals")
    holdout_path, holdout, holdout_refs = _linked_archive(count_path, counts["inputs"]["holdout"], target, summary_key=SUMMARY_KEY)
    late = holdout["cases"]
    if (holdout["deals"] != PRIOR_HOLDOUT_DEALS or [row["seed"] for row in late] != PRIOR_HOLDOUT_DEALS
            or holdout["settings"] != HOLDOUT_SETTINGS or holdout["summary"] != _holdout_summary(late, arms=ARMS)):
        raise ValueError("the 5901–5950 holdout no longer matches its paired archive")

    _, extension, extension_refs = _linked_archive(holdout_path, holdout["inputs"]["fit"], target, summary_key=SUMMARY_KEY)
    evaluation = set(DEALS)
    if evaluation.intersection(extension["training_seeds"] + extension["review_seeds"]):
        raise ValueError("the new deals overlap the extension readout's training or review")
    if evaluation.intersection(readouts["training_seeds"]):
        raise ValueError("the new deals overlap the finalist readout fit")

    terminal_path, terminal, terminal_refs = _linked_archive(count_path, counts["inputs"]["pooled_cli"], target, summary_key=SUMMARY_KEY)
    terminal_proof, terminal_raw = read_file_reference(count_path, counts["inputs"]["pooled_cli"]["verification"])
    check = json.loads(terminal_raw)
    budget_proof, _ = read_file_reference(terminal_path, terminal["inputs"]["finalist_budget_comparison"]["verification"])
    window, earlier, history_size, live_refs = _replication_inputs(budget_proof, target)
    rows = terminal["cases"]
    pooled = earlier + rows
    if (terminal["settings"] != SETTINGS or terminal["deals"] != PRIOR_CLI_DEALS or [row["seed"] for row in rows] != PRIOR_CLI_DEALS
            or terminal["summary"] != _summary(rows) or terminal["pooled_summary"] != _summary(pooled)
            or terminal["pooled_deals"] != [row["seed"] for row in pooled] or terminal["pooled_deals"] != list(range(5601, 5901))
            or terminal["prior_archived_deals_verified"] != history_size or check["prior_archived_deals_verified"] != history_size
            or check["confirmed_cli_runs"] != 100 or check["pooled_deals"] != len(pooled)
            or check["pooled_summary_independently_recounted"] is not True):
        raise ValueError(f"the historical CLI results differ from {terminal_proof}")
    prior_refs = {name: (_reference(*read_file_reference(terminal_path, ref), target) if "path" in ref else
                         {key: _reference(*read_file_reference(terminal_path, link), target) for key, link in ref.items()})
                  for name, ref in terminal["inputs"].items()}
    if prior_refs != live_refs:
        raise ValueError("the CLI no longer uses the historical configuration")

    model = live_refs["frozen_manifest"]
    holdout_model = holdout["inputs"]["original_labels"]["frozen_manifest"]
    if _reference(*read_file_reference(holdout_path, holdout_model), target) != model:
        raise ValueError("the latest CLI and holdout use different frozen checkpoints")
    cli_path, cli, _ = _linked_archive(terminal_path, terminal["inputs"]["previous_cli_holdout"], target, summary_key=SUMMARY_KEY)
    confirmation, confirmed, _ = _linked_archive(cli_path, cli["inputs"]["confirmation"], target, summary_key=SUMMARY_KEY)
    through_5900 = history_size + len(rows)
    through_5950 = holdout["prior_archived_deals_verified"] + len(late)
    if through_5900 != holdout["prior_archived_deals_verified"] or through_5950 != 2200:
        raise ValueError("the previous holdouts do not cover the full historical range")
    _check_evaluation(confirmation, confirmed, target, DEALS, set(range(3751, 3751 + through_5950)))
    if DEALS != RESERVED:
        raise ValueError("expected the reserved 5951–6000 deals in increasing order")

    return window, pooled + [_archived_case(row) for row in late], through_5950, {
        "finalist_readouts": fit_refs, "finalist_counts": count_refs, "extension_fit": extension_refs,
        "previous_cli_replication": terminal_refs, "previous_holdout": holdout_refs,
        "window_verification": live_refs["window_verification"], "frozen_manifest": model,
    }


def run(verification, output):
    window, previous, history_size, refs = _inputs(verification, output / "comparison.json")
    rows = _measure_deals(DEALS, window, output)
    pooled = previous + rows
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": history_size,
            "cases": rows, "summary": _summary(rows), "pooled_deals": [row["seed"] for row in pooled],
            "pooled_summary": _summary(pooled)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the finalist readout comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        write_json(args.output_dir / "comparison.json", run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"fusion CLI confirmation failed: {exc}", file=sys.stderr)
        return 1
    print(args.output_dir / "comparison.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
