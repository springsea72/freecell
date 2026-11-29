"""Measure frozen rule triggers in the earlier 200-deal archive."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.calibrate_initial_fallback_foundation import CONTINUATION, MODEL
from benchmarks.compare_initial_fallback_budget import _exact_trace, _observed
from benchmarks.search_all_divergent_successors import _check_branch, _read_reference
from benchmarks.search_all_initial_fallbacks import _load_cases
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_fallback_foundation import _load_rule, _measure
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from learned_policy import _import_torch


def _load_archive(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, source_data = _read_reference(verification, proof["report"])
    archive = json.loads(source_data)
    confirmation, confirmation_data = _read_reference(source, archive["confirmation"])
    latest, latest_data = _read_reference(source, archive["verification"])
    failures, total, _, _, _ = _load_cases(confirmation, latest)
    prior_deals = [seed for batch in json.loads(confirmation_data)["batches"]
                   for seed in range(batch["seeds"][0], batch["seeds"][1] + 1)]
    all_deals = prior_deals + [row["seed"] for row in json.loads(latest_data)["cases"]]
    by_seed = {row["seed"]: row for row in archive["cases"]}
    if (all_deals != list(range(3501, 3701)) or total != len(all_deals)
            or [row["seed"] for _, row in failures] != list(by_seed) or len(failures) != len(archive["cases"])
            or len(failures) != proof["verified_deals"] or not proof["summary_recounted"]
            or archive["summary"]["total_deals"] != total):
        raise ValueError("verification does not match the earlier 200-deal archive")
    return source, failures, by_seed, all_deals, {"archive": _reference(source, source_data, target),
                                                 "archive_verification": _reference(verification, proof_data, target)}


def _verify_trigger(source, staged_report, case, all_successors, measured, output_dir):
    staged = json.loads(staged_report.read_bytes())
    baseline_path, baseline_data = _read_reference(staged_report, staged["baseline_report"])
    original = next(row["direct"] for row in json.loads(baseline_data)["cases"] if row["seed"] == case["seed"])
    _check_branch(original, measured["continuation"])
    _exact_trace(baseline_path, original, output_dir, measured["continuation"])
    model = measured["model_branch"]
    archived = all_successors["successors"][model["index"] - 1]
    if (archived["index"], archived["move"]) != (model["index"], model["move"]):
        raise ValueError("ranked branch differs from the archived legal opening")
    _check_branch(archived["outcome"], model["outcome"])
    _exact_trace(source, archived["outcome"], output_dir, model["outcome"])


def _summarize(rows, total):
    triggers = [row["comparison"] for row in rows if row["comparison"] is not None]
    continued = {row["seed"] for row in triggers if row["methods"][CONTINUATION]["solved"]}
    modeled = {row["seed"] for row in triggers if row["methods"][MODEL]["solved"]}
    expansions = {method: sum(row["methods"][method]["expanded_nodes"] - row["first_stage"]["expanded_nodes"]
                              for row in triggers) for method in (CONTINUATION, MODEL)}
    return {"total_deals": total, "first_stage_failures": len(rows),
            "triggered_seeds": [row["seed"] for row in triggers], "trigger_rate_all": len(triggers) / total,
            "trigger_rate_failed": len(triggers) / len(rows), "maximum_peak_foundation_cards": max(row["peak_foundation_cards"] for row in rows),
            "continuation_solved_seeds": sorted(continued), "model_solved_seeds": sorted(modeled),
            "continuation_only_seeds": sorted(continued - modeled), "model_only_seeds": sorted(modeled - continued),
            "net_continuation_wins": len(continued) - len(modeled), "additional_expanded_nodes": expansions}


def run(archive_verification, calibration_verification, output_dir):
    target = output_dir / "comparison.json"
    source, failures, opening_archive, deals, inputs = _load_archive(archive_verification, target)
    torch = _import_torch()
    torch.set_num_threads(1)
    reserved, rule, scorer, checkpoint, frozen_inputs = _load_rule(calibration_verification, target)
    if set(deals) & (set(reserved) | set().union(*checkpoint["data_split"].values())):
        raise ValueError("archive overlaps the model's training or reserved validation deals")
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for staged_report, case in failures:
        seed = case["seed"]
        try:
            first, positions = _observed(FreeCellGame(seed=seed), FIRST_STAGE_NODES)
            _check_result(first, case["first_stage"])
            peak = max(sum(len(pile) for pile in state[2]) for state in positions)
            measured = None
            if peak >= rule["threshold"]:
                measured = _measure(seed, rule["threshold"], scorer, output_dir)
                if measured["peak_foundation_cards"] != peak or measured["selected"] != CONTINUATION:
                    raise ValueError("triggered search did not reproduce its first-stage peak")
                _verify_trigger(source, staged_report, case, opening_archive[seed], measured, output_dir)
            rows.append({"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes,
                         "peak_foundation_cards": peak, "comparison": measured})
        except (KeyError, TypeError, ValueError, OSError, StopIteration) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    return {"inputs": {**inputs, **frozen_inputs}, "checkpoint": checkpoint, "deals": deals, "rule": rule,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "additional_nodes": FALLBACK_NODES,
                         "torch_threads": 1, "pytorch_version": str(torch.__version__)},
            "summary": _summarize(rows, len(deals)), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-verification", type=Path, required=True)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.archive_verification, args.calibration_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"foundation trigger audit failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
