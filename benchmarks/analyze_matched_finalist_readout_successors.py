"""Scan all legal openings of the 14 verified 7551–7700 model branches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.analyze_opening_first_probe_cli_successors import SETTINGS, TARGET_NODES, _measure, _summary, _verify_cases
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_finalist_readout_holdout import (
    FINAL_READOUT, READOUT_SHA256, REPLICATION, RESERVED as FIRST_DEALS, SETTINGS as FINAL_READOUT_SETTINGS, _plan,
)
from benchmarks.compare_matched_opening_final_rank_holdout import FINAL_RANK, SETTINGS as FINAL_RANK_SETTINGS
from benchmarks.compare_matched_opening_final_scores import RESERVED as PREVIOUS_DEALS
from benchmarks.compare_matched_opening_finalist_holdout import _summary as _holdout_summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import METHODS, _references
from benchmarks.verify_opening_first_probe_cli_replication import _check_promotion
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES


SUMMARY_KEY = "summary_independently_recounted"
SOURCE_DEALS = PREVIOUS_DEALS + FIRST_DEALS + REPLICATION
RESERVED = list(range(7701, 7751))


def _inputs(verification, target):
    recent, latest, recent_ref = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    training, _ = read_file_reference(recent, latest["inputs"]["training"]["verification"])
    first_proof, _ = read_file_reference(recent, latest["inputs"]["first_holdout"]["verification"])
    _, _, routing, _, count, splits, refs, deals, (first_path, first, _) = _plan(training, target, first_proof)
    joined = first["cases"] + latest["cases"]
    if (latest["settings"] != FINAL_READOUT_SETTINGS or _references(recent, latest["inputs"], target) != refs
            or latest["deals"] != deals or [row["seed"] for row in latest["cases"]] != deals
            or latest["splits"] != splits or latest["historical_deals_isolated"] != count
            or latest["summary"] != _holdout_summary(latest["cases"], candidate=FINAL_READOUT)
            or latest["pooled_deals"] != FIRST_DEALS + REPLICATION
            or latest["pooled_summary"] != _holdout_summary(joined, candidate=FINAL_READOUT)
            or proof["locked_readout_sha256"] != READOUT_SHA256 or proof["pooled_policy_outcomes_recounted"] != 300
            or proof["terminal_trials_reproduced"] != 100 or proof["candidate_trials_reproduced"] != 50
            or proof["byte_identical_reproduction"] is not True or proof["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the independently verified two-cohort locked-readout comparison")
    count, _ = _replication_plan(target, refs, splits, count, REPLICATION, RESERVED)
    earlier_proof, _ = read_file_reference(recent, latest["inputs"]["previous_holdout"]["verification"])
    earlier_path, earlier, earlier_ref = _archive(earlier_proof, target, summary_key=SUMMARY_KEY)
    relative = {key: _references(earlier_path, earlier["inputs"][key], target) for key in ("window", "fit", "frozen_manifest")}
    older = json.loads(earlier_proof.read_bytes())
    if (earlier_ref != refs["previous_holdout"] or earlier["settings"] != FINAL_RANK_SETTINGS
            or earlier["deals"] != PREVIOUS_DEALS or [row["seed"] for row in earlier["cases"]] != PREVIOUS_DEALS
            or relative != {key: refs[key] for key in relative}
            or earlier["summary"] != _holdout_summary(earlier["cases"], candidate=FINAL_RANK)
            or older["byte_identical_reproduction"] is not True or older["reservation_disjointness_verified"] is not True
            or older["terminal_trials_reproduced"] != 100 or older["candidate_trials_reproduced"] != 50):
        raise ValueError("the earlier finalists used different terminal controls or evidence")
    records = [(source, row) for source, batch in ((earlier_path, earlier), (first_path, first), (recent, latest))
               for row in batch["cases"]]
    if count != 3950 or [row["seed"] for _, row in records] != SOURCE_DEALS or set(RESERVED).intersection(SOURCE_DEALS):
        raise ValueError("the three source cohorts or the reserved seed partition changed")
    cases, promotions = [], {}
    for source, row in records:
        if row["route"] != "model_branch":
            continue
        diagnostics = row["model_diagnostics"]
        controls = {**row, "model_diagnostics": {**diagnostics, "methods": {name: diagnostics["methods"][name] for name in METHODS}}}
        for method in METHODS:
            outcome = row["methods"][method]
            if (outcome["node_limit"], outcome["selected_opening_nodes"], outcome["opening_nodes_allocated"],
                    outcome["opening_probe_phase"], outcome["search_start_step"]) != (
                        TARGET_NODES, TARGET_NODES, FALLBACK_NODES, "continuation", 1):
                raise ValueError("a source branch did not allocate the common final budget")
        cases.append((source, controls))
        promotions[str(row["seed"])] = _check_promotion(controls)
    if len(cases) != 14:
        raise ValueError("expected all 14 model branches from the verified cohorts")
    return cases, routing, promotions, {"first_rank_holdout": earlier_ref, "first_readout_holdout": refs["first_holdout"],
                                        "readout_replication": recent_ref, **{key: refs[key] for key in relative}}


def run(verification, output):
    cases, routing, promotions, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case in cases:
        try:
            rows.append(_measure(source, case, routing, promotions, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"searched every legal opening on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": SOURCE_DEALS, "reserved_validation_deals": RESERVED,
            "deals": [row["seed"] for row in rows], "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical successor reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["readout_replication"]["verification"])
    archived, _, _, refs = _inputs(verification, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != SOURCE_DEALS
            or report["reserved_validation_deals"] != RESERVED or report["deals"] != [row["seed"] for _, row in archived]):
        raise ValueError("the scan report has different inputs, budgets, or seed lists")
    return _verify_cases(comparison, reproduction, target, raw, report, archived)


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified hundred-deal finalist-readout comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "successors.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, source) for source in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched finalist successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
