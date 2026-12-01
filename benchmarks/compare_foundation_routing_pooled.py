"""Complete and combine two 50-deal comparisons at the fixed 5,000-node budget."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks.compare_foundation_routing_holdout import DEALS, METHODS, TOTAL_NODES, _measure, _settings, _summarize
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_fallback_foundation import _load_rule
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, FOUNDATION_CONTINUATION_THRESHOLD, INITIAL_DEPTH
from learned_policy import _import_torch


def _same_references(left, right):
    return left.keys() == right.keys() and all(
        (left[key]["sha256"], left[key]["size_bytes"]) == (right[key]["sha256"], right[key]["size_bytes"])
        for key in left
    )


def _check_outcome(measured, archived, output, source, *, direct_from_first_stage=False):
    if ({key: value for key, value in measured.items() if key != "trace"}
            != {key: value for key, value in archived.items() if key != "trace"}):
        raise ValueError("search path or counts differ from the archived outcome")
    if not archived["solved"]:
        return
    _, actual = read_file_reference(output / "comparison.json", measured["trace"])
    _, expected = read_file_reference(source, archived["trace"])
    if direct_from_first_stage:
        recorded = json.loads(expected)
        if recorded["max_nodes"] != FIRST_STAGE_NODES:
            raise ValueError("archived first-stage win has an unexpected budget")
        recorded["max_nodes"] = TOTAL_NODES
        matches = json.loads(actual) == recorded
    else:
        matches = actual == expected
    if not matches:
        raise ValueError("winning trace differs from the archived result")


def _check_first_batch(case, original, executed, original_path, execution_path, output):
    first = original["first_stage"]
    if (case["first_stage_solved"] != first["solved"]
            or case["first_stage_expanded_nodes"] != first["expanded_nodes"]
            or case["peak_foundation_cards"] != executed["peak_foundation_cards"]
            or ("peak_foundation_cards" in original
                and case["peak_foundation_cards"] != original["peak_foundation_cards"])):
        raise ValueError("first-stage counters or measured peak changed")
    routed = case["methods"]["foundation_routed"]
    opening = original["model_branch"]["move"] if executed["route"] == "model_branch" else None
    if (routed["route"] != executed["route"] or routed["total_expanded_nodes"] != executed["expanded_nodes"]
            or routed["opening_move"] != opening):
        raise ValueError("frozen routing decision, opening move or cumulative counts changed")
    _check_outcome(routed["outcome"], executed["outcome"], output, execution_path)
    expected_direct = first if first["solved"] else original["continuation"]
    _check_outcome(case["methods"]["direct"]["outcome"], expected_direct, output, original_path,
                   direct_from_first_stage=first["solved"])


def _rebase_traces(rows, source, target, *, method_names=METHODS):
    for case in rows:
        if set(case["methods"]) != set(method_names):
            raise ValueError("second batch does not record all three planned methods")
        for method in case["methods"].values():
            outcome = method["outcome"]
            if outcome["solved"] != ("trace" in outcome):
                raise ValueError("second-batch trace presence differs from the recorded outcome")
            if outcome["solved"]:
                reference = outcome["trace"]
                path, _ = read_file_reference(source, reference)
                outcome["trace"] = {**reference, "path": manifest_file_reference(path, target)}


def run(calibration, prior_routing, second_verification, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    first_deals, rule, scorer, checkpoint, frozen = _load_rule(calibration, target, extra_evaluation_deals=DEALS)
    execution_path, execution, execution_refs = _verified_report(prior_routing, target)
    original_proof, _ = read_file_reference(execution_path, execution["inputs"]["holdout"]["verification"])
    original_path, original, original_refs = _verified_report(original_proof, target)
    second_path, second, second_refs = _verified_report(second_verification, target)
    executed = {case["seed"]: case for case in execution["cases"]}
    original_settings = second["settings"]
    second_version = original_settings["pytorch_version"]
    expected_early_settings = {
        "first_stage_nodes": FIRST_STAGE_NODES, "additional_nodes": FALLBACK_NODES,
        "depth": INITIAL_DEPTH, "branch_depth": INITIAL_DEPTH - 1, "fallback_rank": 2,
        "model_scoring": "combined", "collapse_symmetries": True, "torch_threads": 1,
        "pytorch_version": original["settings"]["pytorch_version"],
    }
    if (original["deals"] != first_deals or [case["seed"] for case in original["cases"]] != first_deals
            or len(executed) != len(execution["cases"]) or not set(first_deals) <= executed.keys()
            or tuple(second["deals"]) != DEALS or tuple(case["seed"] for case in second["cases"]) != DEALS
            or set(first_deals).intersection(DEALS) or executed.keys() & set(DEALS)
            or rule["threshold"] != FOUNDATION_CONTINUATION_THRESHOLD
            or any(report["rule"] != rule or report["checkpoint"]["sha256"] != checkpoint["sha256"]
                   for report in (original, execution, second))
            or expected_early_settings != original["settings"] or _settings(second_version) != original_settings
            or not _same_references(frozen, original["inputs"])
            or not _same_references(frozen, execution["inputs"]["frozen"])
            or not _same_references(frozen, second["inputs"]["frozen"])
            or not _same_references(execution_refs, second["inputs"]["prior_routing"])
            or not _same_references(original_refs, execution["inputs"]["holdout"])
            or _summarize(second["cases"]) != second["summary"]):
        raise ValueError("source deal lists, methods or frozen inputs differ")

    _rebase_traces(second["cases"], second_path, target)
    output.mkdir(parents=True, exist_ok=False)
    first_rows = []
    for case in original["cases"]:
        seed = case["seed"]
        try:
            measured = _measure(seed, scorer, output)
            _check_first_batch(measured, case, executed[seed], original_path, execution_path, output)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        first_rows.append(measured)

    rows = first_rows + second["cases"]
    return {
        "deals": [*first_deals, *DEALS], "rule": rule, "checkpoint": checkpoint,
        "settings": _settings(str(torch.__version__)), "cases": rows, "summary": _summarize(rows),
        "inputs": {"frozen": frozen, "first_holdout": original_refs, "prior_routing": execution_refs,
                   "second_holdout": second_refs},
        "batches": [{"deals": first_deals, "summary": _summarize(first_rows)},
                    {"deals": DEALS, "summary": second["summary"], "pytorch_version": second_version}],
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--prior-routing-verification", type=Path, required=True)
    parser.add_argument("--second-holdout-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.calibration_verification, args.prior_routing_verification,
                               args.second_holdout_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError, StopIteration) as exc:
        print(f"pooled comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
