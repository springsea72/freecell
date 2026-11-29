"""Calibrate a foundation-card threshold on verified fallback outcomes."""

import argparse
import json
from pathlib import Path
import sys

from benchmarks.compare_initial_fallback_budget import BRANCHES, _load_batch, _observed
from benchmarks.search_all_divergent_successors import _check_branch, _read_reference
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES


VALIDATION_DEALS = range(3851, 3901)
CONTINUATION = "continuation"
MODEL = "original_no_value"
FOCUS_DEAL = 3776


def _load_cases(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, source_data = _read_reference(verification, proof["report"])
    report = json.loads(source_data)
    old_proof, _ = _read_reference(source, report["sources"][0]["verification"])
    new_proof, _ = _read_reference(source, report["sources"][1]["verification"])
    old, old_models, old_refs = _load_batch(old_proof, 3751, BRANCHES, target)
    new, new_models, new_refs = _load_batch(new_proof, 3801, ("heuristic", "no_value_rank_2", "value_rank_2"), target)
    for archived, actual in zip(report["sources"], [old_refs, new_refs], strict=True):
        if archived["report"]["sha256"] != actual["report"]["sha256"]:
            raise ValueError("additional-budget archive refers to a different source comparison")
    cases = [*old, *new]
    if (len(cases) != 28 or proof["verified_deals"] != len(cases) or proof["observed_continuations_verified"] != len(cases)
            or proof["verified_method_results"] != 5 * len(cases) or not proof["byte_identical_reproduction"]
            or old_models != new_models or old_models != report["checkpoint_sha256"]
            or [case["seed"] for _, case, _ in cases] != [row["seed"] for row in report["cases"]]):
        raise ValueError("additional-budget proof does not match the planned calibration sample")
    return source, list(zip(cases, report["cases"], strict=True)), old_models[MODEL], {
        "comparison": _reference(source, source_data, target), "verification": _reference(verification, proof_data, target),
    }


def _measure(source, case, source_methods, added):
    seed = case["seed"]
    observed, positions = _observed(FreeCellGame(seed=seed), FIRST_STAGE_NODES)
    _check_result(observed, case["first_stage"])
    if observed.expanded_nodes != added["first_stage_expanded_nodes"]:
        raise ValueError("first-stage expansions differ from the additional-budget archive")
    peak = max(sum(len(pile) for pile in key[2]) for key in positions)
    continued = added["methods"][CONTINUATION]
    branch = added["methods"][MODEL]
    index = case["methods"][source_methods[1]]["fallback_index"]
    reference = next(row for row in case["branches"] if row["index"] == index)
    if branch["branch_index"] != index:
        raise ValueError("archived model chose a different opening")
    _check_branch(case["direct"], continued["outcome"])
    _check_branch(reference["outcome"], branch["outcome"])
    for method in (continued, branch):
        if method["outcome"]["solved"]:
            _read_reference(source, method["outcome"]["trace"])
    return {"seed": seed, "first_stage_expanded_nodes": observed.expanded_nodes, "peak_foundation_cards": peak,
            CONTINUATION: {"solved": continued["outcome"]["solved"], "extra_expanded_nodes": continued["extra_expanded_nodes"]},
            MODEL: {"solved": branch["outcome"]["solved"], "extra_expanded_nodes": branch["extra_expanded_nodes"],
                    "branch_index": index, "opening_move": reference["move"]}}


def evaluate(rows, threshold):
    continued, solved = [], []
    extra = 0
    for row in rows:
        method = CONTINUATION if row["peak_foundation_cards"] >= threshold else MODEL
        if method == CONTINUATION:
            continued.append(row["seed"])
        outcome = row[method]
        if outcome["solved"]:
            solved.append(row["seed"])
        extra += outcome["extra_expanded_nodes"]
    return {"threshold": threshold, "continued_seeds": continued, "solved_seeds": solved, "extra_expanded_nodes": extra}


def _sweep(rows):
    return [evaluate(rows, threshold) for threshold in range(54)]


def _choose(sweep):
    return min(sweep, key=lambda row: (-len(row["solved_seeds"]), row["extra_expanded_nodes"], -row["threshold"]))


def _compare(candidate, baseline):
    trial, base = set(candidate["solved_seeds"]), set(baseline["solved_seeds"])
    return {"only_routing_seeds": sorted(trial - base), "only_baseline_seeds": sorted(base - trial),
            "extra_expanded_nodes_delta": candidate["extra_expanded_nodes"] - baseline["extra_expanded_nodes"]}


def run(verification, output_dir):
    target = output_dir / "calibration.json"
    source, cases, digest, files = _load_cases(verification, target)
    rows = []
    for (_, case, methods), added in cases:
        try:
            rows.append(_measure(source, case, methods, added))
        except (KeyError, TypeError, ValueError, OSError, StopIteration) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    sweep = _sweep(rows)
    selected = _choose(sweep)
    without_focus = [row for row in rows if row["seed"] != FOCUS_DEAL]
    reduced = _sweep(without_focus)
    unchanged = evaluate(without_focus, selected["threshold"])
    output_dir.mkdir(parents=True, exist_ok=False)
    return {"inputs": files, "model_checkpoint_sha256": digest, "validation_deals": list(VALIDATION_DEALS),
            "rule": {"signal": "peak_foundation_cards_among_first_stage_expansions",
                     "threshold": selected["threshold"], "at_or_above": CONTINUATION, "below": MODEL,
                     "selection_order": ["most_solved", "fewest_extra_expanded_nodes", "highest_threshold"]},
            "selected": selected, "baselines": {CONTINUATION: sweep[0], MODEL: sweep[-1]},
            "matched_differences": {CONTINUATION: _compare(selected, sweep[0]), MODEL: _compare(selected, sweep[-1])},
            "sensitivity_without_3776": {"selected_threshold": unchanged, "refit": _choose(reduced),
                                         "against_model": _compare(unchanged, reduced[-1]),
                                         "against_continuation": _compare(unchanged, reduced[0])},
            "thresholds": sweep, "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "calibration.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"foundation calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
