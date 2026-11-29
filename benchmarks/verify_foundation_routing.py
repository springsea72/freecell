"""Verify that the frozen rule executes only the chosen search path."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import initial_branch_search as search
from benchmarks.compare_initial_fallback_budget import _exact_trace, _result
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_fallback_foundation import MODEL, _load_rule
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from learned_policy import _import_torch
from solver import SearchContinuation
from trace_io import move_to_dict


def _verified_report(verification, target):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, data = _read_reference(verification, proof["report"])
    if not proof["byte_identical_reproduction"]:
        raise ValueError("source report must have a verified reproduction")
    return source, json.loads(data), {"report": _reference(source, data, target),
                                      "verification": _reference(verification, proof_data, target)}


def _archives(calibration, holdout, early, target):
    deals, rule, scorer, checkpoint, frozen = _load_rule(calibration, target)
    held_path, held, held_refs = _verified_report(holdout, target)
    early_path, previous, early_refs = _verified_report(early, target)
    if (held["deals"] != deals or [row["seed"] for row in held["cases"]] != deals or held["rule"] != rule
            or previous["rule"] != rule or rule["threshold"] != search.FOUNDATION_CONTINUATION_THRESHOLD
            or any(report["checkpoint"]["sha256"] != checkpoint["sha256"] for report in (held, previous))
            or previous["summary"]["triggered_seeds"] != [3692]):
        raise ValueError("archived paths do not match the frozen threshold and model")
    cases = [(held_path, row) for row in held["cases"]]
    trigger = next(row["comparison"] for row in previous["cases"] if row["seed"] == 3692)
    cases.append((early_path, trigger))

    cal_path, cal, _ = _verified_report(calibration, target)
    budget_path, budget_data = _read_reference(cal_path, cal["inputs"]["comparison"])
    budget = json.loads(budget_data)
    initial = {}
    for batch in budget["sources"]:
        _, data = _read_reference(budget_path, batch["report"])
        initial.update({row["seed"]: row["first_stage"] for row in json.loads(data)["cases"]})
    peaks = {row["seed"]: row["peak_foundation_cards"] for row in cal["cases"]}
    for seed in (3776, 3836):
        saved = next(row for row in budget["cases"] if row["seed"] == seed)
        branches = saved["methods"]
        cases.append((budget_path, {"seed": seed, "selected": "continuation", "first_stage": initial[seed],
                                    "peak_foundation_cards": peaks[seed], "continuation": branches["continuation"]["outcome"],
                                    "model_branch": {"outcome": branches[MODEL]["outcome"]}}))
    return cases, scorer, checkpoint, rule, {"frozen": frozen, "holdout": held_refs, "early": early_refs}


def _verify(source, expected, scorer, output):
    seed = expected["seed"]
    board = FreeCellGame(seed=seed)
    with (
        patch.object(search, "solve_with_continuation", wraps=search.solve_with_continuation) as first_call,
        patch.object(SearchContinuation, "resume", autospec=True, side_effect=SearchContinuation.resume) as resume_call,
        patch.object(search, "solve", wraps=search.solve) as branch_call,
        patch.object(search, "ranked_successors", wraps=search.ranked_successors) as rank_call,
    ):
        actual = search.solve_foundation_routed_initial(board, scorer)
    calls = {"first": first_call.call_count, "resume": resume_call.call_count,
             "branch": branch_call.call_count, "rank": rank_call.call_count}
    route = "model_branch" if expected["selected"] == MODEL else expected["selected"]
    if actual.route != route or calls != {"first": 1, "resume": int(route == "continuation"),
                                          "branch": int(route == "model_branch"), "rank": int(route == "model_branch")}:
        raise ValueError("runtime search calls differ from the archived routing decision")
    _check_result(actual.first, expected["first_stage"])
    first_expanded = actual.first.expanded_nodes
    saved_first, saved_other = 0, 0
    prefix = ()
    budget, depth = search.FIRST_STAGE_NODES, search.INITIAL_DEPTH
    if route == "first_stage":
        archived = expected["first_stage"]
    else:
        if actual.peak_foundation_cards != expected["peak_foundation_cards"]:
            raise ValueError("routed search measured a different first-stage peak")
        saved_first = first_expanded
        if route == "continuation":
            archived = expected["continuation"]
            budget += search.FALLBACK_NODES
            saved_other = expected["model_branch"]["outcome"]["expanded_nodes"]
        else:
            branch = expected["model_branch"]
            if move_to_dict(actual.opening_move) != branch["move"]:
                raise ValueError("model chose a different original opening coordinate")
            prefix = (actual.opening_move,)
            archived = branch["outcome"]
            budget, depth = search.FALLBACK_NODES, depth - 1
            saved_other = expected["continuation"]["expanded_nodes"] - first_expanded
    _check_result(actual.result, archived)
    storage = output / "traces" / f"seed_{seed:06d}"
    outcome = _result(actual.result, storage / f"{route}.json", output, seed, budget, depth, prefix=prefix)
    _exact_trace(source, archived, output, outcome)
    return {"seed": seed, "route": route, "peak_foundation_cards": actual.peak_foundation_cards,
            "search_calls": calls, "expanded_nodes": outcome["expanded_nodes"] + (first_expanded if prefix else 0),
            "saved_peak_search_expansions": saved_first, "saved_unselected_expansions": saved_other, "outcome": outcome}


def run(calibration, holdout, early, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    cases, scorer, checkpoint, rule, inputs = _archives(calibration, holdout, early, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case in cases:
        try:
            rows.append(_verify(source, case, scorer, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    savings = {key: sum(row[key] for row in rows) for key in ("saved_peak_search_expansions", "saved_unselected_expansions")}
    return {"inputs": inputs, "rule": rule, "checkpoint": checkpoint, "cases": rows, "summary": {
        "deals": len(rows), "solved_seeds": [row["seed"] for row in rows if row["outcome"]["solved"]],
        "routes": {method: [row["seed"] for row in rows if row["route"] == method] for method in ("first_stage", "model_branch", "continuation")},
        "expanded_nodes": sum(row["expanded_nodes"] for row in rows), **savings,
        "total_avoided_expansions": sum(savings.values()),
    }}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--holdout-verification", type=Path, required=True)
    parser.add_argument("--early-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.calibration_verification, args.holdout_verification, args.early_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError, StopIteration) as exc:
        print(f"foundation routing verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
