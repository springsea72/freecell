"""Compare solver continuations after the first different moves in archived win changes."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from artifact_integrity import file_fingerprint, manifest_file_reference
from compare_policy import ARMS
from compare_successors import DecisionPair, _probe_pair
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from replay import reproduce_search
from solver import DEFAULT_SEARCH_PRIORITY, SolveResult
from trace_io import load_trace, move_from_dict, save_trace, verify_trace


BUDGETS = (500, 2000, 5000)
MAX_DEPTH = 200


def _decision_pair(case):
    seed = case["seed"]
    step = case["first_different_step"]
    control, candidate = (case["original"][arm]["moves"] for arm in ARMS)
    choices = [move_from_dict(case["choices"][arm]) for arm in ARMS]
    if (type(step) is not int or not 1 <= step <= min(len(control), len(candidate))
            or step != case["common_prefix_steps"] + 1
            or control[:step - 1] != candidate[:step - 1]
            or [move_from_dict(path[step - 1]) for path in (control, candidate)] != choices
            or choices[0] == choices[1]):
        raise ValueError(f"seed {seed}: invalid archived first difference")

    prefix = tuple(map(move_from_dict, control[:step - 1]))
    parent = FreeCellGame(seed=seed)
    for move in prefix:
        if not parent.apply_move(move):
            raise ValueError(f"seed {seed}: illegal shared prefix")
    if state_to_dict(parent) != case["board"]:
        raise ValueError(f"seed {seed}: shared prefix does not reproduce the archived board")

    legal = parent.generate_legal_moves()
    successors = []
    for move in choices:
        child = parent.clone()
        if move not in legal or not child.apply_move(move):
            raise ValueError(f"seed {seed}: illegal branch move at step {step}")
        successors.append(child)
    home_cards = sum(map(len, successors[0].home_cells.values()))
    symmetric = symmetric_state_key(successors[0].state_key()) == symmetric_state_key(successors[1].state_key())
    return DecisionPair(seed, prefix, *choices, home_cards), symmetric


def _save_and_reproduce(outcome, prefix, seed, budget, target, output_dir):
    stats = {key: value for key, value in outcome.items() if key != "observed"}
    stats["moves"] = [*prefix, *map(move_from_dict, stats["moves"])]
    result = SolveResult(**stats)
    save_trace(
        target, seed, budget, MAX_DEPTH, result, collapse_symmetries=True,
        search_priority=DEFAULT_SEARCH_PRIORITY, search_start_step=len(prefix),
    )
    trace = load_trace(target)
    if not verify_trace(trace) or reproduce_search(trace) != result:
        raise ValueError(f"solution did not reproduce exactly: {target}")
    size, digest = file_fingerprint(target)
    return {"path": target.relative_to(output_dir).as_posix(), "size_bytes": size, "sha256": digest}


def _probe_case(case, training_seed, output_dir):
    pair, symmetric = _decision_pair(case)
    measured = _probe_pair(pair, BUDGETS, MAX_DEPTH)
    outcomes = {}
    for budget in BUDGETS:
        outcomes[str(budget)] = {}
        for arm, key, move in zip(ARMS, ("trace_move", "alternative"), (pair.trace_move, pair.alternative), strict=True):
            outcome = measured["outcomes"][str(budget)][key]
            if outcome["solved"]:
                target = output_dir / "traces" / f"train_{training_seed}" / f"seed_{pair.seed:06d}" / f"{arm}_{budget}.json"
                outcome["trace"] = _save_and_reproduce(outcome, (*pair.prefix, move), pair.seed, budget, target, output_dir)
            outcomes[str(budget)][arm] = outcome
    return {
        "training_seed": training_seed, "seed": pair.seed, "search_start_step": len(pair.prefix) + 1,
        "common_prefix": measured["prefix"], "home_cards_after_move": measured["home_cards_after_move"],
        "symmetric_successors": symmetric, "choices": case["choices"], "outcomes": outcomes,
    }


def _load_cases(summary_path, summary):
    wanted = {(row["training_seed"], row["deal_seed"]) for row in summary["wins_changed"]}
    if not wanted:
        raise ValueError("the summary has no win changes to probe")
    cases = {}
    sources = []
    for group in summary["groups"]:
        training_seed = group["training_seed"]
        selected = {
            seed for training, seed in wanted
            if training == training_seed and group["first_deal"] <= seed <= group["last_deal"]
        }
        if not selected:
            continue
        reference = group["divergence_report"]
        source = summary_path.parent / reference["path"]
        payload = source.read_bytes()
        if len(payload) != reference["size_bytes"] or sha256(payload).hexdigest() != reference["sha256"]:
            raise ValueError(f"source divergence report does not match the summary fingerprint: {source}")
        sources.append(source)
        for case in json.loads(payload)["cases"]:
            if case["seed"] in selected:
                key = (training_seed, case["seed"])
                if key in cases:
                    raise ValueError(f"found duplicate divergence case {key}")
                if case["swapped"] is None or not any(
                    case["original"][arm]["won"] != case["swapped"][arm]["won"] for arm in ARMS
                ):
                    raise ValueError(f"archived divergence case {key} does not change a win outcome")
                cases[key] = case
    if set(cases) != wanted:
        raise ValueError("the summary refers to a missing divergence case")
    return cases, sources


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Cross-checkpoint divergence summary")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the comparison and traces")
    args = parser.parse_args(argv)
    try:
        summary_bytes = args.summary.read_bytes()
        summary = json.loads(summary_bytes)
        cases, sources = _load_cases(args.summary, summary)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        target = args.output_dir / "comparison.json"
        report = {
            "source_summary": {"path": manifest_file_reference(args.summary, target), "size_bytes": len(summary_bytes),
                               "sha256": sha256(summary_bytes).hexdigest()},
            "sources": [manifest_file_reference(source, target) for source in sources],
            "settings": {"budgets": BUDGETS, "max_depth": MAX_DEPTH, "collapse_symmetries": True,
                         "search_priority": DEFAULT_SEARCH_PRIORITY},
            "cases": [_probe_case(cases[key], key[0], args.output_dir) for key in sorted(cases)],
        }
        write_json(target, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"successor search failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
