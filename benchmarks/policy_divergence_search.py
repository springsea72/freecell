"""Compare solver continuations after the first different moves in archived policy play."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from artifact_integrity import file_fingerprint, manifest_file_reference
from compare_policy import ARMS, WIN_OUTCOMES
from compare_successors import DecisionPair, _probe_pair
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from replay import reproduce_search
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, SolveResult, solve
from trace_io import load_trace, move_from_dict, move_to_dict, save_trace, verify_trace


BUDGETS = (500, 2000, 5000)
TOTAL_BUDGETS = (2000, 5000)
STAGED_TOTAL_BUDGET = 5000
STAGED_DIRECT_BUDGET = STAGED_TOTAL_BUDGET // 2
STAGED_BRANCH_BUDGET = STAGED_TOTAL_BUDGET // 4
ALTERNATE_RETRY_BUDGET = STAGED_TOTAL_BUDGET - STAGED_DIRECT_BUDGET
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
    home_cards = {arm: sum(map(len, child.home_cells.values())) for arm, child in zip(ARMS, successors, strict=True)}
    common_home_cards = home_cards["control"] if home_cards["control"] == home_cards["candidate"] else None
    symmetric = symmetric_state_key(successors[0].state_key()) == symmetric_state_key(successors[1].state_key())
    return DecisionPair(seed, prefix, *choices, common_home_cards), parent, symmetric, home_cards


def _save_and_reproduce(
    outcome, prefix, seed, budget, target, output_dir, *, max_depth=MAX_DEPTH, search_priority=DEFAULT_SEARCH_PRIORITY,
):
    stats = {key: value for key, value in outcome.items() if key != "observed"}
    stats["moves"] = [*prefix, *map(move_from_dict, stats["moves"])]
    result = SolveResult(**stats)
    save_trace(
        target, seed, budget, max_depth, result, collapse_symmetries=True,
        search_priority=search_priority, search_start_step=len(prefix),
    )
    trace = load_trace(target)
    if not verify_trace(trace) or reproduce_search(trace) != result:
        raise ValueError(f"solution did not reproduce exactly: {target}")
    size, digest = file_fingerprint(target)
    return {"path": target.relative_to(output_dir).as_posix(), "size_bytes": size, "sha256": digest}


def _measure_successors(pair, training_seed, output_dir, budgets, max_depth):
    measured = _probe_pair(pair, budgets, max_depth)
    outcomes = {}
    for budget in budgets:
        outcomes[str(budget)] = {}
        for arm, key, move in zip(ARMS, ("trace_move", "alternative"), (pair.trace_move, pair.alternative), strict=True):
            outcome = measured["outcomes"][str(budget)][key]
            if outcome["solved"]:
                target = output_dir / "traces" / f"train_{training_seed}" / f"seed_{pair.seed:06d}" / f"{arm}_{budget}.json"
                outcome["trace"] = _save_and_reproduce(
                    outcome, (*pair.prefix, move), pair.seed, budget, target, output_dir, max_depth=max_depth,
                )
            outcomes[str(budget)][arm] = outcome
    return outcomes


def _probe_case(case, training_seed, output_dir):
    pair, _, symmetric, home_cards = _decision_pair(case)
    report = {
        "training_seed": training_seed, "seed": pair.seed, "search_start_step": len(pair.prefix) + 1,
        "common_prefix": list(map(move_to_dict, pair.prefix)), "home_cards_after_move": pair.home_cards_after_move,
        "symmetric_successors": symmetric, "choices": case["choices"],
        "outcomes": _measure_successors(pair, training_seed, output_dir, BUDGETS, MAX_DEPTH),
    }
    if pair.home_cards_after_move is None:
        report["home_cards_by_arm"] = home_cards
    return report


def _measure_direct(pair, parent, training_seed, output_dir, budget, *, search_priority=DEFAULT_SEARCH_PRIORITY):
    result = solve(
        parent, max_nodes=budget, max_depth=MAX_DEPTH, collapse_symmetries=True, search_priority=search_priority,
    )
    outcome = {**asdict(result), "moves": list(map(move_to_dict, result.moves))}
    if result.solved:
        strategy = "direct" if search_priority == DEFAULT_SEARCH_PRIORITY else search_priority
        target = output_dir / "traces" / f"train_{training_seed}" / f"seed_{pair.seed:06d}" / f"{strategy}_{budget}.json"
        outcome["trace"] = _save_and_reproduce(
            outcome, pair.prefix, pair.seed, budget, target, output_dir, search_priority=search_priority,
        )
    return outcome


def _split_outcome(branches, budget_per_branch):
    return {
        "budget_per_branch": budget_per_branch, "branches": branches,
        "solved": any(branch["solved"] for branch in branches.values()),
        "expanded_nodes": sum(branch["expanded_nodes"] for branch in branches.values()),
    }


def _probe_total_case(case, training_seed, output_dir):
    pair, parent, symmetric, home_cards = _decision_pair(case)
    successors = _measure_successors(
        pair, training_seed, output_dir, tuple(budget // 2 for budget in TOTAL_BUDGETS), MAX_DEPTH - 1,
    )
    outcomes = {}
    for budget in TOTAL_BUDGETS:
        outcomes[str(budget)] = {
            "direct": _measure_direct(pair, parent, training_seed, output_dir, budget),
            "split": _split_outcome(successors[str(budget // 2)], budget // 2),
        }
    return {
        "training_seed": training_seed, "seed": pair.seed, "common_prefix": list(map(move_to_dict, pair.prefix)),
        "direct_search_start_step": len(pair.prefix), "split_search_start_step": len(pair.prefix) + 1,
        "symmetric_successors": symmetric, "home_cards_by_arm": home_cards, "choices": case["choices"], "outcomes": outcomes,
    }


def _probe_staged_case(case, training_seed, output_dir, baseline):
    pair, parent, _, _ = _decision_pair(case)
    direct = _measure_direct(pair, parent, training_seed, output_dir, STAGED_DIRECT_BUDGET)
    fallback = None
    if not direct["solved"]:
        successors = _measure_successors(pair, training_seed, output_dir, (STAGED_BRANCH_BUDGET,), MAX_DEPTH - 1)
        fallback = _split_outcome(successors[str(STAGED_BRANCH_BUDGET)], STAGED_BRANCH_BUDGET)
    return {
        "training_seed": training_seed, "seed": pair.seed, "common_prefix": list(map(move_to_dict, pair.prefix)),
        "choices": case["choices"], "direct": direct, "fallback": fallback, "baseline": baseline,
        "solved": direct["solved"] or fallback["solved"],
        "expanded_nodes": direct["expanded_nodes"] + (fallback["expanded_nodes"] if fallback is not None else 0),
    }


def _probe_alternate_case(case, training_seed, output_dir, staged):
    pair, parent, _, _ = _decision_pair(case)
    direct = _measure_direct(pair, parent, training_seed, output_dir, STAGED_DIRECT_BUDGET)
    comparison = {key: value for key, value in direct.items() if key != "trace"}
    expected = {key: value for key, value in staged["direct"].items() if key != "trace"}
    if comparison != expected:
        raise ValueError(f"seed {pair.seed}: first search does not match the two-stage report")

    retry = None
    if not direct["solved"]:
        retry = _measure_direct(
            pair, parent, training_seed, output_dir, ALTERNATE_RETRY_BUDGET, search_priority=BURIED_FIRST_SEARCH_PRIORITY,
        )
    return {
        "training_seed": training_seed, "seed": pair.seed, "common_prefix": list(map(move_to_dict, pair.prefix)),
        "choices": case["choices"], "direct": direct, "retry": retry,
        "baseline": {**staged["baseline"], "staged": {key: staged[key] for key in ("solved", "expanded_nodes")}},
        "solved": retry["solved"] if retry is not None else direct["solved"],
        "expanded_nodes": direct["expanded_nodes"] + (retry["expanded_nodes"] if retry is not None else 0),
    }


def _read_group(summary_path, group):
    reference = group["divergence_report"]
    source = summary_path.parent / reference["path"]
    payload = source.read_bytes()
    if len(payload) != reference["size_bytes"] or sha256(payload).hexdigest() != reference["sha256"]:
        raise ValueError(f"source divergence report does not match the summary fingerprint: {source}")
    return source, json.loads(payload)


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
        source, report = _read_group(summary_path, group)
        sources.append(source)
        for case in report["cases"]:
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


def _load_group_cases(summary_path, summary, group_key):
    training_seed, first_deal = group_key
    groups = [group for group in summary["groups"] if (group["training_seed"], group["first_deal"]) == (training_seed, first_deal)]
    if len(groups) != 1:
        raise ValueError(f"expected one archived group for training seed {training_seed} and first deal {first_deal}")
    group, = groups
    source, report = _read_group(summary_path, group)
    cases = {}
    seen = set()
    for case in report["cases"]:
        seed = case["seed"]
        if seed in seen or not first_deal <= seed <= group["last_deal"]:
            raise ValueError(f"unexpected or duplicate deal {seed} in {source}")
        seen.add(seed)
        if case["first_different_step"] is not None:
            cases[(training_seed, seed)] = case
    if len(seen) != group["summary"]["paired_observations"] or len(cases) != group["summary"]["divergent_paths"]:
        raise ValueError(f"case counts do not match the archived group summary: {source}")
    return cases, [source], {
        "training_seed": training_seed, "first_deal": first_deal, "last_deal": group["last_deal"],
        "deals_in_source": len(seen), "identical_paths_in_source": len(seen) - len(cases),
    }


def _summarize_searches(cases):
    budgets = {}
    for budget in map(str, BUDGETS):
        outcomes = Counter()
        deltas = []
        for case in cases:
            control, candidate = (case["outcomes"][budget][arm] for arm in ARMS)
            outcomes[WIN_OUTCOMES[control["solved"], candidate["solved"]]] += 1
            if control["solved"] and candidate["solved"]:
                deltas.append(candidate["expanded_nodes"] - control["expanded_nodes"])
        budgets[budget] = {
            "control_solved": outcomes["both"] + outcomes["control_only"],
            "candidate_solved": outcomes["both"] + outcomes["candidate_only"],
            "coverage": {label: outcomes[label] for label in WIN_OUTCOMES.values()},
            "mean_candidate_minus_control_expanded_when_both_solved": mean(deltas) if deltas else None,
            "median_candidate_minus_control_expanded_when_both_solved": median(deltas) if deltas else None,
            "candidate_expanded_fewer": sum(delta < 0 for delta in deltas),
            "same_expanded": deltas.count(0),
            "candidate_expanded_more": sum(delta > 0 for delta in deltas),
        }
    return {"pairs": len(cases), "symmetric_successors": sum(case["symmetric_successors"] for case in cases), "budgets": budgets}


def _summarize_total_budgets(cases):
    budgets = {}
    for budget in map(str, TOTAL_BUDGETS):
        rows = [case["outcomes"][budget] for case in cases]
        coverage = Counter((row["direct"]["solved"], row["split"]["solved"]) for row in rows)
        totals = {
            method: {"solved": sum(row[method]["solved"] for row in rows),
                     "expanded_nodes": sum(row[method]["expanded_nodes"] for row in rows)}
            for method in ("direct", "split")
        }
        budgets[budget] = {
            **totals,
            "coverage": {
                "both": coverage[True, True], "direct_only": coverage[True, False],
                "split_only": coverage[False, True], "neither": coverage[False, False],
            },
        }
    return {"pairs": len(cases), "budgets": budgets}


def _load_staged_baseline(path, source_payload, cases):
    payload = path.read_bytes()
    return _fixed_total_baseline(json.loads(payload), source_payload, cases), {
        "size_bytes": len(payload), "sha256": sha256(payload).hexdigest(),
    }


def _fixed_total_baseline(report, source_payload, cases):
    settings = report["settings"]
    if (settings["mode"] != "fixed_total" or STAGED_TOTAL_BUDGET not in settings["budgets"]
            or settings["max_depth"] != MAX_DEPTH or settings["split_depth"] != MAX_DEPTH - 1
            or settings["search_priority"] != DEFAULT_SEARCH_PRIORITY or settings["collapse_symmetries"] is not True):
        raise ValueError("staged comparison requires the matching fixed-total search settings")
    rows = _matching_baseline_rows(report, source_payload, cases, "fixed-total baseline")
    baseline = {}
    for key, row in rows.items():
        search = row["outcomes"][str(STAGED_TOTAL_BUDGET)]
        if search["split"]["budget_per_branch"] * 2 != STAGED_TOTAL_BUDGET:
            raise ValueError(f"the fixed-total baseline has a different split budget for {key}")
        baseline[key] = {
            method: {field: search[method][field] for field in ("solved", "expanded_nodes")}
            for method in ("direct", "split")
        }
    return baseline


def _matching_baseline_rows(report, source_payload, cases, name):
    if (report["source_summary"]["size_bytes"] != len(source_payload)
            or report["source_summary"]["sha256"] != sha256(source_payload).hexdigest()):
        raise ValueError(f"the {name} uses a different source summary")
    rows = {(row["training_seed"], row["seed"]): row for row in report["cases"]}
    if len(rows) != len(report["cases"]) or set(rows) != set(cases):
        raise ValueError(f"the {name} must cover the same cases")
    for key, case in cases.items():
        row = rows[key]
        prefix = case["original"]["control"]["moves"][:case["common_prefix_steps"]]
        if row["common_prefix"] != prefix or row["choices"] != case["choices"]:
            raise ValueError(f"the {name} does not match the archived first difference for {key}")
    return rows


def _load_alternate_baseline(path, source_payload, cases):
    payload = path.read_bytes()
    report = json.loads(payload)
    settings = report["settings"]
    expected = {
        "mode": "staged", "budgets": [STAGED_TOTAL_BUDGET], "direct_budget": STAGED_DIRECT_BUDGET,
        "fallback_budget_per_branch": STAGED_BRANCH_BUDGET, "max_depth": MAX_DEPTH, "fallback_depth": MAX_DEPTH - 1,
        "search_priority": DEFAULT_SEARCH_PRIORITY,
    }
    if any(settings.get(key) != value for key, value in expected.items()) or settings["collapse_symmetries"] is not True:
        raise ValueError("alternate comparison requires matching two-stage search settings")
    rows = _matching_baseline_rows(report, source_payload, cases, "two-stage baseline")
    reference = report["baseline_report"]
    fixed_path = path.parent / reference["path"]
    fixed, fingerprint = _load_staged_baseline(fixed_path, source_payload, cases)
    if any(reference.get(key) != value for key, value in fingerprint.items()):
        raise ValueError("the fixed-total report does not match the two-stage baseline fingerprint")
    for key, row in rows.items():
        if row["baseline"] != fixed[key]:
            raise ValueError(f"the two-stage baseline has different fixed-total results for {key}")
    if _summarize_staged(report["cases"]) != report["summary"]:
        raise ValueError("the two-stage summary does not match its cases")
    return rows, {
        "fixed_total": (fixed_path, fingerprint),
        "staged": (path, {"size_bytes": len(payload), "sha256": sha256(payload).hexdigest()}),
    }


def _summarize_staged(cases):
    comparisons = {}
    for method in ("direct", "split"):
        paired = Counter((row["baseline"][method]["solved"], row["solved"]) for row in cases)
        comparisons[method] = {
            "solved": paired[True, True] + paired[True, False],
            "expanded_nodes": sum(row["baseline"][method]["expanded_nodes"] for row in cases),
            "coverage": {"both": paired[True, True], "baseline_only": paired[True, False],
                         "staged_only": paired[False, True], "neither": paired[False, False]},
        }
    split_only = [row for row in cases if row["baseline"]["split"]["solved"] and not row["baseline"]["direct"]["solved"]]
    fallbacks = [row["fallback"] for row in cases if row["fallback"] is not None]
    return {
        "pairs": len(cases), "solved": sum(row["solved"] for row in cases),
        "expanded_nodes": sum(row["expanded_nodes"] for row in cases),
        "first_stage": {"solved": sum(row["direct"]["solved"] for row in cases),
                        "expanded_nodes": sum(row["direct"]["expanded_nodes"] for row in cases)},
        "fallback": {"attempted": len(fallbacks), "solved": sum(fallback["solved"] for fallback in fallbacks),
                     "expanded_nodes": sum(fallback["expanded_nodes"] for fallback in fallbacks)},
        "comparisons": comparisons,
        "split_only_deals": {
            "retained": [row["seed"] for row in split_only if row["solved"]],
            "missed": [row["seed"] for row in split_only if not row["solved"]],
        },
    }


def _summarize_alternate(cases):
    comparisons = {}
    for method in ("direct", "split", "staged"):
        paired = Counter((row["baseline"][method]["solved"], row["solved"]) for row in cases)
        comparisons[method] = {
            "solved": paired[True, True] + paired[True, False],
            "expanded_nodes": sum(row["baseline"][method]["expanded_nodes"] for row in cases),
            "coverage": {"both": paired[True, True], "baseline_only": paired[True, False],
                         "alternate_only": paired[False, True], "neither": paired[False, False]},
            "baseline_only_deals": [
                row["seed"] for row in cases if row["baseline"][method]["solved"] and not row["solved"]
            ],
            "alternate_only_deals": [
                row["seed"] for row in cases if row["solved"] and not row["baseline"][method]["solved"]
            ],
        }
    retries = [row for row in cases if row["retry"] is not None]
    return {
        "pairs": len(cases), "solved": sum(row["solved"] for row in cases),
        "expanded_nodes": sum(row["expanded_nodes"] for row in cases),
        "first_stage": {"solved": sum(row["direct"]["solved"] for row in cases),
                        "expanded_nodes": sum(row["direct"]["expanded_nodes"] for row in cases)},
        "retry": {"attempted": len(retries), "solved": sum(row["retry"]["solved"] for row in retries),
                  "expanded_nodes": sum(row["retry"]["expanded_nodes"] for row in retries),
                  "solved_deals": [row["seed"] for row in retries if row["retry"]["solved"]]},
        "comparisons": comparisons,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Cross-checkpoint divergence summary")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the comparison and traces")
    parser.add_argument("--group", type=int, nargs=2, metavar=("TRAINING_SEED", "FIRST_DEAL"),
                        help="Probe all first differences in one archived group instead of just win changes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-total-budgets", action="store_true", help="Compare direct search with two equal shares")
    mode.add_argument("--staged-against", type=Path, help="Compare a two-stage search against a matching fixed-total report")
    mode.add_argument("--alternate-against", type=Path, help="Compare same-board alternate ordering against a two-stage report")
    args = parser.parse_args(argv)
    try:
        summary_bytes = args.summary.read_bytes()
        summary = json.loads(summary_bytes)
        if args.group is None:
            cases, sources = _load_cases(args.summary, summary)
        else:
            cases, sources, selection = _load_group_cases(args.summary, summary, args.group)
        if args.staged_against is not None:
            baseline, baseline_fingerprint = _load_staged_baseline(args.staged_against, summary_bytes, cases)
        if args.alternate_against is not None:
            baseline, baseline_reports = _load_alternate_baseline(args.alternate_against, summary_bytes, cases)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        target = args.output_dir / "comparison.json"
        budgets = TOTAL_BUDGETS if args.compare_total_budgets else BUDGETS
        if args.staged_against is not None:
            budgets = (STAGED_TOTAL_BUDGET,)
            results = [_probe_staged_case(cases[key], key[0], args.output_dir, baseline[key]) for key in sorted(cases)]
        elif args.alternate_against is not None:
            budgets = (STAGED_TOTAL_BUDGET,)
            results = [_probe_alternate_case(cases[key], key[0], args.output_dir, baseline[key]) for key in sorted(cases)]
        else:
            probe = _probe_total_case if args.compare_total_budgets else _probe_case
            results = [probe(cases[key], key[0], args.output_dir) for key in sorted(cases)]
        report = {
            "source_summary": {"path": manifest_file_reference(args.summary, target), "size_bytes": len(summary_bytes),
                               "sha256": sha256(summary_bytes).hexdigest()},
            "sources": [manifest_file_reference(source, target) for source in sources],
            "settings": {"budgets": budgets, "max_depth": MAX_DEPTH, "collapse_symmetries": True,
                         "search_priority": DEFAULT_SEARCH_PRIORITY},
            "cases": results,
        }
        if args.group is not None:
            report["selection"] = selection
        if args.staged_against is not None:
            report["settings"].update(mode="staged", direct_budget=STAGED_DIRECT_BUDGET,
                                      fallback_budget_per_branch=STAGED_BRANCH_BUDGET, fallback_depth=MAX_DEPTH - 1)
            report["baseline_report"] = {"path": manifest_file_reference(args.staged_against, target), **baseline_fingerprint}
            report["summary"] = _summarize_staged(results)
        elif args.alternate_against is not None:
            report["settings"].update(mode="alternate", direct_budget=STAGED_DIRECT_BUDGET,
                                      retry_budget=ALTERNATE_RETRY_BUDGET, retry_priority=BURIED_FIRST_SEARCH_PRIORITY)
            report["baseline_reports"] = {
                role: {"path": manifest_file_reference(path, target), **fingerprint}
                for role, (path, fingerprint) in baseline_reports.items()
            }
            report["summary"] = _summarize_alternate(results)
        elif args.compare_total_budgets:
            report["settings"].update(mode="fixed_total", split_depth=MAX_DEPTH - 1)
            report["summary"] = _summarize_total_budgets(report["cases"])
        elif args.group is not None:
            same = [case for case in report["cases"] if case["home_cards_after_move"] is not None]
            different = [case for case in report["cases"] if case["home_cards_after_move"] is None]
            report["summary"] = {
                "all": _summarize_searches(report["cases"]),
                "same_home_cards": _summarize_searches(same),
                "different_home_cards": _summarize_searches(different),
            }
        write_json(target, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"successor search failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
