"""Compare three fixed 5,000-node initial searches on deals 3901–3950."""

import argparse
from itertools import combinations
import sys
from pathlib import Path

from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_fallback_foundation import _load_rule
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FALLBACK_NODES, FIRST_STAGE_NODES, FOUNDATION_CONTINUATION_THRESHOLD, INITIAL_DEPTH,
    solve_foundation_routed_initial, solve_staged_initial,
)
from learned_policy import _import_torch
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


DEALS = tuple(range(3901, 3951))
METHODS = ("direct", "heuristic_staged", "foundation_routed")
TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES


def _load_inputs(calibration, prior_verification, target):
    previous_deals, rule, scorer, checkpoint, frozen = _load_rule(calibration, target, extra_evaluation_deals=DEALS)
    _, prior, prior_refs = _verified_report(prior_verification, target)
    prior_deals = {row["seed"] for row in prior["cases"]}
    if (len(prior_deals) != prior["summary"]["deals"]
            or not set(previous_deals) <= prior_deals
            or prior_deals.intersection(DEALS)
            or prior["rule"] != rule
            or rule["threshold"] != FOUNDATION_CONTINUATION_THRESHOLD
            or prior["checkpoint"]["sha256"] != checkpoint["sha256"]
            or any(ref["sha256"] != prior["inputs"]["frozen"][key]["sha256"] for key, ref in frozen.items())):
        raise ValueError("prior evaluation deals or frozen inputs do not match")
    return rule, scorer, checkpoint, {"frozen": frozen, "prior_routing": prior_refs}


def _record(seed, method, route, result, output, budget, *, opening=None, earlier_expanded=0):
    depth = INITIAL_DEPTH if opening is None else INITIAL_DEPTH - 1
    prefix = () if opening is None else (opening,)
    storage = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
    return {
        "route": route, "opening_move": None if opening is None else move_to_dict(opening),
        "total_expanded_nodes": earlier_expanded + result.expanded_nodes,
        "outcome": _result(result, storage, output, seed, budget, depth, prefix=prefix),
    }


def _measure(seed, scorer, output):
    board = FreeCellGame(seed=seed)
    direct = solve(board, TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    first, heuristic_move, heuristic_branch = solve_staged_initial(board)
    routed = solve_foundation_routed_initial(board, scorer)
    if first != routed.first or (routed.route == "continuation" and direct != routed.result):
        raise ValueError("shared first stage or direct and resumed search differ")

    stages = {"direct": _record(seed, "direct", "direct", direct, output, TOTAL_NODES)}
    if heuristic_branch is None:
        stages["heuristic_staged"] = _record(seed, "heuristic_staged", "first_stage", first, output, FIRST_STAGE_NODES)
    else:
        stages["heuristic_staged"] = _record(
            seed, "heuristic_staged", "heuristic_branch", heuristic_branch, output, FALLBACK_NODES,
            opening=heuristic_move, earlier_expanded=first.expanded_nodes,
        )
    budget = {"continuation": TOTAL_NODES, "first_stage": FIRST_STAGE_NODES, "model_branch": FALLBACK_NODES}[routed.route]
    stages["foundation_routed"] = _record(
        seed, "foundation_routed", routed.route, routed.result, output, budget,
        opening=routed.opening_move, earlier_expanded=first.expanded_nodes if routed.opening_move is not None else 0,
    )
    return {"seed": seed, "first_stage_solved": first.solved, "first_stage_expanded_nodes": first.expanded_nodes,
            "peak_foundation_cards": routed.peak_foundation_cards, "methods": stages}


def _summarize(rows, *, method_names=METHODS, routed_method="foundation_routed"):
    methods = {}
    for method in method_names:
        methods[method] = {
            "solved_seeds": [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]],
            "expanded_nodes": sum(row["methods"][method]["total_expanded_nodes"] for row in rows),
        }
    paired = []
    for baseline, candidate in combinations(method_names, 2):
        before, after = methods[baseline], methods[candidate]
        before_seeds, after_seeds = set(before["solved_seeds"]), set(after["solved_seeds"])
        paired.append({
            "baseline": baseline, "candidate": candidate, "solved_delta": len(after_seeds) - len(before_seeds),
            "baseline_only_seeds": sorted(before_seeds - after_seeds), "candidate_only_seeds": sorted(after_seeds - before_seeds),
            "expanded_nodes_delta": after["expanded_nodes"] - before["expanded_nodes"],
        })
    first_failed = [row for row in rows if not row["first_stage_solved"]]
    routes = {route: [row["seed"] for row in rows if row["methods"][routed_method]["route"] == route]
              for route in ("first_stage", "continuation", "model_branch")}
    return {"deals": len(rows), "first_stage_solved": len(rows) - len(first_failed),
            "maximum_failed_first_stage_peak": max((row["peak_foundation_cards"] for row in first_failed), default=None),
            "threshold_triggered_seeds": [row["seed"] for row in first_failed
                                          if row["peak_foundation_cards"] >= FOUNDATION_CONTINUATION_THRESHOLD],
            "routing": routes, "methods": methods, "paired": paired}


def _settings(pytorch_version):
    return {"total_nodes": TOTAL_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
            "fallback_nodes": FALLBACK_NODES, "max_depth": INITIAL_DEPTH,
            "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY,
            "model_scoring": "combined", "torch_threads": 1, "pytorch_version": pytorch_version}


def run(calibration, prior_verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    rule, scorer, checkpoint, sources = _load_inputs(calibration, prior_verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, scorer, output))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    return {"deals": DEALS, "rule": rule, "checkpoint": checkpoint, "inputs": sources, "cases": rows,
            "settings": _settings(str(torch.__version__)), "summary": _summarize(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-verification", type=Path, required=True)
    parser.add_argument("--prior-routing-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.calibration_verification, args.prior_routing_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError, StopIteration) as exc:
        print(f"holdout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
