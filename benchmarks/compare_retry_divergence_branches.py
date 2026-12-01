"""Compare explicit searches from the first two diverging retry positions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
import sys

from benchmarks.analyze_retry_order_divergence import _position_features
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_tail_retry_allocations import DEPTH, PRIORITIES, TOTAL_NODES
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, Move, symmetric_state_key
from solver import solve
from trace_io import move_to_dict


DEFAULT, BURIED = PRIORITIES
LOCATOR_NODE_LIMIT = TOTAL_NODES // 2 - 1
PLANS = {"default_branch_first": PRIORITIES, "buried_branch_first": PRIORITIES[::-1]}


class _StopLocator(Exception):
    pass


@dataclass(frozen=True)
class LocatedPosition:
    key: tuple
    prefix: tuple[Move, ...]
    expansion: int
    admitted_nodes: int


def _probe(board, priority, visit):
    parents = [None]
    expansion = 0

    def child(parent, move, _key, _depth, duplicate, applied):
        if applied and not duplicate:
            parents.append((parent, move))

    def expand(node, key, depth, _moves):
        nonlocal expansion
        expansion += 1
        prefix = []
        while parents[node] is not None:
            node, move = parents[node]
            prefix.append(move)
        if len(prefix) != depth:
            raise ValueError("candidate lineage has the wrong depth")
        visit(LocatedPosition(key, tuple(reversed(prefix)), expansion, len(parents)))

    try:
        result = solve(board, LOCATOR_NODE_LIMIT, DEPTH, observer={"on_child": child, "on_expand": expand},
                       collapse_symmetries=True, search_priority=priority)
    except _StopLocator:
        return
    raise ValueError(f"{priority} locator ended before a distinct candidate was found: {result.reason}")


def locate_divergence(board):
    """Compare the next positions before either search generates their children."""
    offered, advance = SimpleQueue(), SimpleQueue()
    selected = {}

    def publish(position):
        offered.put(position)
        if not advance.get():
            raise _StopLocator

    def alternate():
        try:
            _probe(board, BURIED, publish)
        finally:
            offered.put(None)

    def compare(position):
        try:
            other = offered.get(timeout=15)
        except Empty as exc:
            raise ValueError("alternate locator did not reach the next expansion") from exc
        if other is None:
            raise ValueError("alternate locator stopped before the next expansion")
        if position.expansion != other.expansion:
            raise ValueError("locators did not advance to the same expansion ordinal")
        if position.key == other.key:
            if position != other:
                raise ValueError("common positions differ in ancestry or admission counts")
            advance.put(True)
            return
        if symmetric_state_key(position.key) == symmetric_state_key(other.key):
            raise ValueError("the first different positions must belong to distinct symmetry classes")
        selected.update({DEFAULT: position, BURIED: other})
        raise _StopLocator

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(alternate)
        try:
            _probe(board, DEFAULT, compare)
        finally:
            advance.put(False)
        worker.result()
    return selected


def _load_cases(verification, target):
    _, report, refs = _verified_report(verification, target)
    batches = report["batches"]
    if ([(batch["name"], len(batch["cases"])) for batch in batches] != [("calibration", 32), ("holdout", 16)]
            or report["settings"]["retry_nodes"] != TOTAL_NODES or report["settings"]["max_depth"] != DEPTH
            or report["settings"]["collapse_symmetries"] is not True):
        raise ValueError("expected the two verified historical retry cohorts")
    return batches, refs


def _branch(board, position, seed, priority, budget, output):
    start = board.clone()
    for move in position.prefix:
        if not start.apply_move(move):
            raise ValueError("candidate prefix could not be replayed")
    if start.state_key() != position.key:
        raise ValueError("replayed prefix differs from the observed candidate")
    depth = DEPTH - len(position.prefix)
    result = solve(start, budget, depth, collapse_symmetries=True, search_priority=priority)
    if result.generated_nodes + 1 > budget:
        raise ValueError("branch exceeded its admitted node allocation")
    storage = output / "traces" / f"seed_{seed:06d}" / f"{priority}-divergent-branch.json"
    return {"prefix": [move_to_dict(move) for move in position.prefix], "max_nodes": budget, "max_depth": depth,
            "outcome": _result(result, storage, output, seed, budget, depth, priority=priority, prefix=position.prefix)}


def _ordered_plan(branches, priorities, located_nodes, located_expanded):
    executed = []
    for priority in priorities:
        arm = branches[priority]
        executed.append(arm)
        if arm["outcome"]["solved"]:
            break
    solved = executed[-1]["outcome"]["solved"]
    return {"solved": solved, "winning_priority": priorities[len(executed) - 1] if solved else None,
            "executed_priorities": list(priorities[:len(executed)]),
            "allocated_nodes": located_nodes + sum(arm["max_nodes"] for arm in executed),
            "admitted_nodes": located_nodes + sum(arm["outcome"]["generated_nodes"] + 1 for arm in executed),
            "expanded_nodes": located_expanded + sum(arm["outcome"]["expanded_nodes"] for arm in executed)}


def _measure(case, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    initial = board.state_key()
    positions = locate_divergence(board)
    archived = case["first_different_expansion"]
    for priority, position in positions.items():
        if (position.expansion != archived["expansion"]
                or _position_features((position.key, len(position.prefix))) != archived[priority]):
            raise ValueError("located candidate differs from the archived divergence")
    located_nodes = sum(position.admitted_nodes for position in positions.values())
    located_expanded = sum(position.expansion - 1 for position in positions.values())
    budget = (TOTAL_NODES - located_nodes) // 2
    branches = {p: _branch(board, positions[p], seed, p, budget, output) for p in PRIORITIES}
    plans = {name: _ordered_plan(branches, plan, located_nodes, located_expanded) for name, plan in PLANS.items()}
    if (board.state_key() != initial or any(not 0 < row["admitted_nodes"] <= row["allocated_nodes"] <= TOTAL_NODES
                                            for row in plans.values())):
        raise ValueError("the locator or branches changed the source deal or exceeded the overall allowance")
    return {"seed": seed, "divergence_expansion": archived["expansion"],
            "locator": {"admitted_nodes_by_order": {p: positions[p].admitted_nodes for p in PRIORITIES},
                        "admitted_nodes": located_nodes, "expanded_nodes": located_expanded},
            "baseline": {p: {"solved": case["orders"][p]["solved"], "expanded_nodes": case["orders"][p]["expanded_nodes"]}
                         for p in PRIORITIES},
            "branches": branches, "plans": plans}


def _summarize(rows):
    baselines = {p: {"solved_seeds": [row["seed"] for row in rows if row["baseline"][p]["solved"]],
                    "expanded_nodes": sum(row["baseline"][p]["expanded_nodes"] for row in rows)} for p in PRIORITIES}
    plans = {}
    for name in PLANS:
        wins = {row["seed"] for row in rows if row["plans"][name]["solved"]}
        calls = [row["plans"][name] for row in rows]
        plans[name] = {"solved_seeds": sorted(wins), "expanded_nodes": sum(call["expanded_nodes"] for call in calls),
                       "admitted_nodes": sum(call["admitted_nodes"] for call in calls),
                       "branch_searches": sum(len(call["executed_priorities"]) for call in calls),
                       "first_branch_wins": [row["seed"] for row in rows if row["plans"][name]["solved"]
                                             and len(row["plans"][name]["executed_priorities"]) == 1],
                       "paired_vs_baseline": {p: {"gained_seeds": sorted(wins - set(base["solved_seeds"])),
                                                  "lost_seeds": sorted(set(base["solved_seeds"]) - wins)}
                                              for p, base in baselines.items()}}
    return {"deals": len(rows), "baselines": baselines, "plans": plans,
            "locator_admitted_nodes": sum(row["locator"]["admitted_nodes"] for row in rows),
            "locator_expanded_nodes": sum(row["locator"]["expanded_nodes"] for row in rows),
            "exclusive_wins_preserved": {p: [row["seed"] for row in rows if row["baseline"][p]["solved"]
                                             and not row["baseline"][next(q for q in PRIORITIES if q != p)]["solved"]
                                             and row["plans"]["default_branch_first"]["solved"]] for p in PRIORITIES}}


def run(verification, output):
    batches, sources = _load_cases(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    grouped = []
    for batch in batches:
        rows = []
        for case in batch["cases"]:
            try:
                rows.append(_measure(case, output))
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
            if len(rows) % 8 == 0:
                print(f"{batch['name']}: verified {len(rows)}/{len(batch['cases'])} branch comparisons", file=sys.stderr, flush=True)
        grouped.append({"name": batch["name"], "cases": rows, "summary": _summarize(rows)})
    return {"source": sources, "settings": {"retry_nodes": TOTAL_NODES, "max_depth_from_deal": DEPTH,
            "collapse_symmetries": True, "locator_limit_per_order": LOCATOR_NODE_LIMIT, "branch_orders": PLANS,
            "use_unexpanded_first_divergence": True}, "batches": grouped,
            "summary": _summarize([row for batch in grouped for row in batch["cases"]])}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--divergence-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.divergence_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"divergent branch comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
