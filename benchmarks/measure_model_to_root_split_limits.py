"""Measure the fixed-budget tradeoff between the two verified exclusive routes."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_model_to_root_gate_fits as previous
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.measure_augmented_route_limits import _model_trial
from benchmarks.measure_winning_node_limits import _scan_to_win
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


inventory, backup, collection = previous.inventory, previous.backup, previous.collection
peak, probe_limits = previous.peak, backup.limits
TOTAL = FIRST_STAGE_NODES + FALLBACK_NODES
PROBE_COST = collection.previous.PROBE_COST
OVERHEAD = PROBE_COST - probe_limits.PROBE
MAX_RESERVE = FALLBACK_NODES - PROBE_COST - 1
SETTINGS = {"source": inventory.SETTINGS, "first_stage_cap": FIRST_STAGE_NODES, "total_cap": TOTAL,
            "model_complete_probe_cost": PROBE_COST, "model_opening_overhead": OVERHEAD,
            "fixed_root_reserve_inclusive": [0, MAX_RESERVE],
            "reserve_maximum_requires": "room_for_one_model_continuation_node_after_full_probes",
            "continuation_order": "root_first_then_rebuild_the_incumbent_model_branch",
            "observation_usage": "none"}


def _inputs(proof, target):
    source, gate, ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    inventory_proof, _ = read_file_reference(source, gate["inputs"]["verified_route_outcomes"]["verification"])
    origin, report, label_ref = _archive(inventory_proof, target, summary_key="training_reservation_disjointness_verified")
    earlier, _ = read_file_reference(origin, report["inputs"]["verified_backup_scores"]["verification"])
    routed, runtime, reservation, _ = inventory._inputs(earlier, target)
    route_labels = {row["seed"]: row for row in report["cases"]}
    observed = gate["summary"][previous.queue_features.STATS]["added"]
    root_seeds, model_seeds = map(set, (gate["exclusive_outcomes"][peak.CONTINUE], gate["exclusive_outcomes"][peak.MODEL]))
    if (gate["settings"] != previous.SETTINGS or report["settings"] != inventory.SETTINGS
            or gate["excluded_observation_deals"] != reservation or report["excluded_observation_deals"] != reservation
            or receipt["observation_deals_used"] is not False or receipt["first_pauses_reproduced"] != len(routed)
            or (len(root_seeds), len(model_seeds)) != (7, 6) or root_seeds & model_seeds
            or root_seeds != set(report["summary"]["original_queue_wins"])
            or model_seeds != set(report["summary"]["incumbent_wins"])
            or (root_seeds | model_seeds) & set(reservation) or not set(observed) <= root_seeds
            or [row["seed"] for _, row in routed] != list(route_labels)):
        raise ValueError("expected the same thirteen verified exclusive wins and unchanged observation reservation")
    cases = {row["seed"]: (row, route_labels[row["seed"]]) for _, row in routed if row["seed"] in root_seeds | model_seeds}
    if len(cases) != len(root_seeds | model_seeds):
        raise ValueError("exclusive route inventory omitted an archived model branch")
    return cases, runtime, origin, reservation, observed, {"verified_route_gates": ref, "verified_route_outcomes": label_ref}


def _initial(board, archived):
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if (queue is None or collection._head(first) != archived["first"] or stats.peak_cards != archived["peak_cards"]
            or stats.first_peak_expansion != archived["first_peak_expansion"]):
        raise ValueError(f"the route scan did not start at the verified first-stage pause for {archived['seed']}")
    return first, queue


def _compare_outcome(result, expected, source, target, *, opening=None):
    if collection._head(result) != {key: value for key, value in expected.items() if key != "trace"}:
        raise ValueError("the live capped route differs from its verified outcome")
    if result.solved:
        path, raw = read_file_reference(source, expected["trace"])
        prefix = () if opening is None else (opening,)
        if json.loads(raw)["moves"] != [move_to_dict(move) for move in (*prefix, *result.moves)]:
            raise ValueError("the capped route changed its verified winning path")
        return _reference(path, raw, target)
    return None


def _scan(archived, outcomes, runtime, source, output, *, audit):
    seed = archived["seed"]
    target = output / "comparison.json"
    model = archived["won"]
    if model:
        choices = collection.correction.promotion._choices(seed, runtime)
        paused = backup._prepare(choices, runtime, archived)
        choice = choices[paused.chosen]
        board, depth, opening, start, upper = choice.board, PROBE_DEPTH, choice.move, probe_limits.PROBE, probe_limits.CAP
        first, queue = paused.result, paused.finalist_continuations[paused.chosen]
        expected = next(row["outcome"] for row in outcomes["candidates"] if row["index"] == archived["incumbent"])
    else:
        board, depth, opening, start, upper = FreeCellGame(seed=seed), INITIAL_DEPTH, None, FIRST_STAGE_NODES, TOTAL
        first, queue = _initial(board, archived)
        expected = outcomes["original_queue"]
    minimum, below, result = _scan_to_win(first, queue, start, upper)
    if below.solved or result.generated_nodes + 1 != minimum:
        raise ValueError(f"the live route did not stop at its exact threshold on {seed}")
    if audit and (solve(board, minimum - 1, depth, collapse_symmetries=True) != below
                  or solve(board, minimum, depth, collapse_symmetries=True) != result
                  or solve(board, upper, depth, collapse_symmetries=True) != result):
        raise ValueError(f"independent budgets did not confirm the winning threshold on {seed}")
    original = _compare_outcome(result, expected, source, target, opening=opening)
    row = {"seed": seed, "exclusive_winner": peak.MODEL if model else peak.CONTINUE,
           "standalone_cap": upper, "scan_start": start, "minimum_winning_cap": minimum,
           "below_minimum": collection._head(below), "verified_source_trace": original}
    if model:
        if archived["minimum_caps"][str(archived["incumbent"])]["minimum_nodes"] != minimum:
            raise ValueError(f"the actual promoted queue no longer matches the archived minimum on {seed}")
        return {**row, "selected_opening": archived["incumbent"], "winning_trace": original,
                "model_budget_required": OVERHEAD + minimum, "most_root_nodes_preserving_model_win": probe_limits.CAP - minimum}
    winner = collection._arm(seed, result, output, "original_queue_minimum.json", minimum, INITIAL_DEPTH)
    return {**row, "root_nodes_required": minimum - FIRST_STAGE_NODES, "winning_trace": winner["trace"],
            "reachable_with_full_model_fallback": minimum - FIRST_STAGE_NODES <= MAX_RESERVE}


def _wins(row, reserve):
    if row["exclusive_winner"] == peak.CONTINUE:
        return reserve >= row["root_nodes_required"]
    return reserve <= row["most_root_nodes_preserving_model_win"]


def _measure_schedule(archived, row, runtime, reserve, *, audit):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    first, queue = _initial(board, archived)
    root = queue.resume(FIRST_STAGE_NODES + reserve, on_pause=None) if reserve else first
    root_win = row["exclusive_winner"] == peak.CONTINUE and _wins(row, reserve)
    if root.solved != root_win:
        raise ValueError(f"the live original queue differs from its winning boundary on {seed}/{reserve}")
    replay = {"root_reserve": reserve, "original_queue": collection._head(root), "model_branch": None,
              "allocated": FIRST_STAGE_NODES + reserve, "expanded": root.expanded_nodes, "won": root.solved}
    if not root.solved:
        choices = collection.correction.promotion._choices(seed, runtime)
        budget = FALLBACK_NODES - reserve
        model = _model_trial(runtime, choices, budget)
        chosen = choices[model.chosen]
        if (model.phase != "continuation" or model.limit != probe_limits.CAP - reserve or model.spent != budget
                or chosen.index != archived["incumbent"] or [choices[probe.position].index for probe in model.second]
                != [item["index"] for item in archived["finalists"]]):
            raise ValueError(f"the live reduced-budget fallback did not retain its original selection on {seed}/{reserve}")
        if audit and solve(chosen.board, model.limit, PROBE_DEPTH, collapse_symmetries=True) != model.result:
            raise ValueError(f"independent model terminal budget changed on {seed}/{reserve}")
        model_win = row["exclusive_winner"] == peak.MODEL and _wins(row, reserve)
        if model.result.solved != model_win or model.expanded > model.spent:
            raise ValueError(f"the live model branch differs from its winning boundary on {seed}/{reserve}")
        replay.update(model_branch={"allocated": budget, "expanded": model.expanded, "terminal_cap": model.limit,
                                    "result": collection._head(model.result)}, allocated=TOTAL,
                      expanded=root.expanded_nodes + model.expanded, won=model.result.solved)
    if (audit and solve(board, FIRST_STAGE_NODES + reserve, INITIAL_DEPTH, collapse_symmetries=True) != root
            or replay["expanded"] > replay["allocated"] or replay["allocated"] > TOTAL or replay["won"] != _wins(row, reserve)):
        raise ValueError(f"the real root-first schedule differs from the fixed-budget bound on {seed}/{reserve}")
    return replay


def _reserves(row):
    if row["exclusive_winner"] == peak.CONTINUE:
        boundary = row["root_nodes_required"]
        around = (boundary - 1, boundary)
    else:
        boundary = row["most_root_nodes_preserving_model_win"]
        around = (boundary, boundary + 1)
    return sorted({r for r in (0, MAX_RESERVE, *around) if 0 <= r <= MAX_RESERVE})


def _summary(rows, from_stats):
    models = [row for row in rows if row["exclusive_winner"] == peak.MODEL]
    roots = [row for row in rows if row["exclusive_winner"] == peak.CONTINUE]
    ceiling = min(row["most_root_nodes_preserving_model_win"] for row in models)
    floor = min(row["root_nodes_required"] for row in roots)
    protected = []
    sweep = []
    for reserve in range(MAX_RESERVE + 1):
        added = [row["seed"] for row in roots if _wins(row, reserve)]
        lost = [row["seed"] for row in models if not _wins(row, reserve)]
        if added and not lost:
            protected.append(reserve)
        sweep.append({"root_reserve": reserve, "added": added, "lost": lost, "wins": len(models) + len(added) - len(lost)})
    best = min(sweep, key=lambda trial: (-trial["wins"], len(trial["lost"]), trial["root_reserve"]))
    return {"tested_fixed_reserves": len(sweep), "reserve_protecting_every_model_win_at_most": ceiling,
            "reserve_winning_any_original_queue_at_least": floor, "protected_reserves_with_gain": protected,
            "minimum_total_budget_protecting_all_models_and_adding_one": TOTAL - ceiling + floor,
            "root_wins_reachable_with_model_fallback": [row["seed"] for row in roots if row["reachable_with_full_model_fallback"]],
            "minimum_root_reserve_for_each_stats_gate_gain": {str(row["seed"]): row["root_nodes_required"] for row in roots if row["seed"] in from_stats},
            "best_unconstrained_fixed_reserve": best}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    cases, runtime, source, reserved, stats_gains, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for seed, (archived, outcomes) in cases.items():
        row = _scan(archived, outcomes, runtime, source, output, audit=audit)
        row["live_schedules"] = [_measure_schedule(archived, row, runtime, r, audit=audit) for r in _reserves(row)]
        rows.append(row)
        print(f"verified winning limit and live root-first allocations for {seed}", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved,
            "cases": rows, "summary": _summary(rows, stats_gains)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical split limits")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_route_gates"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        rebuilt = _run(proof, output, audit=True)
        write_json(output / comparison.name, rebuilt)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (comparison.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the independently reproduced winning trace inventory changed")
        for name in {Path(comparison.name), *traces}:
            main, copy = comparison.parent / name, duplicate if name == comparison.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent fixed-budget split measurement changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "exclusive_minima_reproduced": len(rebuilt["cases"]), "new_root_traces_reproduced": len(traces),
            "live_root_first_schedules_reproduced": sum(len(row["live_schedules"]) for row in rebuilt["cases"]),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"model-to-original split limit measurement failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
