"""Review the pending-home routing signal on the observed 8101–8300 deals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import calibrate_paused_route_windows as calibration
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_paused_route_window_holdout as holdout
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import (
    FIRST_STAGE_NODES, INITIAL_DEPTH, TOP_PENDING, can_move_home, foundation_cards, pending_head,
    pending_near_peak_home, solve_tail_progress_initial, tail_peak_improved,
)
from solver import FoundationStats, solve_with_continuation


CONTROL, SHORT, QUEUE = METHODS = (holdout.CONTROL, holdout.CANDIDATE, "tail_250_pending_home")
DEALS = routes.DEALS + holdout.DEALS
RESERVED = holdout.RESERVED
COHORTS = (calibration.SELECTION_DEALS, calibration.REVIEW_DEALS, holdout.DEALS)
SETTINGS = {**holdout.SETTINGS, "selection": "fixed_windows_and_pending_home", "pending_head_limit": TOP_PENDING,
            "pending_home_peak_distance": 1, "pending_home_method": QUEUE}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    calibration_proof, _ = read_file_reference(source, report["inputs"]["window_calibration"]["verification"])
    routing, _, count, data_splits, refs = holdout._inputs(calibration_proof, source)
    recent = report["cases"]
    if (report["inputs"] != refs or report["settings"] != holdout.SETTINGS or report["deals"] != holdout.DEALS
            or [row["seed"] for row in recent] != holdout.DEALS or report["reserved_validation_deals"] != RESERVED
            or report["historical_deals_isolated"] != count or report["splits"] != data_splits
            or report["summary"] != holdout._summary(recent) or proof["byte_identical_reproduction"] is not True
            or proof["reservation_disjointness_verified"] is not True or proof["cli_controls_recorded"] != len(recent)
            or proof["terminal_configurations_reproduced"] != len(recent) * len(holdout.WINDOWS)):
        raise ValueError("expected the verified independent window comparison and its unused reservation")
    selection_path, raw = read_file_reference(source, refs["window_calibration"]["report"])
    archive = json.loads(raw)
    route_proof, _ = read_file_reference(selection_path, archive["inputs"]["route_comparison"]["verification"])
    _, earlier_source, earlier, earlier_refs = calibration._inputs(route_proof, target)
    rows = [(earlier_source, row["seed"], row["routes"], row["observed_route"], calibration._apply(row, 250)) for row in earlier]
    for row in recent:
        control, short = (row["methods"][method] for method in (CONTROL, SHORT))
        rows.append((source, row["seed"], {control["route"]: control, short["route"]: short}, control["route"], short["route"]))
    if [seed for _, seed, _, _, _ in rows] != DEALS:
        raise ValueError("expected all four observed batches in seed order")
    return routing, rows, {"independent_window_holdout": evidence, **earlier_refs}


def _root(board, *, checking=False):
    stats, pauses = FoundationStats(), []
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                          foundation_stats=stats, on_pause=pauses.append,
                                          pause_frontier_limit=None if checking else TOP_PENDING)
    stage = splits._first_stage(first, stats.peak_cards, stats.first_peak_expansion)
    if queue is None:
        if pauses:
            raise ValueError("a completed initial search reported a paused queue")
        return first, queue, stats, stage, None, False
    pause, = pauses
    if pause.expanded_nodes != first.expanded_nodes:
        raise ValueError("the pending snapshot changed the first-stage expansion count")
    pending = [{"foundation_cards": foundation_cards(node.state_key), "can_move_home": can_move_home(node.state_key)}
               for node in pending_head(pause)]
    signal = pending_near_peak_home(pause, stats.peak_cards)
    if checking:
        expected = stats.peak_cards is not None and any(
            row["can_move_home"] and row["foundation_cards"] + 1 >= stats.peak_cards for row in pending)
        if signal != expected:
            raise ValueError("the independently checked pending conditions disagree with the existing signal")
    return first, queue, stats, stage, pending, signal


def _route_for(first, queue, stats, window):
    if queue is None:
        return "first_stage"
    keep = tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=window)
    return routes.CONTINUE if keep else routes.MODEL


def _case(item, routing, output, *, recorded=None, reproduction=None):
    source, seed, archived, baseline, short = item
    target = output / "comparison.json"
    board = FreeCellGame(seed=seed)
    first, queue, stats, stage, pending, signal = _root(board, checking=recorded is not None)
    if (baseline, short) != (_route_for(first, queue, stats, holdout.WINDOWS[CONTROL]),
                             _route_for(first, queue, stats, holdout.WINDOWS[SHORT])):
        raise ValueError("the independently computed fixed windows differ from the actual archived routes")
    candidate = routes.CONTINUE if signal else short
    decisions = {CONTROL: baseline, SHORT: short, QUEUE: candidate}
    trials, measured = {}, []
    for route in dict.fromkeys(decisions.values()):
        if route in archived:
            trial = dict(archived[route])
            if trial["first_stage"] != stage or trial["first_stage_expanded_nodes"] != first.expanded_nodes:
                raise ValueError("the archived route uses a different first stage")
            if route == "first_stage":
                if trial["outcome"] != splits._outcome(first, FIRST_STAGE_NODES, first.expanded_nodes, None):
                    raise ValueError("the archived first-stage outcome does not match the new search")
                trial.pop("winning_path", None)
            elif trial["outcome"]["solved"]:
                trial["winning_path"] = _reference(*read_file_reference(source, trial["winning_path"]), target)
            trials[route] = trial
            continue
        if route != routes.CONTINUE or not signal or queue is None:
            raise ValueError("the selected route is absent from the verified source")
        result = queue.resume(splits.TOTAL_NODES)
        trial = {"route": route, "first_stage_expanded_nodes": first.expanded_nodes, "first_stage": stage,
                 "outcome": splits._outcome(result, splits.TOTAL_NODES, result.expanded_nodes, None)}
        if result.solved and recorded is None:
            splits._record_path(output, seed, route, trial, result, None, [])
        elif result.solved:
            reference = recorded["route_trials"][route]["winning_path"]
            path, payload = read_file_reference(target, reference)
            relative = Path("traces") / f"seed_{seed:06d}" / f"{route}.json"
            copy = reproduction.parent / relative
            if (path.resolve() != (output / relative).resolve() or same_file_path(path, copy) or copy.read_bytes() != payload
                    or json.loads(payload)["moves"] != splits._path_moves(result, None)):
                raise ValueError("the newly measured continuation trace differs from the independent run")
            _replay_winner(path, seed, splits.TOTAL_NODES, 0, trial["outcome"])
            trial["winning_path"] = reference
        trials[route] = trial
        measured.append(route)
    if recorded is not None and candidate != short:
        live = solve_tail_progress_initial(board, tail_expansions=holdout.WINDOWS[SHORT], use_pending_home=True,
                                           opening_search=routing.search_opening)
        if (live.route != candidate or live.first != first or live.peak_foundation_cards != stats.peak_cards
                or live.first_peak_expansion != stats.first_peak_expansion
                or splits._outcome(live.result, splits.TOTAL_NODES, live.result.expanded_nodes, None) != trials[candidate]["outcome"]):
            raise ValueError("the pending-home production route did not reproduce the changed outcome")
        if live.result.solved:
            _, raw = read_file_reference(target, trials[candidate]["winning_path"])
            if json.loads(raw)["moves"] != splits._path_moves(live.result, None):
                raise ValueError("the changed route did not reproduce its winning path")
    return {"seed": seed, "pending_head": pending, "pending_near_peak_home": signal, "decisions": decisions,
            "route_trials": trials, "measured_routes": measured}


def _summary(rows):
    methods = {}
    wins = {}
    for method in METHODS:
        decisions = [(row["seed"], row["decisions"][method], row["route_trials"][row["decisions"][method]]["outcome"]) for row in rows]
        wins[method] = {seed for seed, _, outcome in decisions if outcome["solved"]}
        methods[method] = {"winning_seeds": sorted(wins[method]), "routes": dict(Counter(route for _, route, _ in decisions)),
                           "total_expanded_nodes": sum(outcome["total_expanded_nodes"] for _, _, outcome in decisions)}
    pairs = {}
    for method, reference in ((SHORT, CONTROL), (QUEUE, CONTROL), (QUEUE, SHORT)):
        changes = [row["seed"] for row in rows if row["decisions"][method] != row["decisions"][reference]]
        pairs[f"{method}_vs_{reference}"] = {**_paired(wins[method], wins[reference]), "changed_route_seeds": changes,
                                            "expanded_nodes_delta": methods[method]["total_expanded_nodes"] - methods[reference]["total_expanded_nodes"]}
    return {"methods": methods, "pairs": pairs,
            "pending_signal_seeds": [row["seed"] for row in rows if row["pending_near_peak_home"]],
            "newly_measured_seeds": [row["seed"] for row in rows if row["measured_routes"]]}


def _summaries(rows):
    by_seed = {row["seed"]: row for row in rows}
    return {"pooled": _summary(rows), "cohorts": [{"deals": deals, **_summary([by_seed[seed] for seed in deals])} for deals in COHORTS]}


def run(verification, output):
    output = output.resolve()
    routing, archived, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in archived:
        try:
            rows.append(_case(item, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {item[1]}: {exc}") from exc
        if len(rows) % 50 == 0:
            print(f"inspected {len(rows)}/{len(DEALS)} observed deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summaries(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical pending-queue reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["independent_window_holdout"]["verification"])
    routing, archived, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or [row["seed"] for row in report["cases"]] != DEALS):
        raise ValueError("the pending-queue inputs, cases or reserved seeds changed")
    rebuilt, traces = [], set()
    for item, row in zip(archived, report["cases"], strict=True):
        try:
            expected = _case(item, routing, comparison.parent, recorded=row, reproduction=reproduction)
            if row != expected:
                raise ValueError("the independent full-frontier scan or selected route differs")
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {item[1]}: {exc}") from exc
        rebuilt.append(expected)
        for route in row["measured_routes"]:
            trial = row["route_trials"][route]
            if trial["outcome"]["solved"]:
                traces.add(Path(trial["winning_path"]["path"]))
    if (report["summary"] != _summaries(rebuilt) or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                                        for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independently recounted summary or new trace inventory differs")
    switches = report["summary"]["pooled"]["pairs"][f"{QUEUE}_vs_{SHORT}"]["changed_route_seeds"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "first_stages_reproduced": len(rebuilt), "pending_snapshots_reproduced": sum(row["pending_head"] is not None for row in rebuilt),
            "changed_signal_routes_reproduced": len(switches), "new_route_searches_reproduced": sum(len(row["measured_routes"]) for row in rebuilt),
            "new_winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8251–8300 window holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paused queue signal comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
