"""Compare the two fixed-budget routes after the first pause on 8101–8250."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_budget_split_holdout as holdout
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, tail_peak_improved


CONTINUE, MODEL = ROUTES = ("continuation", "model_branch")
DEALS = splits.DEALS + holdout.DEALS
RESERVED = holdout.RESERVED
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": FIRST_STAGE_NODES, "fallback_nodes": FALLBACK_NODES,
            "routes": list(ROUTES), "selection": "archived_tail_window"}


def _inputs(verification, target):
    recent_path, recent, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    observed_proof, _ = read_file_reference(recent_path, recent["inputs"]["observed_budget_splits"]["verification"])
    routing, _, count, data_splits, refs = holdout._inputs(observed_proof, recent_path)
    if (recent["inputs"] != refs or recent["settings"] != holdout.SETTINGS or recent["deals"] != holdout.DEALS
            or [row["seed"] for row in recent["cases"]] != holdout.DEALS or recent["reserved_validation_deals"] != RESERVED
            or recent["historical_deals_isolated"] != count or recent["splits"] != data_splits
            or recent["summary"] != splits._summary(recent["cases"], splits=holdout.SPLITS)
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["cli_controls_recorded"] != len(holdout.DEALS)
            or receipt["terminal_configurations_reproduced"] != len(holdout.DEALS) * len(holdout.SPLITS)):
        raise ValueError("expected the verified reserved budget comparison with its actual CLI controls")
    observed_path, payload = read_file_reference(recent_path, refs["observed_budget_splits"]["report"])
    observed = json.loads(payload)
    cases = [(path, row["seed"], row["methods"][splits.CONTROL])
             for path, archive in ((observed_path, observed), (recent_path, recent)) for row in archive["cases"]]
    if [seed for _, seed, _ in cases] != DEALS:
        raise ValueError("expected the observed and reserved cohorts in seed order")
    paused, first_wins = [], []
    for path, seed, control in cases:
        if control["first_stage"]["first_stage_reason"] == "max_nodes_exceeded":
            if control["route"] != _window_route(control):
                raise ValueError("the archived pause disagrees with the current window decision")
            paused.append((path, seed, control))
        elif control["route"] != "first_stage":
            raise ValueError("a deal without a root pause entered a fallback route")
        elif control["outcome"]["solved"]:
            first_wins.append(seed)
    return routing, paused, first_wins, {"recent_budget_holdout": evidence, **_references(recent_path, refs, target)}


def _window_route(control):
    stage = control["first_stage"]
    peak, first_peak = (None if stage[key] == "None" else int(stage[key])
                        for key in ("peak_foundation_cards", "first_peak_expansion"))
    recent_peak = tail_peak_improved(peak, first_peak, control["first_stage_expanded_nodes"],
                                     tail_expansions=SETTINGS["tail_expansions"])
    return CONTINUE if recent_peak else MODEL


def _always_continue(_peak, _first_peak, _expanded):
    return True


def _always_probe(_peak, _first_peak, _expanded):
    return False


DECISIONS = {CONTINUE: _always_continue, MODEL: _always_probe}


def _check_trials(trials, control):
    for route, trial in trials.items():
        if (trial["route"] != route or trial["first_stage"] != control["first_stage"]
                or trial["first_stage_expanded_nodes"] != control["first_stage_expanded_nodes"]):
            raise ValueError("a forced route changed the shared root pause")
    selected = trials[control["route"]]
    if ({key: value for key, value in selected.items() if key != "winning_path"}
            != {key: value for key, value in control.items() if key != "winning_path"}):
        raise ValueError("the window-selected route differs from the archived actual outcome")


def _case(source, seed, control, routing, output):
    target = output / "comparison.json"
    paths, trials = [], {}
    expected_path = None
    if control["outcome"]["solved"]:
        path, payload = read_file_reference(source, control["winning_path"])
        expected_path = _reference(path, payload, target)
        paths.append((json.loads(payload)["moves"], expected_path))
    board = FreeCellGame(seed=seed)
    for route, decision in DECISIONS.items():
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, should_continue=decision)
        if result.solved:
            splits._record_path(output, seed, route, trial, result, opening, paths)
        trials[route] = trial
    _check_trials(trials, control)
    if trials[control["route"]].get("winning_path") != expected_path:
        raise ValueError("the window-selected route changed the archived path")
    return {"seed": seed, "selected_route": control["route"], "routes": trials}


def _summary(rows, first_wins):
    wins, expanded = {}, {}
    root_nodes = sum(row["routes"][CONTINUE]["first_stage_expanded_nodes"] for row in rows)
    for route in ROUTES:
        wins[route] = {row["seed"] for row in rows if row["routes"][route]["outcome"]["solved"]}
        expanded[route] = sum(row["routes"][route]["outcome"]["total_expanded_nodes"] for row in rows)
    selected_wins = [row["seed"] for row in rows if row["routes"][row["selected_route"]]["outcome"]["solved"]]
    selected_expanded = sum(row["routes"][row["selected_route"]]["outcome"]["total_expanded_nodes"] for row in rows)
    available = wins[CONTINUE] | wins[MODEL]
    paired = _paired(wins[MODEL], wins[CONTINUE])
    return {"paused_deals": len(rows), "first_stage_wins": len(first_wins),
            "routes": {route: {"winning_seeds": sorted(wins[route]), "total_expanded_nodes": expanded[route],
                               "post_pause_expanded_nodes": expanded[route] - root_nodes} for route in ROUTES},
            "continuation_only": paired["control_only"], "model_branch_only": paired["candidate_only"], "both_solved": paired["both"],
            "neither_solved": [row["seed"] for row in rows if row["seed"] not in available],
            "selected_route_counts": {route: sum(row["selected_route"] == route for row in rows) for route in ROUTES},
            "selected_winning_seeds": selected_wins, "selected_total_expanded_nodes": selected_expanded,
            "missed_winning_seeds": sorted(available - set(selected_wins)),
            "current_total_wins": len(first_wins) + len(selected_wins), "either_route_total_wins": len(first_wins) + len(available)}


def run(verification, output):
    output = output.resolve()
    routing, paused, first_wins, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, seed, control in paused:
        try:
            rows.append(_case(source, seed, control, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        if len(rows) % 10 == 0 or len(rows) == len(paused):
            print(f"compared both routes on {len(rows)}/{len(paused)} paused deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED,
            "first_stage_winning_seeds": first_wins, "cases": rows, "summary": _summary(rows, first_wins)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical route comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["recent_budget_holdout"]["verification"])
    routing, paused, first_wins, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["first_stage_winning_seeds"] != first_wins
            or report["summary"] != _summary(rows, first_wins)):
        raise ValueError("the route summary, inputs or reserved deals differ")
    new_paths, winning_paths = set(), set()
    for (source, seed, control), row in zip(paused, rows, strict=True):
        if row["seed"] != seed or row["selected_route"] != control["route"] or set(row["routes"]) != set(ROUTES):
            raise ValueError("the archived seed or selected route differs")
        _check_trials(row["routes"], control)
        board = FreeCellGame(seed=seed)
        archived = (read_file_reference(source, control["winning_path"])[0].resolve() if control["outcome"]["solved"] else None)
        for route, decision in DECISIONS.items():
            trial = row["routes"][route]
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=decision)
            if not result.solved:
                if "winning_path" in trial:
                    raise ValueError("an unsuccessful route published a winning path")
                continue
            path, payload = read_file_reference(comparison, trial["winning_path"])
            path = path.resolve()
            if json.loads(payload)["moves"] != splits._path_moves(result, opening) or (route == control["route"] and path != archived):
                raise ValueError("a winning path differs from the independent route search")
            winning_paths.add(path)
            if path == archived:
                continue
            relative = path.relative_to(comparison.parent.resolve())
            if relative not in new_paths:
                copy = reproduction.parent / relative
                if (relative != Path("traces") / f"seed_{seed:06d}" / f"{route}.json"
                        or same_file_path(path, copy) or copy.read_bytes() != payload):
                    raise ValueError("the new trace origin or independent bytes differ")
                outcome = trial["outcome"]
                _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
                new_paths.add(relative)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != new_paths
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the exact-replay trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "source_deals_checked": len(DEALS), "actual_window_routes_matched": len(paused),
            "route_trials_reproduced": len(paused) * len(ROUTES), "distinct_winning_paths_checked": len(winning_paths),
            "new_winning_traces_exact_replayed": len(new_paths), "byte_identical_files": len(new_paths) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8201–8250 budget split holdout")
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
        print(f"paused route comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
