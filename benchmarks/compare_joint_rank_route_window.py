"""Backtest two foundation-progress windows using both actual routes on 8451–8700."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_joint_rank_paused_routes as paused
from benchmarks import compare_opening_finalist_60_cli_holdout as released
from benchmarks import compare_opening_finalist_joint_holdout as earlier
from benchmarks import compare_opening_finalist_joint_ranks as joint
from benchmarks import compare_opening_finalist_joint_root_budgets as roots
from benchmarks import compare_opening_finalist_three_60 as three
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_holdout as first
from benchmarks import compare_routed_later_finalist_replication as pooled
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, tail_peak_improved


DEALS, RESERVED = released.POOLED_DEALS + paused.DEALS, paused.RESERVED
CONTROL, CANDIDATE = paused.SETTINGS["tail_expansions"], 2850
WINDOWS = (CONTROL, CANDIDATE)
SETTINGS = {**paused.SETTINGS, "windows": list(WINDOWS), "selection": "fixed_window_pairing_on_reproduced_routes",
            "followup_gate": "keep_all_control_wins_and_add_a_win"}


def _older_cases(prior, prior_report, target):
    actual_path, actual, actual_ref = _linked_archive(prior, prior_report["inputs"]["released_baseline_holdout"], target,
                                                      summary_key="pooled_summary_independently_recounted")
    second_path, second, _ = _linked_archive(actual_path, actual["inputs"]["two_holdouts"], target,
                                            summary_key="pooled_summary_independently_recounted")
    first_path, initial, _ = _linked_archive(second_path, second["inputs"]["first_holdout"], target,
                                            summary_key=paused.SUMMARY_KEY)
    joint_path, fixed, fixed_ref = _linked_archive(prior, prior_report["inputs"]["observed_joint_comparison"], target,
                                                   summary_key=paused.SUMMARY_KEY)
    _, three_report, _ = _linked_archive(joint_path, fixed["inputs"]["three_finalist_comparison"], target,
                                        summary_key=paused.SUMMARY_KEY)
    by_seed = {row["seed"]: row for row in fixed["cases"]}
    observations = {row["seed"]: row["observations"] for row in three_report["cases"]}
    archive_rows = initial["cases"] + second["cases"] + actual["cases"]
    archived_models = [row["seed"] for row in archive_rows if row["methods"][earlier.CONTROL]["route"] == routes.MODEL]
    if (actual["settings"] != released.SETTINGS or actual["pooled_summary"] != pooled._summary(archive_rows)
            or actual["reserved_validation_deals"] != earlier.DEALS or fixed["settings"] != joint.SETTINGS
            or fixed["source_deals"] != released.POOLED_DEALS or fixed["reserved_validation_deals"] != earlier.DEALS
            or fixed["summary"] != joint._summary(fixed["cases"]) or list(by_seed) != archived_models or set(observations) != set(by_seed)):
        raise ValueError("the observed 150-deal results or joint-model inventory changed")
    cases = []
    for path, report in ((first_path, initial), (second_path, second), (actual_path, actual)):
        for row in report["cases"]:
            seed = row["seed"]
            control = row["methods"][earlier.CONTROL]
            if seed in by_seed:
                fixed_row = by_seed[seed]
                trial = dict(fixed_row["methods"][joint.JOINT])
                if (fixed_row["methods"][joint.three.CONTROL] != {key: val for key, val in control.items() if key != "winning_path"}
                        or any(trial[key] != control[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))):
                    raise ValueError("the verified joint model branch moved away from its original pause")
                if trial["outcome"]["solved"]:
                    trial["winning_path"] = fixed_row["winning_path"]
                cases.append((joint_path, seed, trial, {"updated_20": row["updated_20"], "observations": observations[seed]}))
            else:
                cases.append((path, seed, control, {}))
    if [case[1] for case in cases] != released.POOLED_DEALS:
        raise ValueError("expected all 150 earlier deals")
    return cases, {"earlier_terminal_holdout": actual_ref, "earlier_joint_ranks": fixed_ref}


def _inputs(verification, target):
    source, recent, evidence = _archive(verification, target, summary_key=paused.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    latest_scan, _ = read_file_reference(source, recent["inputs"]["latest_route_scan"]["verification"])
    routing, model, readout, recent_cases, _, _, refs = paused._inputs(latest_scan, source)
    first_wins = [seed for _, seed, trial, _ in recent_cases if trial["route"] == "first_stage" and trial["outcome"]["solved"]]
    paused_seeds = [seed for _, seed, trial, _ in recent_cases if trial["first_stage"]["first_stage_reason"] == "max_nodes_exceeded"]
    rows = recent["cases"]
    if (recent != paused._report(refs, rows, first_wins) or [row["seed"] for row in rows] != paused_seeds
            or receipt["reservation_disjointness_verified"] is not True or receipt["first_stages_reproduced"] != len(recent_cases)
            or receipt["actual_window_routes_matched"] != len(rows) or receipt["route_trials_reproduced"] != len(rows) * len(routes.ROUTES)):
        raise ValueError("expected the verified route comparison on all 23 recent pauses")
    prior, report, _ = _linked_archive(source, recent["inputs"]["earlier_holdout"], target, summary_key=paused.SUMMARY_KEY)
    older_cases, earlier_evidence = _older_cases(prior, report, target)
    if [case[1] for case in older_cases + recent_cases] != DEALS or set(DEALS).intersection(RESERVED):
        raise ValueError("the observed and reserved deals overlap or are incomplete")
    return source, routing, model, readout, older_cases, recent_cases, rows, {"recent_routes": evidence, **earlier_evidence}


def _route(row, window):
    age = row["expanded_since_first_peak"]
    return routes.CONTINUE if row["foundation_peak"] and age is not None and age < window else routes.MODEL


def _window_result(rows, first_wins, unpaused_expanded, window):
    selected = []
    for row in rows:
        route = _route(row, window)
        selected.append((row["seed"], route, row["routes"][route]))
    winning = sorted(first_wins + [seed for seed, _, trial in selected if trial["outcome"]["solved"]])
    return {"winning_seeds": winning, "total_expanded_nodes": unpaused_expanded + sum(trial["outcome"]["total_expanded_nodes"] for _, _, trial in selected),
            "route_counts": {route: sum(actual == route for _, actual, _ in selected) for route in routes.ROUTES}}


def _summary(rows, first_wins, unpaused_expanded):
    if any(_route(row, CONTROL) != row["selected_route"] for row in rows):
        raise ValueError("the current window differs from its original routing decision")
    methods = {str(window): _window_result(rows, first_wins, unpaused_expanded, window) for window in WINDOWS}
    control, candidate = (methods[str(window)] for window in WINDOWS)
    before, after = set(control["winning_seeds"]), set(candidate["winning_seeds"])
    added, lost = sorted(after - before), sorted(before - after)
    changed = [row["seed"] for row in rows if _route(row, CONTROL) != _route(row, CANDIDATE)]
    return {"observed_deals": len(DEALS), "paused_deals": len(rows), "first_stage_wins": len(first_wins), "windows": methods,
            "added_wins": added, "lost_wins": lost, "changed_route_seeds": changed,
            "expanded_nodes_delta": candidate["total_expanded_nodes"] - control["total_expanded_nodes"],
            "qualifies_for_followup": bool(added) and not lost}


def _rebase(source, target, row):
    trials = {}
    for method, trial in row["routes"].items():
        if "winning_path" in trial:
            path, raw = read_file_reference(source, trial["winning_path"])
            trial = {**trial, "winning_path": _reference(path, raw, target)}
        trials[method] = trial
    return {**row, "routes": trials}


def _build(verification, target, *, recorded=None, duplicate=None):
    recent, routing, model, readout, older_cases, recent_cases, recent_rows, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    else:
        for case in older_cases:
            paused._audit_first_stage(case)
    old_pauses = [case for case in older_cases if case[2]["first_stage"]["first_stage_reason"] == "max_nodes_exceeded"]
    unpaused = [case for case in older_cases + recent_cases if case[2]["first_stage"]["first_stage_reason"] != "max_nodes_exceeded"]
    if any(trial["route"] != "first_stage" for _, _, trial, _ in unpaused):
        raise ValueError("a deal without a first-stage pause entered a fallback route")
    first_wins = [seed for _, seed, trial, _ in unpaused if trial["outcome"]["solved"]]
    unpaused_expanded = sum(trial["outcome"]["total_expanded_nodes"] for _, _, trial, _ in unpaused)
    original = [None] * len(old_pauses) if recorded is None else recorded["earlier_cases"]
    rows, new_paths = [], set()
    for case, row in zip(old_pauses, original, strict=True):
        rows.append(paused._case(target, routing, model, readout, case, recent, {},
                                 recorded=row, duplicate=duplicate, new_paths=new_paths))
        if recorded is None and (len(rows) % 10 == 0 or len(rows) == len(old_pauses)):
            print(f"ran both routes on {len(rows)}/{len(old_pauses)} earlier first-stage pauses", file=sys.stderr, flush=True)
    pooled_rows = rows + [_rebase(recent, target, row) for row in recent_rows]
    summary = _summary(pooled_rows, first_wins, unpaused_expanded)
    report = {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED,
              "first_stage_winning_seeds": first_wins, "first_stage_only_expanded_nodes": unpaused_expanded,
              "earlier_cases": rows, "recent_cases": pooled_rows[len(rows):], "summary": summary}
    return report, new_paths, (routing, model, readout)


def _audit_changed_row(comparison, row, routing, model, readout, *, window=CANDIDATE):
    route = _route(row, window)
    trial = row["routes"][route]
    options = roots._audit_options(row["model_diagnostics"], trial, model, readout) if route == routes.MODEL else {}
    result, opening = splits._audit_trial(FreeCellGame(seed=row["seed"]), trial, routing, FIRST_STAGE_NODES,
                                          should_continue=partial(tail_peak_improved, tail_expansions=window), **options)
    if result.solved:
        _, raw = read_file_reference(comparison, trial["winning_path"])
        if json.loads(raw)["moves"] != splits._path_moves(result, opening):
            raise ValueError("the wider live window changed its measured winning path")


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical window backtests")
    report = json.loads(raw)
    previous, _ = read_file_reference(comparison, report["inputs"]["recent_routes"]["verification"])
    rebuilt, traces, context = _build(previous, comparison, recorded=report, duplicate=duplicate)
    if rebuilt != report or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                  for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the window outcomes or independent trace inventory differs")
    changed = set(report["summary"]["changed_route_seeds"])
    for row in report["earlier_cases"] + report["recent_cases"]:
        if row["seed"] in changed:
            _audit_changed_row(comparison, row, *context)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "older_first_stages_reproduced": len(released.POOLED_DEALS),
            "older_route_trials_reproduced": len(report["earlier_cases"]) * len(routes.ROUTES),
            "recent_route_trials_from_verified_source": len(report["recent_cases"]) * len(routes.ROUTES),
            "live_changed_window_trials_reproduced": len(changed), "new_winning_traces_exact_replayed": len(traces),
            "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8601–8700 paired routes")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"joint-rank route window comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
