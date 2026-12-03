"""Run both fixed-budget routes on every first-stage pause in the two observed cohorts."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_opening_finalist_joint_root_holdout_successors as scan
from benchmarks import compare_opening_finalist_joint_holdout as earlier
from benchmarks import compare_opening_finalist_joint_ranks as joint
from benchmarks import compare_opening_finalist_joint_root_budgets as roots
from benchmarks import compare_opening_finalist_joint_root_holdout as later
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from solver import FoundationStats, solve


DEALS, RESERVED = earlier.DEALS + later.DEALS, later.RESERVED
SETTINGS = {**joint.SETTINGS, "routes": list(routes.ROUTES), "tail_expansions": earlier.FUSION_TAIL_EXPANSIONS,
            "original_queue_limit": splits.TOTAL_NODES, "selection": "archived_tail_window",
            "scope": "all_first_stage_pauses", "peak_age_unit": "expanded_nodes"}
SUMMARY_KEY = "summary_independently_recounted"


def _inputs(verification, target):
    scan_path, scan_report, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    new_proof, _ = read_file_reference(scan_path, scan_report["inputs"]["adjusted_holdout"]["verification"])
    new_path, routing, model, readout, scanned, refs = scan._inputs(new_proof, scan_path)
    if (scan_report != scan._report(refs, scan_report["cases"])
            or [row["seed"] for row in scan_report["cases"]] != [row["seed"] for row in scanned]
            or receipt["fixed_budget_outcomes_reproduced"] != scan_report["summary"]["legal_coordinates"] * len(scan.BUDGETS)
            or receipt["original_queue_trials_reproduced"] != len(scanned) * len(scan.FIRST_LIMITS)
            or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the verified route and opening scan of the second cohort")

    new_report = json.loads(new_path.read_bytes())
    split_path, split_report, _ = _linked_archive(new_path, new_report["inputs"]["observed_budget_comparison"], target, summary_key=SUMMARY_KEY)
    old_scan, old_scan_report, _ = _linked_archive(split_path, split_report["inputs"]["opening_budget_diagnosis"], target, summary_key=SUMMARY_KEY)
    old_path, old_report, old_ref = _linked_archive(old_scan, old_scan_report["inputs"]["joint_holdout"], target, summary_key=SUMMARY_KEY)
    if (old_report["deals"] != earlier.DEALS or old_report["reserved_validation_deals"] != later.DEALS
            or new_report["deals"] != later.DEALS or new_report["reserved_validation_deals"] != RESERVED
            or old_report["settings"] != earlier.SETTINGS or old_report["summary"] != earlier._summary(old_report["cases"])):
        raise ValueError("the two observed cohorts and next reservation do not match")
    batches = ((old_path, old_report["cases"], earlier.CANDIDATE), (new_path, new_report["cases"], later.JOINT))
    cases = []
    for path, rows, method in batches:
        for row in rows:
            diagnostics = row["diagnostics"][method] if "diagnostics" in row else row
            cases.append((path, row["seed"], row["methods"][method], diagnostics))
    if [seed for _, seed, _, _ in cases] != DEALS or set(DEALS).intersection(RESERVED):
        raise ValueError("expected all 100 observed deals without overlap or omissions")
    prior_roots = {row["seed"]: row["original_queues"][str(FIRST_STAGE_NODES)] for row in scan_report["cases"]}
    return routing, model, readout, cases, scan_path, prior_roots, {"latest_route_scan": evidence, "earlier_holdout": old_ref}


def _peak_age(trial):
    stage = trial["first_stage"]
    position = None if stage["first_peak_expansion"] == "None" else int(stage["first_peak_expansion"])
    return None if position is None else trial["first_stage_expanded_nodes"] - position


def _check_trace(source, target, duplicate, seed, route, trial, result, opening, archived, new_paths):
    if not result.solved:
        if "winning_path" in trial:
            raise ValueError("an unsuccessful route published a winning trace")
        return
    path, payload = read_file_reference(target, trial["winning_path"])
    if json.loads(payload)["moves"] != splits._path_moves(result, opening):
        raise ValueError("a winning path differs from the independently repeated route")
    if archived is not None:
        old, _ = read_file_reference(source, archived)
        if not same_file_path(path, old):
            raise ValueError("the selected route changed its verified trace reference")
        return
    relative = Path("traces") / f"seed_{seed:06d}" / f"{route}.json"
    copy = duplicate.parent / relative
    if path.resolve() != (target.parent / relative).resolve() or same_file_path(path, copy) or copy.read_bytes() != payload:
        raise ValueError("the new route trace path or independent bytes differ")
    outcome = trial["outcome"]
    _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
    new_paths.add(relative)


def _case(target, routing, model, readout, case, scan_path=None, prior_roots=None, *, recorded=None, duplicate=None, new_paths=None):
    source, seed, control, control_diagnostics = case
    board = FreeCellGame(seed=seed)
    trials, model_diagnostics = {}, None
    selected_route = routes._window_route(control)
    if control["route"] != selected_route:
        raise ValueError("the archived first-stage pause differs from its window decision")
    for route, decision in routes.DECISIONS.items():
        measured = {}
        archived_source = source
        archived = control.get("winning_path") if route == selected_route else None
        prior_root = prior_roots.get(seed) if prior_roots is not None and route == routes.CONTINUE else None
        if archived is None and prior_root is not None and prior_root["outcome"]["solved"]:
            archived_source, archived = scan_path, prior_root["winning_path"]
        if recorded is None:
            trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, should_continue=decision,
                                                  run_probes=joint._search(model, readout, measured))
            updated = _scores(trial, measured)
            if result.solved:
                if archived is None:
                    splits._record_path(target.parent, seed, route, trial, result, opening, [])
                else:
                    old, raw = read_file_reference(archived_source, archived)
                    if json.loads(raw)["moves"] != splits._path_moves(result, opening):
                        raise ValueError("the selected route changed its original winning moves")
                    trial["winning_path"] = _reference(old, raw, target)
        else:
            trial = recorded["routes"][route]
            options = {}
            if route == routes.MODEL:
                updated = recorded["model_diagnostics"]["updated_20"]
                options = roots._audit_options(recorded["model_diagnostics"], trial, model, readout)
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=decision, **options)
            _check_trace(archived_source, target, duplicate, seed, route, trial, result, opening, archived, new_paths)
        if route == routes.MODEL:
            observations = earlier._observations(board, trial, model, readout, independent=recorded is not None)
            roots._check_probes(roots.CONTROL, trial, observations, updated)
            model_diagnostics = {"updated_20": updated, "observations": observations}
            if selected_route == route and any(model_diagnostics[key] != control_diagnostics[key] for key in model_diagnostics):
                raise ValueError("the archived model-route scores or pauses changed")
        else:
            if prior_root is not None and prior_root["outcome"] != trial["outcome"]:
                raise ValueError("the original queue disagrees with the already verified route scan")
            if prior_root is not None and result.solved:
                _, raw = read_file_reference(scan_path, prior_root["winning_path"])
                if json.loads(raw)["moves"] != splits._path_moves(result, opening):
                    raise ValueError("the original queue changed the already verified winning moves")
        trials[route] = trial
    routes._check_trials(trials, control)
    peak = control["first_stage"]["peak_foundation_cards"]
    return {"seed": seed, "selected_route": selected_route, "foundation_peak": None if peak == "None" else int(peak),
            "expanded_since_first_peak": _peak_age(control), "routes": trials, "model_diagnostics": model_diagnostics}


def _audit_first_stage(case):
    source, seed, control, _ = case
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    result = solve(board, FIRST_STAGE_NODES, splits.INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if (splits._first_stage(result, stats.peak_cards, stats.first_peak_expansion) != control["first_stage"]
            or result.expanded_nodes != control["first_stage_expanded_nodes"]):
        raise ValueError("the independent first stage changed the archived pause inventory")
    if control["route"] == "first_stage":
        if control["outcome"] != splits._outcome(result, FIRST_STAGE_NODES, result.expanded_nodes, None):
            raise ValueError("a deal outside the pause inventory changed its result")
        if result.solved:
            _, raw = read_file_reference(source, control["winning_path"])
            if json.loads(raw)["moves"] != splits._path_moves(result, None):
                raise ValueError("a first-stage victory changed its verified move list")


def _report(refs, rows, first_wins):
    summary = routes._summary(rows, first_wins)
    summary["cohorts"] = {f"{batch[0]}_{batch[-1]}": routes._summary([row for row in rows if row["seed"] in batch],
                                                               [seed for seed in first_wins if seed in batch])
                          for batch in (earlier.DEALS, later.DEALS)}
    return {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED,
            "first_stage_winning_seeds": first_wins, "cases": rows, "summary": summary}


def _compare_cases(target, routing, model, readout, cases, scan_path=None, prior_roots=None, *, recorded=None, duplicate=None):
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    else:
        for case in cases:
            _audit_first_stage(case)
    paused, first_wins = [], []
    for case in cases:
        _, seed, control, _ = case
        if control["first_stage"]["first_stage_reason"] == "max_nodes_exceeded":
            paused.append(case)
        elif control["route"] != "first_stage":
            raise ValueError("a deal without a pause entered a fallback route")
        elif control["outcome"]["solved"]:
            first_wins.append(seed)
    rows, new_paths = [], set()
    existing = [None] * len(paused) if recorded is None else recorded["cases"]
    for case, saved in zip(paused, existing, strict=True):
        rows.append(_case(target, routing, model, readout, case, scan_path, prior_roots,
                          recorded=saved, duplicate=duplicate, new_paths=new_paths))
        if recorded is None and (len(rows) % 10 == 0 or len(rows) == len(paused)):
            print(f"compared both routes on {len(rows)}/{len(paused)} first-stage pauses", file=sys.stderr, flush=True)
    return rows, first_wins, new_paths


def _build(verification, target, *, recorded=None, duplicate=None):
    routing, model, readout, cases, scan_path, prior_roots, refs = _inputs(verification, target)
    rows, first_wins, new_paths = _compare_cases(target, routing, model, readout, cases, scan_path, prior_roots,
                                                recorded=recorded, duplicate=duplicate)
    return _report(refs, rows, first_wins), new_paths


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical observations of both routes")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["latest_route_scan"]["verification"])
    rebuilt, traces = _build(verification, comparison, recorded=report, duplicate=duplicate)
    if rebuilt != report or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently reproduced route report or new trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "first_stages_reproduced": len(DEALS), "actual_window_routes_matched": len(report["cases"]),
            "route_trials_reproduced": len(report["cases"]) * len(routes.ROUTES),
            "new_winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified route scan for 8651–8700")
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
        print(f"paired joint-rank routes failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
