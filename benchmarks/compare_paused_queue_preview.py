"""Compare short root continuations before model search within a 5,000-node budget."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_paused_queue_home_signal as signal
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_matched_opening_finalist_holdout import _capture_opening_calls
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import search_opening_probes
from solver import FoundationStats, solve, solve_with_continuation


CONTROL, SHORT = signal.CONTROL, signal.SHORT
PREVIEWS = {"preview_100": 100, "preview_250": 250}
METHODS = (CONTROL, SHORT, *PREVIEWS)
DEALS, RESERVED = signal.DEALS, signal.RESERVED
SETTINGS = {**routes.SETTINGS, "selection": "short_root_preview_on_window_disagreement", "preview_nodes": PREVIEWS,
            "control_windows": signal.SETTINGS["windows"], "shared_routes": "verified_window_outcome"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    window_proof, _ = read_file_reference(source, report["inputs"]["independent_window_holdout"]["verification"])
    routing, archived, refs = signal._inputs(window_proof, source)
    cases = report["cases"]
    if (report["inputs"] != refs or report["settings"] != signal.SETTINGS or report["deals"] != DEALS
            or [row["seed"] for row in cases] != DEALS or report["reserved_validation_deals"] != RESERVED
            or report["summary"] != signal._summaries(cases) or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["first_stages_reproduced"] != len(cases)):
        raise ValueError("expected the verified observed queue comparison and unchanged reservation")
    controls = []
    for (owner, seed, trials, baseline, short), case in zip(archived, cases, strict=True):
        if (case["seed"], case["decisions"][CONTROL], case["decisions"][SHORT]) != (seed, baseline, short):
            raise ValueError("the window decisions differ from their actual archived routes")
        for route in {baseline, short}:
            original = dict(trials[route])
            if route == "first_stage":
                original.pop("winning_path", None)
            elif "winning_path" in original:
                original["winning_path"] = _reference(*read_file_reference(owner, original["winning_path"]), source)
            if original != case["route_trials"][route]:
                raise ValueError("a stored window route differs from its verified archival trial")
        controls.append((seed, trials[baseline], trials[short]))
    return routing, controls, {"queue_signal_review": evidence}


def _preview(board, routing, control, extra):
    stats = FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    stage = splits._first_stage(first, stats.peak_cards, stats.first_peak_expansion)
    if queue is None or control["first_stage"] != stage or control["first_stage_expanded_nodes"] != first.expanded_nodes:
        raise ValueError("the short continuation did not start at the archived root pause")
    root_limit = FIRST_STAGE_NODES + extra
    preview = queue.resume(root_limit)
    root = splits._outcome(preview, root_limit, preview.expanded_nodes, None)
    trial = {"root_preview": root, "route": routes.CONTINUE if preview.solved else routes.MODEL}
    if preview.solved:
        trial["outcome"] = root
        return trial, preview, None, preview

    remainder = FALLBACK_NODES - extra
    with _capture_opening_calls(partial(search_opening_probes, fallback_nodes=remainder)) as (choices_records, searches):
        branch = routing.search_opening(board)
    choices, = choices_records
    search, = searches
    trial["probes"] = splits._describe_probes(choices, search)
    trial["outcome"] = splits._opening_outcome(branch, preview.expanded_nodes)
    return trial, branch.result, branch.opening_move, preview


def _window_controls(control, short):
    return {method: {"route": trial["route"], "outcome": trial["outcome"]}
            for method, trial in ((CONTROL, control), (SHORT, short))}


def _case(seed, control, short, routing, output):
    row = {"seed": seed, "windows": _window_controls(control, short)}
    if control["route"] == short["route"]:
        return row
    previews = {}
    board = FreeCellGame(seed=seed)
    for method, extra in PREVIEWS.items():
        trial, result, opening, _ = _preview(board, routing, control, extra)
        if result.solved:
            splits._record_path(output, seed, method, trial, result, opening, [])
        previews[method] = trial
    return {**row, "previews": previews}


def _summary(rows):
    methods, wins = {}, {}
    for method in METHODS:
        trials = []
        for row in rows:
            trial = row["windows"].get(method)
            if trial is None:
                trial = row.get("previews", {}).get(method, row["windows"][CONTROL])
            trials.append((row["seed"], trial))
        wins[method] = {seed for seed, trial in trials if trial["outcome"]["solved"]}
        methods[method] = {"winning_seeds": sorted(wins[method]),
                           "routes": dict(Counter(trial["route"] for _, trial in trials)),
                           "total_expanded_nodes": sum(trial["outcome"]["total_expanded_nodes"] for _, trial in trials)}
        if method in PREVIEWS:
            methods[method]["preview_winning_seeds"] = [seed for seed, trial in trials if trial.get("root_preview", {}).get("solved")]
            methods[method]["preview_model_winning_seeds"] = [seed for seed, trial in trials if "root_preview" in trial
                                                              and trial["route"] == routes.MODEL and trial["outcome"]["solved"]]
    pairs = {f"{method}_vs_{reference}": {**_paired(wins[method], wins[reference]), "expanded_nodes_delta":
                                          methods[method]["total_expanded_nodes"] - methods[reference]["total_expanded_nodes"]}
             for method in PREVIEWS for reference in (CONTROL, SHORT)}
    return {"methods": methods, "pairs": pairs, "disagreement_seeds": [row["seed"] for row in rows if "previews" in row]}


def _summaries(rows):
    by_seed = {row["seed"]: row for row in rows}
    return {"pooled": _summary(rows), "cohorts": [{"deals": deals, **_summary([by_seed[seed] for seed in deals])} for deals in signal.COHORTS]}


def run(verification, output):
    output = output.resolve()
    routing, controls, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed, control, short in controls:
        try:
            rows.append(_case(seed, control, short, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summaries(rows)}


def _audit_preview(comparison, reproduction, board, seed, method, extra, trial, control, routing, traces):
    expected, terminal, opening, preview = _preview(board, routing, control, extra)
    if {key: value for key, value in trial.items() if key != "winning_path"} != expected:
        raise ValueError("the preview and live model promotion decisions did not reproduce")
    if preview != solve(board, FIRST_STAGE_NODES + extra, INITIAL_DEPTH, collapse_symmetries=True):
        raise ValueError("the resumed root differs from a fresh search at the same cumulative limit")
    if trial["outcome"]["total_expanded_nodes"] > splits.TOTAL_NODES:
        raise ValueError("the run exceeded the shared expansion budget")
    if not preview.solved:
        splits._audit_opening_branch(board, trial, terminal, opening, preview.expanded_nodes, FALLBACK_NODES - extra)
    if not terminal.solved:
        if "winning_path" in trial:
            raise ValueError("an unsuccessful trial published a winning path")
        return
    path, payload = read_file_reference(comparison, trial["winning_path"])
    relative = Path("traces") / f"seed_{seed:06d}" / f"{method}.json"
    copy = reproduction.parent / relative
    if (path.resolve() != (comparison.parent / relative).resolve() or same_file_path(path, copy) or copy.read_bytes() != payload
            or json.loads(payload)["moves"] != splits._path_moves(terminal, opening)):
        raise ValueError("the archived winning trace differs from the independent run")
    outcome = trial["outcome"]
    _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
    traces.add(relative)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical short continuation comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["queue_signal_review"]["verification"])
    routing, controls, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or [row["seed"] for row in rows] != DEALS):
        raise ValueError("the preview settings, inputs or reserved seeds differ")
    traces, checked = set(), 0
    for (seed, control, short), row in zip(controls, rows, strict=True):
        if row["seed"] != seed or row["windows"] != _window_controls(control, short):
            raise ValueError("a published window outcome differs from its verified archive")
        if control["route"] == short["route"]:
            if "previews" in row:
                raise ValueError("a deal with shared routing unexpectedly entered the preview comparison")
            continue
        if set(row["previews"]) != set(PREVIEWS):
            raise ValueError("a routing disagreement is missing a preview budget")
        board = FreeCellGame(seed=seed)
        for method, extra in PREVIEWS.items():
            _audit_preview(comparison, reproduction, board, seed, method, extra, row["previews"][method], control, routing, traces)
            checked += 1
    if (report["summary"] != _summaries(rows) or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                                     for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independently recounted results or trace inventory differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "source_deals_checked": len(rows), "preview_trials_reproduced": checked,
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8101–8300 pending-queue comparison")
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
        print(f"short root continuation comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
