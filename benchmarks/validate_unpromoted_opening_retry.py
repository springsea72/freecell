"""Compare four equal-budget opening retries on the reserved deals 6201–6250."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.calibrate_unpromoted_opening_retry import (
    CANDIDATE_ORDER, METHODS, PAUSED_VALUE, RESTART, RESERVED, RESUME, SETTINGS, UNPROMOTED_LIMIT, UNPROMOTED_METHODS,
    _inputs as _calibration_inputs, _measure as _compare_retries, _summary as _calibration_summary,
)
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure as _measure_cli
from benchmarks.replicate_selected_opening_continuation import _check_retry, _check_trace
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_selected_opening_continuation import _check_primary, _inputs as _original_inputs
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, solve_tail_progress_initial
from opening_fusion import opening_probe_candidates, score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, search_opening_probes
from trace_io import move_to_dict


DEALS = RESERVED.copy()


def _inputs(verification, target):
    source, calibration, calibration_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    scan, _ = read_file_reference(source, calibration["inputs"]["failure_scan"]["verification"])
    window, pairs, _, prior, refs = _calibration_inputs(scan, target)
    earlier = calibration["cases"]
    historical_summary = _calibration_summary(earlier, prior)
    attempts = historical_summary["methods"]
    fixed = min(UNPROMOTED_METHODS, key=lambda name: (-len(attempts[name]["additional_wins"]), attempts[name]["extra_expanded_nodes"], name))
    if (calibration["settings"] != SETTINGS or calibration["reserved_validation_deals"] != RESERVED
            or calibration["deals"] != [row["seed"] for row in earlier] or calibration["deals"] != [row["seed"] for _, row in pairs]
            or calibration["summary"] != historical_summary or fixed != PAUSED_VALUE
            or proof["reserved_validation_deals_used"] is not False or proof["counts"]["historical_model_branch_failures"] != len(pairs)
            or _rebase_inputs(source, calibration["inputs"], target) != refs):
        raise ValueError("the calibration does not match the verified rule, reserved deals and frozen inputs")

    first, first_bytes = read_file_reference(target, refs["first_holdout"]["report"])
    _, second_bytes = read_file_reference(target, refs["comparison"]["report"])
    opening_scan, _ = read_file_reference(first, json.loads(first_bytes)["inputs"]["opening_scan"]["verification"])
    historical_deals = json.loads(second_bytes)["pooled_deals"]
    checked_window, history, _, _ = _original_inputs(opening_scan, target, deals=DEALS, earlier_holdout=historical_deals)
    if (DEALS != RESERVED or history != 2450 or historical_deals != list(range(6101, 6201))
            or checked_window.resolve() != window.resolve()):
        raise ValueError("expected the isolated 6201–6250 deals and the calibrated window")
    return window, history, {"calibration": calibration_refs, **refs}


def _measure(seed, window, routing, output):
    target = output / "comparison.json"
    trace = output / "traces" / f"seed_{seed:06d}" / "primary.json"
    route, stage, primary = _measure_cli(seed, CANDIDATE, window, trace)
    if primary["solved"]:
        primary["trace"] = _reference(trace, trace.read_bytes(), target)
    entry = {"seed": seed, "route": route, "first_stage": stage, "primary": primary}
    retry = _compare_retries(None, entry, None, routing, output) if route == "model_branch" and not primary["solved"] else None
    return {**entry, "retry": retry}


def _summary(rows):
    wins = [row["seed"] for row in rows if row["primary"]["solved"]]
    prior = {"primary_solved_seeds": wins, "primary_expanded_nodes": sum(row["primary"]["total_expanded_nodes"] for row in rows),
             "deals": len(rows)}
    retries = [row["retry"] for row in rows if row["retry"] is not None]
    summary = _calibration_summary(retries, prior)
    summary["deals"] = summary.pop("historical_deals")
    summary["primary_solved_seeds"] = wins
    summary["retry_seeds"] = [entry["seed"] for entry in retries]
    candidate = set(summary["methods"][PAUSED_VALUE]["additional_wins"])
    controls = set(summary["methods"][RESUME]["additional_wins"]) | set(summary["methods"][RESTART]["additional_wins"])
    summary["primary_candidate_vs_either_control"] = {"candidate_only": sorted(candidate - controls),
                                                       "control_only": sorted(controls - candidate),
                                                       "both": sorted(candidate & controls)}
    return summary


def _audit_retry(report, row, board, routed, routing, trace_paths):
    retry = row["retry"]
    total = routed.first.expanded_nodes + routed.opening_branch.expanded_nodes
    if retry["seed"] != row["seed"] or retry["primary_expanded_nodes"] != total or set(retry["methods"]) != set(METHODS):
        raise ValueError("retry accounting does not match the independently replayed primary")
    value, scorer, torch = routing._opening_models()
    choices = opening_probe_candidates(board, value, scorer, torch)
    probe = search_opening_probes((candidate.board for candidate in choices),
                                  lambda _, nodes: score_pending_openings(nodes, value, torch))
    shortlisted = [{"index": c.index, "move": move_to_dict(c.move), "symmetry_class": c.symmetry_class,
                    "value_rank": c.value_rank, "score": p.value, "source": p.source, "outcome": _result_fields(p.result)}
                   for c, p in zip(choices, probe.first, strict=True)]
    advanced = {attempt.position for attempt in probe.second}
    selected_index = None if probe.chosen is None else choices[probe.chosen].index
    available = selected_index is not None and routed.result.reason == "max_nodes_exceeded"
    eligible = [p.position for p in probe.first if available and p.position != 0 and p.position not in advanced and p.pending is not None]
    if (retry["first_probes"] != shortlisted or retry["selected_index"] != selected_index
            or retry["promoted_indices"] != [choices[p.position].index for p in probe.second]
            or retry["fusion_index"] != choices[0].index or retry["eligible_indices"] != [choices[p].index for p in eligible]):
        raise ValueError("the independent probes disagree with the archived shortlist, scores or available queues")

    by_order = eligible[0] if eligible else None
    by_value = max(eligible, key=lambda p: probe.first[p].value) if eligible else None
    positions = {RESTART: 0, RESUME: probe.chosen if available else None, PAUSED_VALUE: by_value, CANDIDATE_ORDER: by_order}
    verified = {}
    for method, position in positions.items():
        entry = retry["methods"][method]
        if (entry is None) != (position is None):
            raise ValueError("the retry availability differs from the independent decision")
        if entry is None:
            continue
        pick = choices[position]
        if (entry["index"], entry["symmetry_class"]) != (pick.index, pick.symmetry_class):
            raise ValueError("the retry selected a different opening coordinate")
        limit, previous = FALLBACK_NODES, 0
        if method == RESUME:
            limit, previous = routed.opening_branch.selected_limit + FALLBACK_NODES, routed.result.expanded_nodes
        elif method in UNPROMOTED_METHODS:
            limit, previous = UNPROMOTED_LIMIT, probe.first[position].result.expanded_nodes
            if (entry["initial_limit"], entry["initial_expanded_nodes"]) != (FIRST_PROBE_NODES, previous):
                raise ValueError("the retained retry starts at a different first-probe limit")
        verified[method] = _check_retry(report, row["seed"], entry, pick.move, pick.board, limit, previous, total)
        if verified[method][0]:
            trace_paths.add(entry["outcome"]["trace"]["path"])
    return verified


def audit(report, data, routing):
    primary_wins, primary_expanded, routes = [], 0, Counter()
    trials, traces = {method: [] for method in METHODS}, set()
    for row in data["cases"]:
        seed = row["seed"]
        board = FreeCellGame(seed=seed)
        routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS, opening_search=routing.search_opening)
        _check_primary(routed, row["route"], row["first_stage"], row["primary"])
        branch = routed.opening_branch
        routes[routed.route] += 1
        primary_expanded += routed.result.expanded_nodes if branch is None else routed.first.expanded_nodes + branch.expanded_nodes
        if ("trace" in row["primary"]) != routed.result.solved:
            raise ValueError(f"the primary trace does not match the independent result for seed {seed}")
        if routed.result.solved:
            primary_wins.append(seed)
            prefix = () if routed.opening_move is None else (routed.opening_move,)
            trace = row["primary"]["trace"]
            _check_trace(report, trace, seed, row["primary"]["node_limit"], prefix, routed.result)
            traces.add(trace["path"])
        active = routed.route == "model_branch" and not routed.result.solved
        if active != (row["retry"] is not None):
            raise ValueError(f"the retry route changed for seed {seed}")
        if active:
            for method, (solved, extra) in _audit_retry(report, row, board, routed, routing, traces).items():
                trials[method].append((seed, solved, extra))
    summary = data["summary"]
    if (primary_wins, primary_expanded) != (summary["primary_solved_seeds"], summary["primary_expanded_nodes"]):
        raise ValueError("the primary summary does not match the independent searches")
    for method, entries in trials.items():
        wins = [seed for seed, solved, _ in entries if solved]
        extra = sum(count for _, _, count in entries)
        actual = {"attempted_seeds": [seed for seed, _, _ in entries], "additional_wins": wins,
                  "deals_solved_after_retry": len(primary_wins) + len(wins), "extra_expanded_nodes": extra,
                  "total_expanded_nodes": primary_expanded + extra}
        if summary["methods"][method] != actual:
            raise ValueError("the retry summary does not match the independently checked openings")
    if _summary(data["cases"]) != summary:
        raise ValueError("the paired win comparison differs from the audited rows")
    return {"primary_searches_checked": len(data["cases"]), "routes": dict(routes),
            "retry_outcomes_independently_checked": {method: len(entries) for method, entries in trials.items()},
            "exact_winning_traces": len(traces)}


def run(verification, output):
    window, history, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, window, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "primary_candidate": PAUSED_VALUE,
            "prior_archived_deals_verified": history, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified historical calibration")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"unpromoted opening retry validation failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
