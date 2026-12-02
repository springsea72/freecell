"""Recheck the original-queue progress rule after the missed win on 6827."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import BASE, _fresh, _minimum, _reject_model_branch
from benchmarks.calibrate_original_queue_gate import _rules, _snapshot
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_combined_retries_cli import (
    DEALS as FIRST_COMBINED, REPLICATION_DEALS as SECOND_COMBINED, _inputs as _reserved_inputs, _load_first_holdout as _first_combined,
    _summary as _combined_summary,
)
from benchmarks.validate_original_queue_gate import FROZEN_RULE
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.validate_selected_retry_budget import (
    REPLICATION_DEALS as SECOND_BUDGET, _load_first_holdout as _first_budget, _summary as _budget_summary, _winning_traces,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_pause_prefix import _archived_cases
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import TOP_PENDING, can_move_home, foundation_cards, solve_tail_progress_initial
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES


HISTORY = list(range(6301, 6851))
RESERVED = list(range(6851, 6901))
MISSED_SEED = 6827
PEAK_WINDOWS = (2000, 2500, 3000, 3500)
PENDING_LIMITS = (TOP_PENDING, 40, 80, 160)
BASELINE = {"peak_window": PEAK_WINDOWS[0], "pending_limit": TOP_PENDING}
CANDIDATES = tuple({"peak_window": age, "pending_limit": limit} for age in PEAK_WINDOWS for limit in PENDING_LIMITS)
SETTINGS = {"pause_limit": BASE, "extended_limit": EXTENDED_INITIAL_QUEUE_NODES, "routing_window": FUSION_TAIL_EXPANSIONS,
            "control": BASELINE, "control_rule": FROZEN_RULE, "peak_windows": list(PEAK_WINDOWS),
            "pending_limits": list(PENDING_LIMITS),
            "selection_order": ["most_wins", "fewest_extra_expansions", "smallest_pending_limit", "shortest_peak_window"]}


def _read(source, reference):
    path, payload = read_file_reference(source, reference)
    return path, json.loads(payload)


def _extension_rows(source, rows, outcome_for):
    cases = []
    for row in rows:
        base = row["primary"]
        pause = row["pause"]
        eligible = row["route"] == "continuation" and base["reason"] == "max_nodes_exceeded"
        if (pause is not None) != eligible or row["gate_passed"] != (eligible and _rules(pause)[FROZEN_RULE]):
            raise ValueError(f"seed {row['seed']}: archived pause or control rule is inconsistent")
        if eligible:
            outcome = outcome_for(row)
            if outcome["node_limit"] != EXTENDED_INITIAL_QUEUE_NODES or outcome["search_start_step"] != 0:
                raise ValueError("a retained extension did not use the original queue and fixed cap")
            cases.append((row, pause, outcome, outcome["expanded_nodes"] - base["expanded_nodes"], outcome.get("trace"), source))
    return cases


def _inputs(verification, target):
    raw = verification.read_bytes()
    second = json.loads(raw)
    calibration, frozen = _read(verification, second["inputs"]["calibration"])
    first, _ = read_file_reference(verification, second["inputs"]["first_holdout"])
    anchor, combined_two = _read(calibration, frozen["inputs"]["last_combined"])
    combined_first, _ = read_file_reference(anchor, combined_two["inputs"]["first_holdout"])
    terminal, terminal_doc = _read(anchor, combined_two["inputs"]["terminal_verification"])
    gate_two, _ = read_file_reference(terminal, terminal_doc["inputs"]["second_holdout"])
    older_cases, _, older_refs = _archived_cases(gate_two, target)

    first_combined, first_ref, combined_window = _first_combined(combined_first, terminal, target)
    last_combined = combined_two["cases"]
    last = second["cases"]
    first_plan = frozen["holdout_plan"]
    window, window_raw = read_file_reference(verification, second["inputs"]["window"])
    refs = {"calibration": _reference(calibration, calibration.read_bytes(), target),
            "window": _reference(window, window_raw, target)}
    first_budget, budget_ref = _first_budget(first, target, refs, first_plan)
    expected_plan = {**first_plan, "deals": SECOND_BUDGET, "historical_deals_isolated": 3050}
    recent_deals = [row["seed"] for row in first_combined + last_combined + first_budget + last]
    joined_budget = first_budget + last
    if (combined_window != refs["window"] or older_refs["window"] != refs["window"]
            or [row["seed"] for row in first_combined + last_combined] != FIRST_COMBINED + SECOND_COMBINED
            or combined_two["summary"] != _combined_summary(last_combined)
            or second["holdout_plan"] != expected_plan or second["settings"] != frozen["settings"]
            or second["pooled_deals"] != [row["seed"] for row in joined_budget]
            or second["summary"] != _budget_summary(last) or second["pooled_summary"] != _budget_summary(joined_budget)
            or second["terminal_trials_checked"] != len(SECOND_BUDGET) * 2
            or second["exact_replayed_winning_traces"] != len(_winning_traces(last))
            or recent_deals != list(range(6651, 6851))):
        raise ValueError("the four recent cohorts did not match the verified routing or archived outcomes")
    checked, count, _ = _reserved_inputs(terminal, target, RESERVED, earlier_holdout=recent_deals)
    if checked.resolve() != window.resolve() or count != 3100:
        raise ValueError("the reserved validation deals overlap a prior cohort or changed routing")

    cases = older_cases
    for source, rows in ((combined_first, first_combined), (anchor, last_combined)):
        cases += _extension_rows(source, rows, lambda row: row["always_and_split"])
    for source, rows in ((first, first_budget), (verification, last)):
        cases += _extension_rows(source, rows, lambda row: row["original_queue_extension"]["outcome"])
    seeds = [row["seed"] for row, *_ in cases]
    if sorted(set(seeds)) != seeds or len(cases) != 87:
        raise ValueError("expected 87 distinct original-queue pauses across 6301–6850")
    return cases, {**older_refs, **refs, "combined_first": first_ref, "combined_second": _reference(anchor, anchor.read_bytes(), target),
                   "budget_first": budget_ref, "budget_second": _reference(verification, raw, target)}, count


def _observe(row):
    pauses = []

    def capture(pause, stats):
        pauses.append((pause, _snapshot(pause, stats)))

    board = FreeCellGame(seed=row["seed"])
    routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS, opening_search=_reject_model_branch,
                                         retain_continuation=True, on_original_queue_pause=capture)
    _check_primary(routed, "continuation", row["first_stage"], row["primary"])
    if routed.continuation is None or len(pauses) != 1 or routed.result.generated_nodes + 1 != BASE:
        raise ValueError("the original search did not expose a resumable 5,000-node pause")
    return board, routed, *pauses[0]


def _first_pending_home(pause, peak):
    positions = pause.frontier if pause.during_expansion else (pause.active, *pause.frontier)
    for index, node in enumerate(positions, 1):
        cards = foundation_cards(node.state_key)
        if cards >= peak - 1 and can_move_home(node.state_key):
            return {"index": index, "foundation_cards": cards}
    return None


def _measure(row, expected_pause, expected, extra, trace, source, output):
    seed = row["seed"]
    target = output / "verification.json"
    board, routed, pause, snapshot = _observe(row)
    if snapshot != expected_pause:
        raise ValueError("the recomputed pause differs from the archived signal")
    first_home = _first_pending_home(pause, snapshot["peak_foundation_cards"])
    if (first_home is not None and first_home["index"] <= TOP_PENDING) != snapshot["pending_near_peak_home"]:
        raise ValueError("the first eligible position disagrees with the production prefix")
    result = routed.continuation.resume(EXTENDED_INITIAL_QUEUE_NODES, on_pause=None)
    measured = _result_fields(result)
    if (result != _fresh(board, EXTENDED_INITIAL_QUEUE_NODES) or result.expanded_nodes - routed.result.expanded_nodes != extra
            or any(measured[key] != expected[key] for key in measured.keys() & expected.keys())
            or result.solved != (trace is not None)):
        raise ValueError("the full extension differs from its archive or fresh capped search")
    entry = {"seed": seed, "pause": snapshot, "first_pending_near_peak_home": first_home, "solved": result.solved,
             "extra_expanded_nodes": extra, "reason": result.reason}
    if trace is not None:
        path, payload = read_file_reference(source, trace)
        limit = trace.get("node_limit", EXTENDED_INITIAL_QUEUE_NODES)
        _replay_winner(path, seed, limit, 0, {**measured, "path_length": len(result.moves), "opening": None})
        entry["trace"] = {**_reference(path, payload, target), "node_limit": limit}
    minimum = _minimum(board, seed, EXTENDED_INITIAL_QUEUE_NODES, result, output) if seed == MISSED_SEED else None
    return entry, minimum


def _matches(row, rule):
    pause, home = row["pause"], row["first_pending_near_peak_home"]
    recent = pause["peak_foundation_cards"] > 0 and pause["expansions_since_peak"] < rule["peak_window"]
    return recent or (home is not None and home["index"] <= rule["pending_limit"])


def _totals(attempted, winners, full_cost):
    captured = [row["seed"] for row in attempted if row["solved"]]
    cost = sum(row["extra_expanded_nodes"] for row in attempted)
    return {"attempted_seeds": [row["seed"] for row in attempted], "winning_seeds": captured,
            "missed_wins": sorted(winners - set(captured)), "extra_expanded_nodes": cost, "avoided_expanded_nodes": full_cost - cost}


def _summary(rows):
    winners = {row["seed"] for row in rows if row["solved"]}
    cost = sum(row["extra_expanded_nodes"] for row in rows)
    baseline = [row for row in rows if _rules(row["pause"])[FROZEN_RULE]]
    if baseline != [row for row in rows if _matches(row, BASELINE)]:
        raise ValueError("the widened comparison did not reproduce the existing rule")
    controls = {"always": _totals(rows, winners, cost), "existing": _totals(baseline, winners, cost)}
    baseline_seeds = {row["seed"] for row in baseline}
    trials = []
    for rule in CANDIDATES:
        attempted = [row for row in rows if _matches(row, rule)]
        extra_cases = [row for row in attempted if row["seed"] not in baseline_seeds]
        trial = _totals(attempted, winners, cost)
        trial.update(rule=rule, added_attempts=[row["seed"] for row in extra_cases],
                     added_wins=[row["seed"] for row in extra_cases if row["solved"]],
                     added_expanded_nodes=sum(row["extra_expanded_nodes"] for row in extra_cases))
        trials.append(trial)
    chosen = min(trials, key=lambda trial: (-len(trial["winning_seeds"]), trial["extra_expanded_nodes"],
                                           trial["rule"]["pending_limit"], trial["rule"]["peak_window"]))
    return {"controls": controls, "candidates": trials, "selected": chosen}


def run(verification, output):
    target = output / "verification.json"
    cases, refs, count = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    minimum = None
    for case in cases:
        seed = case[0]["seed"]
        try:
            measured, boundary = _measure(*case, output)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        rows.append(measured)
        if boundary is not None:
            minimum = boundary
        if len(rows) % 20 == 0:
            print(f"rechecked {len(rows)}/{len(cases)} original queues", file=sys.stderr, flush=True)
    summary = _summary(rows)
    if minimum is None or summary["controls"]["existing"]["missed_wins"] != [MISSED_SEED]:
        raise ValueError("the reported missed win did not reproduce")
    return {"inputs": refs, "settings": SETTINGS, "historical_deals": HISTORY, "cases": rows, "summary": summary,
            "fresh_extension_matches": len(rows), "exact_archived_winning_traces": sum(row["solved"] for row in rows),
            "missed_win_boundary": {"seed": MISSED_SEED, **minimum},
            "holdout_plan": {"deals": RESERVED, "historical_deals_isolated": count, "candidate": summary["selected"]["rule"],
                             "control": BASELINE, "always_control": True, "node_limit": EXTENDED_INITIAL_QUEUE_NODES}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6801–6850 retry budget report")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original queue widening calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
