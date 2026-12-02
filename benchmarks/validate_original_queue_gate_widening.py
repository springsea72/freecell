"""Verify the widened original-queue pause rule on independent deals 6851–6900."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_initial_queue_extension import _reject_model_branch
from benchmarks.calibrate_original_queue_gate import _position
from benchmarks.calibrate_original_queue_gate_widening import (
    BASELINE, HISTORY, MISSED_SEED, RESERVED, SETTINGS, _inputs as _historical_inputs, _summary as _historical_summary,
)
from benchmarks.validate_original_queue_gate import _case as _terminal_controls, _summary as _control_summary, _winning_traces
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_original_queue_progress_cli import _check_progress, _trial
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import TOP_PENDING, pending_head, solve_tail_progress_initial, tail_peak_improved
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES, extend_original_queue, original_queue_progress
from replay import SEARCH_COUNT_FIELDS
from trace_io import moves_from_trace


def _inputs(verification, target):
    raw = verification.read_bytes()
    archive = json.loads(raw)
    budget, _ = read_file_reference(verification, archive["inputs"]["budget_second"])
    earlier, refs, count = _historical_inputs(budget, verification)
    cases = archive["cases"]
    expected = [(row["seed"], snapshot, extra, trace is not None) for row, snapshot, _, extra, trace, _ in earlier]
    if (archive["inputs"] != refs or archive["settings"] != SETTINGS or archive["historical_deals"] != HISTORY
            or [(row["seed"], row["pause"], row["extra_expanded_nodes"], row["solved"]) for row in cases] != expected
            or archive["fresh_extension_matches"] != len(earlier)):
        raise ValueError("calibration differed from the archived original-queue trials")
    summary = _historical_summary(cases)
    plan = {"deals": RESERVED, "historical_deals_isolated": count, "candidate": summary["selected"]["rule"],
            "control": BASELINE, "always_control": True, "node_limit": EXTENDED_INITIAL_QUEUE_NODES}
    if (archive["summary"] != summary or archive["holdout_plan"] != plan or count != 3100
            or plan["candidate"] != {"peak_window": 3000, "pending_limit": TOP_PENDING}):
        raise ValueError("expected the frozen 3,000 / front 20 rule and the isolated deals")
    traces = [row["trace"] for row in cases if row["solved"]]
    if len(traces) != archive["exact_archived_winning_traces"] or archive["missed_win_boundary"]["seed"] != MISSED_SEED:
        raise ValueError("calibration did not verify the missed win and trace count")
    for trace in [*traces, archive["missed_win_boundary"]["trace"]]:
        read_file_reference(verification, trace)
    window, payload = read_file_reference(verification, refs["window"])
    return window, {"calibration": _reference(verification, raw, target), "window": _reference(window, payload, target)}, plan


def _candidate_trial(row, rule, target):
    captures = []

    def capture(pause, stats):
        signal = original_queue_progress(pause, stats)
        recent = tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, pause.expanded_nodes,
                                    tail_expansions=rule["peak_window"])
        captures.append((signal, recent, [_position(node) for node in pending_head(pause)]))

    board = FreeCellGame(seed=row["seed"])
    routed = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS, opening_search=_reject_model_branch,
                                         retain_continuation=True, on_original_queue_pause=capture,
                                         original_queue_pause_frontier_limit=rule["pending_limit"])
    _check_primary(routed, "continuation", row["first_stage"], row["primary"])
    if len(captures) != 1:
        raise ValueError("the candidate did not observe a single original-queue pause")
    signal, recent, pending = captures[0]
    archived = row["pause"]
    if ((signal.peak_foundation_cards, signal.expansions_since_peak, signal.pending_near_peak_home, pending, signal.should_extend)
            != (archived["peak_foundation_cards"], archived["expansions_since_peak"], archived["pending_near_peak_home"],
                archived["pending_head"], row["gate_passed"])):
        raise ValueError("the bounded candidate pause differed from the terminal pause")
    if not (recent or signal.pending_near_peak_home):
        return False, row["primary"]
    outcome = row["always_extend"]
    result = extend_original_queue(routed)
    fields = (*SEARCH_COUNT_FIELDS, "expanded_nodes", "solved", "reason")
    if result is None or any(getattr(result, key) != outcome[key] for key in fields):
        raise ValueError("the candidate extension differed from the complete retained and fresh searches")
    if outcome["solved"]:
        _, raw = read_file_reference(target, outcome["trace"])
        if result.moves != moves_from_trace(json.loads(raw)):
            raise ValueError("the candidate did not reproduce the exact winning path")
    return True, outcome


def _case(seed, window, rule, output, scratch):
    target = output / "verification.json"
    row = _terminal_controls(seed, window, output, scratch)
    conditional = row["conditional_extend"]
    _check_progress(window, target, _trial(row, conditional, extended=row["gate_passed"], combined=False),
                    conditional, scratch, target)
    passed, result = _candidate_trial(row, rule, target) if row["pause"] is not None else (False, row["primary"])
    if row["gate_passed"] and not passed:
        raise ValueError("the widened rule skipped an existing trigger")
    return {**row, "candidate_passed": passed, "candidate_extend": result}


def _summary(rows):
    existing = _control_summary(rows)
    widened = _control_summary([{**row, "gate_passed": row["candidate_passed"], "conditional_extend": row["candidate_extend"]}
                                for row in rows])
    methods = {**existing["methods"], "candidate_extend": widened["methods"]["conditional_extend"]}
    baseline = set(methods["primary"]["winning_seeds"])
    for outcome in methods.values():
        winners = set(outcome["winning_seeds"])
        if not baseline <= winners:
            raise ValueError("an extension lost an original win")
        outcome["additional_wins"] = sorted(winners - baseline)
    newly = [row for row in rows if row["candidate_passed"] and not row["gate_passed"]]
    extra = sum(row["always_extend"]["total_expanded_nodes"] - row["primary"]["total_expanded_nodes"] for row in newly)
    former, candidate = methods["conditional_extend"], methods["candidate_extend"]
    wins = [row["seed"] for row in newly if row["candidate_extend"]["solved"]]
    if (candidate["extra_expanded_nodes"] != former["extra_expanded_nodes"] + extra
            or candidate["additional_wins"] != sorted(former["additional_wins"] + wins)):
        raise ValueError("newly triggered queues did not account for the widened rule")
    keys = ("triggered_seeds", "skipped_seeds", "skipped_wins", "avoided_expanded_nodes")
    return {"routes": existing["routes"], "eligible_seeds": existing["eligible_seeds"], "methods": methods,
            "existing": {key: existing[key] for key in keys}, "candidate": {key: widened[key] for key in keys},
            "newly_triggered": {"seeds": [row["seed"] for row in newly], "wins": wins, "extra_expanded_nodes": extra}}


def run(verification, output):
    target = output / "verification.json"
    window, refs, plan = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as directory:
        scratch = Path(directory) / "terminal.json"
        for seed in plan["deals"]:
            try:
                rows.append(_case(seed, window, plan["candidate"], output, scratch))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"checked terminal controls and candidate on {len(rows)}/{len(plan['deals'])} deals",
                      file=sys.stderr, flush=True)
    summary = _summary(rows)
    return {"inputs": refs, "settings": SETTINGS, "holdout_plan": plan, "cases": rows, "summary": summary,
            "terminal_trials_checked": len(rows) * 3, "bounded_candidate_pauses_checked": len(summary["eligible_seeds"]),
            "exact_replayed_winning_traces": len({trace["path"] for trace in _winning_traces(rows)})}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified original-queue widening calibration")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original queue widening holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
