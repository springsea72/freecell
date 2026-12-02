"""Compare the fixed 700/550 retry split on reserved deals 6301–6350."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_retry_split import (
    BASELINES, RESERVED, SETTINGS as CALIBRATION_SETTINGS, SPLITS,
    _inputs as _calibration_inputs, _split, _summary as _calibration_summary,
)
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.replicate_selected_opening_continuation import _audit_case, _check_retry
from benchmarks.validate_selected_opening_continuation import (
    RESTART, RESUME, _inputs as _original_inputs, _measure as _measure_controls, _summary as _control_summary,
)
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from trace_io import move_from_dict


DEALS = RESERVED.copy()
CANDIDATE = "split_700_550"
SHARES = SPLITS[CANDIDATE]
SETTINGS = {**CALIBRATION_SETTINGS, "splits": {CANDIDATE: SHARES}, "no_retained_queue": RESTART}


def _inputs(verification, target, *, deals=None, earlier_holdout=()):
    deals = DEALS if deals is None else deals
    source, calibration, calibration_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    previous_proof, _ = read_file_reference(source, calibration["inputs"]["latest_holdout"]["verification"])
    window, measured, refs = _calibration_inputs(previous_proof, target)
    rows = calibration["cases"]
    counts = receipt["counts"]
    if (calibration["settings"] != CALIBRATION_SETTINGS or calibration["reserved_validation_deals"] != RESERVED
            or calibration["deals"] != [r["seed"] for _, r, _, _ in measured] or calibration["deals"] != [row["seed"] for row in rows]
            or calibration["summary"] != _calibration_summary(rows) or receipt["reserved_validation_deals_used"] is not False
            or counts["historical_triggers"] != len(rows) or counts["full_control_outcomes_checked"] != len(rows) * len(BASELINES)
            or counts["split_outcomes_checked"] != len(rows) * len(SPLITS) or _rebase_inputs(source, calibration["inputs"], target) != refs):
        raise ValueError("the historical split calibration does not match its verified inputs and trials")
    splits = calibration["summary"]["splits"]
    chosen = min(splits, key=lambda name: (-len(splits[name]["winning_seeds"]), splits[name]["extra_expanded_nodes"], name))
    if chosen != CANDIDATE:
        raise ValueError("historical calibration does not select the frozen 700/550 split")

    prior, prior_bytes = read_file_reference(target, refs["holdout"]["report"])
    _, latest_bytes = read_file_reference(target, refs["latest_holdout"]["report"])
    earlier = json.loads(prior_bytes)
    _, paired_bytes = read_file_reference(prior, earlier["inputs"]["comparison"]["report"])
    first, first_bytes = read_file_reference(prior, earlier["inputs"]["first_holdout"]["report"])
    scan, _ = read_file_reference(first, json.loads(first_bytes)["inputs"]["opening_scan"]["verification"])
    historical = json.loads(paired_bytes)["pooled_deals"] + earlier["deals"] + json.loads(latest_bytes)["deals"]
    if earlier_holdout and list(earlier_holdout) != RESERVED:
        raise ValueError("the earlier split holdout does not cover the original reserved deals")
    checked_window, count, _, _ = _original_inputs(scan, target, deals=deals, earlier_holdout=[*historical, *earlier_holdout])
    first_seed = RESERVED[0] + len(earlier_holdout)
    if (deals != list(range(first_seed, first_seed + len(RESERVED))) or historical != list(range(6101, 6301))
            or count != 2550 + len(earlier_holdout)
            or checked_window.resolve() != window.resolve()):
        raise ValueError(f"expected the isolated {first_seed}–{first_seed + len(RESERVED) - 1} deals and the verified routing")
    return window, count, {"split_calibration": calibration_refs, **refs}


def _child(board, move):
    child = board.clone()
    if not child.apply_move(move):
        raise ValueError("the retry opening is illegal")
    return child


def _measure(seed, window, routing, output):
    row = _measure_controls(seed, window, routing, output)
    retry = row["retries"]
    trial = None
    if retry:
        board = FreeCellGame(seed=seed)
        selected = None if retry[RESUME] is None else move_from_dict(retry[RESUME]["opening"])
        fused = move_from_dict(retry[RESTART]["opening"])
        trial = _split(board, row, routing, selected, fused, _child(board, fused), retry, CANDIDATE, SHARES, output)
    return {**row, "split": trial}


def _paired(candidate, control):
    return {"candidate_only": sorted(candidate - control), "control_only": sorted(control - candidate),
            "both": sorted(candidate & control)}


def _summary(rows):
    control = _control_summary(rows)
    trials = [(row["seed"], row["split"]) for row in rows if row["split"] is not None]
    winners = {seed for seed, entry in trials if entry["solved"]}
    extra = sum(entry["extra_expanded_nodes"] for _, entry in trials)
    stats = {"attempted_seeds": [seed for seed, _ in trials], "additional_wins": sorted(winners),
             "solved": len(control["primary_solved_seeds"]) + len(winners), "extra_expanded_nodes": extra,
             "total_expanded_nodes": control["primary_expanded_nodes"] + extra,
             "additional_nodes_allocated": sum(entry["additional_nodes_allocated"] for _, entry in trials),
             "same_opening_seeds": [seed for seed, entry in trials if entry["same_opening"]],
             "fusion_fallback_seeds": [seed for seed, entry in trials if len(entry["stages"]) == 2]}
    by_control = {m: set(control["retries"][m]["additional_wins"]) for m in BASELINES}
    return {"controls": control, "split": stats, "versus_each_control": {m: _paired(winners, wins) for m, wins in by_control.items()},
            "versus_any_control": _paired(winners, set().union(*by_control.values()))}


def _audit_split(report, row):
    board = FreeCellGame(seed=row["seed"])
    trial, retry = row["split"], row["retries"]
    primary = row["primary"]
    selected = None if retry[RESUME] is None else move_from_dict(retry[RESUME]["opening"])
    fused = move_from_dict(retry[RESTART]["opening"])
    same = selected == fused
    stages = trial["stages"]

    def check(method, move, limit, prior):
        return _check_retry(report, row["seed"], stages[method], move, _child(board, move), limit, prior, primary["total_expanded_nodes"])

    if selected is None:
        expected = {RESTART}
        won, extra = check(RESTART, fused, FALLBACK_NODES, 0)
        allocated = FALLBACK_NODES
    else:
        expected = {RESUME}
        allocated = FALLBACK_NODES if same else SHARES[0]
        won, extra = check(RESUME, selected, primary["node_limit"] + allocated, primary["expanded_nodes"])
        if not same and not won:
            expected.add(RESTART)
            won, more = check(RESTART, fused, SHARES[1], 0)
            extra += more
            allocated += SHARES[1]
    if (set(stages) != expected or trial["same_opening"] != same
            or (trial["solved"], trial["extra_expanded_nodes"], trial["additional_nodes_allocated"]) != (won, extra, allocated)
            or allocated > FALLBACK_NODES):
        raise ValueError("the split stages or additional budgets differ from the independent search")
    return won, extra, allocated


def audit(report, data, routing):
    primary, primary_expanded, routes = [], 0, Counter()
    attempts = {method: [] for method in BASELINES}
    splits, traces = [], set()
    for row in data["cases"]:
        seed = row["seed"]
        solved, total, checked = _audit_case(report, row, routing)
        routes[row["route"]] += 1
        primary_expanded += total
        if solved:
            primary.append(seed)
            traces.add(row["primary"]["trace"]["path"])
        for method, (won, extra) in checked.items():
            attempts[method].append((seed, won, extra))
            if won:
                traces.add(row["retries"][method]["outcome"]["trace"]["path"])
        if bool(row["retries"]) != (row["split"] is not None):
            raise ValueError("the fixed split did not trigger on the same model-branch failures")
        if row["split"] is not None:
            won, extra, allocated = _audit_split(report, row)
            splits.append((seed, won, extra, allocated))
            traces.update(entry["outcome"]["trace"]["path"] for entry in row["split"]["stages"].values() if entry["outcome"]["solved"])
    summary = data["summary"]
    control = summary["controls"]
    if (primary, primary_expanded) != (control["primary_solved_seeds"], control["primary_expanded_nodes"]):
        raise ValueError("the primary totals did not reproduce")
    for name, entries in attempts.items():
        wins = [seed for seed, won, _ in entries if won]
        extra = sum(cost for _, _, cost in entries)
        if control["retries"][name] != {"attempted_seeds": [seed for seed, _, _ in entries], "additional_wins": wins,
                                       "solved": len(primary) + len(wins), "extra_expanded_nodes": extra,
                                       "total_expanded_nodes": primary_expanded + extra}:
            raise ValueError("the control retry totals did not reproduce")
    candidate = summary["split"]
    expected = {"attempted_seeds": [seed for seed, _, _, _ in splits], "additional_wins": [seed for seed, won, _, _ in splits if won],
                "extra_expanded_nodes": sum(cost for _, _, cost, _ in splits), "additional_nodes_allocated": sum(cap for _, _, _, cap in splits)}
    if any(candidate[k] != v for k, v in expected.items()) or _summary(data["cases"]) != summary:
        raise ValueError("the fixed split totals or paired win counts did not reproduce")
    return {"primary_searches_checked": len(data["cases"]), "routes": dict(routes),
            "control_outcomes_checked": {method: len(entries) for method, entries in attempts.items()},
            "split_outcomes_checked": len(splits), "exact_winning_traces": len(traces)}


def run(verification, output):
    window, count, refs = _inputs(verification, output / "comparison.json")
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
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "primary_candidate": CANDIDATE,
            "prior_archived_deals_verified": count, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified historical retry split calibration")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening retry split validation failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
