"""Compare two and three opening finalists on 50 verified historical branch deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_pause_extension_successors import (
    SETTINGS as SCAN_SETTINGS, _inputs as _holdout_inputs, _summary as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.train_opening_pause_budget_values import _partition
from benchmarks.validate_opening_pause_extension_holdout import SETTINGS as HOLDOUT_SETTINGS
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES
from solver import solve


BASELINE = "top_two"
CANDIDATE = "top_three"
ADVANCES = {BASELINE: ADVANCE, CANDIDATE: 3}
CAPS = {name: FALLBACK_NODES - FIRST_PROBE_NODES * OPENING_CANDIDATE_LIMIT
        - (SECOND_PROBE_NODES - FIRST_PROBE_NODES) * count + SECOND_PROBE_NODES for name, count in ADVANCES.items()}
RESERVED = list(range(5951, 6001))
SETTINGS = {**HOLDOUT_SETTINGS, "methods": list(ADVANCES), "scores": HOLDOUT_SETTINGS["scores"]["frozen_both"],
            "two_stage": {**HOLDOUT_SETTINGS["two_stage"], "advance": ADVANCES}, "final_caps": CAPS}
CAUSES = ("solved", "no_shortlist_win_at_1080", "not_advanced_at_1080", "lost_to_smaller_final_cap", "ranked_out_at_final_cap")


def _inputs(verification, target, torch):
    scan_path, scan, scan_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    scan_proof = json.loads(verification.read_bytes())
    holdout_verification, _ = read_file_reference(scan_path, scan["inputs"]["holdout"]["verification"])
    source, later, value, scorer, _, holdout_refs = _holdout_inputs(holdout_verification, target, torch)
    for name, ref in scan["inputs"]["holdout"].items():
        if _reference(*read_file_reference(scan_path, ref), target) != holdout_refs[name]:
            raise ValueError("the opening scan and branch holdout reference different evidence")
    scanned = scan["cases"]
    if (scan["settings"] != SCAN_SETTINGS or scan["summary"] != _scan_summary(scanned)
            or scan["deals"] != scan_proof["trigger_seeds"] or scan["deals"] != [case["seed"] for case in scanned]
            or scan["deals"] != [case["seed"] for case in later] or scan_proof["byte_identical_reproduction"] is not True):
        raise ValueError("the latest opening scan does not match the live branch triggers")

    holdout = json.loads(source.read_bytes())
    label_refs = holdout["inputs"]["extension_labels"]
    manifest_path, raw = read_file_reference(source, label_refs["manifest"])
    label_verification, verification_raw = read_file_reference(source, label_refs["verification"])
    if _reference(*read_file_reference(label_verification, json.loads(verification_raw)["manifest"]), target) != _reference(manifest_path, raw, target):
        raise ValueError("the branch labels do not match their verification")
    manifest = json.loads(raw)
    _, terminal, terminal_refs = _linked_archive(manifest_path, manifest["inputs"]["terminal_holdout"], target, summary_key=SUMMARY_KEY)
    earlier = {seed: deal["rows"] for name in ("training", "review")
               for seed, deal in _partition(name, manifest_path, manifest, value, torch).items()}
    if (list(earlier) != terminal["pooled_summary"]["triggered_seeds"] or terminal["pooled_deals"] != list(range(5601, 5901))
            or len(earlier) != 43 or len(later) != 7 or set(earlier).intersection(scan["deals"])
            or set(RESERVED).intersection([*earlier, *scan["deals"]])):
        raise ValueError("the historical branch cohort is incomplete or overlaps reserved deals")
    refs = {"opening_scan": scan_refs, "holdout": holdout_refs, "pooled_cli": terminal_refs,
            "pause_labels": {name: _reference(*read_file_reference(source, ref), target) for name, ref in label_refs.items()}}
    baseline_wins = (terminal["pooled_summary"]["methods"]["frozen_both"]["branch_wins"]
                     + holdout["summary"]["methods"]["frozen_both"]["branch_wins"])
    cases = [(seed, manifest_path, labels, None) for seed, labels in earlier.items()]
    for case, full in zip(later, scanned, strict=True):
        labels = case["coverage"]["by_budget"][str(CAPS[BASELINE])]
        if [entry["index"] for entry in labels] != [entry["index"] for entry in full["shortlist"]]:
            raise ValueError("the latest shortlist differs from the full scan")
        cases.append((case["seed"], source, labels, case["methods"]["frozen_both"]))
    return cases, baseline_wins, value, scorer, refs


def _diagnosis(won, shortlisted, advanced_at_1080, advanced_at_cap):
    if won:
        return "solved"
    if not shortlisted:
        return "no_shortlist_win_at_1080"
    if not advanced_at_1080:
        return "not_advanced_at_1080"
    return "ranked_out_at_final_cap" if advanced_at_cap else "lost_to_smaller_final_cap"


def _measure(seed, source, labels, archived_trial, value, scorer, torch, output):
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    shortlist = [identity for identity, _, _ in choices]
    if (len(shortlist) != OPENING_CANDIDATE_LIMIT
            or any(identity != {key: label[key] for key in identity} for identity, label in zip(shortlist, labels, strict=True))):
        raise ValueError("the live and archived shortlists differ")
    coverage = {name: {identity["index"]: solve(board, CAPS[name], PROBE_DEPTH, collapse_symmetries=True)
                       for identity, _, board in choices} for name in ADVANCES}
    for label in labels:
        _check_result(coverage[BASELINE][label["index"]], label["outcome"])
    for index, result in coverage[CANDIDATE].items():
        if result.solved and result != coverage[BASELINE][index]:
            raise ValueError("the two final caps disagree on a common winning path")

    methods = {}
    first_attempts = None
    moves = {identity["index"]: move for identity, move, _ in choices}
    old_wins = [index for index, result in coverage[BASELINE].items() if result.solved]
    for name, count in ADVANCES.items():
        trial, result, _ = _search_two_stage(choices, value, torch, advance=count)
        if (trial["phase"] != "continuation" or trial["total_node_limit"] != FALLBACK_NODES
                or trial["selected_limit"] != CAPS[name] or len(trial["second_attempts"]) != count):
            raise ValueError("the finalists did not use the fixed allocation")
        first = trial.pop("first_attempts")
        if first_attempts is None:
            first_attempts = first
        if first != first_attempts:
            raise ValueError("changing the number of finalists changed the first probes")
        order = [entry["index"] for entry in sorted(first, key=lambda entry: -entry["pending"]["value"])]
        if [entry["index"] for entry in trial["second_attempts"]] != order[:count]:
            raise ValueError("the finalists differ from the frozen first-probe order")
        chosen = trial["selected_index"]
        if result != coverage[name][chosen]:
            raise ValueError("resuming the selected queue differs from a fresh search")
        if name == BASELINE and archived_trial is not None:
            if first != archived_trial["first_attempts"] or any(archived_trial[key] != field for key, field in trial.items()):
                raise ValueError("the two-finalist arm differs from the latest verified baseline")
        trace_path = output / "traces" / f"seed_{seed:06d}" / f"{name}.json"
        outcome = _result(result, trace_path, output, seed, CAPS[name], PROBE_DEPTH, prefix=(moves[chosen],))
        if name == BASELINE and result.solved:
            archived = next(label["outcome"] for label in labels if label["index"] == chosen)
            if trace_path.read_bytes() != read_file_reference(source, archived["trace"])[1]:
                raise ValueError("the baseline winning path differs from the verified label")
        shortlisted = [index for index, direct in coverage[name].items() if direct.solved]
        advanced_at_1080 = [index for index in order[:count] if index in old_wins]
        advanced_at_cap = [index for index in order[:count] if index in shortlisted]
        methods[name] = {**trial, "outcome": outcome, "shortlist_winning_indices": shortlisted,
                         "advanced_winning_indices_at_1080": advanced_at_1080, "advanced_winning_indices": advanced_at_cap,
                         "diagnosis": _diagnosis(result.solved, old_wins, advanced_at_1080, advanced_at_cap)}
    return {"seed": seed, "shortlist": shortlist, "first_attempts": first_attempts, "first_probe_order": order,
            "fixed_cap_searches": {name: {index: _result_fields(result) for index, result in cases.items()}
                                   for name, cases in coverage.items()}, "methods": methods}


def _summary(rows):
    methods = {}
    for name in ADVANCES:
        trials = [(row["seed"], row["methods"][name]) for row in rows]
        methods[name] = {
            "winning_seeds": [seed for seed, row in trials if row["solved"]],
            "shortlist_covered_seeds": [seed for seed, row in trials if row["shortlist_winning_indices"]],
            "advanced_covered_seeds": [seed for seed, row in trials if row["advanced_winning_indices"]],
            "branch_expanded_nodes": sum(row["branch_expanded_nodes"] for _, row in trials),
            "by_diagnosis": {reason: [seed for seed, row in trials if row["diagnosis"] == reason] for reason in CAUSES},
        }
    old, new = (set(methods[name]["winning_seeds"]) for name in ADVANCES)
    losses = old - new
    return {"deals": len(rows), "methods": methods, "added_wins": sorted(new - old), "lost_wins": sorted(losses),
            "lost_baseline_choices_at_1050": [row["seed"] for row in rows if row["seed"] in losses
                and row["methods"][BASELINE]["selected_index"] not in row["methods"][CANDIDATE]["shortlist_winning_indices"]],
            "changed_choices_on_lost_wins": [row["seed"] for row in rows if row["seed"] in losses
                and row["methods"][BASELINE]["selected_index"] != row["methods"][CANDIDATE]["selected_index"]]}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases, winners, value, scorer, refs = _inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed, source, labels, archived_trial in cases:
        try:
            rows.append(_measure(seed, source, labels, archived_trial, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    summary = _summary(rows)
    if summary["methods"][BASELINE]["winning_seeds"] != winners:
        raise ValueError("the two-finalist wins differ from the historical CLI and holdout")
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": summary}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 5901–5950 opening scan")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening finalist count comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
