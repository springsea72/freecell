"""Label all legal openings and shortlist pauses at the live 1,080-node cap."""

import argparse
from math import isclose
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_model_branch_successors import _cause
from benchmarks.analyze_selected_opening_continuation_failures import _coverage
from benchmarks.build_opening_pause_budget_extension import _partition_summary
from benchmarks.build_opening_pause_budget_labels import SETTINGS as SNAPSHOT_SETTINGS, TARGET_NODES, VERSION, _measure_shortlist
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_other_finalist_split import (
    REPLICATION_DEALS, SETTINGS as HOLDOUT_SETTINGS, _check_pooled, _first_holdout, _inputs as _calibration_inputs,
    _replication_plan, _summary as _holdout_summary,
)
from benchmarks.validate_selected_opening_continuation import _reproduce_primary
from benchmarks.validate_selected_retry_budget import _winning_traces
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, SECOND_PROBE_NODES


RESERVED = list(range(7201, 7251))
SOURCE_DEALS = list(range(7101, 7201))
SETTINGS = {**SNAPSHOT_SETTINGS, "label_all_legal_coordinates": True, "second_probe_snapshots": "all_shortlist_coordinates",
            "actual_production_scores": "shortlist_first_probe_and_promoted_second_probe",
            "finalist_slots": ADVANCE, "branch_nodes": FALLBACK_NODES}


def _inputs(verification, target):
    path, holdout, archive = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    first_proof, _ = read_file_reference(path, holdout["inputs"]["first_holdout"]["verification"])
    calibration, _ = read_file_reference(path, holdout["inputs"]["calibration"]["verification"])
    _, window, controls, count, refs = _calibration_inputs(calibration, target)
    earlier, refs["first_holdout"] = _first_holdout(first_proof, target, refs, count)
    count = _replication_plan(target, refs, count)
    actual = {key: (_reference(*read_file_reference(path, ref), target) if "path" in ref else
                    {name: _reference(*read_file_reference(path, link), target) for name, link in ref.items()})
              for key, ref in holdout["inputs"].items()}
    rows = holdout["cases"]
    joined = earlier["cases"] + rows
    traces = _winning_traces(rows)
    if (holdout["settings"] != HOLDOUT_SETTINGS or actual != refs or [row["seed"] for row in rows] != REPLICATION_DEALS
            or holdout["deals"] != REPLICATION_DEALS or holdout["pooled_deals"] != SOURCE_DEALS
            or [row["seed"] for row in joined] != SOURCE_DEALS or holdout["historical_deals_isolated"] != count
            or holdout["first_summary"] != earlier["summary"] or holdout["summary"] != _holdout_summary(rows)
            or holdout["pooled_summary"] != _holdout_summary(joined) or proof["pooled_summary_independently_recounted"] is not True
            or proof["partition_seed_disjointness_verified"] is not True or proof["pooled_policy_outcomes_recounted"] != 400
            or holdout["exact_replayed_holdout_traces"] != len(traces) or proof["exact_replayed_holdout_traces"] != len(traces)
            or holdout["historical_controls"] != earlier["historical_controls"]
            or [r["seed"] for r in holdout["historical_controls"]] != list(controls)):
        raise ValueError("expected the independently reproduced 100-deal split retry comparison")
    _check_pooled(earlier["summary"], holdout["summary"], holdout["pooled_summary"])
    for trace in traces.values():
        read_file_reference(path, trace)

    manifest, raw = read_file_reference(target, refs["frozen_manifest"])
    held = set(RESERVED)
    metadata, evidence = read_file_reference(target, refs["holdout"]["report"])
    splits = json.loads(evidence)["splits"]
    if (held & set(range(3751, 3751 + count + len(rows)))
            or (set(SOURCE_DEALS) | held).intersection(splits["readout_training_deals"] + splits["readout_review_deals"])):
        raise ValueError("the source or reserved deals intersect a training or review split")
    _check_model_splits(manifest, raw, set(SOURCE_DEALS) | held)
    first_path, _ = read_file_reference(target, refs["first_holdout"]["report"])
    selected = [(source, row) for source, group in ((first_path, earlier["cases"]), (path, rows))
                for row in group if row["route"] == "model_branch"]
    if len(selected) != 13 or sum(row["primary"]["solved"] for _, row in selected) != 2:
        raise ValueError("expected 13 model branches including the two baseline wins")
    return window, selected, {"replication": archive, "first_holdout": refs["first_holdout"],
                              "window": refs["window"], "frozen_manifest": refs["frozen_manifest"],
                              "readout_split_source": _reference(metadata, evidence, target)}


def _attach_live_scores(labels, trial):
    by_index = {row["index"]: row for row in labels}
    for budget, attempts in ((FIRST_PROBE_NODES, trial["first_attempts"]), (SECOND_PROBE_NODES, trial["second_attempts"])):
        cap = str(budget)
        for attempt in attempts:
            label = by_index[attempt["index"]]
            snapshot, pending = label["snapshots"][cap], attempt["pending"]
            if label["probes"][cap] != attempt["probe"] or (snapshot is None) != (pending is None):
                raise ValueError("the separately observed probe differs from the production queue")
            if pending is None:
                continue
            if any(snapshot[key] != value for key, value in pending.items() if key != "value"):
                raise ValueError("the snapshot has different coordinates or board identity")
            if not isclose(snapshot["frozen_value"], pending["value"], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("the stored snapshot has a different frozen value")
            snapshot["production_frozen_value"] = pending["value"]


def _measure(source, row, routing, models, output):
    seed, primary = row["seed"], row["primary"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, row["first_stage"], primary)
    value, scorer, torch = models
    choices = _shortlist(board, value, scorer, torch)
    trial, result, position = _search_two_stage(choices, value, torch)
    shortlist = [identity for identity, _, _ in choices]
    promoted = [item["index"] for item in trial["second_attempts"]]
    if (position is None or choices[position][1] != branch.opening_move or result != branch.result
            or trial["phase"] != "continuation" or trial["selected_limit"] != TARGET_NODES
            or trial["branch_expanded_nodes"] != branch.expanded_nodes or trial["total_node_limit"] != FALLBACK_NODES
            or len(shortlist) != OPENING_CANDIDATE_LIMIT or len(promoted) != ADVANCE):
        raise ValueError("the frozen timing, shortlist, or selected queue did not reproduce")

    scan = _measure_successors(seed, board, board.generate_legal_moves(), output, budget=TARGET_NODES)
    entries = {item["index"]: item for item in scan["successors"]}

    def check_outcome(identity, outcome):
        fixed = entries[identity["index"]]
        if any(fixed[key] != identity[key] for key in ("move", "symmetry_class")):
            raise ValueError("a shortlist label does not match the all-coordinate scan")
        _check_result(outcome, fixed["outcome"])

    labels = _measure_shortlist(seed, choices, value, torch, output, check_outcome)
    if any(label["outcome"] != entries[label["index"]]["outcome"] for label in labels):
        raise ValueError("the retained probe queue differs from its fixed-budget result or trace")
    _attach_live_scores(labels, trial)
    selected, fused = trial["selected_index"], shortlist[0]["index"]
    first_cost = primary["total_expanded_nodes"] - branch.expanded_nodes
    _check_cli_outcome(source, output, primary, entries[selected], first_cost, total_expanded=branch.expanded_nodes)
    coverage = _coverage(scan, shortlist, promoted, selected, fused)
    if coverage["selected_coordinate_wins"] != primary["solved"]:
        raise ValueError("the all-coordinate label differs from the baseline result")
    cause = "baseline_solved" if primary["solved"] else _cause(scan, coverage)
    return {"seed": seed, "baseline_solved": primary["solved"], "first_stage_expanded_nodes": first_cost,
            "shortlist": shortlist, "two_stage": trial, "promoted_indices": promoted, "selected_index": selected,
            "scan": scan, "coverage": coverage, "first_missed_stage": cause}, labels


def _summary(rows, labels):
    stages = ("baseline_solved", "no_win_at_cap", "outside_shortlist", "not_promoted", "not_selected")
    coverage = ("shortlisted_winning_indices", "promoted_winning_indices", "selected_coordinate_wins")
    buckets = {stage: [row["seed"] for row in rows if row["first_missed_stage"] == stage] for stage in stages}
    if sum(map(len, buckets.values())) != len(rows):
        raise ValueError("the fixed-budget coverage did not classify every deal")
    return {"model_branches": len(rows), "legal_coordinates": sum(len(row["scan"]["successors"]) for row in rows),
            "winning_coordinates": sum(len(row["scan"]["solving_indices"]) for row in rows),
            "winning_classes": sum(row["scan"]["solving_symmetry_classes"] for row in rows),
            "recoverable_seeds": [row["seed"] for row in rows if row["scan"]["solving_indices"]],
            "coverage_seeds": {key: [row["seed"] for row in rows if row["coverage"][key]] for key in coverage},
            "first_missed_stage": buckets, "shortlist_labels": _partition_summary(labels)}


def run(verification, output):
    target = output / "successors.json"
    window, cases, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    models = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows, labels = [], []
    for source, case in cases:
        try:
            row, data = _measure(source, case, routing, models, output)
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        rows.append(row)
        labels.extend(data)
        print(f"labeled {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    label_path = output / "candidate_pauses.jsonl"
    write_jsonl(label_path, labels)
    return {"version": VERSION, "inputs": refs, "settings": SETTINGS, "source_deals": SOURCE_DEALS,
            "deals": [row["seed"] for row in rows], "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows, labels),
            "candidate_pause_labels": _reference(label_path, label_path.read_bytes(), target)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 7151–7200 replication and pooled 100-deal comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched opening label scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
