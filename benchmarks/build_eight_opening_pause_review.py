"""Record 20- and 50-node pauses for every shortlisted opening on 8301–8400."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_original_leader_holdout_successors as later
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import analyze_two_finalist_gate_holdout_successors as earlier
from benchmarks import build_two_finalist_pause_labels as recent
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.build_opening_pause_budget_labels import _snapshot
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json, write_jsonl
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, paused_opening_node
from solver import solve, solve_with_continuation
from trace_io import move_to_dict


STAGES = (FIRST_PROBE_NODES, SECOND_PROBE_NODES)
DEALS = earlier.holdout.DEALS + later.holdout.DEALS
RESERVED = later.holdout.RESERVED
CAP = int(scan.LOW)
DATASET = "shortlist_pauses.jsonl"
SETTINGS = {"probe_limits": list(STAGES), "target_nodes": CAP, "candidate_limit": OPENING_CANDIDATE_LIMIT,
            "branch_nodes": FALLBACK_NODES, "all_deep_final_cap": FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - 1) * SECOND_PROBE_NODES,
            "depth": PROBE_DEPTH, "collapse_symmetries": True, "score": "frozen", "tie_break": "original_shortlist_order",
            "unit_of_partition": "deal_seed", "partition": "observed_review", "scope": "all_original_shortlist_openings"}


def _inputs(first, second, target):
    cases, refs, routings = [], {}, []
    specifications = (("first_scan", first, earlier, "score_gate_holdout"),
                      ("second_scan", second, later, "original_leader_holdout"))
    for name, verification, module, archive_key in specifications:
        source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
        proof = read_file_reference(source, report["inputs"][archive_key]["verification"])[0]
        result = module._inputs(proof, source)
        routing, branches, prior_refs = result[1], result[-2], result[-1]
        rows = report["cases"]
        receipt = json.loads(verification.read_bytes())
        summary = module._summary(rows)
        if (report["inputs"] != prior_refs or report["settings"] != module.SETTINGS or report["source_deals"] != module.holdout.DEALS
                or report["reserved_validation_deals"] != module.holdout.RESERVED or report["summary"] != summary
                or [row["seed"] for row in rows] != [row["seed"] for row in branches] or receipt["byte_identical_reproduction"] is not True
                or receipt["reservation_disjointness_verified"] is not True
                or receipt["fixed_budget_outcomes_reproduced"] != summary["legal_coordinates"] * len(scan.BUDGETS)):
            raise ValueError("expected the verified two-budget scans covering all actual model branches")
        for row, branch in zip(rows, branches, strict=True):
            control = branch["methods"][module.holdout.CONTROL]
            if row["shortlist"] != control["probes"]["shortlist"]:
                raise ValueError("the scan no longer matches the observed frozen shortlist")
            cases.append((source, row, control))
        refs[name] = evidence
        routings.append(routing)
    first_context, second_context = routings
    if (earlier.holdout.RESERVED != later.holdout.DEALS or set(DEALS) & set(RESERVED)
            or any(context.first_probe_readout is not None for context in routings)
            or any(not same_file_path(getattr(first_context, key), getattr(second_context, key))
                   for key in ("value_checkpoint", "action_checkpoint"))):
        raise ValueError("the cohorts overlap the reservation or use different frozen model inputs")
    refs["value_checkpoint"] = _reference(first_context.value_checkpoint, first_context.value_checkpoint.read_bytes(), target)
    return cases, first_context, refs


def _measure_pauses(board, *, fixed, stages=STAGES, cap=CAP):
    observations = []
    pauses = []
    queue = None
    for stage in stages:
        pauses.clear()
        if stage == stages[0] or fixed:
            result, queue = solve_with_continuation(board, stage, PROBE_DEPTH, collapse_symmetries=True,
                                                    on_pause=pauses.append, pause_frontier_limit=1)
        elif queue is not None:
            result = queue.resume(stage, on_pause=pauses.append, pause_frontier_limit=1)
            queue = queue if pauses else None
        node, source = paused_opening_node(result, pauses)
        if (node is not None) != (queue is not None):
            raise ValueError("the observed pause did not match the resumable queue")
        observations.append((node, source, result))
    if cap is None:
        return observations, None
    if fixed:
        final = solve(board, cap, PROBE_DEPTH, collapse_symmetries=True)
    else:
        final = result if queue is None else queue.resume(cap, on_pause=None)
    return observations, final


def _assign_values(labels, pending, budget, value, torch):
    scores = score_pending_openings([node for _, node in pending], value, torch)
    for (position, _), score in zip(pending, scores, strict=True):
        labels[position]["snapshots"][budget]["frozen_value"] = score


def _case(source, archived, control, routing, value, torch, target, *, fixed):
    seed = archived["seed"]
    choices, search, _ = recent._plan(seed, routing, control)
    labels, pending = [], {str(stage): [] for stage in STAGES}
    for position, choice in enumerate(choices):
        identity = {"index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class}
        entry = archived["successors"][choice.index - 1]
        if any(entry[key] != item for key, item in identity.items()):
            raise ValueError("a labeled opening changed its legal coordinate or symmetry class")
        observations, final = _measure_pauses(choice.board, fixed=fixed)
        scanned = entry["outcomes"][scan.LOW]
        _check_result(final, scanned)
        outcome = _result_fields(final)
        if final.solved:
            outcome["trace"] = _reference(*read_file_reference(source, scanned["trace"]), target)
        snapshots, probes = {}, {}
        for stage, (node, pause_source, result) in zip(STAGES, observations, strict=True):
            key = str(stage)
            snapshots[key] = _snapshot(_pending_record(node, pause_source), node, result)
            probes[key] = _result_fields(result)
            if node is not None:
                pending[key].append((position, node))
        labels.append({"seed": seed, "probe_order": position + 1, **identity, "snapshots": snapshots, "probes": probes, "outcome": outcome})
    for stage, live_attempts in zip(STAGES, (search.first, search.second), strict=True):
        key = str(stage)
        _assign_values(labels, pending[key], key, value, torch)
        for attempt in live_attempts:
            label = labels[attempt.position]
            snapshot = label["snapshots"][key]
            expected = _snapshot(_pending_record(attempt.pending, attempt.source), attempt.pending, attempt.result)
            same_pause = expected is None if snapshot is None else {k: v for k, v in snapshot.items() if k != "frozen_value"} == expected
            if (not same_pause or label["probes"][key] != _result_fields(attempt.result)
                    or (snapshot is not None and not isclose(snapshot["frozen_value"], attempt.value, abs_tol=1e-6))):
                raise ValueError("the reconstructed pause, score or probe result differs from the verified live branch")
    return labels


def _summary(grouped):
    stages = [str(stage) for stage in STAGES]
    stats = {key: {"snapshots": 0, "best_winner_in_top_one": [], "best_winner_in_top_two": []} for key in stages}
    rows, known_wins = [], []
    for labels in grouped:
        seed = labels[0]["seed"]
        winners = [label["index"] for label in labels if label["outcome"]["solved"]]
        if winners:
            known_wins.append(seed)
        details = {}
        for key in stages:
            pending = [label for label in labels if label["snapshots"][key] is not None]
            ranked = sorted(pending, key=lambda label: (-label["snapshots"][key]["frozen_value"], label["probe_order"]))
            ranked_indices = [label["index"] for label in ranked]
            winner_ranks = {str(index): ranked_indices.index(index) + 1 for index in winners if index in ranked_indices}
            early_wins = [label["index"] for label in labels if label["probes"][key]["solved"]]
            stats[key]["snapshots"] += len(pending)
            for depth, field in enumerate(("best_winner_in_top_one", "best_winner_in_top_two"), 1):
                if any(rank <= depth for rank in winner_ranks.values()):
                    stats[key][field].append(seed)
            details[key] = {"ranking": ranked_indices, "winner_ranks": winner_ranks, "probe_wins": early_wins}
        rows.append({"seed": seed, "winning_indices": winners, "stages": details})
    return {"model_branches": len(rows), "candidates": sum(map(len, grouped)),
            "winning_candidates": sum(len(row["winning_indices"]) for row in rows), "recoverable_seeds": known_wins,
            "stages": stats, "cases": rows}


def _collect(cases, routing, target, *, fixed):
    value, _, torch = routing._opening_models()
    grouped = []
    for source, archived, control in cases:
        labels = _case(source, archived, control, routing, value, torch, target, fixed=fixed)
        if len(labels) != OPENING_CANDIDATE_LIMIT:
            raise ValueError("a model branch has an incomplete shortlist")
        grouped.append(labels)
        print(f"checked both pause limits on {len(grouped)}/{len(cases)} observed model branches", file=sys.stderr, flush=True)
    return grouped


def _report(grouped, refs, dataset):
    return {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED,
            "dataset": dataset, "summary": _summary(grouped)}


def run(first, second, output):
    target = output / "comparison.json"
    cases, routing, refs = _inputs(first, second, target)
    output.mkdir(parents=True, exist_ok=False)
    grouped = _collect(cases, routing, target, fixed=False)
    path = output / DATASET
    write_jsonl(path, (label for labels in grouped for label in labels))
    return _report(grouped, refs, _reference(path, path.read_bytes(), target))


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical eight-candidate reports")
    report = json.loads(raw)
    path, dataset = read_file_reference(comparison, report["dataset"])
    copy, copied = read_file_reference(reproduction, report["dataset"])
    if path.resolve() != (comparison.parent / DATASET).resolve() or same_file_path(path, copy) or dataset != copied:
        raise ValueError("the two independent label files differ")
    first, second = (read_file_reference(comparison, report["inputs"][name]["verification"])[0] for name in ("first_scan", "second_scan"))
    cases, routing, refs = _inputs(first, second, comparison)
    grouped = _collect(cases, routing, comparison, fixed=True)
    labels = [label for group in grouped for label in group]
    if (labels != list(iter_jsonl(path, expected_sha256=report["dataset"]["sha256"]))
            or _report(grouped, refs, _reference(path, dataset, comparison)) != report):
        raise ValueError("the fixed-cap pauses, ranks, labels or their cohort do not reproduce")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "byte_identical_dataset": True, "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "model_branch_trials_reproduced": len(cases), "terminal_labels_reproduced": len(labels),
            "snapshots_reproduced": sum(stats["snapshots"] for stats in report["summary"]["stages"].values())}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8301–8350 model-branch scan")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--second-scan", type=Path, help="verified 8351–8400 model-branch scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.second_scan is None):
        parser.error("supply --verification and --second-scan together")
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.second_scan, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"eight-candidate pause review failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
