"""Capture fixed-budget labels on an additional, explicitly training-only deal range."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_continuation_splits as previous
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, OpeningBranchResult, tail_peak_improved
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


staged, current = previous.staged, previous.current
snapshots = current.labels.snapshots
splits = staged.same.short.splits
DEALS = list(range(9001, 9201))
STAGES, CAP = (40, 120), previous.CAP
TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
DATASET = "shortlist_labels.jsonl"
SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL_NODES, "tail_expansions": FUSION_TAIL_EXPANSIONS,
            "stages": list(STAGES), "fixed_finalist_nodes": CAP, "shortlist_width": OPENING_CANDIDATE_LIMIT,
            "promotion_width": staged.WIDTH, "representative": "rightmost_free_cell", "depth": PROBE_DEPTH,
            "candidate_scope": "all_original_shortlists_on_root_pauses", "partition": "training_only"}


def _inputs(proof, target):
    path, prior, evidence = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    if prior["settings"] != previous.SETTINGS or receipt["reserved_deals_used"] is not False:
        raise ValueError("expected the verified same-budget continuation comparison")
    staged_proof, _ = read_file_reference(path, prior["inputs"]["staged_comparison"]["verification"])
    groups, reserved, refs = current.labels._cases(staged_proof, target)
    staged_path, staged_raw = read_file_reference(path, prior["inputs"]["staged_comparison"]["report"])
    audit, raw = read_file_reference(staged_path, json.loads(staged_raw)["inputs"]["verified_fresh_shortlist_audit"]["report"])
    holdout, raw = read_file_reference(audit, json.loads(raw)["inputs"]["independent_holdout"]["report"])
    split = json.loads(raw)["splits"]
    prior_seeds = {row["seed"] for _, rows in groups.values() for row in rows}
    previous_training = set().union(*map(set, split.values()))
    if (reserved != prior["reserved_validation_deals"] or set(DEALS) & (prior_seeds | previous_training | set(reserved))
            or max(prior_seeds | previous_training) >= DEALS[0]):
        raise ValueError("the new training cohort overlaps a prior fit, review, or reservation")
    runtime = groups[staged.GROUPS[-1]][0]
    window = runtime[0].input_paths[1]
    manifest, manifest_raw = read_file_reference(window, json.loads(window.read_bytes())["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, manifest_raw, set(DEALS) | set(reserved))
    return runtime, reserved, {"prior_budget_comparison": evidence, **refs,
                               "prior_fitting_splits": _reference(holdout, raw, target),
                               "frozen_manifest": _reference(manifest, manifest_raw, target)}


def _root(board, *, fixed):
    stats = FoundationStats()
    if fixed:
        first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    else:
        first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    stage = splits._first_stage(first, stats.peak_cards, stats.first_peak_expansion)
    if first.reason != "max_nodes_exceeded":
        return first, stage, "first_stage", first
    if tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=FUSION_TAIL_EXPANSIONS):
        continued = solve(board, TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True) if fixed else queue.resume(TOTAL_NODES)
        return first, stage, "continuation", continued
    return first, stage, "model_branch", None


def _candidates(seed, choices, model, readout, search, output, *, fixed, stages=STAGES):
    value, torch, heads = model
    pending = {str(stage): [] for stage in stages}
    rows = []
    for position, choice in enumerate(choices):
        probes, result = snapshots._measure_pauses(choice.board, fixed=fixed, stages=stages, cap=CAP)
        outcome = _result_fields(result)
        if result.solved:
            trace = output / "traces" / f"seed_{seed:06d}" / f"index_{choice.index}_{CAP}.json"
            outcome = _result(result, trace, output, seed, CAP, PROBE_DEPTH, prefix=(choice.move,))
        row = {"seed": seed, "index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class,
               "probe_order": position + 1, "snapshots": {}, "probes": {}, "outcomes": {str(CAP): outcome}}
        for stage, (node, source, probe) in zip(pending, probes, strict=True):
            row["snapshots"][stage] = snapshots._snapshot(snapshots._pending_record(node, source), node, probe)
            row["probes"][stage] = _result_fields(probe)
            if node is not None:
                pending[stage].append((position, node))
        rows.append(row)
    for stage, entries in pending.items():
        snapshots._assign_values(rows, entries, stage, value, torch)
        if stage in (str(FIRST_PROBE_NODES), str(STAGES[0])):
            weights = heads[stage] if stage == str(FIRST_PROBE_NODES) else readout
            scores = score_pending_openings_with_readout([node for _, node in entries], value, torch, weights)
            for (index, _), score in zip(entries, scores, strict=True):
                rows[index]["snapshots"][stage]["learned_value"] = score
    if search.chosen is not None:
        row = rows[search.chosen]
        terminal = row["outcomes"][str(CAP)] if search.phase == "continuation" else _result_fields(
            solve(choices[search.chosen].board, search.limit, PROBE_DEPTH, collapse_symmetries=True))
        _check_result(search.result, terminal)
    for attempt in search.second:
        _check_result(attempt.result, rows[attempt.position]["probes"][str(STAGES[-1])])
    return rows


def _case(seed, runtime, output, *, fixed):
    board = FreeCellGame(seed=seed)
    root, stage, route, actual = _root(board, fixed=fixed)
    row = {"seed": seed, "route": route, "first_stage": stage, "root": _result_fields(root),
           "route_outcome": None if actual is None else _result_fields(actual)}
    if root.reason != "max_nodes_exceeded":
        return row, []
    routing, model, readout = runtime
    value, torch, _ = model
    choices = staged.same.short.reps._rightmost_choices(board, *routing._opening_models())
    run = ranks._search(model, readout, {}, second_probe_nodes=STAGES[-1])
    search = run((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch))
    probes = splits._describe_probes(choices, search)
    if search.phase == "continuation" and (search.limit, search.spent) != (CAP, FALLBACK_NODES):
        raise ValueError(f"seed {seed} changed the normal 910-node continuation cap")
    if search.chosen is None:
        row["methods"] = {staged.BASELINE: {"probes": probes, "outcome": {"solved": False, "opening_probe_phase": search.phase}}}
    else:
        choice = choices[search.chosen]
        branch = OpeningBranchResult(search.result, choice.move, search.phase, search.spent, search.limit, search.expanded)
        arm = {"probes": probes, "outcome": splits._opening_outcome(branch, root.expanded_nodes)}
        row["methods"] = {staged.BASELINE: arm}
        if route == "model_branch":
            row["route_outcome"] = _result_fields(search.result)
    row["continued_root_solved"] = actual.solved if route == "continuation" else False
    return row, _candidates(seed, choices, model, readout, search, output, fixed=fixed)


def _inventory(groups, rows):
    by_seed = {row["seed"]: row for row in rows}
    summary = {"route_counts": dict(Counter(row["route"] for row in rows)),
               "actual_winning_seeds": [row["seed"] for row in rows if (row["route_outcome"] or {}).get("solved")],
               "paused_seeds": list(groups)}
    for name in ("shortlist", "finalists"):
        candidates, pairs, all_winners, usable_count = {}, {}, {}, 0
        for seed, group in groups.items():
            if name == "finalists":
                arm = by_seed[seed]["methods"][staged.BASELINE]
                if arm["outcome"]["opening_probe_phase"] != "continuation":
                    continue
                selected = [entry["opening_index"] for entry in arm["probes"]["second_attempts"]]
                group = [row for row in group if row["index"] in selected]
            candidates[seed] = len(group)
            all_winners[seed] = sum(row["outcomes"][str(CAP)]["solved"] for row in group)
            usable = [row for row in group if all(row["snapshots"][str(stage)] is not None for stage in STAGES)]
            wins = sum(row["outcomes"][str(CAP)]["solved"] for row in usable)
            pairs[seed] = wins * (len(usable) - wins)
            usable_count += len(usable)
        summary[name] = {"deals": list(candidates), "candidates": sum(candidates.values()), "both_pauses": usable_count,
                         "winnable_seeds": [seed for seed, wins in all_winners.items() if wins],
                         "winning_candidates": sum(all_winners.values()), "pair_seeds": [seed for seed, count in pairs.items() if count],
                         "pairs": sum(pairs.values()), "pairs_by_seed": pairs}
    return summary


def _run(verification, output, *, fixed=False):
    target = output / "comparison.json"
    runtime, reserved, refs = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=fixed)
    rows, groups = [], {}
    for number, seed in enumerate(DEALS, 1):
        row, group = _case(seed, runtime, output, fixed=fixed)
        rows.append(row)
        if group:
            groups[seed] = group
        if number % 25 == 0:
            print(f"collected eight-candidate labels and root routes for {number}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    labels = output / DATASET
    write_jsonl(labels, (row for group in groups.values() for row in group))
    return {"inputs": refs, "settings": SETTINGS, "training_only_deals": DEALS, "reserved_validation_deals": reserved,
            "summary": _inventory(groups, rows), "cases": rows, "labels": _reference(labels, labels.read_bytes(), target)}


def _verify(comparison, copy, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, copy) or copy.read_bytes() != raw:
        raise ValueError("expected independent byte-identical new training comparisons")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["prior_budget_comparison"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        folder = Path(location)
        rebuilt = _run(proof, folder, fixed=True)
        write_json(folder / comparison.name, rebuilt)
        files = {Path(DATASET), Path(comparison.name), *(p.relative_to(folder) for p in (folder / "traces").rglob("*.json"))}
        for root in (comparison.parent, copy.parent):
            if {p.relative_to(root) for p in (root / "traces").rglob("*.json")} != {p for p in files if p.parts[0] == "traces"}:
                raise ValueError("winning trace inventory differs from the independent scans")
        for path in files:
            primary, twin = comparison.parent / path, copy.parent / path
            if same_file_path(primary, twin) or primary.read_bytes() != twin.read_bytes() or primary.read_bytes() != (folder / path).read_bytes():
                raise ValueError(f"independent fixed queries changed the new training artifact {path}")
    candidates = saved["summary"]["shortlist"]["candidates"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "training_reservation_disjointness_verified": True, "first_stage_routes_reproduced": len(DEALS),
            "terminal_labels_reproduced": candidates, "pause_limits_reproduced": candidates * len(STAGES),
            "winning_traces_exact_replayed": sum(p.parts[0] == "traces" for p in files), "byte_identical_files": len(files)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, item) for item in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"training label collection failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
