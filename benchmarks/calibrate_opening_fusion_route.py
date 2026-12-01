"""Compare full-budget routes among two fused classes on four archived holdouts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks import compare_opening_fusion_class_ranks_holdout as fourth
from benchmarks import compare_opening_fusion_tie_rules_holdout as third
from benchmarks import compare_opening_rank_fusion_holdout as first
from benchmarks import replicate_opening_rank_fusion_holdout as second
from benchmarks.compare_initial_branches import _search
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_initial_opening_value_holdout import _opening_children
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from trace_io import move_to_dict, verify_trace


ROUTES = ("fusion_first", "fusion_second", "prefer_action", "prefer_value", "prefer_worst_rank")
METHODS = ("direct", *ROUTES)
PAIRS = {f"{name}_vs_{baseline}": (baseline, name) for name in ROUTES[2:] for baseline in ROUTES[:2]}
COHORTS = (first, second, third, fourth)


def _archive(verification, target, *, summary_key):
    source, data, references = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    if not proof[summary_key]:
        raise ValueError(f"archive summary was not independently verified: {source}")
    return source, data, references


def _linked_archive(container, references, target, *, summary_key="summary_recounted"):
    verification, _ = read_file_reference(container, references["verification"])
    report, payload = read_file_reference(container, references["report"])
    archive = _archive(verification, target, summary_key=summary_key)
    if _reference(report, payload, target) != archive[2]["report"]:
        raise ValueError("linked report and verification name different archives")
    return archive


def _load_inputs(verification, target):
    full_latest = _archive(verification, target, summary_key="summary_independently_recounted")
    latest = _linked_archive(full_latest[0], full_latest[1]["inputs"], target)
    full_prior = _linked_archive(latest[0], latest[1]["inputs"]["opening_scan"], target,
                                 summary_key="summary_independently_recounted")
    prior = _linked_archive(full_prior[0], full_prior[1]["inputs"], target)
    joint = _linked_archive(prior[0], prior[1]["inputs"]["tie_investigation"], target,
                             summary_key="summary_independently_recounted")
    older = [_linked_archive(joint[0], {field: joint[1]["inputs"][f"{name}_{key}"]
                                      for field, key in (("verification", "verification"), ("report", "comparison"))},
                             target) for name in ("first", "second")]
    batches = [*older, prior, latest]

    manifest_path, manifest_data = read_file_reference(latest[0], latest[1]["inputs"]["frozen_manifest"])
    model_ref = _reference(manifest_path, manifest_data, target)
    for cohort, (path, report, _) in zip(COHORTS, batches, strict=True):
        frozen_path, frozen = read_file_reference(path, report["inputs"]["frozen_manifest"])
        summary = _summarize(report["cases"], methods=cohort.METHODS, pairs=cohort.PAIRS)
        if (report["deals"] != cohort.DEALS or [row["seed"] for row in report["cases"]] != cohort.DEALS
                or report["settings"] != cohort.SETTINGS or _reference(frozen_path, frozen, target) != model_ref
                or any(report["summary"][key] != value for key, value in summary.items())):
            raise ValueError(f"archived holdout has a different cohort, model, settings or summary: {path}")
    if joint[1]["settings"] != first.SETTINGS:
        raise ValueError("the tie investigation used a different search protocol")
    for scan, batch in ((full_prior, prior), (full_latest, latest)):
        cases = scan[1]["cases"]
        misses = [row["seed"] for row in batch[1]["cases"] if not row["first_stage"]["solved"]]
        if ([row["seed"] for row in cases] != misses or scan[1]["deals"] != misses
                or scan[1]["settings"]["nodes_per_successor"] != FALLBACK_NODES
                or scan[1]["settings"]["successor_depth"] != INITIAL_DEPTH - 1):
            raise ValueError("full opening scan and comparison cover different budgets or deals")

    supplemental = defaultdict(list)
    for row in [*joint[1]["cases"], joint[1]["missed_value_case"]]:
        for group in row["classes"]:
            supplemental[row["seed"]].extend((joint[0], item) for item in group["coordinates"])
    for path, scan, _ in (full_prior, full_latest):
        for row in scan["cases"]:
            supplemental[row["seed"]].extend((path, item) for item in row["successors"])
    refs = {"cohorts": [batch[2] for batch in batches], "tie_investigation": joint[2], "frozen_manifest": model_ref,
            "full_opening_scans": [full_prior[2], full_latest[2]]}
    return batches, supplemental, refs


def _choose_ranks(order):
    best, second_best = order[:2]
    return {"fusion_first": 1, "fusion_second": 2,
            "prefer_action": 1 if best["action_rank"] <= second_best["action_rank"] else 2,
            "prefer_value": 1 if best["value_rank"] <= second_best["value_rank"] else 2,
            "prefer_worst_rank": 1 if max(best["action_rank"], best["value_rank"])
            <= max(second_best["action_rank"], second_best["value_rank"]) else 2}


def _read_opening(seed, move, sources, target):
    first_outcome = None
    first_trace = None
    evidence = []
    for source, item in sources:
        outcome = item["outcome"]
        if item["move"] != move_to_dict(move):
            raise ValueError("archived branch index has different legal coordinates")
        if first_outcome is not None:
            _check_branch(first_outcome, outcome)
        trace_ref = None
        if outcome["solved"]:
            path, raw = read_file_reference(source, outcome["trace"])
            trace = json.loads(raw)
            if (trace["seed"] != seed or trace["max_nodes"] != FALLBACK_NODES or trace["max_depth"] != INITIAL_DEPTH - 1
                    or trace["search_start_step"] != 1 or trace["moves"] != [item["move"], *outcome["moves"]]
                    or not verify_trace(trace) or (first_trace is not None and raw != first_trace)):
                raise ValueError("archived opening trace differs from verified branch coordinates, budget or path")
            trace_ref = _reference(path, raw, target)
            first_trace = raw
        if first_outcome is None:
            first_outcome = {**outcome, "trace": trace_ref} if trace_ref is not None else outcome
        evidence.append(manifest_file_reference(source, target))
    return first_outcome, evidence


def _measure(source, case, supplemental, output):
    seed = case["seed"]
    methods = {"direct": case["methods"]["direct"]}
    first_stage = {"solved": case["first_stage"]["solved"], "expanded_nodes": case["first_stage"]["expanded_nodes"]}
    if first_stage["solved"]:
        methods.update({name: {**first_stage, "fallback_index": None} for name in ROUTES})
        return {"seed": seed, "first_stage": first_stage, "branches": [], "methods": methods, "selected_ranks": {}}

    board = FreeCellGame(seed=seed)
    legal = board.generate_legal_moves()
    order = case["fusion"]["fused_class_order"]
    groups = case["fusion"]["class_by_opening"]
    available = [(source, item) for item in case["branches"]] + supplemental.get(seed, [])
    if (len(groups) != len(legal) or {row["symmetry_class"] for row in order} != set(groups)
            or len(order) != len(set(groups)) or order != sorted(order, key=lambda row: (
                row["action_rank"] + row["value_rank"], row["action_rank"]))):
        raise ValueError("archived fusion rankings differ from the prescribed class order")
    branches = []
    children = _opening_children(board, legal)
    group_by_key = {}
    actual_groups = [group_by_key.setdefault(symmetric_state_key(child.state_key()), len(group_by_key) + 1)
                     for child in children]
    if actual_groups != groups:
        raise ValueError("archived group assignments differ from the actual successor positions")
    for rank, entry in enumerate(order[:2], 1):
        index = entry["action_representative_index"]
        if not 1 <= index <= len(legal) or groups[index - 1] != entry["symmetry_class"]:
            raise ValueError("archived action representative is outside its opening class")
        move = legal[index - 1]
        sources = [(path, item) for path, item in available if item["index"] == index]
        result, evidence = _read_opening(seed, move, sources, output / "comparison.json")
        if result is None:
            trace = output / "traces" / f"seed_{seed:06d}" / f"move_{index:03d}.json"
            result = _search(seed, children[index - 1], FALLBACK_NODES, INITIAL_DEPTH - 1, trace, output, prefix=(move,))
        branches.append({**entry, "rank": rank, "index": index, "move": move_to_dict(move),
                         "outcome": result, "archive_sources": evidence})
    ranks = _choose_ranks(order)
    for method, rank in ranks.items():
        branch = branches[rank - 1]
        outcome = branch["outcome"]
        methods[method] = {"solved": outcome["solved"], "fallback_index": branch["index"],
                           "expanded_nodes": first_stage["expanded_nodes"] + outcome["expanded_nodes"]}
    return {"seed": seed, "first_stage": first_stage, "branches": branches, "selected_ranks": ranks, "methods": methods}


def _summary(rows):
    summary = _summarize(rows, methods=METHODS, pairs=PAIRS)
    summary["distinct_openings"] = summary.pop("unique_fallback_searches")
    summary["new_opening_searches"] = sum(not branch["archive_sources"] for row in rows for branch in row["branches"])
    return summary


def run(verification, output):
    batches, supplemental, inputs = _load_inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    measured = []
    for source, batch, _ in batches:
        rows = []
        for case in batch["cases"]:
            try:
                rows.append(_measure(source, case, supplemental, output))
            except (KeyError, TypeError, ValueError, OSError, IndexError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
        measured.append(rows)
        print(f"assembled {batch['deals'][0]}–{batch['deals'][-1]}", file=sys.stderr, flush=True)
    selection = _summary([row for batch in measured[:2] for row in batch])
    review = _summary([row for batch in measured[2:] for row in batch])
    selection_order = sorted(ROUTES, key=lambda method: (-selection["methods"][method]["solved"],
                                                        selection["methods"][method]["expanded_nodes"]))
    return {"inputs": inputs, "deals": [row["seed"] for batch in measured for row in batch],
            "settings": {"route_order_if_tied": list(ROUTES), "branch_nodes": FALLBACK_NODES,
                         "selection_deals": [4551, 4650], "review_deals": [4651, 4750]},
            "candidate": selection_order[0], "selection_order": selection_order, "selection": selection, "review": review,
            "cohorts": [{"deals": [rows[0]["seed"], rows[-1]["seed"]], "summary": _summary(rows), "cases": rows}
                        for rows in measured]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4701–4750 full opening scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening fusion route calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
