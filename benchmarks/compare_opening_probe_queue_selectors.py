"""Compare queue selection rules at fixed branch budgets on archived openings."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_shortlist_probe_holdout import (
    DEALS as HOLDOUT_DEALS, DEPTH, DIAGNOSTIC_DEALS, MAX_CANDIDATES, PROBE_NODES, SETTINGS as HOLDOUT_SETTINGS, _shortlist,
)
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.train_opening_budget_values import _load_inputs as _load_labels, _load_partition
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, Suit
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch, state_value_scores_from_output
from policy_features import MOVE_FEATURE_SIZE, state_to_features
from solver import FoundationStats, solve_with_continuation


METHODS = ("foundation_peak", "opening_value", "pending_value")
SETTINGS = {
    "candidate_limit": MAX_CANDIDATES, "probe_nodes": PROBE_NODES, "branch_nodes": FALLBACK_NODES,
    "branch_depth": DEPTH, "collapse_symmetries": True, "search_priority": "default",
    "methods": list(METHODS), "pending_state": "active_before_expansion_else_heap_head_or_active_remainder",
    "pending_value_tie": "probe_order", "selection_order": ["wins_descending", "expanded_nodes_ascending", "method_order"],
    "diagnostic_seeds_excluded": list(DIAGNOSTIC_DEALS),
}


def _inputs(labels_verification, shortlist_verification, target, torch):
    path, manifest, archived, value, scorer, refs = _load_labels(labels_verification, target)
    review = _load_partition("review", path, manifest, archived, value, scorer, torch)
    part, part_raw = read_file_reference(path, manifest["partitions"]["review"]["file"])
    if len(review) != 71 or any(not 4801 <= seed <= 5050 for seed in review):
        raise ValueError("expected the 71 archived review deals")
    holdout_path, holdout, holdout_refs = _archive(shortlist_verification, target, summary_key=SUMMARY_KEY)
    if (holdout["deals"] != HOLDOUT_DEALS or holdout["settings"] != HOLDOUT_SETTINGS
            or [row["seed"] for row in holdout["diagnostics"]] != list(DIAGNOSTIC_DEALS)
            or _reference(*read_file_reference(holdout_path, holdout["inputs"]["frozen_manifest"]), target)
            != refs["frozen_manifest"]):
        raise ValueError("the shortlist holdout uses different deals, models or settings")
    diagnostics = {row["seed"]: row for row in holdout["diagnostics"]}
    return value, scorer, review, diagnostics, {
        **refs, "review_labels": _reference(part, part_raw, target), "shortlist_holdout": holdout_refs,
    }


def _state_dict(key):
    columns, free_cells, home = key

    def card(pair):
        suit, value = pair
        return {"suit": suit, "value": value}

    return {"columns": [list(map(card, col)) for col in columns],
            "free_cells": [None if cell is None else card(cell) for cell in free_cells],
            "home_cells": {suit.name: list(map(card, pile)) for suit, pile in zip(Suit, home, strict=True)}}


def _score_pending(nodes, value, torch):
    if not nodes:
        return []
    features = [state_to_features(_state_dict(node.state_key)) + [0.0] * MOVE_FEATURE_SIZE for node in nodes]
    batch = torch.tensor(features, dtype=torch.float32, device=value.device)
    with torch.inference_mode():
        scores = state_value_scores_from_output(value.model(batch))
        if scores is None:
            raise ValueError("the frozen checkpoint did not return state values")
        values = scores.cpu().tolist()
    if len(values) != len(nodes) or not all(map(isfinite, values)):
        raise ValueError("the frozen checkpoint did not score every pending state")
    return values


def _pause_details(result, pauses):
    if (result.reason == "max_nodes_exceeded") != bool(pauses) or len(pauses) > 1:
        raise ValueError("probe result disagrees with its pause snapshot")
    if not pauses:
        return None, None
    pause = pauses[0]
    if pause.expanded_nodes != result.expanded_nodes:
        raise ValueError("pause does not match the measured probe")
    node, role = pause.active, "active"
    if pause.during_expansion:
        node, role = (pause.frontier[0], "heap_head") if pause.frontier else (pause.active, "active_remainder")
    return node, {"node_id": node.node_id, "depth": node.depth, "source": role,
                  "state_sha256": sha256(json.dumps(node.state_key, separators=(",", ":")).encode()).hexdigest()}


def _start_probe(identity, board, *, probe_nodes=PROBE_NODES, pauses=None):
    stats = FoundationStats()
    if pauses is None:
        pauses = []
    first, queue = solve_with_continuation(
        board, probe_nodes, DEPTH, collapse_symmetries=True, foundation_stats=stats, on_pause=pauses.append,
    )
    if bool(pauses) != (queue is not None):
        raise ValueError("probe result disagrees with its resumable queue")
    node, node_info = _pause_details(first, pauses)
    return {**identity, "peak": stats.peak_cards, "first_peak_expansion": stats.first_peak_expansion,
            "pending": node_info, "probe": _result_fields(first)}, first, queue, node


def _add_pending_scores(candidates, pending, value, torch):
    scores = _score_pending([node for _, node in pending], value, torch)
    for (index, _), score in zip(pending, scores, strict=True):
        candidates[index]["pending"]["value"] = score


def _probe(seed, choices, value, torch, output, archived=None):
    adjusted = FALLBACK_NODES - (len(choices) - 1) * PROBE_NODES
    candidates, pending = [], []
    for identity, move, board in choices:
        record, first, queue, node = _start_probe(identity, board)
        if node is not None:
            pending.append((len(candidates), node))
        final = first if queue is None else queue.resume(adjusted)
        limit = PROBE_NODES if queue is None else adjusted
        index = identity["index"]
        if archived is not None:
            previous = archived[index - 1]
            if (previous["opening_move"] != identity["move"] or previous["symmetry_class"] != identity["symmetry_class"]):
                raise ValueError(f"seed {seed}, move {index}: shortlist differs from the verified opening labels")
            if final.solved:
                archived_outcome = {key: item for key, item in previous["outcomes"]["1000"].items() if key != "reused"}
                _check_result(final, archived_outcome)
        trace = output / "traces" / f"seed_{seed:06d}" / f"move_{index:03d}.json"
        candidates.append({**record, "limit": limit,
                           "outcome": _result(final, trace, output, seed, limit, DEPTH, prefix=(move,))})
    _add_pending_scores(candidates, pending, value, torch)
    return adjusted, candidates


def _choose(candidates, methods):
    early = next((i for i, row in enumerate(candidates) if row["probe"]["solved"]), None)
    eligible = [i for i, row in enumerate(candidates) if row["pending"] is not None]
    if early is not None or not eligible:
        return dict.fromkeys(methods, early)
    keys = {
        "foundation_peak": lambda i: (-(candidates[i]["peak"] or 0), candidates[i]["first_peak_expansion"] or sys.maxsize, i),
        "opening_value": lambda i: (candidates[i]["value_rank"], i),
        "pending_value": lambda i: (-candidates[i]["pending"]["value"], i),
    }
    return {name: min(eligible, key=keys[name]) for name in methods}


def _select(candidates):
    chosen = _choose(candidates, METHODS)
    early = next((i for i, row in enumerate(candidates) if row["probe"]["solved"]), None)
    results = {}
    probes = candidates if early is None else candidates[:early + 1]
    probe_expanded = sum(row["probe"]["expanded_nodes"] for row in probes)
    for method, i in chosen.items():
        row = candidates[i] if i is not None else None
        extra = 0 if row is None else row["outcome"]["expanded_nodes"] - row["probe"]["expanded_nodes"]
        results[method] = {"selected_index": None if row is None else row["index"],
                           "solved": row is not None and row["outcome"]["solved"],
                           "expanded_nodes": probe_expanded + extra}
    return results


def _measure(seed, value, scorer, torch, output, *, labels=None, diagnostic=None):
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    cap, candidates = _probe(seed, choices, value, torch, output, None if labels is None else labels["rows"])
    selectors = _select(candidates)
    if diagnostic is not None:
        old = diagnostic
        if ([item for item, _, _ in choices] != old["candidates"] or any(
            actual["probe"] != prior["outcome"] or actual["peak"] != prior["peak"]
            or actual["first_peak_expansion"] != prior["first_peak_expansion"]
            for actual, prior in zip(candidates, old["attempts"], strict=True)
        ) or selectors["foundation_peak"]["selected_index"] != old["selected_index"]):
            raise ValueError("diagnostic candidates or the prior selection changed")
    known_wins = ([row["opening_index"] for row in labels["rows"] if row["outcomes"]["1250"]["solved"]]
                  if labels is not None else diagnostic["known_winning_indices"])
    return {"seed": seed, "adjusted_limit": cap, "candidates": candidates,
            "winning_indices": [row["index"] for row in candidates if row["outcome"]["solved"]],
            "known_winning_indices_at_1250": known_wins,
            "shortlisted_winning_indices_at_1250": [row["index"] for row in candidates if row["index"] in known_wins],
            "selectors": selectors}


def _summary(rows):
    covered = {row["seed"] for row in rows if row["winning_indices"]}
    selectors = {}
    for name in METHODS:
        winners = {row["seed"] for row in rows if row["selectors"][name]["solved"]}
        selectors[name] = {"winning_seeds": sorted(winners), "missed_covered_seeds": sorted(covered - winners),
                           "expanded_nodes": sum(row["selectors"][name]["expanded_nodes"] for row in rows)}
    selected = min(METHODS, key=lambda name: (-len(selectors[name]["winning_seeds"]), selectors[name]["expanded_nodes"]))
    uncovered = [row for row in rows if row["seed"] not in covered and row["known_winning_indices_at_1250"]]
    return {"deals": len(rows), "candidate_coordinates": sum(len(row["candidates"]) for row in rows),
            "winning_candidate_coordinates": sum(len(row["winning_indices"]) for row in rows),
            "covered_seeds": sorted(covered),
            "uncovered_with_winning_opening_at_1250": [row["seed"] for row in uncovered],
            "known_wins_outside_shortlist": [row["seed"] for row in uncovered if not row["shortlisted_winning_indices_at_1250"]],
            "shortlist_wins_only_at_larger_budget": [row["seed"] for row in uncovered if row["shortlisted_winning_indices_at_1250"]],
            "fusion_first_wins_at_1250": [row["seed"] for row in rows
                if row["candidates"][0]["index"] in row["known_winning_indices_at_1250"]],
            "selectors": selectors, "selected_method": selected}


def run(labels_verification, shortlist_verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, review, diagnostics, refs = _inputs(
        labels_verification, shortlist_verification, output / "comparison.json", torch,
    )
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed, labels in review.items():
        rows.append(_measure(seed, value, scorer, torch, output, labels=labels))
        if len(rows) % 10 == 0:
            print(f"checked {len(rows)}/{len(review)} review deals", file=sys.stderr, flush=True)
    diagnostics = [_measure(seed, value, scorer, torch, output, diagnostic=row) for seed, row in diagnostics.items()]
    return {"inputs": refs, "settings": SETTINGS, "deals": list(review), "summary": _summary(rows),
            "cases": rows, "diagnostics": diagnostics}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-verification", type=Path, required=True)
    parser.add_argument("--shortlist-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.labels_verification, args.shortlist_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening queue selector comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
