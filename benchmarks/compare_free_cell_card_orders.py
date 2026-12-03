"""Compare four card tie orders for moves from free cells on 8301–8400."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_free_cell_move_ties as ties
from benchmarks import compare_opening_free_cell_layouts as layouts
from benchmarks.analyze_paired_promotion_successors import BUDGETS
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import Suit
import solver


SUIT_ASCENDING, SUIT_DESCENDING, RANK_ASCENDING, RANK_DESCENDING = ORDERS = (
    "suit_ascending", "suit_descending", "rank_ascending", "rank_descending",
)
SUITS = {name: index for index, name in enumerate(sorted(suit.name for suit in Suit))}
METRICS = ("solved", "reason", "expanded_nodes", "generated_nodes", "explored_nodes", "max_frontier", "path_length")
SETTINGS = {**ties.SETTINGS, "card_orders": list(ORDERS), "ascending_suit_order": list(SUITS),
            "reported_metrics": list(METRICS), "layout_order_in_metrics": list(layouts.ARMS),
            "followup_criterion": "agree_across_layouts_preserve_all_original_wins_and_gain_a_win_or_reduce_total_expanded_nodes"}


def _suit_descending(card):
    suit, rank = card
    return -SUITS[suit], -rank


def _rank_ascending(card):
    suit, rank = card
    return rank, SUITS[suit]


def _rank_descending(card):
    suit, rank = card
    return -rank, -SUITS[suit]


CARD_KEYS = {SUIT_ASCENDING: None, SUIT_DESCENDING: _suit_descending, RANK_ASCENDING: _rank_ascending, RANK_DESCENDING: _rank_descending}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    prior = read_file_reference(source, report["inputs"]["free_cell_layout_comparison"]["verification"])[0]
    original, refs = ties._inputs(prior, source)
    measured = report["cases"]
    summary = ties._summary(original, measured)
    if (report["inputs"] != refs or report["settings"] != ties.SETTINGS or report["source_deals"] != layouts.DEALS
            or report["reserved_validation_deals"] != layouts.RESERVED or report["summary"] != summary
            or [row["seed"] for row in measured] != [row["seed"] for row in original]
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["card_ordered_layout_budgets_verified"] != summary["legal_coordinates"] * len(BUDGETS) * len(layouts.ARMS)):
        raise ValueError("expected the verified suit-ascending comparison and its untouched reservation")
    return original, measured, {"suit_ascending_comparison": evidence}


def _coordinate_metrics(rows):
    return [{"seed": row["seed"], "coordinates": [
        {"index": branch["index"], "budgets": {cap: [[branch["card_ordered"][layout][cap][field] for field in METRICS]
                                                    for layout in layouts.ARMS] for cap in BUDGETS}}
        for branch in row["successors"]]} for row in rows]


def _followup(summary):
    budgets = list(summary["budgets"].values())
    changes = [row for budget in budgets for row in budget["original_coordinate_changes"]]
    layout_agreement = all(not budget["card_ordered_layout_counter_disagreements"] and not budget["card_ordered_layout_win_disagreements"]
                           for budget in budgets)
    keeps_wins = all(not row["lost"] for row in changes)
    gained = any(row["gained"] for row in changes)
    expansion_delta = sum(budget["card_ordered_expanded_nodes"] - budget["previous_expanded_nodes"] for budget in budgets)
    return {"layout_agreement": layout_agreement, "preserves_original_wins": keeps_wins,
            "gains_original_coordinate": gained, "expanded_nodes_delta_across_budgets": expansion_delta,
            "qualifies": layout_agreement and keeps_wins and (gained or expansion_delta < 0)}


def _report(original, previous, refs, *, fixed):
    policies = {}
    for order in ORDERS:
        with patch.object(solver, "_ordered_moves", partial(ties._card_order, card_key=CARD_KEYS[order])):
            rows = [ties._case(case, fixed=fixed) for case in original]
        if order == SUIT_ASCENDING and rows != previous:
            raise ValueError("the archived suit-ascending outcomes or mapped winning paths changed")
        summary = ties._summary(original, rows)
        full_bytes = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        policies[order] = {"positions_and_mapped_wins_sha256": sha256(full_bytes).hexdigest(), "coordinate_metrics": _coordinate_metrics(rows),
                           "summary": summary, "followup": _followup(summary)}
        print(f"checked {order} on all {len(original)} observed branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": layouts.DEALS, "reserved_validation_deals": layouts.RESERVED,
            "policies": policies, "followup_candidates": [order for order, result in policies.items() if result["followup"]["qualifies"]]}


def run(verification, output):
    original, previous, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    return _report(original, previous, refs, fixed=False)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical free-cell card-order comparisons")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["suit_ascending_comparison"]["verification"])[0]
    original, previous, refs = _inputs(proof, comparison)
    rebuilt = _report(original, previous, refs, fixed=True)
    if rebuilt != report:
        raise ValueError("the independent fixed-budget counts, mapped paths or policy decisions differ")
    summaries = [entry["summary"] for entry in rebuilt["policies"].values()]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "card_ordered_layout_budgets_verified": sum(summary["legal_coordinates"] for summary in summaries) * len(BUDGETS) * len(layouts.ARMS),
            "mapped_winning_paths_replayed": sum(budget["mapped_winning_paths"] for summary in summaries for budget in summary["budgets"].values()),
            "followup_candidates": rebuilt["followup_candidates"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified suit-ascending free-cell tie order for 8301–8400")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"free-cell card-order comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
