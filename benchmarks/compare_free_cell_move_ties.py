"""Measure card-ordered free-cell move ties on all observed opening layouts."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_opening_free_cell_layouts as layouts
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_layouts import _map_winner
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import MoveType
import solver


SETTINGS = {**layouts.SETTINGS, "move_tie_break": "free_cell_source_card_key_before_slot_index",
            "affected_moves": [MoveType.FREE_TO_HOME.name, MoveType.FREE_TO_COL.name]}


def _card_order(moves, state_key, previous_move, *, card_key=None):
    def key(move):
        priority = solver._move_priority(move, state_key, previous_move)
        if move.move_type in (MoveType.FREE_TO_HOME, MoveType.FREE_TO_COL):
            card = state_key[1][move.from_idx]
            return (*priority[:-2], card if card_key is None else card_key(card), priority[-1])
        return priority

    return sorted(moves, key=key)


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    first, second = (read_file_reference(source, report["inputs"][name]["verification"])[0]
                     for name in ("first_scan", "second_scan"))
    scans, refs = layouts._inputs(first, second, source)
    cases = report["cases"]
    summary = layouts._summary(cases)
    if (report["inputs"] != refs or report["settings"] != layouts.SETTINGS or report["source_deals"] != layouts.DEALS
            or report["reserved_validation_deals"] != layouts.RESERVED or report["summary"] != summary
            or [row["seed"] for row in cases] != [row["seed"] for row in scans] or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["original_coordinate_budgets_reproduced"] != summary["legal_coordinates"] * len(scan.BUDGETS)
            or receipt["normalized_coordinate_budgets_verified"] != summary["legal_coordinates"] * len(scan.BUDGETS) * 2):
        raise ValueError("expected the verified three-layout comparison on the observed branches")
    return cases, {"free_cell_layout_comparison": evidence}


def _case(archived, *, fixed):
    seed = archived["seed"]
    rows, cache = [], {}
    for (_, child, identity), entry in zip(scan._coordinates(seed), archived["successors"], strict=True):
        if any(entry[key] != value for key, value in identity.items()):
            raise ValueError("the replayed legal coordinate or symmetry class changed")
        measured = {}
        for arm in layouts.ARMS:
            if arm == layouts.ORIGINAL:
                normalized = child
                columns = tuple(range(len(child.columns)))
                cells = list(range(len(child.free_cells)))
            else:
                normalized, columns, cells = layouts._layout(child, arm)
                if cells != entry["layouts"][arm]["sorted_to_original_free_cells"]:
                    raise ValueError("the measured empty-cell permutation differs from the source")
            key = normalized.state_key()
            if key not in cache:
                cache[key] = layouts._search(normalized, fixed=fixed)
            outcomes = {}
            for cap, result in zip(scan.BUDGETS, cache[key], strict=True):
                mapped = _map_winner(child, normalized, result.moves, columns, cells) if result.solved else []
                counts = {key: value for key, value in scan._search_result(result).items() if key != "moves"}
                outcomes[cap] = {**counts, "path_length": len(mapped) + 1 if result.solved else 0, "mapped_continuation": mapped}
            measured[arm] = outcomes
        rows.append({**identity, "card_ordered": measured})
    return {"seed": seed, "shortlist": archived["shortlist"], "actual_selected_indices": archived["actual_selected_indices"], "successors": rows}


def _summary(archived, rows):
    by_budget = {}
    for cap in scan.BUDGETS:
        stats = {"previous_layout_win_disagreements": [], "card_ordered_layout_win_disagreements": [],
                 "card_ordered_layout_counter_disagreements": [], "original_coordinate_changes": [], "shortlist_coordinate_changes": [],
                 "selected_coordinate_changes": []}
        by_budget[cap] = stats
        totals = {"previous_winning_coordinates": 0, "card_ordered_winning_coordinates": 0,
                  "previous_expanded_nodes": 0, "card_ordered_expanded_nodes": 0, "mapped_winning_paths": 0}
        for before, after in zip(archived, rows, strict=True):
            seed = after["seed"]
            selected = set(after["actual_selected_indices"].values())
            shortlist = set(after["shortlist"])
            gained, lost = set(), set()
            for entry, branch in zip(before["successors"], after["successors"], strict=True):
                index = branch["index"]
                previous = [entry["original"][cap], *(entry["layouts"][name]["outcomes"][cap] for name in (layouts.LEFT, layouts.RIGHT))]
                measured = [branch["card_ordered"][name][cap] for name in layouts.ARMS]
                old, new = previous[0], measured[0]
                totals["previous_winning_coordinates"] += old["solved"]
                totals["card_ordered_winning_coordinates"] += new["solved"]
                totals["previous_expanded_nodes"] += old["expanded_nodes"]
                totals["card_ordered_expanded_nodes"] += new["expanded_nodes"]
                totals["mapped_winning_paths"] += sum(outcome["solved"] for outcome in measured)
                if len({outcome["solved"] for outcome in previous}) > 1:
                    stats["previous_layout_win_disagreements"].append([seed, index])
                if len({outcome["solved"] for outcome in measured}) > 1:
                    stats["card_ordered_layout_win_disagreements"].append([seed, index])
                counts = [{key: value for key, value in outcome.items() if key != "mapped_continuation"} for outcome in measured]
                if any(count != counts[0] for count in counts[1:]):
                    stats["card_ordered_layout_counter_disagreements"].append([seed, index])
                if new["solved"] and not old["solved"]:
                    gained.add(index)
                if old["solved"] and not new["solved"]:
                    lost.add(index)
            for key, subset in (("original_coordinate_changes", gained | lost), ("shortlist_coordinate_changes", shortlist),
                                ("selected_coordinate_changes", selected)):
                if (gained | lost) & subset:
                    stats[key].append({"seed": seed, "gained": sorted(gained & subset), "lost": sorted(lost & subset)})
        stats.update(totals)
    return {"model_branches": len(rows), "legal_coordinates": sum(len(row["successors"]) for row in rows), "budgets": by_budget}


def _report(archived, refs, *, fixed):
    rows = []
    with patch.object(solver, "_ordered_moves", _card_order):
        for case in archived:
            rows.append(_case(case, fixed=fixed))
            print(f"checked free-cell move ties on {len(rows)}/{len(archived)} observed branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": layouts.DEALS, "reserved_validation_deals": layouts.RESERVED,
            "cases": rows, "summary": _summary(archived, rows)}


def run(verification, output):
    cases, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    return _report(cases, refs, fixed=False)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical free-cell move tie comparisons")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["free_cell_layout_comparison"]["verification"])[0]
    cases, refs = _inputs(proof, comparison)
    rebuilt = _report(cases, refs, fixed=True)
    if rebuilt != report:
        raise ValueError("the independent fixed-limit outcomes, mapped wins or summary differ")
    summary = rebuilt["summary"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "card_ordered_layout_budgets_verified": summary["legal_coordinates"] * len(scan.BUDGETS) * len(layouts.ARMS),
            "mapped_winning_paths_replayed": sum(entry["mapped_winning_paths"] for entry in summary["budgets"].values())}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified free-cell layout comparison for 8301–8400")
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
        print(f"free-cell move tie comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
