"""Compare original and sorted successor layouts on the verified 7901–8000 branches."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_finalist_frontier_successors as baseline
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, Move, MoveType, symmetric_state_key
from solver import solve
from trace_io import move_from_dict, move_to_dict


SETTINGS = {
    **baseline.SCAN_SETTINGS,
    "layout_order": {"columns": "card_key_sequences", "free_cells": "card_key_then_empty"},
    "reorder_step": 1,
}
REPORT_NAME = "comparison.json"


def _source(verification, target):
    raw = verification.read_bytes()
    receipt = json.loads(raw)
    source, scan_raw = read_file_reference(verification, receipt["report"])
    report = json.loads(scan_raw)
    terminal, _ = read_file_reference(source, report["inputs"]["replication"]["verification"])
    archived, _, queues, refs = baseline._inputs(terminal, source)
    rows = report["cases"]
    seeds = [row["seed"] for _, row in archived]
    summary = baseline._summary(rows, baseline.METHODS, stages=baseline.STAGES)
    if (report["inputs"] != refs or report["settings"] != baseline.SETTINGS
            or report["source_deals"] != baseline.SOURCE_DEALS or report["reserved_validation_deals"] != baseline.RESERVED
            or report["deals"] != seeds or [row["seed"] for row in rows] != seeds
            or report["summary"] != summary or receipt["first_missed_stage"] != summary["first_missed_stage"]
            or receipt["fixed_budget_outcomes_reproduced"] != summary["legal_coordinates"]
            or receipt["winning_traces_exact_replayed"] != summary["winning_coordinates"]
            or receipt["selected_terminal_outcomes_checked"] != len(seeds) * len(baseline.METHODS)
            or receipt["selected_queues_reproduced"] != queues
            or not all(receipt[key] is True for key in ("byte_identical_reproduction", "summary_independently_recounted",
                                                        "reservation_disjointness_verified"))):
        raise ValueError("expected the verified full coordinate scan of both frontier cohorts")
    if any(row["shortlist"] != case["model_diagnostics"]["shortlist"] for row, (_, case) in zip(rows, archived, strict=True)):
        raise ValueError("the scan shortlist differs from the terminal trials")
    return rows, {"verification": _reference(verification, raw, target), "scan": _reference(source, scan_raw, target)}


def _sorted_layout(child):
    column_keys, cell_keys, _ = child.state_key()
    columns = sorted(range(len(column_keys)), key=column_keys.__getitem__)
    cells = sorted(range(len(cell_keys)), key=lambda index: (cell_keys[index] is None, cell_keys[index]))
    normalized = child.clone()
    normalized.columns = [normalized.columns[index] for index in columns]
    normalized.free_cells = [normalized.free_cells[index] for index in cells]
    return normalized, columns, cells


def _permuted_key(board, columns, cells):
    column_keys, cell_keys, homes = board.state_key()
    return tuple(column_keys[index] for index in columns), tuple(cell_keys[index] for index in cells), homes


def _map_winner(actual, normalized, moves, columns, cells):
    actual, normalized = actual.clone(), normalized.clone()
    mapped = []
    for step, move in enumerate(moves, 2):
        kind = move.move_type
        sources = cells if kind in (MoveType.FREE_TO_COL, MoveType.FREE_TO_HOME) else columns
        target = move.to_idx
        if kind in (MoveType.COL_TO_COL, MoveType.FREE_TO_COL):
            target = columns[target]
        elif kind == MoveType.COL_TO_FREE:
            target = cells[normalized.free_cells.index(None) if target is None else target]
        actual_move = Move(kind, sources[move.from_idx], target, move.count)
        if (not normalized.apply_move(move) or not actual.apply_move(actual_move)
                or normalized.state_key() != _permuted_key(actual, columns, cells)):
            raise ValueError(f"mapped path diverged at step {step}")
        mapped.append(move_to_dict(actual_move))
    if not actual.is_won() or not normalized.is_won():
        raise ValueError("mapped path failed to solve both layouts")
    return mapped


def _search(board):
    result = solve(board, max_nodes=SETTINGS["nodes_per_successor"], max_depth=SETTINGS["successor_depth"],
                   collapse_symmetries=SETTINGS["collapse_symmetries"], search_priority=SETTINGS["search_priority"])
    return {**asdict(result), "moves": list(map(move_to_dict, result.moves))}


def _validate_case(source_row, recorded=None):
    seed = source_row["seed"]
    board = FreeCellGame(seed=seed)
    classes, canonical, rows = {}, {}, []
    archived = source_row["scan"]["successors"]
    legal = board.generate_legal_moves()
    scanned = recorded["successors"] if recorded is not None else [None] * len(legal)
    for index, (move, source, entry) in enumerate(zip(legal, archived, scanned, strict=True), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError(f"seed {seed}: opening {index} did not replay")
        class_id = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        if (index, move_to_dict(move), class_id) != (source["index"], source["move"], source["symmetry_class"]):
            raise ValueError(f"seed {seed}: opening {index} changed coordinate or class")
        normalized, columns, cells = _sorted_layout(child)
        key = normalized.state_key()
        if key != _permuted_key(child, columns, cells) or symmetric_state_key(key) != symmetric_state_key(child.state_key()):
            raise ValueError(f"seed {seed}: opening {index} changed the underlying position")
        actual_outcome = {name: value for name, value in source["outcome"].items() if name != "trace"}
        if entry is None:
            if _search(child) != actual_outcome:
                raise ValueError(f"seed {seed}: original outcome for opening {index} differs from the verified scan")
            outcome = _search(normalized)
        else:
            outcome = entry["sorted"]
        if (not 0 <= outcome["generated_nodes"] < SETTINGS["nodes_per_successor"]
                or not 0 <= outcome["expanded_nodes"] <= SETTINGS["nodes_per_successor"]
                or len(outcome["moves"]) > SETTINGS["successor_depth"] or (not outcome["solved"] and outcome["moves"])):
            raise ValueError(f"seed {seed}: sorted outcome for opening {index} violates the fixed search limits")
        if canonical.setdefault(class_id, (key, outcome)) != (key, outcome):
            raise ValueError(f"seed {seed}: sorting did not give class {class_id} one position and search result")
        mapped = []
        if outcome["solved"]:
            mapped = _map_winner(child, normalized, map(move_from_dict, outcome["moves"]), columns, cells)
        row = {"index": index, "symmetry_class": class_id, "opening": source["move"], "sorted_to_original_columns": columns,
               "sorted_to_original_free_cells": cells, "sorted": outcome, "mapped_continuation": mapped}
        if entry is not None and entry != row:
            raise ValueError(f"seed {seed}: stored permutation or mapped path differs at opening {index}")
        rows.append(row)
    return {"seed": seed, "shortlist": source_row["shortlist"], "successors": rows}


def _summary(source, rows):
    cases = []
    for archived, row in zip(source, rows, strict=True):
        original, sorted_layout = {}, {}
        for entry, branch in zip(archived["scan"]["successors"], row["successors"], strict=True):
            original[entry["index"]] = entry["outcome"]
            sorted_layout[branch["index"]] = branch["sorted"]
        class_ids = {branch["index"]: branch["symmetry_class"] for branch in row["successors"]}
        shortlist = set(row["shortlist"])
        coverage = {}
        for name, outcomes in (("original", original), ("sorted", sorted_layout)):
            winners = {index for index, result in outcomes.items() if result["solved"]}
            winning_classes = {class_ids[index] for index in winners}
            coverage[name] = {
                "winning_indices": sorted(winners), "winning_classes": sorted(winning_classes),
                "shortlist_winning_indices": sorted(winners & shortlist),
                "shortlist_winning_classes": sorted(winning_classes & {class_ids[index] for index in shortlist}),
                "expanded_nodes": sum(result["expanded_nodes"] for result in outcomes.values()),
            }
        transitions = {}
        for key in ("winning_indices", "winning_classes", "shortlist_winning_indices", "shortlist_winning_classes"):
            before, after = set(coverage["original"][key]), set(coverage["sorted"][key])
            transitions[key] = {"gained": sorted(after - before), "lost": sorted(before - after)}
        cases.append({"seed": row["seed"], **coverage, "transitions": transitions,
                      "previously_selected_indices": {method: entry["selected_index"] for method, entry in archived["methods"].items()}})
    totals = {}
    for arm in ("original", "sorted"):
        totals[arm] = {
            "winning_coordinates": sum(len(case[arm]["winning_indices"]) for case in cases),
            "winning_classes": sum(len(case[arm]["winning_classes"]) for case in cases),
            "expanded_nodes": sum(case[arm]["expanded_nodes"] for case in cases),
            "recoverable_seeds": [case["seed"] for case in cases if case[arm]["winning_indices"]],
            "shortlist_coordinate_covered_seeds": [case["seed"] for case in cases if case[arm]["shortlist_winning_indices"]],
            "shortlist_class_covered_seeds": [case["seed"] for case in cases if case[arm]["shortlist_winning_classes"]],
        }
    return {"legal_coordinates": sum(len(row["successors"]) for row in rows),
            "symmetry_classes": sum(len({branch["symmetry_class"] for branch in row["successors"]}) for row in rows),
            **totals, "cases": cases}


def _report(rows, source, refs):
    return {"settings": SETTINGS, "source": refs, "reserved_validation_deals": baseline.RESERVED,
            "cases": rows, "summary": _summary(source, rows)}


def run(verification, output):
    source, refs = _source(verification, output / REPORT_NAME)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in source:
        rows.append(_validate_case(row))
        print(f"compared layouts on {len(rows)}/{len(source)} model branches", file=sys.stderr, flush=True)
    return _report(rows, source, refs)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical layout comparisons")
    report = json.loads(raw)
    receipt, _ = read_file_reference(comparison, report["source"]["verification"])
    source, refs = _source(receipt, comparison)
    checked = [_validate_case(archived, row) for archived, row in zip(source, report["cases"], strict=True)]
    rebuilt = _report(checked, source, refs)
    if rebuilt != report:
        raise ValueError("the recorded settings, coordinates, summary or reservation differs from verification")
    summary = rebuilt["summary"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "paired_coordinates_reproduced": summary["legal_coordinates"],
            "equivalent_positions_checked": summary["symmetry_classes"], "summary_independently_recounted": True,
            "mapped_winning_paths_replayed": summary["sorted"]["winning_coordinates"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 7901–8000 full successor scan")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    material = args.output_dir / REPORT_NAME
    try:
        if args.verification is not None:
            target = material
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (material, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(material, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening layout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
