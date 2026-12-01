"""Build per-coordinate opening labels at 1,000 and 1,250 retained nodes."""

import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_budget_selectors import (
    BASELINE, BUDGETS, SETTINGS as SELECTOR_SETTINGS, _use_archived,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_branches import _search
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from trace_io import move_to_dict


RANGES = {"training": (4651, 4800), "review": (4801, 5050), "reserved_holdout": (5051, 5100)}
SETTINGS = {key: SELECTOR_SETTINGS[key] for key in ("opening_budgets", "opening_depth", "search_priority", "collapse_symmetries")}
VERSION = 1


def _validate_settings(options, depth_key):
    if (options[depth_key] != SETTINGS["opening_depth"] or options["search_priority"] != SETTINGS["search_priority"]
            or options["collapse_symmetries"] is not True):
        raise ValueError("an opening archive used incompatible search settings")


def _load_inputs(verification, target):
    source, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = report["cases"]
    misses = [row for row in rows if not row["first_solved"]]
    if (report["settings"] != SELECTOR_SETTINGS or [row["seed"] for row in rows] != list(range(4651, 5051))
            or proof["deals"] != len(rows) or len(misses) != 109 or proof["opening_rankings_rebuilt"] != len(misses)):
        raise ValueError("the selector archive does not cover the expected historical seeds and budgets")

    linked = partial(_linked_archive, target=target, summary_key=SUMMARY_KEY)
    cache = {}

    def add(path, seed, budget, index, branch):
        key = (seed, budget, index)
        if key in cache:
            prior_path, previous = cache[key]
            if previous["move"] != branch["move"]:
                raise ValueError("two archived results disagree on the opening coordinates")
            _check_branch(previous["outcome"], branch["outcome"])
            if branch["outcome"]["solved"]:
                left = read_file_reference(prior_path, previous["outcome"]["trace"])[1]
                right = read_file_reference(path, branch["outcome"]["trace"])[1]
                if left != right:
                    raise ValueError("two archived searches have different winning trace bytes")
            return
        cache[key] = path, branch

    scans = []
    for links in report["inputs"]["same_budget_full_scans"]:
        path, archive, scan_refs = linked(source, links)
        _validate_settings(archive["settings"], "successor_depth")
        if archive["settings"]["nodes_per_successor"] != FALLBACK_NODES:
            raise ValueError("a full opening scan used a different node budget")
        for row in archive["cases"]:
            for branch in row["successors"]:
                add(path, row["seed"], FALLBACK_NODES, branch["index"], branch)
        scans.append(scan_refs)

    path, recent, latest_refs = linked(source, report["inputs"]["latest_opening_scan"])
    _validate_settings(recent["settings"], "opening_depth")
    if recent["settings"]["opening_budgets"] != list(BUDGETS):
        raise ValueError("the recent opening scan used different node budgets")
    for row in recent["cases"]:
        for label, budget in zip(("reduced", "full"), BUDGETS, strict=True):
            for branch in row[label]["successors"]:
                add(path, row["seed"], budget, branch["index"], branch)

    for row in misses:
        for label, branches in row["branches"].items():
            budget = int(label)
            if budget not in BUDGETS:
                raise ValueError("a selector branch used a different node budget")
            for index, branch in branches.items():
                add(source, row["seed"], budget, int(index), branch)
    return misses, cache, {"selectors": refs, "full_opening_scans": scans, "two_budget_opening_scan": latest_refs}


def _build_deal(case, cache, output):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    classes = {}
    rankings = {row["symmetry_class"]: (rank, row) for rank, row in enumerate(case["fused_order"], 1)}
    chosen = case["selected"][BASELINE]
    rows = []
    for index, move in enumerate(board.generate_legal_moves(), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError("a generated opening move is illegal")
        group = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        rank, evidence = rankings[group]
        coordinates = move_to_dict(move)
        results = {}
        for budget in BUDGETS:
            archived = cache.get((seed, budget, index))
            if archived is None:
                path = output / "traces" / f"seed_{seed:06d}" / f"move_{index:03d}_nodes_{budget}.json"
                result = _search(seed, child, budget, INITIAL_DEPTH - 1, path, output, prefix=(move,))
            else:
                result = _use_archived(*archived, output / "manifest.json", seed, budget, coordinates, group)
            results[budget] = {**result, "reused": archived is not None}
        low, high = ({key: val for key, val in results[budget].items() if key != "reused"} for budget in BUDGETS)
        if low["solved"]:
            _check_branch(high, low)
        rows.append({"version": VERSION, "seed": seed, "opening_index": index, "opening_move": coordinates,
                     "symmetry_class": group, "state": state_to_dict(child), "fused_class_rank": rank,
                     "action_class_rank": evidence["action_rank"], "value_class_rank": evidence["value_rank"],
                     "fixed_fusion_representative": index == chosen, "outcomes": results})
    if set(classes.values()) != rankings.keys() or not 1 <= chosen <= len(rows):
        raise ValueError("the frozen ranking does not cover all opening classes")
    for _, group in rankings.values():
        for name in ("action_representative_index", "value_representative_index"):
            index = group[name]
            if not 1 <= index <= len(rows) or rows[index - 1]["symmetry_class"] != group["symmetry_class"]:
                raise ValueError("the archived representative is outside its class")
    return rows


def _summary(rows):
    seeds = sorted({row["seed"] for row in rows})
    by_budget = {}
    for budget in BUDGETS:
        classes, winning_indices, losing_indices = set(), defaultdict(list), defaultdict(list)
        outcomes = [row["outcomes"][budget] for row in rows]
        for row, outcome in zip(rows, outcomes, strict=True):
            group = (row["seed"], row["symmetry_class"])
            (winning_indices if outcome["solved"] else losing_indices)[group].append(row["opening_index"])
            classes.add(group)
        recoverable = sorted({seed for seed, _ in winning_indices})
        selected = [row["seed"] for row, outcome in zip(rows, outcomes, strict=True)
                    if row["fixed_fusion_representative"] and outcome["solved"]]
        mixed = [{"seed": seed, "symmetry_class": group, "winning_indices": winning_indices[seed, group],
                  "unsolved_indices": losing_indices[seed, group]} for seed, group in sorted(winning_indices.keys() & losing_indices.keys())]
        reused = sum(outcome["reused"] for outcome in outcomes)
        by_budget[budget] = {"reused_searches": reused, "new_searches": len(outcomes) - reused,
                             "winning_coordinates": sum(outcome["solved"] for outcome in outcomes),
                             "classes": len(classes), "winning_classes": len(winning_indices), "mixed_classes": mixed,
                             "recoverable_seeds": recoverable, "fixed_representative_wins": selected,
                             "fixed_representative_misses": sorted(set(recoverable) - set(selected))}
    return {"seeds": seeds, "coordinates": len(rows), "budgets": by_budget}


def run(verification, output):
    target = output / "manifest.json"
    cases, cache, refs = _load_inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    partitions = {"training": [], "review": []}
    for number, case in enumerate(cases, 1):
        seed = case["seed"]
        name = "training" if seed <= RANGES["training"][1] else "review"
        try:
            partitions[name].extend(_build_deal(case, cache, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if number % 10 == 0 or number == len(cases):
            print(f"labeled {number}/{len(cases)} paused deals", file=sys.stderr, flush=True)

    manifests = {}
    for name, rows in partitions.items():
        summary = _summary(rows)
        low, high = RANGES[name]
        if summary["seeds"] != [row["seed"] for row in cases if low <= row["seed"] <= high]:
            raise ValueError("dataset partition differs from its specified seed range")
        path = output / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifests[name] = {"file": _reference(path, path.read_bytes(), target), **summary}
    return {"version": VERSION, "settings": SETTINGS, "ranges": RANGES, "inputs": refs, "partitions": manifests}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the historical opening selector calibration")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "manifest.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening budget label build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
