"""Search every coordinate in the classes tied at the fused second rank."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_initial_branches import _search
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_initial_opening_value_holdout import _opening_children
from benchmarks.compare_opening_rank_fusion_holdout import METHODS, PAIRS, SETTINGS, _rank_board
from benchmarks.replicate_opening_rank_fusion_holdout import (
    DEALS, _fusion_summary, _load_inputs as _load_replication_inputs, _tie_seeds,
)
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from solver import solve
from trace_io import move_to_dict


MISSED_VALUE_SEED = 4638
RULES = ("action_rank", "value_rank")
REPRESENTATIVES = ("action", "value")


def _load_inputs(verification, target, torch):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    source, raw = read_file_reference(verification, proof["report"])
    report = json.loads(raw)
    prior_verification, _ = read_file_reference(source, report["inputs"]["prior_verification"])
    first, bundle, scorer, previous, inputs = _load_replication_inputs(prior_verification, target, torch)
    sources = {name: read_file_reference(source, report["inputs"][name])
               for name in ("prior_comparison", "prior_verification", "frozen_manifest")}
    if any(_reference(path, data, target) != inputs[name] for name, (path, data) in sources.items()):
        raise ValueError("the two fusion holdouts use different verified inputs")
    for name, archived in report["inputs"]["opening_scan"].items():
        path, data = read_file_reference(source, archived)
        if _reference(path, data, target) != inputs["opening_scan"][name]:
            raise ValueError("the two fusion holdouts use different opening analyses")
    second = report["cases"]
    pooled = [*first, *second]
    ties = _tie_seeds(pooled)
    if (report["deals"] != DEALS or [row["seed"] for row in second] != DEALS or report["settings"] != SETTINGS
            or not proof["summary_recounted"] or not proof["pooled_summary_recounted"] or not proof["byte_identical_reproduction"]
            or proof["deals"] != len(second) or proof["pooled_deals"] != len(pooled)
            or report["prior_archived_deals_verified"] != previous
            or report["summary"] != _summarize(second, methods=METHODS, pairs=PAIRS)
            or report["pooled_summary"] != _summarize(pooled, methods=METHODS, pairs=PAIRS)
            or report["pooled_fusion_summary"] != _fusion_summary(pooled) or len(ties) != 14 or MISSED_VALUE_SEED in ties):
        raise ValueError("the archived fusion pairs do not match the verified protocol")

    first_path, _ = sources["prior_comparison"]
    by_seed = {row["seed"]: (path, row) for path, rows in ((first_path, first), (source, second)) for row in rows}
    _, lost = by_seed[MISSED_VALUE_SEED]
    if (not lost["methods"]["value_second"]["solved"]
            or any(lost["methods"][f"fusion_{arm}_representative"]["solved"] for arm in REPRESENTATIVES)):
        raise ValueError("seed 4638 no longer matches the verified value-only win")
    return by_seed, ties, bundle, scorer, {
        "first_comparison": inputs["prior_comparison"], "first_verification": inputs["prior_verification"],
        "second_comparison": _reference(source, raw, target), "second_verification": _reference(verification, proof_data, target),
        "frozen_manifest": inputs["frozen_manifest"], "opening_scan": inputs["opening_scan"],
    }


def _rank_sum(row):
    return row["action_rank"] + row["value_rank"]


def _search_classes(seed, board, legal, groups, selected, source, archived, output):
    previous = {row["index"]: row for row in archived}
    if len(previous) != len(archived):
        raise ValueError("archived branches have duplicate opening indices")
    children = _opening_children(board, legal)
    storage = output / "traces" / f"seed_{seed:06d}"
    classes = {group: [] for group in selected}
    matched = 0
    for index, (move, child, group) in enumerate(zip(legal, children, groups, strict=True), 1):
        if group not in classes:
            continue
        outcome = _search(seed, child, FALLBACK_NODES, INITIAL_DEPTH - 1, storage / f"move_{index:03d}.json",
                          output, prefix=(move,))
        coordinates = move_to_dict(move)
        if index in previous:
            branch = previous[index]
            if branch["move"] != coordinates:
                raise ValueError("archived branch coordinates changed")
            _check_branch(branch["outcome"], outcome)
            if outcome["solved"]:
                _, raw = read_file_reference(source, branch["outcome"]["trace"])
                if (output / outcome["trace"]["path"]).read_bytes() != raw:
                    raise ValueError("archived winning trace changed")
            matched += 1
        classes[group].append({"index": index, "move": coordinates, "outcome": outcome})
    return classes, matched


def _measure(source, case, bundle, scorer, output, torch, *, tied):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    _check_result(first, case["first_stage"])
    if first.solved:
        raise ValueError("a diagnostic deal unexpectedly solved in the first stage")
    choices, ranks = _rank_board(board, bundle, scorer, torch)
    legal = board.generate_legal_moves()
    indices = {name: legal.index(move) + 1 for name, (move, _) in choices}
    if ranks != case["fusion"] or any(case["methods"][name]["fallback_index"] != i for name, i in indices.items()):
        raise ValueError("fusion ranks or opening selections changed")

    groups = ranks["class_by_opening"]
    order = ranks["fused_class_order"]
    first_rule = order[1]
    value_class = groups[indices["value_second"] - 1]
    if tied:
        selected = [row for row in order if _rank_sum(row) == _rank_sum(first_rule)]
        other_rule = sorted(order, key=lambda row: (_rank_sum(row), row["value_rank"]))[1]
        if len(selected) < 2 or other_rule not in selected:
            raise ValueError("the alternative tie rule did not preserve the score at rank two")
    else:
        selected = [row for row in order if row["symmetry_class"] in (first_rule["symmetry_class"], value_class)]
        other_rule = None
    class_ids = [row["symmetry_class"] for row in selected]
    outcomes, matched = _search_classes(seed, board, legal, groups, class_ids, source, case["branches"], output)
    classes = []
    for rank in selected:
        coordinates = outcomes[rank["symmetry_class"]]
        wins = [row["index"] for row in coordinates if row["outcome"]["solved"]]
        classes.append({**rank, "fused_rank": order.index(rank) + 1, "rank_sum": _rank_sum(rank),
                        "winning_indices": wins,
                        "representatives_solved": {arm: rank[f"{arm}_representative_index"] in wins for arm in REPRESENTATIVES},
                        "coordinates": coordinates})
    return {"seed": seed, "second_rank_sum": _rank_sum(first_rule), "original_value_second_class": value_class,
            "selection_by_tie_rule": {"action_rank": first_rule["symmetry_class"],
                                      "value_rank": other_rule["symmetry_class"] if other_rule is not None else None},
            "archived_branches_matched": matched, "classes": classes}


def _summary(rows, missed):
    methods = {rule: {arm: [] for arm in (*REPRESENTATIVES, "any_coordinate")} for rule in RULES}
    any_tied = {arm: [] for arm in (*REPRESENTATIVES, "any_coordinate")}
    chosen_without_a_win = []
    changed_class = []
    for row in rows:
        classes = {group["symmetry_class"]: group for group in row["classes"]}
        selected = row["selection_by_tie_rule"]
        if selected["action_rank"] != selected["value_rank"]:
            changed_class.append(row["seed"])
        if any(group["winning_indices"] for group in classes.values()) and not classes[selected["action_rank"]]["winning_indices"]:
            chosen_without_a_win.append(row["seed"])
        for rule, class_id in selected.items():
            chosen = classes[class_id]
            for arm, solved in {**chosen["representatives_solved"], "any_coordinate": bool(chosen["winning_indices"])}.items():
                if solved:
                    methods[rule][arm].append(row["seed"])
        for arm in REPRESENTATIVES:
            if any(group["representatives_solved"][arm] for group in classes.values()):
                any_tied[arm].append(row["seed"])
        if any(group["winning_indices"] for group in classes.values()):
            any_tied["any_coordinate"].append(row["seed"])

    all_rows = [*rows, missed]
    all_classes = [group for row in all_rows for group in row["classes"]]
    return {"tied_deals": len(rows), "measured_classes": len(all_classes),
            "searched_openings": sum(len(group["coordinates"]) for group in all_classes),
            "winning_openings": sum(len(group["winning_indices"]) for group in all_classes),
            "archived_branches_matched": sum(row["archived_branches_matched"] for row in all_rows),
            "different_selected_classes_by_tie_rule": changed_class, "wins_by_tie_rule": methods,
            "any_tied_class_upper_bound": any_tied, "original_class_misses_despite_winning_tie": chosen_without_a_win,
            "seed_4638": {"fusion_class": missed["selection_by_tie_rule"]["action_rank"],
                          "value_second_class": missed["original_value_second_class"],
                          "winning_indices_by_class": {group["symmetry_class"]: group["winning_indices"] for group in missed["classes"]}}}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive, ties, bundle, scorer, inputs = _load_inputs(verification, output / "diagnosis.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in [*ties, MISSED_VALUE_SEED]:
        try:
            rows.append(_measure(*archive[seed], bundle, scorer, output, torch, tied=seed in ties))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
    return {"inputs": inputs, "settings": SETTINGS, "tied_deals": ties, "cases": rows[:-1],
            "missed_value_case": rows[-1], "summary": _summary(rows[:-1], rows[-1])}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the second fusion holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "diagnosis.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening rank fusion tie analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
