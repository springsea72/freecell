"""Search and rank every opening on the verified 4401–4500 first-stage misses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_initial_fallback_holdout import _measure_openings, _rank
from benchmarks.analyze_initial_fallback_state_value import _pairwise_summary, _scored_ranking, _successor_values
from benchmarks.build_initial_opening_value_dataset import RESERVED_HOLDOUT
from benchmarks.compare_initial_fallback_holdout import _summarize
from benchmarks.compare_initial_opening_value_holdout import METHODS, PAIRS, SEARCH_SETTINGS, STAGED_METHODS, _design
from benchmarks.replicate_initial_opening_value_holdout import DEALS, _load_inputs as _load_replication_inputs
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from learned_policy import _import_torch, prepare_legal_move_scorer


def _load_inputs(verification, target, torch):
    proof_data = verification.read_bytes()
    proof = json.loads(proof_data)
    second_path, second_data = read_file_reference(verification, proof["report"])
    second = json.loads(second_data)
    first_verification, _ = read_file_reference(second_path, second["inputs"]["prior_verification"])
    first, bundles, _, inputs = _load_replication_inputs(first_verification, target, torch)
    sources = {name: read_file_reference(second_path, second["inputs"][name]) for name in inputs}
    for name, (linked, payload) in sources.items():
        if _reference(linked, payload, target) != inputs[name]:
            raise ValueError(f"the two holdouts use different verified inputs: {name}")
    first_path, first_data = sources["prior_comparison"]

    later = second["cases"]
    distinct_misses = [row for row in [*first, *later] if not row["first_stage"]["solved"]]
    if (second["deals"] != DEALS or [row["seed"] for row in later] != DEALS
            or second["settings"] != SEARCH_SETTINGS or second["selectors"] != _design()["selectors"]
            or proof["deals"] != len(DEALS) or proof["pooled_deals"] != len(first) + len(later)
            or not proof["summary_recounted"] or not proof["pooled_summary_recounted"] or not proof["byte_identical_reproduction"]
            or second["summary"] != _summarize(later, methods=METHODS, pairs=PAIRS)
            or second["pooled_summary"] != _summarize([*first, *later], methods=METHODS, pairs=PAIRS)
            or len(distinct_misses) != 28 or sum(len(row["branches"]) for row in distinct_misses) != 188):
        raise ValueError("the paired holdouts do not match the verified search settings and fallback counts")
    cohorts = [(first_path, [row for row in first if not row["first_stage"]["solved"]]),
               (second_path, [row for row in later if not row["first_stage"]["solved"]])]
    return cohorts, bundles, {
        "first_comparison": _reference(first_path, first_data, target), "first_verification": inputs["prior_verification"],
        "second_comparison": _reference(second_path, second_data, target),
        "second_verification": _reference(verification, proof_data, target),
        "frozen_manifest": inputs["frozen_manifest"], "freeze_verification": inputs["freeze_verification"],
    }


def _mixed_representatives(successors, winning, mixed, rankings):
    groups = {row["index"]: row["symmetry_class"] for row in successors}
    rows = []
    for group in mixed:
        by_model = {}
        for arm, ranking in rankings.items():
            index = next(row["index"] for row in ranking["ranks"]
                         if row["deduplicated_rank"] is not None and groups[row["index"]] == group)
            by_model[arm] = {"index": index, "solved": index in winning}
        rows.append({"symmetry_class": group, "winning_indices": sorted(i for i in winning if groups[i] == group),
                     "representatives": by_model})
    return rows


def _measure_case(source, case, bundles, scorers, output, torch):
    board, legal, measured, archived = _measure_openings(source, case, output)
    successors = measured["successors"]
    winning = set(measured["solving_indices"])
    children = [board.clone() for _ in legal]
    for child, move in zip(children, legal, strict=True):
        if not child.apply_move(move):
            raise ValueError("generated successor is illegal")
    selections = {}
    for name, scorer in (("heuristic", None), *scorers.items()):
        recorded = case["methods"][name]["fallback_index"]
        selections[name] = _rank(board, legal, successors, scorer, recorded)["selected_index"]

    rankings = {}
    for arm, bundle in bundles.items():
        values = _successor_values(children, bundle, torch)
        rank = _scored_ranking(successors, dict(enumerate(values, 1)), winning)
        rankings[arm] = rank
        selections[f"{arm}_value_first"] = rank["ranks"][0]["index"]
        selections[f"{arm}_value_second"] = rank["selected_index"]
        for branch, value in zip(successors, values, strict=True):
            branch.setdefault("successor_values", {})[arm] = value

    stored = {method: case["methods"][method]["fallback_index"] for method in STAGED_METHODS}
    if selections != stored or set(selections.values()) != archived:
        raise ValueError("recomputed opening ranks differ from the archived selections")
    for method, index in selections.items():
        archived_method = case["methods"][method]
        first_nodes = case["first_stage"]["expanded_nodes"]
        if (archived_method["solved"] != (index in winning)
                or archived_method["expanded_nodes"] != first_nodes + successors[index - 1]["outcome"]["expanded_nodes"]):
            raise ValueError(f"selected opening differs from the archived outcome for {method}")
    mixed = _mixed_representatives(successors, winning, measured["mixed_symmetry_classes"], rankings)
    return {"seed": case["seed"], "direct_solved": case["direct"]["solved"], **measured, "selections": selections,
            "archived_branches_matched": len(archived), "rankings": rankings, "mixed_class_representatives": mixed}


def _summary(rows, total_deals):
    recoverable = {row["seed"] for row in rows if row["solving_indices"]}
    fixed_wins = {method: [row["seed"] for row in rows if row["selections"][method] in row["solving_indices"]]
                  for method in STAGED_METHODS}
    direct = {row["seed"] for row in rows if row["direct_solved"]}
    fixed = set().union(*fixed_wins.values())
    models = {}
    for arm in rows[0]["rankings"]:
        ranks = [row["rankings"][arm] for row in rows]
        models[arm] = {
            "pairs_by_coordinate": _pairwise_summary(ranks, "pairs_by_coordinate"),
            "pairs_by_representative": _pairwise_summary(ranks, "pairs_by_representative"),
            "first_winning_representative_rank": {row["seed"]: row["rankings"][arm]["first_deduplicated_win_rank"]
                                                  for row in rows if row["seed"] in recoverable},
            "winning_classes_with_losing_representative": sum(
                len(rank["winning_classes_with_losing_representative"]) for rank in ranks),
        }
    return {
        "deals": total_deals, "first_stage_failures": len(rows),
        "openings": sum(len(row["successors"]) for row in rows),
        "winning_openings": sum(len(row["solving_indices"]) for row in rows),
        "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
        "winning_symmetry_classes": sum(row["solving_symmetry_classes"] for row in rows),
        "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
        "mixed_symmetry_seeds": [row["seed"] for row in rows if row["mixed_symmetry_classes"]],
        "archived_branches_matched": sum(row["archived_branches_matched"] for row in rows),
        "recoverable_seeds": sorted(recoverable), "direct_wins_with_winning_opening": sorted(direct & recoverable),
        "direct_wins_without_winning_opening": sorted(direct - recoverable),
        "missed_by_all_fixed_rank_methods": sorted(recoverable - fixed),
        "missed_by_direct_and_fixed_rank_methods": sorted(recoverable - (fixed | direct)),
        "maximum_staged_wins_with_one_branch_per_deal": total_deals - len(rows) + len(recoverable),
        "fixed_rank_wins": fixed_wins, "models": models,
    }


def run(verification, output):
    target = output / "successors.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cohorts, bundles, inputs = _load_inputs(verification, target, torch)
    scorers = {f"{arm}_action_second": prepare_legal_move_scorer(bundles[arm]) for arm in ("frozen", "shared_encoder")}
    output.mkdir(parents=True, exist_ok=False)
    rows, batches = [], []
    for (source, cases), seed_range in zip(cohorts, (RESERVED_HOLDOUT, DEALS), strict=True):
        batch = []
        for case in cases:
            try:
                batch.append(_measure_case(source, case, bundles, scorers, output, torch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {case['seed']}: {exc}") from exc
            if (len(rows) + len(batch)) % 7 == 0:
                print(f"searched all legal openings for {len(rows) + len(batch)}/28 deals", file=sys.stderr, flush=True)
        batches.append({"deal_range": [seed_range[0], seed_range[-1]], "summary": _summary(batch, len(seed_range))})
        rows.extend(batch)
    return {"inputs": inputs, "deals": [row["seed"] for row in rows], "batches": batches,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "search_priority": SEARCH_SETTINGS["search_priority"], "collapse_symmetries": True,
                         "tie_order": "legal_move_order", "pytorch_version": str(torch.__version__), "torch_threads": 1},
            "summary": _summary(rows, len(RESERVED_HOLDOUT) + len(DEALS)), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the second frozen holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening value holdout analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
