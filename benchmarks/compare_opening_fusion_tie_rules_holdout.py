"""Compare three fixed fusion tie rules on reserved deals 4651–4700."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_rank_fusion_ties import _load_inputs as _load_tie_inputs
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_opening_rank_fusion_holdout import SETTINGS as FUSION_SETTINGS, _rank_board
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(4651, 4701))
FUSION_METHODS = ("fusion_action_rank", "fusion_value_rank", "fusion_worst_rank")
STAGED_METHODS = ("heuristic_second", "action_second", "value_second", *FUSION_METHODS)
METHODS = ("direct", *STAGED_METHODS)
PAIRS = {"value_tie_vs_action_tie": ("fusion_action_rank", "fusion_value_rank"),
         "worst_tie_vs_action_tie": ("fusion_action_rank", "fusion_worst_rank"),
         "worst_tie_vs_value_tie": ("fusion_value_rank", "fusion_worst_rank"),
         **{f"{arm}_vs_value_second": ("value_second", arm) for arm in FUSION_METHODS}}
SETTINGS = {**FUSION_SETTINGS, "fusion": {"weights": [1, 1], "order": "ascending_rank_sum",
                                        "representative": "action", "tie_breaks": {
                                            "fusion_action_rank": ["action_rank"],
                                            "fusion_value_rank": ["value_rank"],
                                            "fusion_worst_rank": ["max_action_value_rank", "action_rank"],
                                        }}}


def _load_inputs(verification, target, torch):
    source, diagnosis, diagnosis_refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    if (diagnosis["settings"] != FUSION_SETTINGS or not proof["summary_independently_recounted"]
            or proof["independent_opening_searches"] != 141 or proof["measured_classes"] != 36
            or proof["archived_branches_matched"] != 29 or len(diagnosis["tied_deals"]) != 14):
        raise ValueError("the source tie investigation does not match the verified protocol")
    second_proof, _ = read_file_reference(source, diagnosis["inputs"]["second_verification"])
    archive, ties, bundle, scorer, validated = _load_tie_inputs(second_proof, target, torch)
    for name in ("first_comparison", "second_comparison", "first_verification", "second_verification", "frozen_manifest"):
        path, payload = read_file_reference(source, diagnosis["inputs"][name])
        if _reference(path, payload, target) != validated[name]:
            raise ValueError(f"the tie investigation has a different verified input: {name}")
    if diagnosis["tied_deals"] != ties or list(archive) != list(range(4551, 4651)):
        raise ValueError("the verified fusion archives do not account for the previous cohorts")

    _, data = read_file_reference(source, diagnosis["inputs"]["second_comparison"])
    second = json.loads(data)
    historical_count = second["prior_archived_deals_verified"] + len(second["cases"])
    evaluation = set(DEALS)
    if historical_count != 900 or len(evaluation) != 50 or evaluation.intersection(range(3751, 4651)):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    manifest_path, raw = read_file_reference(source, diagnosis["inputs"]["frozen_manifest"])
    _check_model_splits(manifest_path, raw, evaluation)
    return bundle, scorer, historical_count, {**validated, "tie_investigation": diagnosis_refs}


def _check_model_splits(manifest_path, raw, evaluation):
    manifest = json.loads(raw)
    for ref in manifest["checkpoints"].values():
        for split, seeds in ref["data_split"].items():
            if evaluation.intersection(seeds):
                raise ValueError(f"new deals overlap checkpoint {split}")
    dataset_manifest, data = read_file_reference(manifest_path, manifest["inputs"]["dataset_manifest"])
    _, evidence = read_file_reference(dataset_manifest, json.loads(data)["inputs"]["search_evidence"])
    split = json.loads(evidence)["split"]
    earlier = set(split["training_seeds"]) | set().union(*split["prior_seeds"].values())
    if evaluation.intersection(earlier | set(manifest["training"]["training_seeds"])):
        raise ValueError("new deals overlap training or calibration evidence")


def _rank_sum(entry):
    return entry["action_rank"] + entry["value_rank"]


def _order_classes(order):
    return {
        "fusion_action_rank": order,
        "fusion_value_rank": sorted(order, key=lambda row: (_rank_sum(row), row["value_rank"])),
        "fusion_worst_rank": sorted(order, key=lambda row: (
            _rank_sum(row), max(row["action_rank"], row["value_rank"]), row["action_rank"],
        )),
    }


def _select_classes(order):
    return {name: ranked[1] for name, ranked in _order_classes(order).items()}


def _measure(seed, bundle, scorer, output, torch):
    diagnosis = None

    def choose(board):
        nonlocal diagnosis
        choices, fusion = _rank_board(board, bundle, scorer, torch)
        order = fusion["fused_class_order"]
        selected = _select_classes(order)
        chosen = {name: branch for name, branch in choices[:3]}
        legal = board.generate_legal_moves()
        for name, entry in selected.items():
            move = legal[entry["action_representative_index"] - 1]
            child = board.clone()
            if not child.apply_move(move):
                raise ValueError("the selected class representative is illegal")
            chosen[name] = move, child
        diagnosis = {**fusion, "selected_classes": {name: entry["symmetry_class"] for name, entry in selected.items()}}
        return chosen.items()

    row = _search_selected_deal(seed, output, STAGED_METHODS, choose)
    return {**row, "fusion": diagnosis}


def run(verification, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bundle, scorer, previous, inputs = _load_inputs(verification, target, torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, bundle, scorer, output, torch))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    summary = _summarize(rows, methods=METHODS, pairs=PAIRS)
    tied, changed = [], []
    for row in rows:
        fusion = row["fusion"]
        if fusion is None:
            continue
        sums = [_rank_sum(entry) for entry in fusion["fused_class_order"]]
        if sums.count(sums[1]) > 1:
            tied.append(row["seed"])
        if len(set(fusion["selected_classes"].values())) > 1:
            changed.append(row["seed"])
    summary["rank_sum_ties_at_second"] = tied
    summary["different_classes_by_tie_rule"] = changed
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS, "settings": SETTINGS,
            "summary": summary, "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the fusion tie investigation")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening fusion tie rule holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
