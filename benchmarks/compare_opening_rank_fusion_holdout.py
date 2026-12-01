"""Compare fused symmetry-class rankings on reserved deals 4551–4600."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_initial_fallback_state_value import _successor_values
from benchmarks.analyze_opening_continuation_holdout import _load_inputs as _load_archived_inputs
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_initial_opening_value_holdout import SEARCH_SETTINGS, _opening_children
from benchmarks.compare_opening_continuation_holdout import DEALS as PREVIOUS_DEALS
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import symmetric_state_key
from learned_policy import _import_torch
from learned_policy_eval import _rerank_adjustment


DEALS = list(range(4551, 4601))
STAGED_METHODS = ("heuristic_second", "action_second", "value_second", "fusion_action_representative", "fusion_value_representative")
METHODS = ("direct", *STAGED_METHODS)
PAIRS = {
    "fusion_action_representative_vs_action_second": ("action_second", "fusion_action_representative"),
    "fusion_value_representative_vs_value_second": ("value_second", "fusion_value_representative"),
    "value_representative_vs_action_representative": ("fusion_action_representative", "fusion_value_representative"),
}
SETTINGS = {**SEARCH_SETTINGS, "opening_rank": 2, "action_model": "frozen", "value_model": "shared_encoder",
            "fusion": {"weights": [1, 1], "order": "ascending_rank_sum", "tie_break": "action_rank"}}


def _load_inputs(verification, target, torch, *, deals):
    scan_path, scan, scan_refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    if (not proof["summary_independently_recounted"] or proof["deals"] != 16
            or proof["legal_openings"] != 559 or proof["independent_branch_searches"] != 1118
            or proof["archived_branches_matched"] != 64 or [row["seed"] for row in scan["cases"]] != scan["deals"]):
        raise ValueError("the archived opening analysis does not match the verified scan")

    holdout_proof, _ = read_file_reference(scan_path, scan["inputs"]["verification"])
    source, misses, bundle, scorer, validated = _load_archived_inputs(holdout_proof, target, torch)
    expected_source, raw = read_file_reference(scan_path, scan["inputs"]["comparison"])
    holdout = json.loads(raw)
    if (expected_source.resolve() != source.resolve() or _reference(source, raw, target) != validated["comparison"]
            or holdout["deals"] != PREVIOUS_DEALS or scan["deals"] != [row["seed"] for row in misses]
            or holdout["prior_archived_deals_verified"] != 750):
        raise ValueError("the verified opening scan does not account for the preceding holdout")

    manifest_path, manifest_data = read_file_reference(scan_path, scan["inputs"]["frozen_manifest"])
    if _reference(manifest_path, manifest_data, target) != validated["frozen_manifest"]:
        raise ValueError("the archived search and analysis use different frozen models")
    manifest = json.loads(manifest_data)
    historical = set(range(3751, 4501)) | set(holdout["deals"])
    evaluation = set(deals)
    if len(historical) != 800 or len(evaluation) != 50 or historical.intersection(evaluation):
        raise ValueError("new deals overlap historical evaluations or archive coverage is incomplete")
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
    return bundle, scorer, len(historical), {**validated, "opening_scan": scan_refs}


def _rank_classes(scores, groups):
    ordered = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    representatives = {}
    for index in ordered:
        representatives.setdefault(groups[index], index + 1)
    return {group: (rank, index) for rank, (group, index) in enumerate(representatives.items(), 1)}


def _fuse_classes(action, value):
    if action.keys() != value.keys() or len(action) < 2:
        raise ValueError("both rankings must contain the same two or more opening classes")
    groups = sorted(action, key=lambda group: (action[group][0] + value[group][0], action[group][0]))
    return [{"symmetry_class": group, "action_rank": action[group][0], "value_rank": value[group][0],
             "action_representative_index": action[group][1], "value_representative_index": value[group][1]}
            for group in groups]


def _rank_board(board, bundle, scorer, torch):
    legal = board.generate_legal_moves()
    children = _opening_children(board, legal)
    classes = {}
    groups = []
    for child in children:
        identity = symmetric_state_key(child.state_key())
        groups.append(classes.setdefault(identity, len(classes) + 1))
    raw = scorer(board, legal, state_key=board.state_key())
    if [move for move, _ in raw] != legal or any(not isfinite(score) for _, score in raw):
        raise ValueError("action scorer returned invalid opening scores")
    heuristic = [_rerank_adjustment(board, move) for move in legal]
    action = [score + bonus for (_, score), bonus in zip(raw, heuristic, strict=True)]
    value = _successor_values(children, bundle, torch)
    action_classes = _rank_classes(action, groups)
    value_classes = _rank_classes(value, groups)
    fused = _fuse_classes(action_classes, value_classes)
    selected = fused[1]
    choices = {
        "heuristic_second": list(_rank_classes(heuristic, groups).values())[1][1],
        "action_second": list(action_classes.values())[1][1],
        "value_second": list(value_classes.values())[1][1],
        "fusion_action_representative": selected["action_representative_index"],
        "fusion_value_representative": selected["value_representative_index"],
    }
    return [(name, (legal[index - 1], children[index - 1])) for name, index in choices.items()], {
        "selected_class": selected["symmetry_class"], "fused_class_order": fused, "class_by_opening": groups,
    }


def _measure(seed, bundle, scorer, output, torch):
    fusion = None

    def choose(board):
        nonlocal fusion
        branches, fusion = _rank_board(board, bundle, scorer, torch)
        return branches

    row = _search_selected_deal(seed, output, STAGED_METHODS, choose)
    return {**row, "fusion": fusion}


def _measure_batch(deals, bundle, scorer, output, torch):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_measure(seed, bundle, scorer, output, torch))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    return rows


def run(verification, output):
    target = output / "comparison.json"
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bundle, scorer, previous, inputs = _load_inputs(verification, target, torch, deals=DEALS)
    rows = _measure_batch(DEALS, bundle, scorer, output, torch)
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS,
            "settings": SETTINGS,
            "summary": _summarize(rows, methods=METHODS, pairs=PAIRS), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the dual-budget opening analysis")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening rank fusion holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
