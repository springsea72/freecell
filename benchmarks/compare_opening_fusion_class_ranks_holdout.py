"""Compare the first and second fused opening classes on reserved deals 4701–4750."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_fusion_tie_rules_holdout import _load_inputs as _load_previous_comparison
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_initial_opening_value_holdout import SEARCH_SETTINGS
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits, _load_inputs as _load_frozen_inputs
from benchmarks.compare_opening_rank_fusion_holdout import _rank_board
from benchmarks.verify_foundation_routing import _verified_report
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(4701, 4751))
STAGED_METHODS = ("heuristic_second", "action_second", "value_first", "value_second", "fusion_first", "fusion_second")
METHODS = ("direct", *STAGED_METHODS)
PAIRS = {"fusion_first_vs_second": ("fusion_second", "fusion_first"),
         "fusion_first_vs_value_first": ("value_first", "fusion_first"),
         "fusion_second_vs_value_second": ("value_second", "fusion_second"),
         "value_first_vs_second": ("value_second", "value_first")}
SETTINGS = {**SEARCH_SETTINGS, "action_model": "frozen", "value_model": "shared_encoder",
            "fusion": {"weights": [1, 1], "order": "ascending_rank_sum", "tie_break": "action_rank",
                       "representative": "action", "opening_ranks": [1, 2]}}


def _load_inputs(verification, target, torch):
    scan_path, scan, scan_refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    previous_proof, _ = read_file_reference(scan_path, scan["inputs"]["verification"])
    source, misses, previous_refs = _load_previous_comparison(previous_proof, target)
    previous_path, raw = read_file_reference(scan_path, scan["inputs"]["report"])
    previous = json.loads(raw)
    if (previous_path.resolve() != source.resolve() or _reference(previous_path, raw, target) != previous_refs["report"]
            or not proof["summary_independently_recounted"] or proof["independent_opening_searches"] != 382
            or proof["archived_branches_matched"] != 42 or proof["top_rank_entries_verified"] != 66
            or scan["deals"] != proof["deals"] or scan["deals"] != [case["seed"] for case in misses]):
        raise ValueError("the full opening scan does not match the verified previous comparison")

    tie_proof, _ = read_file_reference(source, previous["inputs"]["tie_investigation"]["verification"])
    bundle, scorer, earlier, validated = _load_frozen_inputs(tie_proof, target, torch)
    for name in ("frozen_manifest", "second_comparison"):
        path, data = read_file_reference(source, previous["inputs"][name])
        if _reference(path, data, target) != validated[name]:
            raise ValueError(f"the previous comparison has a different verified input: {name}")
    historical = set(range(3751, 3751 + earlier)) | set(previous["deals"])
    evaluation = set(DEALS)
    if (previous["prior_archived_deals_verified"] != earlier or historical != set(range(3751, 4701))
            or len(DEALS) != 50 or len(evaluation) != 50 or evaluation.intersection(historical)):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    manifest_path, raw = read_file_reference(source, previous["inputs"]["frozen_manifest"])
    _check_model_splits(manifest_path, raw, evaluation)
    return bundle, scorer, len(historical), {"opening_scan": scan_refs, "prior_comparison": previous_refs,
                                             "frozen_manifest": validated["frozen_manifest"]}


def _measure(seed, bundle, scorer, output, torch):
    fusion = None

    def choose(board):
        nonlocal fusion
        choices, fusion = _rank_board(board, bundle, scorer, torch)
        legal = board.generate_legal_moves()
        ranked = fusion["fused_class_order"]
        best_value = next(entry for entry in ranked if entry["value_rank"] == 1)
        extra_indices = {"value_first": best_value["value_representative_index"],
                         "fusion_first": ranked[0]["action_representative_index"]}
        by_name = dict(choices)
        by_name["fusion_second"] = by_name["fusion_action_representative"]
        for name, index in extra_indices.items():
            move = legal[index - 1]
            child = board.clone()
            if not child.apply_move(move):
                raise ValueError(f"the selected {name} opening is illegal")
            by_name[name] = move, child
        class_by_move = dict(zip(legal, fusion["class_by_opening"], strict=True))
        fusion["selected_classes"] = {name: class_by_move[by_name[name][0]] for name in STAGED_METHODS}
        return [(name, by_name[name]) for name in STAGED_METHODS]

    row = _search_selected_deal(seed, output, STAGED_METHODS, choose)
    return {**row, "fusion": fusion}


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
    summary["different_fusion_class_seeds"] = [row["seed"] for row in rows if row["fusion"] is not None
                                              and row["fusion"]["selected_classes"]["fusion_first"]
                                              != row["fusion"]["selected_classes"]["fusion_second"]]
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS, "settings": SETTINGS,
            "summary": summary, "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4651–4700 full opening scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening fusion class-rank holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
