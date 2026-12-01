"""Verify the selected full-budget fusion route on reserved deals 4751–4800."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import (
    ROUTES, _archive, _choose_ranks, _load_inputs as _load_calibration_sources, _summary as _calibration_summary,
)
from benchmarks.compare_initial_fallback_holdout import _search_selected_deal, _summarize
from benchmarks.compare_opening_fusion_class_ranks_holdout import SETTINGS as CLASS_SETTINGS, _load_inputs as _load_frozen_inputs
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_rank_fusion_holdout import _rank_board
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from learned_policy import _import_torch


DEALS = list(range(4751, 4801))
CANDIDATE = "fusion_second"
STAGED_METHODS = ("heuristic_second", "action_second", "value_second", "fusion_first", CANDIDATE, "prefer_value")
METHODS = ("direct", *STAGED_METHODS)
PAIRS = {"candidate_vs_fusion_first": ("fusion_first", CANDIDATE),
         "prefer_value_vs_candidate": (CANDIDATE, "prefer_value"),
         "prefer_value_vs_fusion_first": ("fusion_first", "prefer_value"),
         "prefer_value_vs_value_second": ("value_second", "prefer_value")}
SETTINGS = {**CLASS_SETTINGS, "frozen_candidate": CANDIDATE,
            "prefer_value": {"candidate_classes": [1, 2], "order": "ascending_value_rank", "tie_break": "fusion_rank"}}


def _load_inputs(verification, target, torch):
    source, calibration, calibration_refs = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    selection_rows = [row for cohort in calibration["cohorts"][:2] for row in cohort["cases"]]
    review_rows = [row for cohort in calibration["cohorts"][2:] for row in cohort["cases"]]
    selection_deals = [row["seed"] for row in selection_rows]
    review_deals = [row["seed"] for row in review_rows]
    selection = _calibration_summary(selection_rows)
    ranked = sorted(ROUTES, key=lambda name: (-selection["methods"][name]["solved"],
                                              selection["methods"][name]["expanded_nodes"]))
    if (len(calibration["cohorts"]) != 4 or proof["deals"] != 200 or proof["independent_opening_searches"] != 128
            or selection_deals != list(range(4551, 4651)) or review_deals != list(range(4651, 4751))
            or calibration["deals"] != selection_deals + review_deals or proof["selection_deals"] != selection_deals
            or proof["review_deals"] != review_deals or calibration["selection"] != selection
            or calibration["review"] != _calibration_summary(review_rows) or calibration["selection_order"] != ranked
            or calibration["settings"] != {"route_order_if_tied": list(ROUTES), "branch_nodes": SETTINGS["nodes_per_fallback"],
                                           "selection_deals": [4551, 4650], "review_deals": [4651, 4750]}
            or not (ranked[0] == calibration["candidate"] == proof["candidate"] == CANDIDATE)):
        raise ValueError("the routing archive does not match the preregistered candidate and selection protocol")

    latest_proof, _ = read_file_reference(source, calibration["inputs"]["full_opening_scans"][-1]["verification"])
    batches, _, validated = _load_calibration_sources(latest_proof, target)
    if [seed for _, batch, _ in batches for seed in batch["deals"]] != calibration["deals"]:
        raise ValueError("source cohorts differ from the verified route calibration")
    manifest, raw = read_file_reference(source, calibration["inputs"]["frozen_manifest"])
    if _reference(manifest, raw, target) != validated["frozen_manifest"]:
        raise ValueError("the routing archive uses a different frozen manifest")
    linked = [*calibration["inputs"]["cohorts"], *calibration["inputs"]["full_opening_scans"],
              calibration["inputs"]["tie_investigation"]]
    verified = [*validated["cohorts"], *validated["full_opening_scans"], validated["tie_investigation"]]
    for bundle_refs, expected in zip(linked, verified, strict=True):
        if {name: _reference(*read_file_reference(source, ref), target) for name, ref in bundle_refs.items()} != expected:
            raise ValueError("the routing archive references different verified sources")

    latest_path, latest, _ = batches[-1]
    prior_scan, _ = read_file_reference(latest_path, latest["inputs"]["opening_scan"]["verification"])
    bundle, scorer, earlier, history_refs = _load_frozen_inputs(prior_scan, target, torch)
    if history_refs["frozen_manifest"] != validated["frozen_manifest"] or latest["prior_archived_deals_verified"] != earlier:
        raise ValueError("historical comparison and route calibration use different frozen models or deal counts")
    historical = set(range(3751, 3751 + earlier)) | set(latest["deals"])
    evaluation = set(DEALS)
    if (historical != set(range(3751, 4751)) or len(DEALS) != 50 or len(evaluation) != 50
            or historical.intersection(evaluation)):
        raise ValueError("new deals overlap earlier evaluations or the historical archive is incomplete")
    _check_model_splits(manifest, raw, evaluation)
    return bundle, scorer, len(historical), {"calibration": calibration_refs, "frozen_manifest": validated["frozen_manifest"],
                                             "historical_sources": validated}


def _measure(seed, bundle, scorer, output, torch):
    fusion = None

    def choose(board):
        nonlocal fusion
        choices, fusion = _rank_board(board, bundle, scorer, torch)
        legal = board.generate_legal_moves()
        order = fusion["fused_class_order"]
        first_move = legal[order[0]["action_representative_index"] - 1]
        child = board.clone()
        if not child.apply_move(first_move):
            raise ValueError("first fusion representative is not legal")
        ranked = {1: (first_move, child), 2: dict(choices)["fusion_action_representative"]}
        ranks = _choose_ranks(order)
        selected = dict(choices[:3])
        selected.update({name: ranked[ranks[name]] for name in ("fusion_first", CANDIDATE, "prefer_value")})
        groups = dict(zip(legal, fusion["class_by_opening"], strict=True))
        fusion["selected_classes"] = {name: groups[selected[name][0]] for name in STAGED_METHODS}
        fusion["preferred_value_fusion_rank"] = ranks["prefer_value"]
        return [(name, selected[name]) for name in STAGED_METHODS]

    row = _search_selected_deal(seed, output, STAGED_METHODS, choose)
    return {**row, "fusion": fusion}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bundle, scorer, previous, inputs = _load_inputs(verification, output / "comparison.json", torch)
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
    summary["preferred_value_second_seeds"] = [row["seed"] for row in rows if row["fusion"] is not None
                                                and row["fusion"]["preferred_value_fusion_rank"] == 2]
    return {"inputs": inputs, "prior_archived_deals_verified": previous, "deals": DEALS, "settings": SETTINGS,
            "summary": summary, "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 4551–4750 route calibration")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening fusion route holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
