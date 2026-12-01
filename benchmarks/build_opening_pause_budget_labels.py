"""Label opening-queue snapshots by the outcome of their original continuation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_probe_queue_selectors import _pause_details, _start_probe
from benchmarks.compare_opening_shortlist_probe_holdout import DEPTH, _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import (
    DEALS as PREVIOUS_DEALS, FIRST, SECOND, SETTINGS as PREVIOUS_SETTINGS, _summary as _previous_summary,
)
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.train_opening_budget_values import _load_inputs as _load_opening_labels, _load_partition
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from learned_policy import _import_torch
from opening_fusion import score_pending_openings, state_dict_from_key


VERSION = 1
TARGET_NODES = 1080
RESERVED = (5601, 5650)
PARTITIONS = ("training", "review")
SETTINGS = {
    "probe_limits": [FIRST, SECOND], "target_nodes": TARGET_NODES, "depth": DEPTH, "search_priority": "default",
    "collapse_symmetries": True, "shortlist_order": PREVIOUS_SETTINGS["shortlist_order"],
    "candidate_limit": PREVIOUS_SETTINGS["candidate_limit"], "pending_state": PREVIOUS_SETTINGS["pending_state"],
    "score_tie": "original_probe_order", "target_queue": "same_queue_as_both_snapshots",
    "unit_of_partition": "deal_seed",
}


def _inputs(labels_verification, staged_verification, target, torch):
    path, manifest, archived, value, scorer, refs = _load_opening_labels(labels_verification, target)
    staged_path, staged, staged_refs = _archive(staged_verification, target, summary_key=SUMMARY_KEY)
    staged_proof = json.loads(staged_verification.read_bytes())
    staged_frozen, raw = read_file_reference(staged_path, staged["inputs"]["frozen_manifest"])
    if (staged["settings"] != PREVIOUS_SETTINGS or staged["deals"] != PREVIOUS_DEALS
            or [row["seed"] for row in staged["cases"]] != PREVIOUS_DEALS
            or staged["summary"] != _previous_summary(staged["cases"])
            or staged_proof["independent_primary_deals"] != len(PREVIOUS_DEALS)
            or refs["frozen_manifest"] != _reference(staged_frozen, raw, target)):
        raise ValueError("the staged holdout and label archive use different verified settings")
    _check_model_splits(staged_frozen, raw, set(range(RESERVED[0], RESERVED[1] + 1)))
    partitions = {name: _load_partition(name, path, manifest, archived, value, scorer, torch) for name in PARTITIONS}
    training, review = partitions["training"], partitions["review"]
    if (len(training) != 38 or len(review) != 71 or training.keys() & review.keys()
            or set(training) | set(review) != set(archived)
            or any(seed in range(RESERVED[0], RESERVED[1] + 1) for seed in (*training, *review))):
        raise ValueError("the frozen training and review seed lists do not match the source partition")
    files = {name: _reference(*read_file_reference(path, manifest["partitions"][name]["file"]), target)
             for name in PARTITIONS}
    return partitions, value, scorer, {**refs, "source_partition_files": files, "staged_holdout": staged_refs}


def _snapshot(record, node, probe):
    if node is None:
        return None
    return {**record, "state": state_dict_from_key(node.state_key), "expanded_nodes": probe.expanded_nodes,
            "generated_nodes": probe.generated_nodes}


def _measure(seed, archived, value, scorer, torch, output):
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    if len(choices) != SETTINGS["candidate_limit"]:
        raise ValueError("the archived deal does not have the expected fixed shortlist size")
    for identity, _, board in choices:
        source = archived["rows"][identity["index"] - 1]
        if (source["opening_move"] != identity["move"] or source["symmetry_class"] != identity["symmetry_class"]
                or source["value_class_rank"] != identity["value_rank"] or source["state"] != state_to_dict(board)):
            raise ValueError("the shortlisted opening differs from the verified labels")

    def check_outcome(identity, result):
        if result.solved:
            source = archived["rows"][identity["index"] - 1]
            old = {key: item for key, item in source["outcomes"]["1250"].items() if key != "reused"}
            _check_result(result, old)

    return _measure_shortlist(seed, choices, value, torch, output, check_outcome)


def _measure_shortlist(seed, choices, value, torch, output, check_outcome):
    rows, nodes = [], {str(FIRST): [], str(SECOND): []}
    for position, (identity, move, board) in enumerate(choices, 1):
        pauses = []
        first, result, queue, node = _start_probe(identity, board, probe_nodes=FIRST, pauses=pauses)
        stages = {str(FIRST): first["probe"]}
        snapshots = {str(FIRST): _snapshot(first["pending"], node, result), str(SECOND): None}
        if node is not None:
            nodes[str(FIRST)].append((position - 1, node))
        if queue is not None:
            pauses.clear()
            result = queue.resume(SECOND)
            node, descriptor = _pause_details(result, pauses)
            stages[str(SECOND)] = _result_fields(result)
            snapshots[str(SECOND)] = _snapshot(descriptor, node, result)
            if node is not None:
                nodes[str(SECOND)].append((position - 1, node))
                result = queue.resume(TARGET_NODES)
        check_outcome(identity, result)
        trace = output / "traces" / f"seed_{seed:06d}" / f"move_{identity['index']:03d}.json"
        outcome = _result(result, trace, output, seed, TARGET_NODES, DEPTH, prefix=(move,))
        rows.append({"seed": seed, "probe_order": position, **identity, "snapshots": snapshots,
                     "probes": stages, "outcome": outcome})
    for budget, items in nodes.items():
        scores = score_pending_openings([node for _, node in items], value, torch)
        for (index, _), score in zip(items, scores, strict=True):
            rows[index]["snapshots"][budget]["frozen_value"] = score
    return rows


def _summary(rows):
    cases = defaultdict(list)
    for row in rows:
        cases[row["seed"]].append(row)
    wins = {seed: [row for row in candidates if row["outcome"]["solved"]] for seed, candidates in cases.items()}
    top_two = {}
    for budget in (str(FIRST), str(SECOND)):
        covered = []
        for seed, records in cases.items():
            eligible = [row for row in records if row["snapshots"][budget] is not None]
            ranked = sorted(eligible, key=lambda row: (-row["snapshots"][budget]["frozen_value"], row["probe_order"]))[:2]
            if any(row["outcome"]["solved"] for row in ranked):
                covered.append(seed)
        top_two[budget] = covered
    return {"seeds": list(cases), "candidates": len(rows), "winning_candidates": sum(map(len, wins.values())),
            "recoverable_seeds": [seed for seed, successful in wins.items() if successful],
            "mixed_outcome_seeds": [seed for seed, successful in wins.items() if 0 < len(successful) < len(cases[seed])],
            "total_snapshots": {budget: sum(row["snapshots"][budget] is not None for row in rows) for budget in top_two},
            "positive_snapshots": {budget: sum(row["outcome"]["solved"] and row["snapshots"][budget] is not None for row in rows)
                                   for budget in top_two},
            "frozen_top_two_covered_seeds": top_two}


def run(labels_verification, staged_verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    target = output / "manifest.json"
    partitions, value, scorer, refs = _inputs(labels_verification, staged_verification, target, torch)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, deals in partitions.items():
        rows = []
        for i, (seed, labels) in enumerate(deals.items(), 1):
            try:
                rows.extend(_measure(seed, labels, value, scorer, torch, output))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"{name}, seed {seed}: {exc}") from exc
            if i % 10 == 0 or i == len(deals):
                print(f"{name}: labeled {i}/{len(deals)} deals", file=sys.stderr, flush=True)
        path = output / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest[name] = {"file": _reference(path, path.read_bytes(), target), **_summary(rows)}
    return {"version": VERSION, "settings": SETTINGS, "reserved_seed_range": list(RESERVED),
            "inputs": refs, "partitions": manifest}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-verification", required=True, type=Path)
    parser.add_argument("--staged-verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "manifest.json"
    try:
        write_json(target, run(args.labels_verification, args.staged_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pause budget labels failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
