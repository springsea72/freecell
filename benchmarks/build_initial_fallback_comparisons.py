"""Build balanced opening comparisons from replayed fixed-budget search evidence."""

import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import sys

from artifact_integrity import file_fingerprint, manifest_file_reference
from audit_dataset import audit_dataset
from benchmarks.search_all_divergent_successors import _read_reference
from benchmarks.verify_initial_single_branch_comparison import _reference, _verify_search
from comparison_dataset_builder import comparison_from_sample
from console_io import configure_console_encoding
from dataset_builder import sample_from_state
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY
from trace_io import move_to_dict, moves_from_trace, trace_provenance
from train_policy import load_comparison_samples


def _load_evidence(path):
    proof_data = path.read_bytes()
    proof = json.loads(proof_data)
    evidence_path, evidence_data = _read_reference(path, proof["report"])
    evidence = json.loads(evidence_data)
    settings = {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}
    split = evidence["split"]
    training, holdout = set(split["training_seeds"]), set(split["reserved_holdout_seeds"])
    prior = set().union(*split["prior_seeds"].values())
    if (evidence["settings"] != settings or evidence["summary"] != proof["summary"] or proof["held_out_deals_in_output"]
            or proof["first_stage_searches_reproduced"] != len(training)
            or proof["successor_searches_reproduced"] != evidence["summary"]["legal_successors"]
            or [row["seed"] for row in evidence["cases"]] != split["training_seeds"]
            or len(evidence["cases"]) != len(training) or not holdout or training & holdout or (training | holdout) & prior):
        raise ValueError("search evidence lacks matching verification or isolated deal seeds")
    return evidence_path, evidence_data, proof_data, evidence


def _rank_openings(board, fallback):
    legal = board.generate_legal_moves()
    rows = fallback["successors"]
    classes, by_class = {}, defaultdict(set)
    winning = []
    for index, (move, row) in enumerate(zip(legal, rows, strict=True), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError(f"illegal opening at index {index}")
        class_id = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        solved = row["outcome"]["solved"]
        if (index, move_to_dict(move), class_id) != (row["index"], row["move"], row["symmetry_class"]) or type(solved) is not bool:
            raise ValueError(f"opening coordinates or result differ at index {index}")
        by_class[class_id].add(solved)
        if solved:
            winning.append(index)
    mixed = [key for key, statuses in by_class.items() if len(statuses) > 1]
    if (winning != fallback["solving_indices"] or mixed != fallback["mixed_symmetry_classes"]
            or sorted(row["heuristic_rank"] for row in rows) != list(range(1, len(legal) + 1))):
        raise ValueError("winning indices, scores or mixed symmetry classes disagree with the report")

    preferred_groups, rejected_by_class = defaultdict(list), {}
    for row in sorted(rows, key=lambda item: item["heuristic_rank"]):
        if row["outcome"]["solved"]:
            preferred_groups[row["symmetry_class"]].append(row)
    preferred = [row for bucket in zip_longest(*preferred_groups.values()) for row in bucket if row is not None]
    for row in sorted(rows, key=lambda item: (item["index"] != fallback["heuristic_index"], item["heuristic_rank"])):
        if by_class[row["symmetry_class"]] == {False}:
            rejected_by_class.setdefault(row["symmetry_class"], row)
    return legal, preferred, list(rejected_by_class.values())


def _make_pair(evidence_path, dataset, board, legal, seed, preferred, rejected, counts):
    for key, branch in (("preferred", preferred), ("rejected", rejected)):
        move = legal[branch["index"] - 1]
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError(f"seed {seed}: unable to apply {key} action")
        _verify_search(evidence_path, branch["outcome"], seed, child, FALLBACK_NODES, INITIAL_DEPTH - 1,
                       counts, key, prefix=(branch["move"],))
    trace_path, payload = _read_reference(evidence_path, preferred["outcome"]["trace"])
    trace = json.loads(payload)
    moves = moves_from_trace(trace)
    sample = sample_from_state(board, moves[0], seed, manifest_file_reference(trace_path, dataset), 0, len(moves))
    sample["trace_provenance"] = trace_provenance(trace, moves)
    pair = comparison_from_sample(sample, preferred["index"] - 1, rejected["index"] - 1,
                                  negative_strategy="fixed_budget_opening", rejected_rank=rejected["heuristic_rank"] - 1)
    pair["reason"] = "winning_opening_vs_unsolved_at_equal_budget"
    pair["opening_search"] = {
        "max_nodes": FALLBACK_NODES, "max_depth": INITIAL_DEPTH - 1,
        **{key: {"index": branch["index"], "symmetry_class": branch["symmetry_class"],
                 "reason": branch["outcome"]["reason"], "expanded_nodes": branch["outcome"]["expanded_nodes"]}
           for key, branch in (("preferred", preferred), ("rejected", rejected))},
    }
    return pair, trace_path


def run(verification, output_dir):
    evidence_path, evidence_data, proof_data, evidence = _load_evidence(verification)
    candidates = []
    mixed = {}
    for case in evidence["cases"]:
        fallback = case["fallback"]
        if fallback is None:
            continue
        seed = case["seed"]
        board = FreeCellGame(seed=seed)
        legal, preferred, rejected = _rank_openings(board, fallback)
        if fallback["mixed_symmetry_classes"]:
            mixed[seed] = fallback["mixed_symmetry_classes"]
        if preferred and rejected:
            candidates.append((seed, board, legal, preferred, rejected))
    if not candidates or [seed for seed, *_ in candidates] != evidence["summary"]["comparison_seeds"]:
        raise ValueError("verified comparison deals are missing or have no wholly unsolved class")
    per_deal = min(min(len(preferred), len(rejected)) for _, _, _, preferred, rejected in candidates)
    dataset = output_dir / "comparisons.jsonl"
    counts = Counter()
    pairs, traces = [], []
    for seed, board, legal, preferred, rejected in candidates:
        for positive, negative in zip(preferred[:per_deal], rejected[:per_deal], strict=True):
            pair, trace = _make_pair(evidence_path, dataset, board, legal, seed, positive, negative, counts)
            pairs.append(pair)
            traces.append(trace)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(dataset, pairs)
    audit = audit_dataset(dataset, traces, verify_state=True)
    if audit["verified_rows"] != len(pairs) or load_comparison_samples(dataset) != pairs:
        raise ValueError("comparison data did not pass provenance audit or training loader")
    target = output_dir / "manifest.json"
    size, digest = file_fingerprint(dataset)
    return {"comparison_dataset": {"path": dataset.name, "size_bytes": size, "sha256": digest},
            "search_evidence": _reference(evidence_path, evidence_data, target),
            "search_verification": _reference(verification, proof_data, target),
            "sampled_training_seeds": evidence["split"]["training_seeds"],
            "reserved_holdout_seeds": evidence["split"]["reserved_holdout_seeds"],
            "rows_per_seed": dict(Counter(pair["seed"] for pair in pairs)), "pairs_per_deal": per_deal,
            "mixed_symmetry_classes": mixed, "verified_searches": dict(counts), "provenance_audit": audit}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of training search evidence")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "manifest.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"initial fallback comparison build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
