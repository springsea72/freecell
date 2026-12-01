"""Build state-only value supervision from verified fixed-budget opening searches."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import file_fingerprint, read_file_reference
from benchmarks.build_initial_fallback_comparisons import _load_evidence
from benchmarks.compare_initial_fallback_value_holdout import _previous_evaluations
from benchmarks.verify_initial_single_branch_comparison import _reference, _verify_search
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from solver_value_dataset_builder import BOUNDED_OPENING_VALUE_SOURCE, VALUE_DATASET_VERSION
from trace_io import move_to_dict
from train_policy import _load_value_partitions, load_value_samples


TRAINING_RANGE = list(range(3701, 3751))
RESERVED_HOLDOUT = list(range(4401, 4451))
LATER_EVALUATIONS = (("initial_fallback_value_holdout_4301_4350", 4301, 4350),
                     ("initial_fallback_state_value_holdout_4351_4400", 4351, 4400))


def _verify_isolation(verification, target, evidence):
    archive_root = verification.parent.parent
    previous, sources = _previous_evaluations(archive_root, target)
    for name, first, last in LATER_EVALUATIONS:
        proof_path = archive_root / name / "verification.json"
        proof_data = proof_path.read_bytes()
        proof = json.loads(proof_data)
        report_path, report_data = read_file_reference(proof_path, proof["report"])
        report = json.loads(report_data)
        deals = list(range(first, last + 1))
        if (report["deals"] != deals or [row["seed"] for row in report["cases"]] != deals
                or previous.intersection(deals) or not proof["byte_identical_reproduction"] or not proof["summary_recounted"]):
            raise ValueError(f"earlier evaluation does not match its verified cohort: {name}")
        previous.update(deals)
        sources[name] = {"report": _reference(report_path, report_data, target),
                         "verification": _reference(proof_path, proof_data, target)}
    split = evidence["split"]
    historical = set().union(*split["prior_seeds"].values())
    reserved = set(RESERVED_HOLDOUT)
    training = set(TRAINING_RANGE)
    if (split["training_seeds"] != TRAINING_RANGE or previous != set(range(3751, 4401))
            or (training | reserved) & (previous | historical) or training & reserved):
        raise ValueError("the value dataset or reserved holdout overlaps prior deal seeds")
    return sources


def _replay_case(source, case, counts):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    first = case["first_stage"]
    _verify_search(source, first, seed, board, FIRST_STAGE_NODES, INITIAL_DEPTH, counts, "first_stage")
    fallback = case["fallback"]
    if first["solved"] != (fallback is None):
        raise ValueError("first-stage outcome and opening evidence disagree")
    if fallback is None:
        return [], []

    classes, by_class = {}, defaultdict(list)
    rows = []
    for index, (move, branch) in enumerate(zip(board.generate_legal_moves(), fallback["successors"], strict=True), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError(f"illegal opening at index {index}")
        state_key = child.state_key()
        group = classes.setdefault(symmetric_state_key(state_key), len(classes) + 1)
        opening = move_to_dict(move)
        outcome = branch["outcome"]
        if (index, opening, group) != (branch["index"], branch["move"], branch["symmetry_class"]) or type(outcome["solved"]) is not bool:
            raise ValueError(f"opening coordinates or result differ at index {index}")
        _verify_search(source, outcome, seed, child, FALLBACK_NODES, INITIAL_DEPTH - 1, counts, "opening", prefix=(opening,))
        row = {"version": VALUE_DATASET_VERSION, "source": BOUNDED_OPENING_VALUE_SOURCE, "seed": seed,
               "state": state_to_dict(child), "state_key": state_key, "state_value": float(outcome["solved"]),
               "opening_index": index, "opening_move": opening, "symmetry_class": group}
        by_class[group].append(row)
        rows.append(row)
    mixed = []
    for group, members in by_class.items():
        positive = [row["opening_index"] for row in members if row["state_value"] == 1]
        negative = [row["opening_index"] for row in members if row["state_value"] == 0]
        if positive and negative:
            mixed.append({"seed": seed, "symmetry_class": group, "winning_indices": positive, "unsolved_indices": negative})
    if ([row["opening_index"] for row in rows if row["state_value"] == 1] != fallback["solving_indices"]
            or [row["symmetry_class"] for row in mixed] != fallback["mixed_symmetry_classes"]
            or len(classes) != fallback["symmetry_classes"]):
        raise ValueError("opening labels or symmetry classes do not match verified evidence")
    return rows, mixed


def _verify_folds(dataset, rows):
    by_deal = Counter(row["seed"] for row in rows)
    positives = Counter(row["seed"] for row in rows if row["state_value"] == 1)
    recoverable = sorted(positives)
    others = sorted(by_deal.keys() - positives.keys())
    if len(recoverable) != 4 or len(others) != 8:
        raise ValueError("the source no longer has four recoverable and eight unsolved training deals")
    loaded, total, held_out = load_value_samples(dataset)
    if len(loaded) != len(rows) or total != len(rows) or held_out:
        raise ValueError("value loader collapsed or skipped actual opening states")
    folds = []
    for number, seed in enumerate(recoverable):
        validation = sorted([seed, *others[number::len(recoverable)]])
        training = sorted(by_deal.keys() - set(validation))
        train_rows, validation_rows, total, held_out = _load_value_partitions(dataset, set(validation))
        training_count = sum(by_deal[s] for s in training)
        validation_count = sum(by_deal[s] for s in validation)
        if (len(train_rows) != training_count or len(validation_rows) != validation_count
                or total != len(rows) or held_out != validation_count
                or {row["seed"] for row in train_rows} != set(training)
                or {row["seed"] for row in validation_rows} != set(validation)):
            raise ValueError("value loader partitions do not match the planned validation deals")
        folds.append({"fold": number + 1, "training_seeds": training, "validation_seeds": validation,
                      "training_rows": training_count, "validation_rows": validation_count,
                      "training_positive_rows": sum(positives[s] for s in training),
                      "validation_positive_rows": positives[seed]})
    return folds, {seed: {"rows": n, "positive_rows": positives[seed]} for seed, n in by_deal.items()}


def run(verification, output_dir):
    source, evidence_data, proof_data, evidence = _load_evidence(verification)
    target = output_dir / "manifest.json"
    prior = _verify_isolation(verification, target, evidence)
    counts = Counter()
    rows, mixed = [], []
    for case in evidence["cases"]:
        try:
            samples, conflicts = _replay_case(source, case, counts)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        rows.extend(samples)
        mixed.extend(conflicts)
    summary = evidence["summary"]
    if (len(rows) != summary["legal_successors"] or counts["opening_traces"] != summary["winning_successors"]
            or counts["first_stage_traces"] != summary["first_stage_wins"] or len(mixed) != summary["mixed_symmetry_classes"]):
        raise ValueError("replayed counts differ from verified training evidence")
    output_dir.mkdir(parents=True, exist_ok=False)
    dataset = output_dir / "value_dataset.jsonl"
    write_jsonl(dataset, rows)
    folds, by_deal = _verify_folds(dataset, rows)
    size, digest = file_fingerprint(dataset)
    return {
        "inputs": {"search_evidence": _reference(source, evidence_data, target),
                   "search_verification": _reference(verification, proof_data, target), "prior_evaluations": prior},
        "value_dataset": {"path": dataset.name, "size_bytes": size, "sha256": digest},
        "sampled_training_seeds": TRAINING_RANGE, "reserved_holdout_seeds": RESERVED_HOLDOUT,
        "target": {"source": BOUNDED_OPENING_VALUE_SOURCE, "max_nodes": FALLBACK_NODES, "max_depth": INITIAL_DEPTH - 1,
                   "search_priority": evidence["settings"]["search_priority"], "collapse_symmetries": True,
                   "winning_value": 1.0, "unsolved_value": 0.0},
        "rows": len(rows), "positive_rows": counts["opening_traces"], "negative_rows": len(rows) - counts["opening_traces"],
        "rows_per_seed": by_deal, "verified_searches": dict(counts), "mixed_symmetry_classes": mixed, "folds": folds,
    }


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
        print(f"opening value dataset build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
