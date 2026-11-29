"""Compare two-branch coverage of fixed model scores on verified legal successors."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path

from artifact_integrity import manifest_file_reference
from benchmarks.compare_heuristic_branches import BRANCH_BUDGET, BRANCH_DEPTH
from benchmarks.policy_divergence_search import _decision_pair
from benchmarks.search_all_divergent_successors import _load_failures, _read_reference
from compare_policy import ARMS, SPLIT_FIELDS, WIN_OUTCOMES
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import symmetric_state_key
from learned_policy import _import_torch, load_checkpoint, prepare_legal_move_scorer
from learned_policy_eval import _rerank_adjustment, _reranked_score
from solver import DEFAULT_SEARCH_PRIORITY
from trace_io import move_to_dict


SCORING = ("model", "combined")


def _fingerprint(payload):
    return {"size_bytes": len(payload), "sha256": sha256(payload).hexdigest()}


def _checkpoint_specs(archive_path, archive, selections):
    groups = {(g["training_seed"], g["first_deal"]): g for g in archive["groups"]}
    specs = {}
    evaluations = defaultdict(set)
    group_keys = {}
    for selection in selections:
        training, first, last = (selection[name] for name in ("training_seed", "first_deal", "last_deal"))
        path, payload = _read_reference(archive_path, groups[training, first]["source_report"])
        report = json.loads(payload)
        if report["deals"] != list(range(first, last + 1)) or report["settings"].get("require_holdout") is not True:
            raise ValueError(f"unexpected evaluation deals or settings: {path}")
        evaluations[training].update(report["deals"])
        group_keys.update({(training, seed): first for seed in report["deals"]})
        for arm in ARMS:
            reference = report["checkpoints"][arm]
            spec = ((path.parent / reference["reference"]).resolve(), reference["sha256"])
            if specs.setdefault((training, arm), spec) != spec or reference["training_seed"] != training:
                raise ValueError(f"checkpoint differs across archive groups: {training}, {arm}")
    return specs, evaluations, group_keys


def _check_split(metadata, training, evaluation):
    split = metadata.get("data_split")
    if not isinstance(split, dict):
        raise ValueError("checkpoint is missing its data split")
    fields = {}
    for field in SPLIT_FIELDS:
        values = split.get(field)
        if not isinstance(values, list) or any(type(seed) is not int for seed in values):
            raise ValueError(f"invalid checkpoint split field: {field}")
        if evaluation.intersection(values):
            raise ValueError(f"checkpoint {field} overlaps evaluation deals")
        fields[field] = sorted(values)
    training_deals = set(fields["train_seeds"]) | set(fields["comparison_train_seeds"]) | set(fields["value_train_seeds"])
    if metadata.get("seed") != training or training_deals.intersection(fields["validation_seeds"]):
        raise ValueError("checkpoint training seed or validation split does not match")
    return fields


def _load_scorers(specs, evaluations, target):
    scorers = {}
    checkpoints = defaultdict(dict)
    for (training, arm), (path, digest) in sorted(specs.items()):
        bundle, checksum = load_checkpoint(path, device="cpu", expected_sha256=digest)
        fields = _check_split(bundle.metadata, training, evaluations[training])
        weight = bundle.metadata.get("value_loss_weight")
        if type(weight) not in (float, int) or not isfinite(weight) or (weight != 0 if arm == "control" else weight <= 0):
            raise ValueError(f"unexpected value loss weight: {training}, {arm}")
        checkpoints[training][arm] = {
            "path": manifest_file_reference(path, target), "sha256": checksum, "data_split": fields,
            "value_loss_weight": weight,
        }
        scorers[training, arm] = prepare_legal_move_scorer(bundle, "cpu")
    for arms in checkpoints.values():
        for field in ("train_seeds", "validation_seeds", "comparison_train_seeds"):
            if arms["control"]["data_split"][field] != arms["candidate"]["data_split"][field]:
                raise ValueError(f"checkpoint pair has different {field}")
    return scorers, dict(checkpoints)


def _pick_moves(branches, scores):
    ordered = sorted(branches, key=scores.__getitem__, reverse=True)
    chosen = {}
    for move in ordered:
        branch = branches[move]
        chosen.setdefault(branch["symmetry_class"], move)
        if len(chosen) == 2:
            break
    return list(chosen.values())


def _selection_outcome(branches):
    return {"indices": [branch["index"] for branch in branches], "solved": any(branch["solved"] for branch in branches),
            "expanded_nodes": sum(branch["expanded_nodes"] for branch in branches)}


def _select(branches, scores):
    return _selection_outcome([branches[move] for move in _pick_moves(branches, scores)])


def _model_scores(board, legal, scorer):
    native = dict(scorer(board, legal, state_key=board.state_key()))
    if native.keys() != set(legal) or not all(isfinite(score) for score in native.values()):
        raise ValueError("checkpoint did not score every legal move")
    return {"model": native, "combined": {move: _reranked_score(board, move, native[move]) for move in legal}}


def _score_case(row, archived, previous, first_deal, scorers):
    pair, board, _, _ = _decision_pair(archived)
    legal = board.generate_legal_moves()
    if (row["common_prefix"] != previous["common_prefix"] or row["search_start_step"] != len(pair.prefix) + 1
            or row["seed"] != pair.seed or [move_to_dict(move) for move in legal] != [b["move"] for b in row["successors"]]):
        raise ValueError(f"successors do not match archived position: {pair.seed}")
    classes = {}
    branches = {}
    for index, (move, branch) in enumerate(zip(legal, row["successors"], strict=True), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError("generated successor is illegal")
        class_id = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        outcome = branch["outcome"]
        if (branch["symmetry_class"] != class_id or type(outcome["solved"]) is not bool
                or type(outcome["expanded_nodes"]) is not int or not 0 <= outcome["expanded_nodes"] <= BRANCH_BUDGET):
            raise ValueError(f"invalid recorded successor: {pair.seed}, move {index}")
        branches[move] = {"index": index, "move": branch["move"], "symmetry_class": class_id,
                          "solved": outcome["solved"], "expanded_nodes": outcome["expanded_nodes"]}
    adjustment = {move: _rerank_adjustment(board, move) for move in legal}
    heuristic = _select(branches, adjustment)
    actual_choices = {f"rank_{rank}": row["successors"][index - 1]["move"]
                      for rank, index in enumerate(heuristic["indices"], 1)}
    if (actual_choices != previous["heuristic_choices"] or any(heuristic[field] != previous["heuristic"][field]
            for field in ("solved", "expanded_nodes")) or sum(b["solved"] for b in branches.values()) != row["solving_successors"]):
        raise ValueError(f"recorded heuristic selections or outcomes do not match: {pair.seed}")

    scores = {}
    choices = {mode: {} for mode in SCORING}
    for arm in ARMS:
        scores[arm] = _model_scores(board, legal, scorers[arm])
        for mode in SCORING:
            choices[mode][arm] = _select(branches, scores[arm][mode])
    for move, branch in branches.items():
        branch["heuristic_score"] = adjustment[move]
        branch["scores"] = {arm: {mode: scores[arm][mode][move] for mode in SCORING} for arm in ARMS}
    return {"training_seed": row["training_seed"], "seed": pair.seed, "first_deal": first_deal,
            "heuristic": heuristic, "choices": choices, "successors": list(branches.values())}


def _paired(rows, left, right):
    counts = Counter(WIN_OUTCOMES[left(row)["solved"], right(row)["solved"]] for row in rows)
    return {label: counts[label] for label in WIN_OUTCOMES.values()}


def _summarize(rows):
    def measure(selected):
        outcomes = [selected(row) for row in rows]
        return {"solved": sum(row["solved"] for row in outcomes), "expanded_nodes": sum(row["expanded_nodes"] for row in outcomes)}

    def heuristic(row):
        return row["heuristic"]

    modes = {}
    for mode in SCORING:
        def control(row):
            return row["choices"][mode]["control"]

        def candidate(row):
            return row["choices"][mode]["candidate"]

        modes[mode] = {
            "control": measure(control), "candidate": measure(candidate), "paired": _paired(rows, control, candidate),
            "heuristic_vs_control": _paired(rows, heuristic, control),
            "heuristic_vs_candidate": _paired(rows, heuristic, candidate),
        }
    return {"cases": len(rows), "distinct_deals": len({row["seed"] for row in rows}),
            "heuristic": measure(heuristic), "modes": modes}


def run(successors_path, target):
    payload = successors_path.read_bytes()
    report = json.loads(payload)
    if report["settings"] != {"nodes_per_successor": BRANCH_BUDGET, "successor_depth": BRANCH_DEPTH,
                              "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY}:
        raise ValueError("incompatible successor search settings")
    previous_path, previous_payload = _read_reference(successors_path, report["source_comparison"])
    previous = json.loads(previous_payload)
    archive_path, archive_payload = _read_reference(previous_path, previous["source_summary"])
    failures, expected = _load_failures(previous_path)
    rows = {(row["training_seed"], row["seed"]): row for row in report["cases"]}
    if expected != _fingerprint(previous_payload) or len(rows) != len(report["cases"]) or rows.keys() != failures.keys():
        raise ValueError("successor archive does not cover exactly the archived direct-search failures")
    specs, evaluations, group_keys = _checkpoint_specs(
        archive_path, json.loads(archive_payload), (group["selection"] for group in previous["groups"]),
    )
    torch = _import_torch()
    torch.set_num_threads(1)
    scorers, checkpoints = _load_scorers(specs, evaluations, target)
    results = []
    for key, row in sorted(rows.items()):
        archived, prior, _ = failures[key]
        active = {arm: scorers[key[0], arm] for arm in ARMS}
        results.append(_score_case(row, archived, prior, group_keys[key], active))
    per_group = defaultdict(list)
    per_training_seed = defaultdict(list)
    for row in results:
        per_group[row["training_seed"], row["first_deal"]].append(row)
        per_training_seed[row["training_seed"]].append(row)
    return {
        "source_successors": {"path": manifest_file_reference(successors_path, target), **_fingerprint(payload)},
        "settings": {"nodes_per_branch": BRANCH_BUDGET, "branch_depth": BRANCH_DEPTH, "device": "cpu",
                     "pytorch_version": str(torch.__version__), "pytorch_threads": torch.get_num_threads()},
        "evaluation_deals": {seed: sorted(deals) for seed, deals in evaluations.items()}, "checkpoints": checkpoints,
        "groups": [{"training_seed": seed, "first_deal": first, **_summarize(rows)}
                   for (seed, first), rows in sorted(per_group.items())],
        "by_training_seed": {seed: _summarize(rows) for seed, rows in per_training_seed.items()},
        "summary": _summarize(results), "cases": results,
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--successors", type=Path, required=True, help="Report from search_all_divergent_successors")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the model ranking comparison")
    args = parser.parse_args(argv)
    target = args.output_dir / "rankings.json"
    try:
        report = run(args.successors, target)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(target, report)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"successor scoring failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
