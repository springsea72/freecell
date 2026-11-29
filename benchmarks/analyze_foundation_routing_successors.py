"""Search every legal opening on the 30 shared misses of the two frozen models."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_initial_fallback_holdout import _rank
from benchmarks.compare_foundation_routing_holdout import _settings
from benchmarks.compare_foundation_routing_pooled import _check_outcome, _same_references
from benchmarks.compare_foundation_routing_value import DEALS, MODELS
from benchmarks.compare_initial_fallback_budget import _observed
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, FOUNDATION_CONTINUATION_THRESHOLD, INITIAL_DEPTH
from learned_policy_eval import _reranked_score
from solver import DEFAULT_SEARCH_PRIORITY
from trace_io import move_from_dict, move_to_dict


METHODS = ("heuristic_staged", *MODELS)


def _load_inputs(verification, target):
    value_path, value, value_refs = _verified_report(verification, target)
    proof = json.loads(verification.read_bytes())
    pooled_proof, _ = read_file_reference(value_path, value["inputs"]["pooled"]["verification"])
    pooled_path, pooled, pooled_refs = _verified_report(pooled_proof, target)
    cases = value["cases"]
    selected = [case for case in cases if not any(arm["outcome"]["solved"] for arm in case["methods"].values())]
    expected = {**_settings(value["settings"]["pytorch_version"]), "fallback_rank": 2, "fallback_depth": INITIAL_DEPTH - 1}
    if (value["deals"] != DEALS or pooled["deals"] != DEALS or [row["seed"] for row in pooled["cases"]] != DEALS
            or value["settings"] != expected or value["rule"] != pooled["rule"]
            or value["rule"]["threshold"] != FOUNDATION_CONTINUATION_THRESHOLD
            or not _same_references(value["inputs"]["pooled"], pooled_refs)
            or value["checkpoints"][MODELS[0]]["sha256"] != pooled["checkpoint"]["sha256"]
            or len(cases) != 31 or len(selected) != 30
            or [case["seed"] for case in cases] != value["model_branch_deals"]
            or value["model_branch_deals"] != pooled["summary"]["routing"]["model_branch"]
            or value["model_branch_deals"] != proof["model_branch_deals"]
            or proof["branch_results_reproduced"] != len(MODELS) * len(cases)
            or proof["legal_actions_independently_scored"] != sum(len(case["actions"]) for case in cases)
            or not proof["paired_counts_independently_verified"]):
        raise ValueError("shared misses do not match the verified value comparison and pooled report")
    return value_path, pooled_path, selected, {row["seed"]: row for row in pooled["cases"]}, {
        "value_comparison": value_refs, "pooled": pooled_refs,
    }


def _checked_raw_scores(board, legal, actions):
    if [action["move"] for action in actions] != list(map(move_to_dict, legal)):
        raise ValueError("verified action order differs from the generated legal openings")
    raw = {name: [(move, action["raw_scores"][name]) for move, action in zip(legal, actions, strict=True)] for name in MODELS}
    for name, scored in raw.items():
        if (any(not isfinite(score) for _, score in scored)
                or [_reranked_score(board, move, score) for move, score in scored]
                != [action["combined_scores"][name] for action in actions]):
            raise ValueError(f"verified combined scores do not match the live ranking adjustment: {name}")
    return raw


def _measure(value_path, pooled_path, value, pooled, output):
    seed = value["seed"]
    board = FreeCellGame(seed=seed)
    legal = board.generate_legal_moves()
    raw = _checked_raw_scores(board, legal, value["actions"])
    first, observed = _observed(board, FIRST_STAGE_NODES)
    peak = max(sum(len(pile) for pile in state[2]) for state in observed)
    if (first.solved or pooled["first_stage_solved"]
            or first.expanded_nodes != value["first_stage_expanded_nodes"]
            or first.expanded_nodes != pooled["first_stage_expanded_nodes"]
            or peak != value["peak_foundation_cards"] or peak != pooled["peak_foundation_cards"]
            or peak >= FOUNDATION_CONTINUATION_THRESHOLD):
        raise ValueError("first-stage outcome or measured routing signal changed")
    measured = _measure_successors(seed, board, legal, output)
    candidates = measured["successors"]
    indices = {move: index for index, move in enumerate(legal, 1)}
    rankings = {}
    for name in METHODS:
        if name == "heuristic_staged":
            archived, source, scorer = pooled["methods"][name], pooled_path, None
        else:
            archived, source = value["methods"][name], value_path

            def scorer(_game, _moves, *, state_key, scores=raw[name]):
                return scores

        index = indices[move_from_dict(archived["opening_move"])]
        candidate = candidates[index - 1]
        if (candidate["move"] != archived["opening_move"]
                or candidate["outcome"]["expanded_nodes"] + first.expanded_nodes != archived["total_expanded_nodes"]):
            raise ValueError(f"archived opening or expansion count changed: {name}")
        _check_outcome(candidate["outcome"], archived["outcome"], output, source)
        ranking = _rank(board, legal, candidates, scorer, index)
        winners = set(measured["solving_indices"])
        ranking["first_winning_class_rank"] = min(
            (entry["class_rank"] for entry in ranking["ranks"] if entry["index"] in winners), default=None,
        )
        rankings[name] = ranking
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "peak_foundation_cards": peak,
            "direct_solved": pooled["methods"]["direct"]["outcome"]["solved"], **measured, "rankings": rankings}


def _summarize(rows):
    recoverable = [row["seed"] for row in rows if row["solving_indices"]]
    methods = {}
    for name in METHODS:
        second_wins = [row["seed"] for row in rows if row["rankings"][name]["selected_index"] in row["solving_indices"]]
        methods[name] = {
            "fixed_second_rank_wins": second_wins,
            "missed_recoverable_seeds": sorted(set(recoverable) - set(second_wins)),
            "no_winning_representative_seeds": [row["seed"] for row in rows if row["solving_indices"]
                                               and row["rankings"][name]["first_deduplicated_win_rank"] is None],
        }
    return {"deals": len(rows), "legal_openings": sum(len(row["successors"]) for row in rows),
            "winning_openings": sum(len(row["solving_indices"]) for row in rows),
            "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
            "winning_symmetry_classes": sum(row["solving_symmetry_classes"] for row in rows),
            "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
            "mixed_symmetry_seeds": [row["seed"] for row in rows if row["mixed_symmetry_classes"]],
            "recoverable_seeds": recoverable,
            "no_winning_opening_seeds": [row["seed"] for row in rows if not row["solving_indices"]],
            "archived_arm_results_matched": len(METHODS) * len(rows), "methods": methods}


def run(verification, output):
    target = output / "successors.json"
    value_path, pooled_path, selected, pooled, sources = _load_inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, case in enumerate(selected, 1):
        seed = case["seed"]
        try:
            rows.append(_measure(value_path, pooled_path, case, pooled[seed], output))
        except (KeyError, TypeError, ValueError, OSError, StopIteration) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if index % 5 == 0:
            print(f"searched all legal successors for {index}/{len(selected)} deals", file=sys.stderr, flush=True)
    return {"inputs": sources, "deals": [row["seed"] for row in rows], "cases": rows, "summary": _summarize(rows),
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY,
                         "model_scoring": "combined", "fallback_rank": 2}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--value-verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.value_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"foundation routing successor analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
