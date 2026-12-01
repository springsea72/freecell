"""Search every legal opening successor of verified first-stage failures."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from benchmarks.compare_initial_branches import _search
from benchmarks.search_all_divergent_successors import _check_branch, _read_reference
from benchmarks.time_initial_branch_search import METHODS, _check_result, _load_expected
from benchmarks.verify_initial_single_branch_comparison import _branch_index, _case_result, _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, heuristic_successors, second_successor
from learned_policy_eval import _ranked_moves
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


def _load_cases(confirmation_path, proof_path):
    previous, training, _, _ = _load_expected(confirmation_path)
    confirmation_data = confirmation_path.read_bytes()
    confirmation = json.loads(confirmation_data)
    source_by_seed = {seed: confirmation_path.parent / batch["report"]["path"] for batch in confirmation["batches"]
                      for seed in range(batch["seeds"][0], batch["seeds"][1] + 1)}
    proof_data = proof_path.read_bytes()
    proof = json.loads(proof_data)
    verified_confirmation, _ = _read_reference(proof_path, proof["previous_confirmation"])
    if verified_confirmation.resolve() != confirmation_path.resolve() or proof["training_seed"] != training:
        raise ValueError("comparison verification uses a different confirmation or training seed")
    new_path, new_data = _read_reference(proof_path, proof["comparison"])
    new = json.loads(new_data)
    cases = {row["seed"]: row for row in new["cases"]}
    if (list(cases) != new["deals"] or len(cases) != len(new["cases"]) or previous.keys() & cases.keys()
            or [_case_result(row, training) for row in cases.values()] != proof["cases"]):
        raise ValueError("new comparison does not match verified deals")
    all_cases = {**previous, **cases}
    source_by_seed.update(dict.fromkeys(cases, new_path))
    failures = [(source_by_seed[seed], case) for seed, case in sorted(all_cases.items()) if not case["first_stage"]["solved"]]
    if (len(all_cases) != proof["pooled"]["deals"]
            or len(all_cases) - len(failures) != proof["pooled"]["first_stage_solved"]):
        raise ValueError("combined deals or first-stage failures differ from verification")
    return failures, len(all_cases), training, confirmation_data, proof_data


def _measure_successors(seed, board, legal, output_dir, *, budget=FALLBACK_NODES, trace_suffix="", priority=DEFAULT_SEARCH_PRIORITY):
    ranks = {move: rank for rank, move in enumerate(_ranked_moves(board, None, None, "heuristic"), 1)}
    classes, outcomes_by_class = {}, defaultdict(set)
    successors = []
    storage = output_dir / "traces" / f"seed_{seed:06d}"
    for index, move in enumerate(legal, 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError(f"illegal generated successor {index}")
        # Search all coordinates because equivalent positions can have different tie-breaking.
        class_id = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        move_data = move_to_dict(move)
        outcome = _search(seed, child, budget, INITIAL_DEPTH - 1, storage / f"move_{index:03d}{trace_suffix}.json",
                          output_dir, prefix=(move,), priority=priority)
        outcomes_by_class[class_id].add(outcome["solved"])
        successors.append({"index": index, "move": move_data, "heuristic_rank": ranks[move],
                           "symmetry_class": class_id, "outcome": outcome})
    winning = [row["index"] for row in successors if row["outcome"]["solved"]]
    return {"successors": successors, "solving_indices": winning,
            "symmetry_classes": len(classes), "solving_symmetry_classes": sum(True in values for values in outcomes_by_class.values()),
            "mixed_symmetry_classes": [key for key, values in outcomes_by_class.items() if len(values) > 1]}


def _measure_case(source, case, training, output_dir):
    seed = case["seed"]
    board = FreeCellGame(seed=seed)
    first = solve(board, max_nodes=FIRST_STAGE_NODES, max_depth=INITIAL_DEPTH, collapse_symmetries=True)
    _check_result(first, case["first_stage"])
    legal = board.generate_legal_moves()
    fallback = case["fallback"]
    archived = {row["index"]: row for row in fallback["successors"]}
    selected = {method: _branch_index(fallback, method, training) for method in METHODS[1:]}
    heuristic, _ = second_successor(heuristic_successors(board))
    if (len(legal) != fallback["legal_moves"] or len(archived) != len(fallback["successors"])
            or not set(selected.values()) <= archived.keys() or not archived.keys() <= set(range(1, len(legal) + 1))
            or legal.index(heuristic) + 1 != selected["heuristic"]):
        raise ValueError("recorded fallback choices do not match the legal successors")
    measured = _measure_successors(seed, board, legal, output_dir)
    for branch in measured["successors"]:
        index = branch["index"]
        old = archived.get(index)
        branch["matches_archived_branch"] = old is not None
        if old is None:
            continue
        if any(old[key] != branch[key] for key in ("move", "symmetry_class")):
            raise ValueError(f"archived branch {index} has different coordinates or symmetry class")
        outcome = branch["outcome"]
        _check_branch(old["outcome"], outcome)
        if outcome["solved"]:
            _, payload = _read_reference(source, old["outcome"]["trace"])
            if (output_dir / outcome["trace"]["path"]).read_bytes() != payload:
                raise ValueError(f"archived winning branch {index} has different trace bytes")
    return {"seed": seed, "direct_solved": case["baseline_direct"]["solved"], "first_stage_expanded_nodes": first.expanded_nodes,
            "selected": selected, **measured}


def _summarize(rows, total_deals):
    recoverable = {row["seed"] for row in rows if row["solving_indices"]}
    methods = {}
    for method in METHODS[1:]:
        solved = {row["seed"] for row in rows if row["selected"][method] in row["solving_indices"]}
        methods[method] = {"solved_seeds": sorted(solved), "missed_recoverable_seeds": sorted(recoverable - solved)}
    known = set().union(*(entry["solved_seeds"] for entry in methods.values()))
    return {"total_deals": total_deals, "first_stage_failures": len(rows),
            "legal_successors": sum(len(row["successors"]) for row in rows),
            "solving_successors": sum(len(row["solving_indices"]) for row in rows),
            "matched_archived_branches": sum(branch["matches_archived_branch"] for row in rows for branch in row["successors"]),
            "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
            "solving_symmetry_classes": sum(row["solving_symmetry_classes"] for row in rows),
            "mixed_symmetry_classes": sum(len(row["mixed_symmetry_classes"]) for row in rows),
            "mixed_symmetry_seeds": [row["seed"] for row in rows if row["mixed_symmetry_classes"]],
            "recoverable_seeds": sorted(recoverable), "missed_by_all_methods": sorted(recoverable - known),
            "no_winning_successor_seeds": [row["seed"] for row in rows if not row["solving_indices"]],
            "direct_wins_without_winning_successor": [row["seed"] for row in rows
                                                      if row["direct_solved"] and not row["solving_indices"]],
            "maximum_staged_wins_with_one_branch_per_deal": total_deals - len(rows) + len(recoverable),
            "methods": methods}


def run(confirmation_path, proof_path, output_dir):
    cases, deals, training, confirmation_data, proof_data = _load_cases(confirmation_path, proof_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    target = output_dir / "successors.json"
    rows = []
    for index, (source, case) in enumerate(cases, 1):
        try:
            rows.append(_measure_case(source, case, training, output_dir))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        if index % 10 == 0:
            print(f"searched all legal successors for {index}/{len(cases)} deals", file=sys.stderr, flush=True)
    return {"confirmation": _reference(confirmation_path, confirmation_data, target),
            "verification": _reference(proof_path, proof_data, target), "training_seed": training,
            "settings": {"first_stage_nodes": FIRST_STAGE_NODES, "first_stage_depth": INITIAL_DEPTH,
                         "nodes_per_successor": FALLBACK_NODES, "successor_depth": INITIAL_DEPTH - 1,
                         "collapse_symmetries": True, "search_priority": DEFAULT_SEARCH_PRIORITY},
            "summary": _summarize(rows, deals), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "successors.json"
    try:
        write_json(target, run(args.confirmation, args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"initial fallback search failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
