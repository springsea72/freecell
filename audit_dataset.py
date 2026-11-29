import argparse
import json
import sys
from pathlib import Path

from dataset_builder import state_to_dict, trace_paths_from_args, winning_action_indices
from game_model import FreeCellGame
from trace_io import load_trace, move_from_dict, move_to_dict, moves_from_trace, trace_provenance, verify_trace


def load_trace_index(trace_paths):
    index = {}
    for path in trace_paths:
        try:
            trace = load_trace(path)
            if not verify_trace(trace):
                raise ValueError("trace does not replay to a win")
            moves = moves_from_trace(trace)
            provenance = trace_provenance(trace, moves)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid trace {path}: {exc}") from exc
        index[provenance["id"]] = (trace["seed"], provenance, [move_to_dict(move) for move in moves])
    return index


def _same_fields(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_fields(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_fields(item, value) for item, value in zip(actual, expected)
        )
    return actual == expected


def _parent_state(seed, actions, step, *, previous=None):
    if previous is not None and previous[0] <= step:
        start_step, game = previous
    else:
        start_step, game = 0, FreeCellGame(seed=seed)
    for action in actions[start_step:step]:
        if not game.apply_move(move_from_dict(action)):
            raise ValueError("verified trace has an illegal prefix")
    return game


def _check_alternatives(row, canonical_actions, index):
    try:
        primary, *alternatives = winning_action_indices(row)
    except (KeyError, TypeError, ValueError):
        return "invalid_winning_alternatives"
    legal_moves = row.get("legal_moves")
    game = _parent_state(row["seed"], canonical_actions, row["step_index"])
    if (state_to_dict(game) != row.get("state") or legal_moves != [move_to_dict(move) for move in game.generate_legal_moves()]
            or type(primary) is not int or not 0 <= primary < len(legal_moves) or legal_moves[primary] != row["action"]):
        return "winning_state_mismatch"
    for action_index, proof in zip(alternatives, row["winning_alternatives"], strict=True):
        evidence = {"seed": row["seed"], "action": legal_moves[action_index],
                    "step_index": proof["step_index"], "trace_provenance": proof["trace_provenance"]}
        status = check_row(evidence, index)
        if status != "verified":
            return f"winning_alternative_{status}"
        _, _, proof_actions = index[proof["trace_provenance"]["id"]]
        if state_to_dict(_parent_state(row["seed"], proof_actions, proof["step_index"])) != row["state"]:
            return "winning_alternative_state_mismatch"
    return "verified"


def check_row(row, index, *, verify_state=False):
    return _check_row(row, index, {} if verify_state else None)


def _check_row(row, index, positions):
    if not isinstance(row, dict):
        return "row_is_not_an_object"
    if "trace_provenance" not in row:
        return "invalid_winning_alternatives" if "winning_alternatives" in row else "untracked"
    provenance = row["trace_provenance"]
    if not isinstance(provenance, dict) or not isinstance(provenance.get("id"), str):
        return "invalid_provenance"
    trace_id = provenance["id"]
    if trace_id not in index:
        return "trace_not_supplied"
    seed, expected_provenance, actions = index[trace_id]
    row_seed = row.get("seed")
    if type(row_seed) is not type(seed) or row_seed != seed or not _same_fields(provenance, expected_provenance):
        return "trace_metadata_mismatch"
    step = row.get("step_index")
    if type(step) is not int or not 0 <= step < len(actions):
        return "invalid_step"
    is_pair = "preferred_action" in row
    action_key = "preferred_action" if is_pair else "action"
    if not _same_fields(row.get(action_key), actions[step]):
        return "action_mismatch"
    if is_pair and row.get("source_sample") != f"{trace_id}:{step}":
        return "source_sample_mismatch"
    if positions is not None:
        game = _parent_state(seed, actions, step, previous=positions.get(trace_id))
        positions[trace_id] = (step, game)
        if not _same_fields(row.get("state"), state_to_dict(game)):
            return "state_mismatch"
    if "winning_alternatives" in row:
        return "invalid_winning_alternatives" if is_pair else _check_alternatives(row, actions, index)
    return "verified"


def audit_dataset(dataset, trace_paths, *, verify_state=False):
    index = load_trace_index(trace_paths)
    positions = {} if verify_state else None
    summary = {
        "unique_traces": len(index),
        "rows": 0,
        "verified_rows": 0,
        "untracked_rows": 0,
        "invalid_rows": 0,
        "issues": {},
    }
    with Path(dataset).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            summary["rows"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                outcome = "invalid_json"
            else:
                outcome = _check_row(row, index, positions)
            if outcome in ("verified", "untracked"):
                summary[f"{outcome}_rows"] += 1
            else:
                summary["invalid_rows"] += 1
                issue = summary["issues"].setdefault(outcome, {"count": 0, "first_line": number})
                issue["count"] += 1
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check dataset provenance against solved FreeCell traces.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--verify-state", action="store_true", help="Also replay each trace prefix and check the recorded position.")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--trace", action="append", help="Solved trace JSON path. May repeat.")
    sources.add_argument("--trace-dir", help="Directory containing trace JSON files.")
    args = parser.parse_args(argv)
    try:
        summary = audit_dataset(args.dataset, trace_paths_from_args(args), verify_state=args.verify_state)
    except (OSError, ValueError) as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if summary["invalid_rows"] else 0


if __name__ == "__main__":
    sys.exit(main())
