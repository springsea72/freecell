import argparse
import json
import sys
from pathlib import Path


VALUE_DATASET_VERSION = 1
VALUE_DATASET_SOURCE = "solver_outcome_value"
BOUNDED_OPENING_VALUE_SOURCE = "bounded_opening_state_value"
GENERATOR_VERSION = "solver_value_dataset_v1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build a prototype value dataset using outcome labels.")
    parser.add_argument("--outcome-labels", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def load_outcome_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_value_dataset(input_path, output_path) -> dict:
    rows = load_outcome_rows(input_path)
    output = Path(output_path)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)

    summary = _empty_summary(len(rows))
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            value_row, skip_reason = value_row_from_outcome(row)
            if value_row is None:
                summary[skip_reason] += 1
                continue
            handle.write(json.dumps(value_row, ensure_ascii=False, sort_keys=True) + "\n")
            summary["rows_written"] += 1

    return summary


def value_row_from_outcome(row: dict):
    if not isinstance(row.get("state"), dict):
        return None, "skipped_missing_state"

    labels = row.get("labels")
    if not isinstance(labels, dict):
        return None, "skipped_missing_value"

    state_value = labels.get("state_value")
    if not _is_number(state_value):
        return None, "skipped_missing_value"

    if not _valid_action_index(row):
        return None, "skipped_invalid_action_index"
    if _action_mismatch(row):
        return None, "skipped_action_mismatch"

    return {
        "version": VALUE_DATASET_VERSION,
        "source": VALUE_DATASET_SOURCE,
        "seed": row.get("seed"),
        "state": row["state"],
        "state_key": row.get("state_key"),
        "legal_moves": row.get("legal_moves", []),
        "action": row.get("action"),
        "action_index": row.get("action_index"),
        "child_search_status": labels.get("child_search_status"),
        "child_eventual_solution": labels.get("child_eventual_solution"),
        "child_distance_to_solution": labels.get("child_distance_to_solution"),
        "child_min_remaining_solution_steps": labels.get("child_min_remaining_solution_steps"),
        "state_value": state_value,
        "generator_version": GENERATOR_VERSION,
    }, None


def render_summary(summary: dict) -> str:
    fields = [
        "rows_read",
        "rows_written",
        "skipped_missing_state",
        "skipped_missing_value",
        "skipped_invalid_action_index",
        "skipped_action_mismatch",
    ]
    return "\n".join(f"{field}: {summary[field]}" for field in fields)


def main(argv=None):
    args = parse_args(argv)
    if not Path(args.outcome_labels).exists():
        print(f"outcome labels file does not exist: {args.outcome_labels}", file=sys.stderr)
        return 1

    try:
        summary = build_value_dataset(args.outcome_labels, args.output)
    except json.JSONDecodeError as exc:
        print(f"invalid json: {exc}", file=sys.stderr)
        return 1

    print(render_summary(summary))
    return 0


def _empty_summary(rows_read: int) -> dict:
    return {
        "rows_read": rows_read,
        "rows_written": 0,
        "skipped_missing_state": 0,
        "skipped_missing_value": 0,
        "skipped_invalid_action_index": 0,
        "skipped_action_mismatch": 0,
    }


def _valid_action_index(row: dict) -> bool:
    legal_moves = row.get("legal_moves")
    action_index = row.get("action_index")
    return isinstance(legal_moves, list) and isinstance(action_index, int) and 0 <= action_index < len(legal_moves)


def _action_mismatch(row: dict) -> bool:
    return _move_key(row.get("action")) != _move_key(row.get("legal_moves", [])[row["action_index"]])


def _move_key(move) -> tuple:
    if not isinstance(move, dict):
        return None
    return (
        move.get("move_type"),
        move.get("from_idx"),
        move.get("to_idx"),
        move.get("count", 1),
    )


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


if __name__ == "__main__":
    raise SystemExit(main())
