import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Report on solver value dataset JSONL quality.")
    parser.add_argument("--value-dataset", required=True)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser.parse_args(argv)


def load_value_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize_value_rows(rows) -> dict:
    state_values = [
        row.get("state_value")
        for row in rows
        if isinstance(row.get("state_value"), (int, float)) and not isinstance(row.get("state_value"), bool)
    ]
    invalid_action_index_count = sum(1 for row in rows if not _valid_action_index(row))
    action_mismatch_count = sum(1 for row in rows if _valid_action_index(row) and _action_mismatch(row))
    missing_state_count = sum(1 for row in rows if not isinstance(row.get("state"), dict))

    return {
        "rows": len(rows),
        "unique_states": len({_json_id(row.get("state_key")) for row in rows if row.get("state_key") is not None}),
        "state_value_min": min(state_values) if state_values else None,
        "state_value_max": max(state_values) if state_values else None,
        "state_value_average": sum(state_values) / len(state_values) if state_values else None,
        "child_search_status_counts": _count_sorted(row.get("child_search_status", "unknown") for row in rows),
        "child_eventual_solution_counts": _with_known_keys(
            Counter(_eventual_key(row.get("child_eventual_solution")) for row in rows),
            ("true", "false", "null"),
        ),
        "move_type_counts": _count_sorted(row.get("action", {}).get("move_type", "unknown") for row in rows),
        "invalid_action_index_count": invalid_action_index_count,
        "action_mismatch_count": action_mismatch_count,
        "missing_state_count": missing_state_count,
    }


def render_text(summary: dict) -> str:
    lines = [
        f"rows: {summary['rows']}",
        f"unique_states: {summary['unique_states']}",
        f"state_value_min: {_format_optional_float(summary['state_value_min'])}",
        f"state_value_max: {_format_optional_float(summary['state_value_max'])}",
        f"state_value_average: {_format_optional_float(summary['state_value_average'])}",
        "child_search_status_counts:",
    ]
    lines.extend(f"  {key}: {value}" for key, value in summary["child_search_status_counts"].items())
    lines.append("child_eventual_solution_counts:")
    lines.extend(f"  {key}: {value}" for key, value in summary["child_eventual_solution_counts"].items())
    lines.append("move_type_counts:")
    lines.extend(f"  {key}: {value}" for key, value in summary["move_type_counts"].items())
    lines.extend(
        [
            f"invalid_action_index_count: {summary['invalid_action_index_count']}",
            f"action_mismatch_count: {summary['action_mismatch_count']}",
            f"missing_state_count: {summary['missing_state_count']}",
        ]
    )
    return "\n".join(lines)


def render_json(summary: dict) -> str:
    return json.dumps(summary, indent=2, ensure_ascii=False)


def main(argv=None):
    args = parse_args(argv)
    try:
        rows = load_value_rows(args.value_dataset)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"error: invalid json: {exc}", file=sys.stderr)
        return 1

    summary = summarize_value_rows(rows)
    if args.format == "json":
        print(render_json(summary))
    else:
        print(render_text(summary))
    return 0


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


def _eventual_key(value) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "null"


def _with_known_keys(counter: Counter, keys) -> dict:
    result = {key: counter.get(key, 0) for key in keys}
    for key in sorted(counter):
        if key not in result:
            result[key] = counter[key]
    return result


def _count_sorted(values) -> dict:
    return dict(sorted(Counter(values).items()))


def _format_optional_float(value) -> str:
    return "null" if value is None else f"{value:.6f}"


def _json_id(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    raise SystemExit(main())
