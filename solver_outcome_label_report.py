import argparse
import json
import sys
from collections import Counter
from pathlib import Path


KNOWN_STATUSES = (
    "solution_path",
    "duplicate",
    "unapplied",
    "expanded",
    "generated_unexpanded",
    "unresolved",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Report on solver outcome label JSONL quality.")
    parser.add_argument("--outcome-labels", required=True)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser.parse_args(argv)


def load_outcome_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize_outcome_rows(rows) -> dict:
    status_counts = Counter(_labels(row).get("child_search_status", "unknown") for row in rows)
    eventual_counts = Counter(_eventual_key(_labels(row).get("child_eventual_solution")) for row in rows)
    state_values = [
        value
        for value in (_labels(row).get("state_value") for row in rows)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    invalid_action_index_count = sum(1 for row in rows if not _valid_action_index(row))
    action_mismatch_count = sum(1 for row in rows if _valid_action_index(row) and _action_mismatch(row))
    missing_state_count = sum(1 for row in rows if not isinstance(row.get("state"), dict))

    normalized_status_counts = _with_known_keys(status_counts, KNOWN_STATUSES)
    normalized_eventual_counts = _with_known_keys(eventual_counts, ("true", "false", "null"))

    return {
        "rows": len(rows),
        "seeds": sorted({row.get("seed") for row in rows if row.get("seed") is not None}),
        "states": len({_json_id(row.get("state_key")) for row in rows if row.get("state_key") is not None}),
        "actions": _count_sorted(row.get("action", {}).get("move_type", "unknown") for row in rows),
        "status_counts": normalized_status_counts,
        "eventual_solution_counts": normalized_eventual_counts,
        "solution_path_rows": normalized_status_counts["solution_path"],
        "duplicate_rows": normalized_status_counts["duplicate"],
        "unapplied_rows": normalized_status_counts["unapplied"],
        "expanded_rows": normalized_status_counts["expanded"],
        "generated_unexpanded_rows": normalized_status_counts["generated_unexpanded"],
        "unresolved_rows": normalized_status_counts["unresolved"],
        "state_value_count": len(state_values),
        "state_value_min": min(state_values) if state_values else None,
        "state_value_max": max(state_values) if state_values else None,
        "state_value_average": sum(state_values) / len(state_values) if state_values else None,
        "missing_state_count": missing_state_count,
        "invalid_action_index_count": invalid_action_index_count,
        "action_mismatch_count": action_mismatch_count,
        "source_counts": _count_sorted(row.get("source", "unknown") for row in rows),
        "generator_version_counts": _count_sorted(row.get("generator_version", "unknown") for row in rows),
        "search_budget_values": {
            "max_nodes": sorted(
                {
                    row.get("search_budget", {}).get("max_nodes")
                    for row in rows
                    if row.get("search_budget", {}).get("max_nodes") is not None
                }
            ),
            "max_depth": sorted(
                {
                    row.get("search_budget", {}).get("max_depth")
                    for row in rows
                    if row.get("search_budget", {}).get("max_depth") is not None
                }
            ),
        },
        "training_risk_flags": {
            "has_unresolved_rows": normalized_status_counts["unresolved"] > 0,
            "has_generated_unexpanded_rows": normalized_status_counts["generated_unexpanded"] > 0,
            "has_null_eventual_solution": normalized_eventual_counts["null"] > 0,
            "has_missing_state": missing_state_count > 0,
            "has_action_mismatch": invalid_action_index_count > 0 or action_mismatch_count > 0,
        },
    }


def render_text(summary: dict) -> str:
    lines = [
        f"rows: {summary['rows']}",
        f"seeds: {summary['seeds']}",
        f"states: {summary['states']}",
        "actions:",
    ]
    lines.extend(f"  {key}: {value}" for key, value in summary["actions"].items())
    lines.append("status_counts:")
    lines.extend(f"  {key}: {value}" for key, value in summary["status_counts"].items())
    lines.append("eventual_solution_counts:")
    lines.extend(f"  {key}: {value}" for key, value in summary["eventual_solution_counts"].items())
    lines.extend(
        [
            f"solution_path_rows: {summary['solution_path_rows']}",
            f"duplicate_rows: {summary['duplicate_rows']}",
            f"unapplied_rows: {summary['unapplied_rows']}",
            f"expanded_rows: {summary['expanded_rows']}",
            f"generated_unexpanded_rows: {summary['generated_unexpanded_rows']}",
            f"unresolved_rows: {summary['unresolved_rows']}",
            f"state_value_count: {summary['state_value_count']}",
            f"state_value_min: {_format_optional_float(summary['state_value_min'])}",
            f"state_value_max: {_format_optional_float(summary['state_value_max'])}",
            f"state_value_average: {_format_optional_float(summary['state_value_average'])}",
            f"missing_state_count: {summary['missing_state_count']}",
            f"invalid_action_index_count: {summary['invalid_action_index_count']}",
            f"action_mismatch_count: {summary['action_mismatch_count']}",
            "source_counts:",
        ]
    )
    lines.extend(f"  {key}: {value}" for key, value in summary["source_counts"].items())
    lines.append("generator_version_counts:")
    lines.extend(f"  {key}: {value}" for key, value in summary["generator_version_counts"].items())
    lines.append("search_budget_values:")
    lines.extend(f"  {key}: {value}" for key, value in summary["search_budget_values"].items())
    lines.append("training_risk_flags:")
    lines.extend(f"  {key}: {value}" for key, value in summary["training_risk_flags"].items())
    return "\n".join(lines)


def render_json(summary: dict) -> str:
    return json.dumps(summary, indent=2, ensure_ascii=False)


def main(argv=None):
    args = parse_args(argv)
    try:
        rows = load_outcome_rows(args.outcome_labels)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"error: invalid json: {exc}", file=sys.stderr)
        return 1

    summary = summarize_outcome_rows(rows)
    if args.format == "json":
        print(render_json(summary))
    else:
        print(render_text(summary))
    return 0


def _labels(row: dict) -> dict:
    labels = row.get("labels", {})
    return labels if isinstance(labels, dict) else {}


def _eventual_key(value) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return "null"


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
