import argparse
import json
import sys
from collections import Counter
from pathlib import Path


COMPARISON_VERSION = 1
COMPARISON_SOURCE = "solver_outcome"
COMPARISON_REASON = "solution_path_over_proven_bad_child"
GENERATOR_VERSION = "solver_outcome_to_comparison_v1"
PREFERRED_STATUS = "solution_path"
REJECTED_STATUSES = {"duplicate", "unapplied"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Convert conservative solver outcome labels to comparison JSONL.")
    parser.add_argument("--outcome-labels", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def load_outcome_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def convert_outcome_labels(input_path, output_path) -> dict:
    rows = load_outcome_rows(input_path)
    output = Path(output_path)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)

    summary = _empty_summary(len(rows))
    groups = {}

    for row in rows:
        if not isinstance(row.get("state"), dict):
            summary["skipped_missing_state"] += 1
            continue
        if not _valid_action(row):
            summary["skipped_invalid_action"] += 1
            continue

        key = (row.get("seed"), _json_id(row.get("state_key")))
        groups.setdefault(
            key,
            {
                "seed": row.get("seed"),
                "state": row["state"],
                "state_key": row.get("state_key"),
                "rows": [],
            },
        )["rows"].append(row)

    summary["states_read"] = len(groups)
    rejected_status_counts = Counter()

    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for group in groups.values():
            preferred_rows = [
                row for row in group["rows"] if _status(row) == PREFERRED_STATUS
            ]
            rejected_rows = [
                row for row in group["rows"] if _status(row) in REJECTED_STATUSES
            ]

            has_preferred = bool(preferred_rows)
            has_rejected = bool(rejected_rows)
            if has_preferred:
                summary["states_with_preferred"] += 1
            if has_rejected:
                summary["states_with_rejected"] += 1

            if not has_preferred:
                summary["skipped_no_preferred"] += 1
                continue

            if not has_rejected:
                summary["skipped_no_rejected"] += 1
                continue

            preferred = min(preferred_rows, key=lambda row: row["action_index"])
            for rejected in sorted(rejected_rows, key=lambda row: row["action_index"]):
                pair = convert_grouped_rows(group, preferred, rejected)
                handle.write(json.dumps(pair, ensure_ascii=False, sort_keys=True) + "\n")
                summary["pairs_written"] += 1
                rejected_status_counts[_status(rejected)] += 1

    summary["rejected_status_counts"] = dict(sorted(rejected_status_counts.items()))
    return summary


def convert_grouped_rows(group: dict, preferred: dict, rejected: dict) -> dict:
    return {
        "version": COMPARISON_VERSION,
        "source": COMPARISON_SOURCE,
        "reason": COMPARISON_REASON,
        "seed": group["seed"],
        "state": group["state"],
        "state_key": group["state_key"],
        "preferred_action": preferred["action"],
        "preferred_action_index": preferred["action_index"],
        "rejected_action": rejected["action"],
        "rejected_action_index": rejected["action_index"],
        "labels": {
            "preferred": preferred.get("labels"),
            "rejected": rejected.get("labels"),
        },
        "solver_context": {
            "preferred": preferred.get("solver_context"),
            "rejected": rejected.get("solver_context"),
        },
        "search_budget": preferred.get("search_budget") or rejected.get("search_budget"),
        "generator_version": GENERATOR_VERSION,
    }


def render_summary(summary: dict) -> str:
    lines = [
        f"rows_read: {summary['rows_read']}",
        f"pairs_written: {summary['pairs_written']}",
        f"states_read: {summary['states_read']}",
        f"states_with_preferred: {summary['states_with_preferred']}",
        f"states_with_rejected: {summary['states_with_rejected']}",
        f"skipped_missing_state: {summary['skipped_missing_state']}",
        f"skipped_invalid_action: {summary['skipped_invalid_action']}",
        f"skipped_no_preferred: {summary['skipped_no_preferred']}",
        f"skipped_no_rejected: {summary['skipped_no_rejected']}",
        "rejected_status_counts:",
    ]
    lines.extend(f"  {status}: {count}" for status, count in summary["rejected_status_counts"].items())
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    if not Path(args.outcome_labels).exists():
        print(f"outcome labels file does not exist: {args.outcome_labels}", file=sys.stderr)
        return 1

    try:
        summary = convert_outcome_labels(args.outcome_labels, args.output)
    except json.JSONDecodeError as exc:
        print(f"invalid json: {exc}", file=sys.stderr)
        return 1

    print(render_summary(summary))
    return 0


def _empty_summary(rows_read: int) -> dict:
    return {
        "rows_read": rows_read,
        "pairs_written": 0,
        "states_read": 0,
        "states_with_preferred": 0,
        "states_with_rejected": 0,
        "skipped_missing_state": 0,
        "skipped_invalid_action": 0,
        "skipped_no_preferred": 0,
        "skipped_no_rejected": 0,
        "rejected_status_counts": {},
    }


def _valid_action(row: dict) -> bool:
    legal_moves = row.get("legal_moves")
    action_index = row.get("action_index")
    if not isinstance(legal_moves, list) or not isinstance(action_index, int):
        return False
    if action_index < 0 or action_index >= len(legal_moves):
        return False
    return _move_key(row.get("action")) == _move_key(legal_moves[action_index])


def _status(row: dict):
    labels = row.get("labels")
    if not isinstance(labels, dict):
        return None
    return labels.get("child_search_status")


def _move_key(move) -> tuple:
    if not isinstance(move, dict):
        return None
    return (
        move.get("move_type"),
        move.get("from_idx"),
        move.get("to_idx"),
        move.get("count", 1),
    )


def _json_id(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    raise SystemExit(main())
