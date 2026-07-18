import argparse
import json
import sys
from collections import Counter
from pathlib import Path


COMPARISON_VERSION = 1
COMPARISON_SOURCE = "solver_preference"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Convert solver preference candidates to comparison JSONL.")
    parser.add_argument("--preferences", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def load_preferences(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def convert_row(row):
    required = (
        "seed",
        "solution_step",
        "state_key",
        "preferred_action",
        "preferred_action_index",
        "rejected_action",
        "rejected_action_index",
        "reason",
        "max_nodes",
        "max_depth",
    )
    if any(key not in row for key in required):
        return None
    if _move_key(row["preferred_action"]) == _move_key(row["rejected_action"]):
        return None

    state = row["state"] if isinstance(row.get("state"), dict) else row["state_key"]

    return {
        "version": COMPARISON_VERSION,
        "source": COMPARISON_SOURCE,
        "reason": row["reason"],
        "seed": row["seed"],
        "state": state,
        "state_key": row["state_key"],
        "preferred_action": row["preferred_action"],
        "preferred_action_index": row["preferred_action_index"],
        "rejected_action": row["rejected_action"],
        "rejected_action_index": row["rejected_action_index"],
        "solution_step": row["solution_step"],
        "max_nodes": row["max_nodes"],
        "max_depth": row["max_depth"],
    }


def convert_preferences(input_path, output_path) -> dict:
    rows = load_preferences(input_path)
    output = Path(output_path)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "preferences_read": len(rows),
        "comparisons_written": 0,
        "skipped_invalid": 0,
        "state_rows": 0,
        "fallback_state_rows": 0,
        "seeds": [],
        "solution_steps_covered": 0,
        "reason_counts": {},
    }
    seeds = set()
    steps = set()
    reasons = Counter()

    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            converted = convert_row(row)
            if converted is None:
                summary["skipped_invalid"] += 1
                continue
            handle.write(json.dumps(converted, ensure_ascii=False, sort_keys=True) + "\n")
            summary["comparisons_written"] += 1
            if isinstance(row.get("state"), dict):
                summary["state_rows"] += 1
            else:
                summary["fallback_state_rows"] += 1
            seeds.add(converted["seed"])
            steps.add(converted["solution_step"])
            reasons[converted["reason"]] += 1

    summary["seeds"] = sorted(seeds)
    summary["solution_steps_covered"] = len(steps)
    summary["reason_counts"] = dict(sorted(reasons.items()))
    return summary


def render_summary(summary: dict) -> str:
    lines = [
        f"preferences_read: {summary['preferences_read']}",
        f"comparisons_written: {summary['comparisons_written']}",
        f"skipped_invalid: {summary['skipped_invalid']}",
        f"state_rows: {summary['state_rows']}",
        f"fallback_state_rows: {summary['fallback_state_rows']}",
        f"seeds: {summary['seeds']}",
        f"solution_steps_covered: {summary['solution_steps_covered']}",
        "reason_counts:",
    ]
    lines.extend(f"  {reason}: {count}" for reason, count in summary["reason_counts"].items())
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    if not Path(args.preferences).exists():
        print(f"preferences file does not exist: {args.preferences}", file=sys.stderr)
        return 1
    try:
        summary = convert_preferences(args.preferences, args.output)
    except json.JSONDecodeError as exc:
        print(f"invalid json: {exc}", file=sys.stderr)
        return 1

    print(render_summary(summary))
    return 0


def _move_key(move) -> tuple:
    if not isinstance(move, dict):
        return None
    return (
        move.get("move_type"),
        move.get("from_idx"),
        move.get("to_idx"),
        move.get("count", 1),
    )


if __name__ == "__main__":
    raise SystemExit(main())
