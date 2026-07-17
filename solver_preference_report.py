import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Report on solver preference candidate JSONL quality.")
    parser.add_argument("--preferences", required=True)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser.parse_args(argv)


def load_preferences(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize_preferences(rows) -> dict:
    seeds = sorted({row.get("seed") for row in rows if row.get("seed") is not None})
    solution_steps = sorted(
        {row.get("solution_step") for row in rows if isinstance(row.get("solution_step"), int)}
    )
    min_step = solution_steps[0] if solution_steps else None
    max_step = solution_steps[-1] if solution_steps else None
    missing_steps = (
        [step for step in range(min_step, max_step + 1) if step not in set(solution_steps)]
        if solution_steps
        else []
    )

    pairs_by_step = defaultdict(int)
    for row in rows:
        step = row.get("solution_step")
        if isinstance(step, int):
            pairs_by_step[step] += 1
    pairs_per_step = list(pairs_by_step.values())

    preferred_indexes = [
        row["preferred_action_index"] for row in rows if isinstance(row.get("preferred_action_index"), int)
    ]
    rejected_indexes = [
        row["rejected_action_index"] for row in rows if isinstance(row.get("rejected_action_index"), int)
    ]
    pair_keys = [_pair_key(row) for row in rows]
    duplicate_pair_count = len(pair_keys) - len(set(pair_keys))

    return {
        "rows": len(rows),
        "seeds": seeds,
        "solution_steps_covered": len(solution_steps),
        "min_solution_step": min_step,
        "max_solution_step": max_step,
        "missing_solution_steps": missing_steps,
        "pairs_per_step_min": min(pairs_per_step) if pairs_per_step else 0,
        "pairs_per_step_max": max(pairs_per_step) if pairs_per_step else 0,
        "pairs_per_step_average": sum(pairs_per_step) / len(pairs_per_step) if pairs_per_step else 0.0,
        "preferred_move_types": _move_type_counts(rows, "preferred_action"),
        "rejected_move_types": _move_type_counts(rows, "rejected_action"),
        "preferred_action_index_average": _average(preferred_indexes),
        "rejected_action_index_average": _average(rejected_indexes),
        "same_preferred_rejected_count": sum(
            1 for row in rows if _move_key(row.get("preferred_action")) == _move_key(row.get("rejected_action"))
        ),
        "duplicate_pair_count": duplicate_pair_count,
        "max_nodes_values": sorted({row.get("max_nodes") for row in rows if row.get("max_nodes") is not None}),
        "max_depth_values": sorted({row.get("max_depth") for row in rows if row.get("max_depth") is not None}),
        "reason_counts": dict(sorted(Counter(row.get("reason", "unknown") for row in rows).items())),
        "source_counts": dict(sorted(Counter(row.get("source", "unknown") for row in rows).items())),
    }


def render_text(summary: dict) -> str:
    lines = [
        f"rows: {summary['rows']}",
        f"seeds: {summary['seeds']}",
        f"solution_steps_covered: {summary['solution_steps_covered']}",
        f"min_solution_step: {summary['min_solution_step']}",
        f"max_solution_step: {summary['max_solution_step']}",
        f"missing_solution_steps: {summary['missing_solution_steps']}",
        f"pairs_per_step_min: {summary['pairs_per_step_min']}",
        f"pairs_per_step_max: {summary['pairs_per_step_max']}",
        f"pairs_per_step_average: {summary['pairs_per_step_average']:.6f}",
        "preferred_move_types:",
    ]
    lines.extend(f"  {key}: {value}" for key, value in summary["preferred_move_types"].items())
    lines.append("rejected_move_types:")
    lines.extend(f"  {key}: {value}" for key, value in summary["rejected_move_types"].items())
    lines.extend(
        [
            f"preferred_action_index_average: {summary['preferred_action_index_average']:.6f}",
            f"rejected_action_index_average: {summary['rejected_action_index_average']:.6f}",
            f"same_preferred_rejected_count: {summary['same_preferred_rejected_count']}",
            f"duplicate_pair_count: {summary['duplicate_pair_count']}",
            f"max_nodes_values: {summary['max_nodes_values']}",
            f"max_depth_values: {summary['max_depth_values']}",
            "reason_counts:",
        ]
    )
    lines.extend(f"  {key}: {value}" for key, value in summary["reason_counts"].items())
    lines.append("source_counts:")
    lines.extend(f"  {key}: {value}" for key, value in summary["source_counts"].items())
    return "\n".join(lines)


def render_json(summary: dict) -> str:
    return json.dumps(summary, indent=2, ensure_ascii=False)


def main(argv=None):
    args = parse_args(argv)
    try:
        rows = load_preferences(args.preferences)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"error: invalid json: {exc}", file=sys.stderr)
        return 1

    summary = summarize_preferences(rows)
    if args.format == "json":
        print(render_json(summary))
    else:
        print(render_text(summary))
    return 0


def _move_type_counts(rows, key: str) -> dict:
    return dict(sorted(Counter(row.get(key, {}).get("move_type", "unknown") for row in rows).items()))


def _average(values) -> float:
    return sum(values) / len(values) if values else 0.0


def _pair_key(row) -> tuple:
    return (
        row.get("seed"),
        row.get("solution_step"),
        json.dumps(row.get("preferred_action"), sort_keys=True, separators=(",", ":")),
        json.dumps(row.get("rejected_action"), sort_keys=True, separators=(",", ":")),
    )


def _move_key(move) -> tuple:
    if move is None:
        return None
    return (
        move.get("move_type"),
        move.get("from_idx"),
        move.get("to_idx"),
        move.get("count", 1),
    )


if __name__ == "__main__":
    raise SystemExit(main())
