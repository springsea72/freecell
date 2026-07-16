import argparse
import json
import sys
from collections import Counter
from pathlib import Path


COMPACT_VERSION = 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compact solver observer events into a lightweight summary.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def build_compact_summary(manifest_path) -> dict:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest_dir = path.parent

    per_seed = []
    event_type_counts = Counter()
    total_expand_count = 0
    total_child_count = 0
    total_duplicate_child_count = 0
    total_applied_false_count = 0
    has_solution_events = False

    for result in manifest.get("results", []):
        event_file = manifest_dir / result["event_file"]
        seed_summary = _summarize_seed_events(event_file)
        has_solution_events = has_solution_events or seed_summary.pop("has_solution_event")

        event_type_counts.update(seed_summary["event_type_counts"])
        total_expand_count += seed_summary["expand_count"]
        total_child_count += seed_summary["child_count"]
        total_duplicate_child_count += seed_summary["duplicate_child_count"]
        total_applied_false_count += seed_summary["applied_false_count"]

        per_seed.append(
            {
                "seed": result["seed"],
                "solved": result["solved"],
                "reason": result["reason"],
                "path_length": result["path_length"],
                "event_count": seed_summary["event_count"],
                "expand_count": seed_summary["expand_count"],
                "child_count": seed_summary["child_count"],
                "duplicate_child_count": seed_summary["duplicate_child_count"],
                "applied_false_count": seed_summary["applied_false_count"],
                "max_depth_seen": seed_summary["max_depth_seen"],
                "unique_expanded_states": seed_summary["unique_expanded_states"],
            }
        )

    solved_seeds = [item["seed"] for item in per_seed if item["solved"]]
    unsolved_seeds = [item["seed"] for item in per_seed if not item["solved"]]
    total_events = sum(event_type_counts.values())

    return {
        "version": COMPACT_VERSION,
        "seeds": manifest.get("seeds", []),
        "max_nodes": manifest.get("max_nodes"),
        "max_depth": manifest.get("max_depth"),
        "total_events": total_events,
        "event_type_counts": dict(sorted(event_type_counts.items())),
        "per_seed": per_seed,
        "totals": {
            "seeds": len(per_seed),
            "solved": len(solved_seeds),
            "expand_count": total_expand_count,
            "child_count": total_child_count,
            "duplicate_child_count": total_duplicate_child_count,
            "applied_false_count": total_applied_false_count,
            "output_size_bytes": manifest.get("totals", {}).get("output_size_bytes", 0),
        },
        "preference_feasibility": {
            "solved_seeds": solved_seeds,
            "unsolved_seeds": unsolved_seeds,
            "has_solution_events": has_solution_events,
            "estimated_pair_candidates": 0,
            "notes": [
                "This compact summary is diagnostic only.",
                "Pair candidates are not generated until a dedicated preference builder exists.",
            ],
        },
    }


def write_summary(output_path, summary: dict) -> None:
    path = Path(output_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def render_summary(summary: dict, output_path) -> str:
    return "\n".join(
        [
            f"seeds: {summary['totals']['seeds']}",
            f"solved: {summary['totals']['solved']}",
            f"total_events: {summary['total_events']}",
            f"expand_count: {summary['totals']['expand_count']}",
            f"child_count: {summary['totals']['child_count']}",
            f"duplicate_child_count: {summary['totals']['duplicate_child_count']}",
            f"applied_false_count: {summary['totals']['applied_false_count']}",
            f"output: {output_path}",
        ]
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        summary = build_compact_summary(args.manifest)
        write_summary(args.output, summary)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"error: invalid json: {exc}", file=sys.stderr)
        return 1

    print(render_summary(summary, args.output))
    return 0


def _summarize_seed_events(event_file: Path) -> dict:
    event_type_counts = Counter()
    duplicate_child_count = 0
    applied_false_count = 0
    max_depth_seen = 0
    expanded_states = set()
    has_solution_event = False

    with event_file.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            event = row.get("event", "unknown")
            event_type_counts[event] += 1
            depth = row.get("depth")
            if isinstance(depth, int):
                max_depth_seen = max(max_depth_seen, depth)
            if event == "expand":
                expanded_states.add(_state_key_id(row.get("state_key")))
            elif event == "child":
                if row.get("duplicate") is True:
                    duplicate_child_count += 1
                if row.get("applied") is False:
                    applied_false_count += 1
            elif event == "solution":
                has_solution_event = True

    return {
        "event_count": sum(event_type_counts.values()),
        "event_type_counts": event_type_counts,
        "expand_count": event_type_counts.get("expand", 0),
        "child_count": event_type_counts.get("child", 0),
        "duplicate_child_count": duplicate_child_count,
        "applied_false_count": applied_false_count,
        "max_depth_seen": max_depth_seen,
        "unique_expanded_states": len(expanded_states),
        "has_solution_event": has_solution_event,
    }


def _state_key_id(state_key) -> str:
    return json.dumps(state_key, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    raise SystemExit(main())
