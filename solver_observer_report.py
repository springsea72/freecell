import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Report on solver observer event logs.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser.parse_args(argv)


def build_report(manifest_path) -> dict:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest_dir = path.parent

    event_type_counts = Counter()
    for result in manifest.get("results", []):
        event_file = manifest_dir / result["event_file"]
        with event_file.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                event_type_counts[row.get("event", "unknown")] += 1

    results = manifest.get("results", [])
    seed_count = len(manifest.get("seeds", []))
    solved_results = [result for result in results if result.get("solved")]
    solved_count = len(solved_results)
    total_events = sum(event_type_counts.values())
    reason_counts = Counter(result.get("reason", "unknown") for result in results)
    average_path_length = (
        sum(result.get("path_length", 0) for result in solved_results) / solved_count if solved_count else 0.0
    )

    return {
        "seeds": seed_count,
        "solved": solved_count,
        "solve_rate": solved_count / seed_count if seed_count else 0.0,
        "total_events": total_events,
        "event_type_counts": dict(sorted(event_type_counts.items())),
        "average_events_per_seed": total_events / seed_count if seed_count else 0.0,
        "average_path_length_for_solved": average_path_length,
        "reason_counts": dict(sorted(reason_counts.items())),
        "output_size_bytes": manifest.get("totals", {}).get("output_size_bytes", 0),
    }


def render_text(report: dict) -> str:
    lines = [
        f"seeds: {report['seeds']}",
        f"solved: {report['solved']}",
        f"solve_rate: {report['solve_rate']:.6f}",
        f"total_events: {report['total_events']}",
        "event_type_counts:",
    ]
    lines.extend(f"  {event}: {count}" for event, count in report["event_type_counts"].items())
    lines.extend(
        [
            f"average_events_per_seed: {report['average_events_per_seed']:.2f}",
            f"average_path_length_for_solved: {report['average_path_length_for_solved']:.2f}",
            "reason_counts:",
        ]
    )
    lines.extend(f"  {reason}: {count}" for reason, count in report["reason_counts"].items())
    lines.append(f"output_size_bytes: {report['output_size_bytes']}")
    return "\n".join(lines)


def render_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)


def main(argv=None):
    args = parse_args(argv)
    try:
        report = build_report(args.manifest)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"error: invalid json: {exc}", file=sys.stderr)
        return 1

    if args.format == "json":
        print(render_json(report))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
