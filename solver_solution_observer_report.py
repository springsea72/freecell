import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Report on solved solver observer runs.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser.parse_args(argv)


def build_report(manifest_path) -> dict:
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest_dir = path.parent

    event_type_counts = Counter()
    solution_events_by_seed = {}
    retained_event_count = 0

    for result in manifest.get("results", []):
        if not result.get("retained_events") or not result.get("event_file"):
            solution_events_by_seed[str(result["seed"])] = False
            continue

        event_file = manifest_dir / result["event_file"]
        has_solution = False
        with event_file.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                event = row.get("event", "unknown")
                event_type_counts[event] += 1
                retained_event_count += 1
                if event == "solution":
                    has_solution = True
        solution_events_by_seed[str(result["seed"])] = has_solution

    results = manifest.get("results", [])
    solved_results = [result for result in results if result.get("solved")]

    return {
        "seeds_requested": len(manifest.get("seeds_requested", [])),
        "seeds_run": len(manifest.get("seeds_run", [])),
        "solved": len(solved_results),
        "solved_seeds": [result["seed"] for result in solved_results],
        "solution_events_by_seed": solution_events_by_seed,
        "retained_event_count": retained_event_count,
        "event_type_counts": dict(sorted(event_type_counts.items())),
        "path_lengths": {str(result["seed"]): result.get("path_length", 0) for result in results},
        "reasons": dict(sorted(Counter(result.get("reason", "unknown") for result in results).items())),
        "output_size_bytes": manifest.get("totals", {}).get("output_size_bytes", 0),
    }


def render_text(report: dict) -> str:
    lines = [
        f"seeds_requested: {report['seeds_requested']}",
        f"seeds_run: {report['seeds_run']}",
        f"solved: {report['solved']}",
        f"solved_seeds: {report['solved_seeds']}",
        f"retained_event_count: {report['retained_event_count']}",
        "event_type_counts:",
    ]
    lines.extend(f"  {event}: {count}" for event, count in report["event_type_counts"].items())
    lines.append("solution_events_by_seed:")
    lines.extend(f"  {seed}: {has_solution}" for seed, has_solution in report["solution_events_by_seed"].items())
    lines.append("path_lengths:")
    lines.extend(f"  {seed}: {length}" for seed, length in report["path_lengths"].items())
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
