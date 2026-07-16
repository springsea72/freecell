import argparse
import json
import sys
import time
from pathlib import Path

from game_model import FreeCellGame
from solver import solve
from solver_observer import JsonlSolverObserver


MANIFEST_VERSION = 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Collect small solver observer event logs.")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-count", type=int, required=True)
    parser.add_argument("--max-nodes", type=int, required=True)
    parser.add_argument("--max-depth", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    if args.seed_count <= 0:
        parser.error("--seed-count must be positive")
    if args.max_nodes <= 0:
        parser.error("--max-nodes must be positive")
    if args.max_depth < 0:
        parser.error("--max-depth must be non-negative")
    return args


def seed_event_filename(seed: int) -> str:
    return f"seed_{seed:06d}.jsonl"


def run_experiment(seed_start: int, seed_count: int, max_nodes: int, max_depth: int, output_dir) -> dict:
    output_path = Path(output_dir)
    events_dir = output_path / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(seed_start, seed_start + seed_count))
    results = []
    total_events = 0
    started = time.perf_counter()

    for seed in seeds:
        event_file = events_dir / seed_event_filename(seed)
        with JsonlSolverObserver(event_file) as observer:
            result = solve(
                FreeCellGame(seed=seed),
                max_nodes=max_nodes,
                max_depth=max_depth,
                observer=observer,
            )

        event_count = count_jsonl_lines(event_file)
        total_events += event_count
        results.append(
            {
                "seed": seed,
                "solved": result.solved,
                "reason": result.reason,
                "path_length": len(result.moves),
                "event_file": str(Path("events") / event_file.name),
                "event_count": event_count,
            }
        )

    elapsed_seconds = time.perf_counter() - started
    manifest = {
        "version": MANIFEST_VERSION,
        "seeds": seeds,
        "max_nodes": max_nodes,
        "max_depth": max_depth,
        "results": results,
        "totals": {
            "solved": sum(1 for result in results if result["solved"]),
            "events": total_events,
            "elapsed_seconds": elapsed_seconds,
            "output_size_bytes": 0,
        },
    }
    write_manifest(output_path / "manifest.json", manifest)
    _refresh_output_size(output_path, manifest)
    return manifest


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def count_jsonl_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def render_summary(manifest: dict, output_dir) -> str:
    return "\n".join(
        [
            f"seeds: {len(manifest['seeds'])}",
            f"solved: {manifest['totals']['solved']}",
            f"events: {manifest['totals']['events']}",
            f"output_dir: {output_dir}",
            f"elapsed_seconds: {manifest['totals']['elapsed_seconds']:.6f}",
        ]
    )


def main(argv=None):
    try:
        args = parse_args(argv)
        manifest = run_experiment(
            seed_start=args.seed_start,
            seed_count=args.seed_count,
            max_nodes=args.max_nodes,
            max_depth=args.max_depth,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(render_summary(manifest, args.output_dir))
    return 0


def _refresh_output_size(output_path: Path, manifest: dict) -> None:
    manifest_path = output_path / "manifest.json"
    for _ in range(5):
        size = _directory_size(output_path)
        if manifest["totals"]["output_size_bytes"] == size:
            break
        manifest["totals"]["output_size_bytes"] = size
        write_manifest(manifest_path, manifest)


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


if __name__ == "__main__":
    raise SystemExit(main())
