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
    parser = argparse.ArgumentParser(description="Collect observer logs for solved small solver runs.")
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seeds", type=int, nargs="+")
    seed_group.add_argument("--seed-start", type=int)
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--max-nodes", type=int, required=True)
    parser.add_argument("--max-depth", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stop-after-solved", type=int, default=0)
    parser.add_argument("--keep-unsolved-events", action="store_true")
    parser.add_argument("--include-state", action="store_true")
    args = parser.parse_args(argv)

    if args.seeds is not None and args.seed_count is not None:
        parser.error("--seed-count can only be used with --seed-start")
    if args.seed_start is not None and args.seed_count is None:
        parser.error("--seed-count is required with --seed-start")
    if args.seed_count is not None and args.seed_count <= 0:
        parser.error("--seed-count must be positive")
    if args.max_nodes <= 0:
        parser.error("--max-nodes must be positive")
    if args.max_depth < 0:
        parser.error("--max-depth must be non-negative")
    if args.stop_after_solved < 0:
        parser.error("--stop-after-solved must be non-negative")
    return args


def seeds_from_args(args) -> list[int]:
    if args.seeds is not None:
        return list(args.seeds)
    return list(range(args.seed_start, args.seed_start + args.seed_count))


def seed_event_filename(seed: int) -> str:
    return f"seed_{seed:06d}.jsonl"


def run_experiment(
    seeds,
    max_nodes: int,
    max_depth: int,
    output_dir,
    stop_after_solved: int = 0,
    keep_unsolved_events: bool = False,
    include_state: bool = False,
) -> dict:
    output_path = Path(output_dir)
    events_dir = output_path / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    seeds_requested = list(seeds)
    seeds_run = []
    results = []
    solved_count = 0
    events_retained = 0
    started = time.perf_counter()

    for seed in seeds_requested:
        event_file = events_dir / seed_event_filename(seed)
        with JsonlSolverObserver(event_file, include_state=include_state) as observer:
            result = solve(
                FreeCellGame(seed=seed),
                max_nodes=max_nodes,
                max_depth=max_depth,
                observer=observer,
            )

        event_count = count_jsonl_lines(event_file)
        retain_events = result.solved or keep_unsolved_events
        if retain_events:
            relative_event_file = str(Path("events") / event_file.name)
            events_retained += event_count
        else:
            relative_event_file = None
            event_file.unlink(missing_ok=True)

        if result.solved:
            solved_count += 1

        seeds_run.append(seed)
        results.append(
            {
                "seed": seed,
                "solved": result.solved,
                "reason": result.reason,
                "path_length": len(result.moves),
                "event_file": relative_event_file,
                "event_count": event_count,
                "retained_events": retain_events,
            }
        )

        if stop_after_solved and solved_count >= stop_after_solved:
            break

    elapsed_seconds = time.perf_counter() - started
    manifest = {
        "version": MANIFEST_VERSION,
        "seeds_requested": seeds_requested,
        "seeds_run": seeds_run,
        "max_nodes": max_nodes,
        "max_depth": max_depth,
        "stop_after_solved": stop_after_solved,
        "keep_unsolved_events": keep_unsolved_events,
        "include_state": include_state,
        "results": results,
        "totals": {
            "solved": solved_count,
            "events_retained": events_retained,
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
    solved_seeds = [result["seed"] for result in manifest["results"] if result["solved"]]
    return "\n".join(
        [
            f"seeds_run: {len(manifest['seeds_run'])}",
            f"solved: {manifest['totals']['solved']}",
            f"solved_seeds: {solved_seeds}",
            f"events_retained: {manifest['totals']['events_retained']}",
            f"output_dir: {output_dir}",
            f"elapsed_seconds: {manifest['totals']['elapsed_seconds']:.6f}",
        ]
    )


def main(argv=None):
    try:
        args = parse_args(argv)
        manifest = run_experiment(
            seeds=seeds_from_args(args),
            max_nodes=args.max_nodes,
            max_depth=args.max_depth,
            output_dir=args.output_dir,
            stop_after_solved=args.stop_after_solved,
            keep_unsolved_events=args.keep_unsolved_events,
            include_state=args.include_state,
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
