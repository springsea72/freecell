import argparse
import json
import sys
import time
from pathlib import Path

from solver_preference_builder import build_preference_candidates
from solver_preference_report import load_preferences, summarize_preferences
from solver_preference_to_comparison import convert_preferences
from solver_solution_observer_experiment import run_experiment as run_observer_experiment


PIPELINE_VERSION = 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare solver preference comparison data.")
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seeds", type=int, nargs="+")
    seed_group.add_argument("--seed-start", type=int)
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--max-nodes", type=int, required=True)
    parser.add_argument("--max-depth", type=int, required=True)
    parser.add_argument("--max-rejected-per-state", type=int, default=3)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stop-after-solved", type=int, default=0)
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
    if args.max_rejected_per_state < 0:
        parser.error("--max-rejected-per-state must be non-negative")
    if args.stop_after_solved < 0:
        parser.error("--stop-after-solved must be non-negative")
    return args


def seeds_from_args(args) -> list[int]:
    if args.seeds is not None:
        return list(args.seeds)
    return list(range(args.seed_start, args.seed_start + args.seed_count))


def pipeline_paths(output_dir) -> dict:
    root = Path(output_dir)
    return {
        "output_dir": root,
        "observer_dir": root / "observer",
        "observer_manifest": root / "observer" / "manifest.json",
        "preferences": root / "preferences.jsonl",
        "preference_report": root / "preference_report.json",
        "comparison_dataset": root / "comparison_dataset.jsonl",
        "manifest": root / "manifest.json",
    }


def run_pipeline(
    seeds,
    max_nodes: int,
    max_depth: int,
    max_rejected_per_state: int,
    output_dir,
    stop_after_solved: int = 0,
) -> dict:
    seed_list = list(seeds)
    paths = pipeline_paths(output_dir)
    output_root = paths["output_dir"]
    output_root.mkdir(parents=True, exist_ok=True)
    _validate_paths_within_output_dir(paths)

    started = time.perf_counter()

    observer_manifest = run_observer_experiment(
        seeds=seed_list,
        max_nodes=max_nodes,
        max_depth=max_depth,
        output_dir=paths["observer_dir"],
        stop_after_solved=stop_after_solved,
        keep_unsolved_events=False,
        include_state=True,
    )

    preference_summary = build_preference_candidates(
        paths["observer_manifest"],
        paths["preferences"],
        max_rejected_per_state=max_rejected_per_state,
    )

    preference_rows = load_preferences(paths["preferences"])
    preference_report = summarize_preferences(preference_rows)
    _write_json(paths["preference_report"], preference_report)

    comparison_summary = convert_preferences(paths["preferences"], paths["comparison_dataset"])

    elapsed_seconds = time.perf_counter() - started
    manifest = {
        "version": PIPELINE_VERSION,
        "seeds": seed_list,
        "max_nodes": max_nodes,
        "max_depth": max_depth,
        "max_rejected_per_state": max_rejected_per_state,
        "stop_after_solved": stop_after_solved,
        "paths": {
            "observer_manifest": _relative_to_output(paths["observer_manifest"], output_root),
            "preferences": _relative_to_output(paths["preferences"], output_root),
            "preference_report": _relative_to_output(paths["preference_report"], output_root),
            "comparison_dataset": _relative_to_output(paths["comparison_dataset"], output_root),
        },
        "observer_summary": observer_manifest,
        "preference_summary": preference_summary,
        "preference_report": preference_report,
        "comparison_summary": comparison_summary,
        "solved_count": observer_manifest.get("totals", {}).get("solved", 0),
        "elapsed_seconds": elapsed_seconds,
        "output_size_bytes": 0,
    }
    _write_json(paths["manifest"], manifest)
    _refresh_output_size(output_root, manifest)
    return manifest


def render_summary(manifest: dict, output_dir) -> str:
    comparison_summary = manifest["comparison_summary"]
    return "\n".join(
        [
            f"seeds_run: {len(manifest['observer_summary'].get('seeds_run', []))}",
            f"solved: {manifest['solved_count']}",
            f"preference_rows: {manifest['preference_summary']['pairs_written']}",
            f"comparison_rows: {comparison_summary['comparisons_written']}",
            f"state_rows: {comparison_summary['state_rows']}",
            f"fallback_state_rows: {comparison_summary['fallback_state_rows']}",
            f"output_dir: {output_dir}",
            f"elapsed_seconds: {manifest['elapsed_seconds']:.6f}",
        ]
    )


def main(argv=None):
    try:
        args = parse_args(argv)
        manifest = run_pipeline(
            seeds=seeds_from_args(args),
            max_nodes=args.max_nodes,
            max_depth=args.max_depth,
            max_rejected_per_state=args.max_rejected_per_state,
            output_dir=args.output_dir,
            stop_after_solved=args.stop_after_solved,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(render_summary(manifest, args.output_dir))
    return 0


def _write_json(path: Path, data: dict) -> None:
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _refresh_output_size(output_root: Path, manifest: dict) -> None:
    manifest_path = output_root / "manifest.json"
    for _ in range(5):
        size = _directory_size(output_root)
        if manifest["output_size_bytes"] == size:
            break
        manifest["output_size_bytes"] = size
        _write_json(manifest_path, manifest)


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _validate_paths_within_output_dir(paths: dict) -> None:
    output_root = paths["output_dir"].resolve()
    for key, path in paths.items():
        if key == "output_dir":
            continue
        path.resolve().relative_to(output_root)


def _relative_to_output(path: Path, output_root: Path) -> str:
    return str(path.resolve().relative_to(output_root.resolve()))


if __name__ == "__main__":
    raise SystemExit(main())
