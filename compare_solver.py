import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from benchmark import run_benchmark, summarize, trace_filename


DEFAULT_SEED_FILE = Path(__file__).with_name("benchmarks") / "paired_seeds.txt"
SEARCH_MODES = (("original", False), ("symmetry", True))


def load_seeds(path):
    seeds = []
    seen = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        field = line.split("#", 1)[0].strip()
        if not field:
            continue
        try:
            seed = int(field)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: expected an integer seed") from exc
        if seed in seen:
            raise ValueError(f"{path}:{number}: duplicate seed {seed}")
        seeds.append(seed)
        seen.add(seed)
    if not seeds:
        raise ValueError(f"{path}: no seeds found")
    return seeds


def compare(seed_file, output_dir, max_nodes, max_depth):
    seeds = load_seeds(seed_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    records = {name: [] for name, _ in SEARCH_MODES}
    games = []
    for index, seed in enumerate(seeds):
        order = SEARCH_MODES if index % 2 == 0 else SEARCH_MODES[::-1]
        game = {"seed": seed, "run_order": [mode for mode, _ in order]}
        for mode, collapse_symmetries in order:
            record, = run_benchmark(
                [seed], max_nodes=max_nodes, max_depth=max_depth,
                save_solved_traces=output_dir / mode,
                collapse_symmetries=collapse_symmetries,
            )
            records[mode].append(record)
            game[mode] = {
                **asdict(record),
                "trace": f"{mode}/{trace_filename(seed)}" if record.solved else None,
            }
        games.append(game)

    original_wins = {record.seed for record in records["original"] if record.solved}
    symmetry_wins = {record.seed for record in records["symmetry"] if record.solved}
    report = {
        "version": 1,
        "seed_file": str(seed_file),
        "max_nodes": max_nodes,
        "max_depth": max_depth,
        "summary": {mode: asdict(summarize(mode_records)) for mode, mode_records in records.items()},
        "only_original": sorted(original_wins - symmetry_wins),
        "only_symmetry": sorted(symmetry_wins - original_wins),
        "games": games,
    }
    report_path = output_dir / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare positional and symmetry-aware FreeCell search.")
    parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED_FILE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--max-depth", type=int, default=200)
    args = parser.parse_args(argv)
    if args.max_nodes < 1:
        parser.error("--max-nodes must be positive")
    if args.max_depth < 0:
        parser.error("--max-depth must be non-negative")
    try:
        report = compare(args.seed_file, args.output_dir, args.max_nodes, args.max_depth)
    except (OSError, ValueError) as exc:
        print(f"comparison failed: {exc}", file=sys.stderr)
        return 1

    for mode, summary in report["summary"].items():
        print(f"{mode}: {summary['solved_games']}/{summary['total_games']} solved")
    print(f"report: {args.output_dir / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
