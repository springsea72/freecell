import argparse
import csv
import io
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from game_model import FreeCellGame
from seed_io import load_seeds
from solver import DEFAULT_SEARCH_PRIORITY, SEARCH_PRIORITIES, solve
from trace_io import load_trace, save_trace, verify_trace


@dataclass
class BenchmarkRecord:
    seed: int
    solved: bool
    reason: str
    explored_nodes: int
    generated_nodes: int
    max_frontier: int
    path_length: int
    elapsed_seconds: float
    expanded_nodes: int | None = None


@dataclass
class BenchmarkSummary:
    total_games: int
    solved_games: int
    solve_rate: float
    average_elapsed_seconds: float
    average_explored_nodes: float
    average_path_length_for_solved: float
    average_expanded_nodes: float | None = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark the offline FreeCell solver.")
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seeds", type=int, nargs="+", help="Explicit seed list.")
    seed_group.add_argument("--seed-start", type=int, help="First seed in a generated range.")
    seed_group.add_argument("--seed-file", type=Path, help="Read fixed seeds in file order, one per line.")
    parser.add_argument("--seed-count", type=int, help="Number of seeds when using --seed-start.")
    parser.add_argument("--max-nodes", type=int, default=50000)
    parser.add_argument("--max-depth", type=int, default=200)
    parser.add_argument("--format", choices=("text", "csv"), default="text")
    parser.add_argument("--include-expanded-nodes", action="store_true", help="Include actual node expansions in the output.")
    parser.add_argument("--progress", action="store_true", help="Show completed game counts on standard error.")
    parser.add_argument("--save-solved-traces", default=None)
    parser.add_argument("--search-priority", choices=SEARCH_PRIORITIES, default=DEFAULT_SEARCH_PRIORITY)
    parser.add_argument(
        "--collapse-symmetries",
        action="store_true",
        help="Treat column permutations and free-cell permutations as equivalent during search.",
    )
    args = parser.parse_args(argv)

    if args.seed_start is None and args.seed_count is not None:
        parser.error("--seed-count can only be used with --seed-start")
    if args.seed_start is not None and args.seed_count is None:
        parser.error("--seed-count is required with --seed-start")
    if args.seed_count is not None and args.seed_count <= 0:
        parser.error("--seed-count must be positive")
    if args.max_nodes <= 0:
        parser.error("--max-nodes must be positive")
    if args.max_depth < 0:
        parser.error("--max-depth must be non-negative")
    return args


def seeds_from_args(args) -> List[int]:
    seeds = getattr(args, "seeds", None)
    if seeds is not None:
        return list(seeds)
    if getattr(args, "seed_file", None) is not None:
        return load_seeds(args.seed_file)
    return list(range(args.seed_start, args.seed_start + args.seed_count))


def trace_filename(seed: int) -> str:
    return f"seed_{seed:06d}.json"


def run_benchmark(
    seeds: Iterable[int],
    max_nodes: int,
    max_depth: int,
    save_solved_traces=None,
    *,
    collapse_symmetries=False,
    search_priority=DEFAULT_SEARCH_PRIORITY,
    on_game_finished=None,
) -> List[BenchmarkRecord]:
    records = []
    trace_dir = Path(save_solved_traces) if save_solved_traces is not None else None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)

    for index, seed in enumerate(seeds, start=1):
        game = FreeCellGame(seed=seed)
        started = time.perf_counter()
        result = solve(
            game, max_nodes=max_nodes, max_depth=max_depth, collapse_symmetries=collapse_symmetries,
            search_priority=search_priority,
        )
        elapsed_seconds = time.perf_counter() - started

        if trace_dir is not None and result.solved:
            trace_path = trace_dir / trace_filename(seed)
            save_trace(
                trace_path, seed, max_nodes, max_depth, result,
                collapse_symmetries=collapse_symmetries, search_priority=search_priority,
            )
            if not verify_trace(load_trace(trace_path)):
                raise ValueError(f"saved trace failed verification: {trace_path}")

        records.append(
            BenchmarkRecord(
                seed=seed,
                solved=result.solved,
                reason=result.reason,
                explored_nodes=result.explored_nodes,
                generated_nodes=result.generated_nodes,
                max_frontier=result.max_frontier,
                path_length=len(result.moves),
                elapsed_seconds=elapsed_seconds,
                expanded_nodes=result.expanded_nodes,
            )
        )
        if on_game_finished is not None:
            on_game_finished(index, seed)
    return records


def summarize(records: List[BenchmarkRecord]) -> BenchmarkSummary:
    total_games = len(records)
    solved_records = [record for record in records if record.solved]
    solved_games = len(solved_records)

    if total_games == 0:
        return BenchmarkSummary(0, 0, 0.0, 0.0, 0.0, 0.0)

    average_elapsed_seconds = sum(record.elapsed_seconds for record in records) / total_games
    average_explored_nodes = sum(record.explored_nodes for record in records) / total_games
    counts = [record.expanded_nodes for record in records if record.expanded_nodes is not None]
    average_expanded_nodes = sum(counts) / total_games if len(counts) == total_games else None
    average_path_length_for_solved = (
        sum(record.path_length for record in solved_records) / solved_games if solved_games else 0.0
    )
    return BenchmarkSummary(
        total_games=total_games,
        solved_games=solved_games,
        solve_rate=solved_games / total_games,
        average_elapsed_seconds=average_elapsed_seconds,
        average_explored_nodes=average_explored_nodes,
        average_path_length_for_solved=average_path_length_for_solved,
        average_expanded_nodes=average_expanded_nodes,
    )


def _record_columns(include_expanded_nodes):
    columns = ["seed", "solved", "reason", "explored_nodes", "generated_nodes", "max_frontier", "path_length", "elapsed_seconds"]
    if include_expanded_nodes:
        columns.append("expanded_nodes")
    return columns


def _record_values(record, include_expanded_nodes):
    values = [
        record.seed, record.solved, record.reason, record.explored_nodes, record.generated_nodes,
        record.max_frontier, record.path_length, f"{record.elapsed_seconds:.6f}",
    ]
    if include_expanded_nodes:
        values.append(record.expanded_nodes)
    return values


def format_text(records: List[BenchmarkRecord], summary: BenchmarkSummary, *, include_expanded_nodes=False) -> str:
    lines = [" ".join(_record_columns(include_expanded_nodes))]
    for record in records:
        lines.append(" ".join(str(value) if value is not None else "-" for value in _record_values(record, include_expanded_nodes)))

    lines.extend(
        [
            "",
            "summary",
            f"total_games: {summary.total_games}",
            f"solved_games: {summary.solved_games}",
            f"solve_rate: {summary.solve_rate:.6f}",
            f"average_elapsed_seconds: {summary.average_elapsed_seconds:.6f}",
            f"average_explored_nodes: {summary.average_explored_nodes:.2f}",
            f"average_path_length_for_solved: {summary.average_path_length_for_solved:.2f}",
        ]
    )
    if include_expanded_nodes:
        average = summary.average_expanded_nodes
        lines.append("average_expanded_nodes: " + (f"{average:.2f}" if average is not None else "-"))
    return "\n".join(lines)


def format_csv(records: List[BenchmarkRecord], summary: BenchmarkSummary, *, include_expanded_nodes=False) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_record_columns(include_expanded_nodes))
    writer.writerows(_record_values(record, include_expanded_nodes) for record in records)

    writer.writerow([])
    writer.writerow(["metric", "value"])
    writer.writerow(["total_games", summary.total_games])
    writer.writerow(["solved_games", summary.solved_games])
    writer.writerow(["solve_rate", f"{summary.solve_rate:.6f}"])
    writer.writerow(["average_elapsed_seconds", f"{summary.average_elapsed_seconds:.6f}"])
    writer.writerow(["average_explored_nodes", f"{summary.average_explored_nodes:.2f}"])
    writer.writerow(["average_path_length_for_solved", f"{summary.average_path_length_for_solved:.2f}"])
    if include_expanded_nodes:
        average = summary.average_expanded_nodes
        writer.writerow(["average_expanded_nodes", f"{average:.2f}" if average is not None else None])
    return output.getvalue().rstrip("\n")


def render(records: List[BenchmarkRecord], output_format: str, *, include_expanded_nodes=False) -> str:
    summary = summarize(records)
    if output_format == "csv":
        return format_csv(records, summary, include_expanded_nodes=include_expanded_nodes)
    return format_text(records, summary, include_expanded_nodes=include_expanded_nodes)


def main(argv=None):
    args = parse_args(argv)
    try:
        seeds = seeds_from_args(args)
    except (OSError, ValueError) as exc:
        print(f"failed to read benchmark seeds: {exc}", file=sys.stderr)
        return 1

    def show_progress(index, seed):
        print(f"benchmarked {index}/{len(seeds)} seed {seed}", file=sys.stderr, flush=True)

    records = run_benchmark(
        seeds,
        max_nodes=args.max_nodes,
        max_depth=args.max_depth,
        save_solved_traces=args.save_solved_traces,
        collapse_symmetries=args.collapse_symmetries,
        search_priority=args.search_priority,
        on_game_finished=show_progress if args.progress else None,
    )
    print(render(records, args.format, include_expanded_nodes=args.include_expanded_nodes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
