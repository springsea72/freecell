import argparse
import platform
import sys
from dataclasses import asdict
from os import linesep
from pathlib import Path
from types import SimpleNamespace

import benchmark
import comparison_dataset_builder
import learned_policy_eval
from artifact_integrity import file_fingerprint, manifest_file_reference, write_text_atomically
from dataset_builder import build_dataset
from dataset_jsonl import write_json
from experiment_manifest import MANIFEST_SCHEMA, MANIFEST_VERSION
import report
from seed_io import seeds_from_args
import train_policy


DEFAULT_TRAINING_SEED = 123


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a small end-to-end FreeCell learned-policy experiment.")
    seed_group = parser.add_mutually_exclusive_group(required=True)
    seed_group.add_argument("--seed-start", type=int)
    seed_group.add_argument("--seeds", type=int, nargs="+", help="Explicit ordered seed list.")
    seed_group.add_argument("--seed-file", type=Path, help="Read fixed seeds in file order, one per line.")
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--max-depth", type=int, default=200)
    parser.add_argument("--collapse-symmetries", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=train_policy.learned_policy.DEFAULT_HIDDEN_SIZE)
    parser.add_argument(
        "--progress-loss-weight",
        type=float,
        default=train_policy.learned_policy.DEFAULT_PROGRESS_LOSS_WEIGHT,
    )
    parser.add_argument("--comparison-negatives-per-sample", type=int, default=0)
    parser.add_argument(
        "--comparison-negative-strategy",
        choices=comparison_dataset_builder.NEGATIVE_STRATEGIES,
        default=comparison_dataset_builder.DEFAULT_NEGATIVE_STRATEGY,
    )
    parser.add_argument("--comparison-loss-weight", type=float, default=0.0)
    parser.add_argument("--extra-comparison-dataset", action="append")
    parser.add_argument("--value-dataset", action="append")
    parser.add_argument("--value-loss-weight", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train_policy.add_validation_arguments(parser)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-format", choices=("text", "json", "both"), default="both")
    parser.add_argument("--include-expanded-nodes", action="store_true", help="Include actual search expansions in the report.")
    parser.add_argument("--progress", action="store_true", help="Show experiment stages and per-game progress on standard error.")
    parser.add_argument("--player-max-steps", type=int, default=500)
    parser.add_argument("--model-max-steps", type=int, default=500)
    parser.add_argument("--model-max-backtracks", type=int, default=0, help="backtrack budget for learned-policy play")
    learned_policy_eval.add_backtrack_extension_argument(parser, option="--model-extend-backtracks")
    parser.add_argument("--model-collapse-symmetries", action="store_true", help="merge equivalent states in learned-policy play")
    parser.add_argument("--training-seed", type=int, default=DEFAULT_TRAINING_SEED)
    args = parser.parse_args(argv)

    if args.seed_start is not None and args.seed_count is None:
        parser.error("--seed-count is required with --seed-start")
    if args.seed_start is None and args.seed_count is not None:
        parser.error("--seed-count can only be used with --seed-start")
    if args.seed_count is not None and args.seed_count <= 0:
        parser.error("--seed-count must be positive")
    if args.max_nodes <= 0:
        parser.error("--max-nodes must be positive")
    if args.max_depth < 0:
        parser.error("--max-depth must be non-negative")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.hidden_size <= 0:
        parser.error("--hidden-size must be positive")
    if args.progress_loss_weight < 0:
        parser.error("--progress-loss-weight must be non-negative")
    if args.comparison_negatives_per_sample < 0:
        parser.error("--comparison-negatives-per-sample must be non-negative")
    if args.comparison_loss_weight < 0:
        parser.error("--comparison-loss-weight must be non-negative")
    if args.value_loss_weight < 0:
        parser.error("--value-loss-weight must be non-negative")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.validation_seed_file is not None:
        args.validation_split = None
    elif not 0 <= args.validation_split < 1:
        parser.error("--validation-split must be >= 0 and < 1")
    if args.player_max_steps < 0:
        parser.error("--player-max-steps must be non-negative")
    if args.model_max_steps < 0:
        parser.error("--model-max-steps must be non-negative")
    if args.model_max_backtracks < 0:
        parser.error("--model-max-backtracks must be non-negative")
    return args


def run_experiment(args) -> dict:
    progress_enabled = getattr(args, "progress", False)

    def announce(message):
        if progress_enabled:
            print(message, file=sys.stderr, flush=True)

    def announce_game(stage, index, total, seed):
        announce(f"{stage} {index}/{total} seed {seed}")

    validation_seed_file = getattr(args, "validation_seed_file", None)
    if validation_seed_file is not None and not Path(validation_seed_file).is_file():
        raise ValueError(f"validation seed file does not exist: {validation_seed_file}")
    model_max_backtracks = getattr(args, "model_max_backtracks", 0)
    extension_values = getattr(args, "model_extend_backtracks", None)
    extension = learned_policy_eval.BacktrackExtension(*extension_values) if extension_values is not None else None
    learned_policy_eval._backtrack_settings(model_max_backtracks, extension)
    extra_comparison_datasets = [Path(path) for path in (args.extra_comparison_dataset or [])]
    value_datasets = [Path(path) for path in train_policy.comparison_dataset_paths(getattr(args, "value_dataset", None))]
    value_loss_weight = getattr(args, "value_loss_weight", 0.0)
    for paths, label in ((extra_comparison_datasets, "extra comparison dataset"), (value_datasets, "value dataset")):
        for path in paths:
            if not path.is_file():
                raise ValueError(f"{label} does not exist: {path}")

    output_dir = Path(args.output_dir)
    trace_dir = output_dir / "traces"
    model_dir = output_dir / "models"
    dataset_path = output_dir / "dataset.jsonl"
    comparison_dataset_path = output_dir / "comparison_dataset.jsonl"
    model_path = model_dir / "policy.pt"
    report_text_path = output_dir / "report.txt"
    report_json_path = output_dir / "report.json"
    manifest_path = output_dir / "manifest.json"

    seeds = seeds_from_args(args)
    if len(seeds) != len(set(seeds)):
        raise ValueError("experiment seeds must be unique")
    outputs = [dataset_path, model_path, manifest_path]
    outputs.extend(trace_dir / benchmark.trace_filename(seed) for seed in seeds)
    if args.comparison_negatives_per_sample > 0:
        outputs.append(comparison_dataset_path)
    if args.report_format in ("text", "both"):
        outputs.append(report_text_path)
    if args.report_format in ("json", "both"):
        outputs.append(report_json_path)
    resolved_outputs = _assert_under_output(output_dir, trace_dir, *outputs)
    inputs = [*extra_comparison_datasets, *value_datasets]
    seed_file = getattr(args, "seed_file", None)
    if seed_file is not None:
        inputs.append(Path(seed_file))
    if validation_seed_file is not None:
        inputs.append(Path(validation_seed_file))
    for path in inputs:
        if path.resolve() in resolved_outputs:
            raise ValueError(f"experiment output would overwrite an input: {path}")

    for path in (trace_dir, model_dir):
        path.mkdir(parents=True, exist_ok=True)

    collapse_symmetries = getattr(args, "collapse_symmetries", False)

    def announce_solver_game(index, seed):
        announce_game("solver", index, len(seeds), seed)

    announce("solving deals")
    solver_records = benchmark.run_benchmark(
        seeds,
        max_nodes=args.max_nodes,
        max_depth=args.max_depth,
        save_solved_traces=trace_dir,
        collapse_symmetries=collapse_symmetries,
        on_game_finished=announce_solver_game if progress_enabled else None,
    )
    solved_trace_paths = [
        trace_dir / benchmark.trace_filename(record.seed)
        for record in solver_records
        if record.solved
    ]
    if not solved_trace_paths:
        raise RuntimeError("solve stage failed: no solved traces")

    announce("building supervision dataset")
    dataset_summary = build_dataset(solved_trace_paths, dataset_path, skip_invalid=False)
    samples = dataset_summary["samples_written"]
    if samples <= 0:
        raise RuntimeError("dataset stage failed: no samples written")

    comparison_summary = {
        "samples_read": 0,
        "pairs_written": 0,
        "skipped_no_negative": 0,
    }
    train_comparison_datasets = []
    if args.comparison_negatives_per_sample > 0:
        announce("building comparison dataset")
        comparison_summary = comparison_dataset_builder.build_comparison_dataset(
            dataset_path,
            comparison_dataset_path,
            negatives_per_sample=args.comparison_negatives_per_sample,
            negative_strategy=args.comparison_negative_strategy,
            seed=args.training_seed,
        )
        train_comparison_datasets.append(comparison_dataset_path)
    train_comparison_datasets.extend(extra_comparison_datasets)
    train_comparison_dataset = _comparison_dataset_arg(train_comparison_datasets)

    announce("training policy model")
    train_summary = train_policy.train(
        SimpleNamespace(
            dataset=dataset_path,
            comparison_dataset=train_comparison_dataset,
            output=model_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            progress_loss_weight=args.progress_loss_weight,
            comparison_loss_weight=args.comparison_loss_weight,
            value_dataset=value_datasets,
            value_loss_weight=value_loss_weight,
            lr=args.lr,
            seed=args.training_seed,
            device=args.device,
            validation_split=args.validation_split,
            validation_seed_file=validation_seed_file,
        )
    )

    announce("evaluating report")
    report_data = report.build_report(
        seeds,
        max_nodes=args.max_nodes,
        max_depth=args.max_depth,
        collapse_symmetries=collapse_symmetries,
        include_expanded_nodes=getattr(args, "include_expanded_nodes", False),
        solver_records=solver_records,
        dataset=dataset_path,
        baseline_policy="heuristic",
        player_policy="heuristic",
        max_steps=args.player_max_steps,
        model_path=model_path,
        model_device=args.device,
        model_max_steps=args.model_max_steps,
        model_collapse_symmetries=getattr(args, "model_collapse_symmetries", False),
        model_max_backtracks=model_max_backtracks,
        model_backtrack_extension=extension,
        on_progress=announce_game if progress_enabled else None,
    )

    announce("writing reports and manifest")
    report_paths = _write_reports(report_data, args.report_format, report_text_path, report_json_path)

    summary = {
        "seeds": len(seeds),
        "solved_traces": len(solved_trace_paths),
        "samples": samples,
        "model_path": str(model_path),
        "report_path": _summary_report_path(report_paths),
        "manifest_path": str(manifest_path),
        "device": train_summary["device"],
        "train_accuracy": train_summary["train_accuracy"],
        "validation_accuracy": train_summary["validation_accuracy"],
        "comparison_samples": train_summary.get("comparison_samples", comparison_summary["pairs_written"]),
        "comparison_loss": train_summary.get("comparison_loss", 0.0),
        "comparison_accuracy": train_summary.get("comparison_accuracy", 0.0),
        "comparison_dataset_path": None if not train_comparison_datasets else str(train_comparison_datasets[0]),
        "comparison_dataset_paths": [str(path) for path in train_comparison_datasets],
        "value_dataset_paths": [str(path) for path in value_datasets],
        "value_loss_weight": value_loss_weight,
        "value_samples": train_summary.get("value_samples", 0),
        "value_draws": train_summary.get("value_draws", 0),
        "value_unique_states_seen": train_summary.get("value_unique_states_seen", 0),
        "trace_dir": str(trace_dir),
        "dataset_path": str(dataset_path),
        "output_dir": str(output_dir),
    }
    _write_manifest(
        manifest_path,
        args=args,
        seeds=seeds,
        solved_trace_paths=solved_trace_paths,
        dataset_path=dataset_path,
        comparison_dataset_path=None if not train_comparison_datasets else train_comparison_datasets[0],
        comparison_dataset_paths=train_comparison_datasets,
        comparison_summary=comparison_summary,
        model_path=model_path,
        report_paths=report_paths,
        train_summary=train_summary,
        summary=summary,
        model_backtrack_extension=extension,
    )
    return summary


def _write_reports(report_data, report_format, text_path: Path, json_path: Path) -> list[Path]:
    reports = []
    if report_format in ("text", "both"):
        reports.append((text_path, report.render_text(report_data)))
    if report_format in ("json", "both"):
        reports.append((json_path, report.render_json(report_data)))
    for path, content in reports:
        write_text_atomically(path, content + "\n", newline=linesep)
    return [path for path, _ in reports]


def _artifact_records(manifest_path, paths):
    entries = []
    for path in paths:
        size, checksum = file_fingerprint(path)
        entries.append({
            "path": manifest_file_reference(path, manifest_path), "bytes": size, "sha256": checksum,
        })
    return entries


def _runtime_environment(device) -> dict:
    runtime = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "device": device,
    }
    torch = sys.modules.get("torch")
    if torch is not None:
        runtime.update(
            torch_version=str(torch.__version__),
            torch_threads=torch.get_num_threads(),
            torch_cuda_build=torch.version.cuda,
        )
    return runtime


def _write_manifest(
    manifest_path: Path,
    *,
    args,
    seeds: list[int],
    solved_trace_paths: list[Path],
    dataset_path: Path,
    comparison_dataset_path,
    comparison_dataset_paths: list[Path],
    comparison_summary: dict,
    model_path: Path,
    report_paths: list[Path],
    train_summary: dict,
    summary: dict,
    model_backtrack_extension: learned_policy_eval.BacktrackExtension | None,
) -> None:
    validation_seed_file = getattr(args, "validation_seed_file", None)
    artifact_paths = {
        "supervision": [dataset_path],
        "comparison": comparison_dataset_paths,
        "value": summary["value_dataset_paths"],
        "validation_seeds": [] if validation_seed_file is None else [validation_seed_file],
        "checkpoint": [model_path],
        "reports": report_paths,
        "solver_traces": solved_trace_paths,
    }
    seed_selection = (
        {"seed_selection": {"seeds": seeds}}
        if getattr(args, "seed_start", None) is None
        else {"seed_range": {"start": args.seed_start, "count": args.seed_count, "seeds": seeds}}
    )
    manifest = {
        "version": MANIFEST_VERSION,
        "schema": MANIFEST_SCHEMA,
        "runtime": _runtime_environment(summary["device"]),
        "artifacts": {role: _artifact_records(manifest_path, paths) for role, paths in artifact_paths.items()},
        "parameters": {
            "max_nodes": args.max_nodes,
            "max_depth": args.max_depth,
            "collapse_symmetries": getattr(args, "collapse_symmetries", False),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "progress_loss_weight": args.progress_loss_weight,
            "comparison_negatives_per_sample": args.comparison_negatives_per_sample,
            "comparison_negative_strategy": args.comparison_negative_strategy,
            "extra_comparison_datasets": [str(path) for path in (args.extra_comparison_dataset or [])],
            "comparison_loss_weight": args.comparison_loss_weight,
            "value_datasets": summary["value_dataset_paths"],
            "value_loss_weight": summary["value_loss_weight"],
            "lr": args.lr,
            "device": args.device,
            "validation_split": args.validation_split,
            "report_format": args.report_format,
            "player_max_steps": args.player_max_steps,
            "model_max_steps": args.model_max_steps,
            "model_collapse_symmetries": getattr(args, "model_collapse_symmetries", False),
            "model_max_backtracks": getattr(args, "model_max_backtracks", 0),
            "training_seed": args.training_seed,
        },
        **seed_selection,
        "summary": {
            "seeds": summary["seeds"],
            "solved_traces": summary["solved_traces"],
            "samples": summary["samples"],
            "model_path": summary["model_path"],
            "report_path": summary["report_path"],
            "manifest_path": summary["manifest_path"],
            "device": summary["device"],
            "train_accuracy": summary["train_accuracy"],
            "validation_accuracy": summary["validation_accuracy"],
            "comparison_samples": summary["comparison_samples"],
            "comparison_loss": summary["comparison_loss"],
            "comparison_accuracy": summary["comparison_accuracy"],
            "value_samples": summary["value_samples"],
            "value_draws": summary["value_draws"],
            "value_unique_states_seen": summary["value_unique_states_seen"],
        },
        "paths": {
            "dataset": str(dataset_path),
            "comparison_dataset": None if comparison_dataset_path is None else str(comparison_dataset_path),
            "comparison_datasets": [str(path) for path in comparison_dataset_paths],
            "extra_comparison_datasets": [str(path) for path in (args.extra_comparison_dataset or [])],
            "value_datasets": summary["value_dataset_paths"],
            "model": str(model_path),
            "reports": [str(path) for path in report_paths],
            "traces": [str(path) for path in solved_trace_paths],
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_size": args.hidden_size,
            "progress_loss_weight": args.progress_loss_weight,
            "comparison_negatives_per_sample": args.comparison_negatives_per_sample,
            "comparison_negative_strategy": args.comparison_negative_strategy,
            "extra_comparison_datasets": [str(path) for path in (args.extra_comparison_dataset or [])],
            "comparison_loss_weight": args.comparison_loss_weight,
            "comparison_dataset": None if comparison_dataset_path is None else str(comparison_dataset_path),
            "comparison_datasets": [str(path) for path in comparison_dataset_paths],
            "comparison_samples": summary["comparison_samples"],
            "value_datasets": summary["value_dataset_paths"],
            "value_loss_weight": summary["value_loss_weight"],
            "lr": args.lr,
            "validation_split": args.validation_split,
            "device": summary["device"],
            "requested_device": args.device,
            "seed": args.training_seed,
        },
        "train_summary": train_summary,
        "comparison_summary": comparison_summary,
    }
    if model_backtrack_extension is not None:
        manifest["parameters"]["model_backtrack_extension"] = asdict(model_backtrack_extension)
    if getattr(args, "include_expanded_nodes", False):
        manifest["parameters"]["include_expanded_nodes"] = True
    if validation_seed_file is not None:
        manifest["parameters"]["validation_seed_file"] = str(validation_seed_file)
        manifest["training"]["validation_seed_file"] = str(validation_seed_file)
    write_json(manifest_path, manifest)


def _summary_report_path(paths: list[Path]) -> str:
    if len(paths) == 1:
        return str(paths[0])
    return ",".join(str(path) for path in paths)


def _comparison_dataset_arg(paths: list[Path]):
    if not paths:
        return None
    if len(paths) == 1:
        return paths[0]
    return list(paths)


def _assert_under_output(output_dir: Path, *paths: Path) -> set[Path]:
    root = output_dir.resolve()
    resolved_paths = set()
    for path in paths:
        resolved = path.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"output path escapes output directory: {path}")
        resolved_paths.add(resolved)
    return resolved_paths


def print_summary(summary) -> None:
    for key in (
        "seeds",
        "solved_traces",
        "samples",
        "model_path",
        "report_path",
        "manifest_path",
        "device",
        "train_accuracy",
        "validation_accuracy",
        "comparison_samples",
        "comparison_loss",
        "comparison_accuracy",
        "value_samples",
        "value_draws",
        "value_unique_states_seen",
    ):
        value = summary[key]
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


def main(argv=None):
    try:
        args = parse_args(argv)
        summary = run_experiment(args)
    except SystemExit:
        raise
    except (ModuleNotFoundError, OSError, ValueError, RuntimeError) as exc:
        print(f"experiment failed: {exc}", file=sys.stderr)
        return 1

    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
