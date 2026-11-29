import argparse
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from artifact_integrity import file_fingerprint


MANIFEST_VERSION = 1
MANIFEST_SCHEMA = "freecell_experiment_manifest"
REQUIRED_ARTIFACTS = ("supervision", "checkpoint", "reports", "solver_traces")
EXPERIMENT_VALUE_OPTIONS = (
    "max_nodes", "max_depth", "epochs", "batch_size", "hidden_size", "progress_loss_weight",
    "comparison_negatives_per_sample", "comparison_negative_strategy", "comparison_loss_weight",
    "value_loss_weight", "lr", "device", "report_format", "player_max_steps", "model_max_steps",
    "model_max_backtracks", "training_seed",
)
EXPERIMENT_SWITCHES = ("collapse_symmetries", "model_collapse_symmetries")


def verify_experiment_artifacts(manifest_path, *, reproduce_search=False, argument_output_dir=None, on_progress=None) -> dict:
    manifest_path = Path(manifest_path).resolve()
    if on_progress is not None:
        on_progress("verifying experiment artifacts")
    manifest = load_experiment_manifest(manifest_path)
    directory = manifest_path.parent
    result = verify_manifest_files(manifest, directory)
    if reproduce_search and result["verified"]:
        result["search_reproduction"] = _reproduce_searches(
            manifest["artifacts"]["solver_traces"], directory, on_progress=on_progress,
        )
    if argument_output_dir is not None and result["verified"]:
        result["experiment_arguments"] = experiment_arguments(manifest, directory, argument_output_dir)
    return result


def load_experiment_manifest(path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != MANIFEST_SCHEMA
        or manifest.get("version") != MANIFEST_VERSION
    ):
        raise ValueError("unsupported experiment manifest")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("manifest has no artifact fingerprints")
    for role in REQUIRED_ARTIFACTS:
        if not artifacts.get(role):
            raise ValueError(f"manifest has no {role} artifacts")
    return manifest


def verify_manifest_files(manifest, directory: Path) -> dict:
    file_count = 0
    issues = []
    for role, records in manifest["artifacts"].items():
        if not isinstance(records, list):
            raise ValueError(f"invalid artifact list for {role}")
        for record in records:
            file_count += 1
            name, expected_size, expected_digest = _read_artifact_record(role, record)
            path = directory / name
            issue = {"role": role, "path": name}
            try:
                size, digest = file_fingerprint(path)
            except FileNotFoundError:
                issues.append({**issue, "reason": "missing"})
                continue
            except OSError as exc:
                issues.append({**issue, "reason": "unreadable", "detail": str(exc)})
                continue
            if (size, digest) != (expected_size, expected_digest):
                issues.append({
                    **issue, "reason": "content_mismatch",
                    "expected_bytes": expected_size, "actual_bytes": size,
                    "expected_sha256": expected_digest, "actual_sha256": digest,
                })
    return {"verified": not issues, "files": file_count, "verified_files": file_count - len(issues), "issues": issues}


def _read_artifact_record(role, record):
    if not isinstance(record, dict):
        raise ValueError(f"invalid artifact record for {role}")
    name, size, digest = record.get("path"), record.get("bytes"), record.get("sha256")
    if not isinstance(name, str) or not name:
        raise ValueError(f"invalid artifact path for {role}")
    if type(size) is not int or size < 0 or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"invalid artifact fingerprint for {role}: {name}")
    return name, size, digest


def _reproduce_searches(records, directory, *, on_progress=None):
    from replay import reproduce_search
    from trace_io import moves_from_trace, verify_trace

    checks = []
    for index, record in enumerate(records, start=1):
        name, size, digest = _read_artifact_record("solver_traces", record)
        check = {"path": name, "same_path": False}
        checks.append(check)
        try:
            content = (directory / name).read_bytes()
            if len(content) != size or sha256(content).hexdigest() != digest:
                check["reason"] = "content_mismatch"
                continue
            trace = json.loads(content.decode("utf-8"))
            if not verify_trace(trace):
                check["reason"] = "invalid_trace"
                continue
            check["seed"] = trace["seed"]
            search = reproduce_search(trace)
            check["search_reason"] = search.reason
            check["same_path"] = search.solved and search.moves == moves_from_trace(trace)
            if not check["same_path"]:
                check["reason"] = "path_mismatch" if search.solved else "search_not_solved"
        except (OSError, ValueError) as exc:
            check["reason"] = "reproduction_failed"
            check["detail"] = str(exc)
        finally:
            if on_progress is not None:
                on_progress(f"solver trace {index}/{len(records)} {name}")
    return {"traces": len(checks), "matched": sum(item["same_path"] for item in checks), "results": checks}


def _seed_arguments(manifest) -> list[str]:
    if "seed_selection" in manifest:
        selection = manifest["seed_selection"]
        seeds = selection.get("seeds") if isinstance(selection, dict) else None
        if (
            "seed_range" in manifest or not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds)
        ):
            raise ValueError("manifest has an invalid explicit experiment seed selection")
        return ["--seeds", *map(str, seeds)]

    seed_range = manifest.get("seed_range")
    if not isinstance(seed_range, dict):
        raise ValueError("manifest has no experiment seed range")
    start, count, seeds = seed_range.get("start"), seed_range.get("count"), seed_range.get("seeds")
    if (type(start) is not int or type(count) is not int or count < 1 or not isinstance(seeds, list)
            or len(seeds) != count or any(type(seed) is not int or seed != start + i for i, seed in enumerate(seeds))):
        raise ValueError("manifest has an inconsistent experiment seed range")
    return ["--seed-start", str(start), "--seed-count", str(count)]


def experiment_arguments(manifest, directory: Path, output_dir) -> list[str]:
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("manifest has no experiment parameters")
    args = [*_seed_arguments(manifest), "--output-dir", str(Path(output_dir).resolve())]
    for name in EXPERIMENT_VALUE_OPTIONS:
        value = parameters.get(name)
        if type(value) not in (int, float, str):
            raise ValueError(f"manifest is missing a valid experiment parameter: {name}")
        args.extend(("--" + name.replace("_", "-"), str(value)))
    for name in EXPERIMENT_SWITCHES:
        value = parameters.get(name)
        if type(value) is not bool:
            raise ValueError(f"manifest is missing a valid experiment switch: {name}")
        if value:
            args.append("--" + name.replace("_", "-"))
    include_expanded_nodes = parameters.get("include_expanded_nodes", False)
    if type(include_expanded_nodes) is not bool:
        raise ValueError("manifest has an invalid expansion reporting switch")
    if include_expanded_nodes:
        args.append("--include-expanded-nodes")

    artifacts = manifest["artifacts"]
    comparison = artifacts.get("comparison", [])
    negatives = parameters["comparison_negatives_per_sample"]
    extra_comparison = parameters.get("extra_comparison_datasets")
    if type(negatives) is not int or negatives < 0 or not isinstance(extra_comparison, list):
        raise ValueError("manifest has invalid comparison inputs")
    generated = int(negatives > 0)
    if len(comparison) != generated + len(extra_comparison):
        raise ValueError("manifest comparison paths do not match recorded inputs")
    for record in comparison[generated:]:
        args.extend(("--extra-comparison-dataset", str((directory / record["path"]).resolve())))
    values = artifacts.get("value", [])
    value_inputs = parameters.get("value_datasets")
    if not isinstance(value_inputs, list) or len(values) != len(value_inputs):
        raise ValueError("manifest value paths do not match recorded inputs")
    for record in values:
        args.extend(("--value-dataset", str((directory / record["path"]).resolve())))

    validation = artifacts.get("validation_seeds", [])
    if len(validation) != int("validation_seed_file" in parameters):
        raise ValueError("manifest validation seed path does not match recorded input")
    if validation:
        args.extend(("--validation-seed-file", str((directory / validation[0]["path"]).resolve())))
    else:
        split = parameters.get("validation_split")
        if type(split) not in (int, float) or not 0 <= split < 1:
            raise ValueError("manifest has an invalid validation split")
        args.extend(("--validation-split", str(split)))
    extension = parameters.get("model_backtrack_extension")
    if extension is not None:
        if not isinstance(extension, dict) or not all(type(extension.get(key)) is int for key in ("max_backtracks", "min_home_cards")):
            raise ValueError("manifest has invalid model backtrack extension parameters")
        args.extend(("--model-extend-backtracks", str(extension["max_backtracks"]), str(extension["min_home_cards"])))
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify the files recorded in a FreeCell experiment manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reproduce-search", action="store_true", help="Rerun every recorded solver trace after verifying files.")
    parser.add_argument("--arguments-for", type=Path, metavar="OUTPUT_DIR", help="Print the experiment arguments for a new output directory.")
    parser.add_argument("--progress", action="store_true", help="Show artifact verification and completed trace counts on standard error.")
    args = parser.parse_args(argv)

    def announce(message):
        print(message, file=sys.stderr, flush=True)

    try:
        result = verify_experiment_artifacts(
            args.manifest, reproduce_search=args.reproduce_search, argument_output_dir=args.arguments_for,
            on_progress=announce if args.progress else None,
        )
    except (OSError, ValueError) as exc:
        print(f"experiment manifest verification failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    if not result["verified"]:
        return 1
    reproduction = result.get("search_reproduction")
    return 1 if reproduction is not None and reproduction["matched"] != reproduction["traces"] else 0


if __name__ == "__main__":
    sys.exit(main())
