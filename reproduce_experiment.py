import argparse
import json
import pickle
import sys
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import experiment
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from experiment_manifest import experiment_arguments, load_experiment_manifest, verify_manifest_files


DATA_AND_TRACE_ROLES = ("supervision", "comparison", "value", "validation_seeds", "solver_traces")


def reproduce_experiment(manifest_path, output_dir, *, match_torch_threads=False) -> dict:
    source = Path(manifest_path).resolve()
    destination = Path(output_dir).resolve()
    manifest = load_experiment_manifest(source)
    verified = verify_manifest_files(manifest, source.parent)
    if not verified["verified"]:
        return {"matched": False, "source_verification": verified}

    args = experiment.parse_args(experiment_arguments(manifest, source.parent, destination))
    original_artifacts = manifest["artifacts"]
    threads = _recorded_torch_threads(manifest) if match_torch_threads else None
    original_reports = _normalized_reports(source.parent, original_artifacts["reports"])

    with _temporary_torch_threads(threads):
        original_weights = _checkpoint_weights(source.parent, original_artifacts["checkpoint"])
        destination.mkdir(parents=True, exist_ok=False)
        summary = experiment.run_experiment(args)
    rebuilt = Path(summary["manifest_path"])
    new_manifest = load_experiment_manifest(rebuilt)
    new_verification = verify_manifest_files(new_manifest, rebuilt.parent)
    if not new_verification["verified"]:
        return {"matched": False, "source_verification": verified, "reproduction_verification": new_verification}

    rebuilt_artifacts = new_manifest["artifacts"]
    new_weights = _checkpoint_weights(rebuilt.parent, rebuilt_artifacts["checkpoint"])
    checks = {
        role: _digests(original_artifacts.get(role, [])) == _digests(rebuilt_artifacts.get(role, []))
        for role in DATA_AND_TRACE_ROLES
    }
    checks["checkpoint_weights"] = _same_weights(original_weights, new_weights)
    checks["reports"] = original_reports == _normalized_reports(rebuilt.parent, rebuilt_artifacts["reports"])
    result = {
        "matched": all(checks.values()), "checks": checks,
        "source_manifest": str(source), "reproduced_manifest": str(rebuilt),
        "source_verification": verified, "reproduction_verification": new_verification,
        "runtime": _compare_runtime(manifest.get("runtime"), new_manifest.get("runtime")),
        "runtime": _compare_runtime(manifest.get("runtime"), new_manifest.get("runtime")),
    }
    write_json(destination / "reproduction.json", result)
    return result


def _checked_bytes(directory, record):
    path = directory / record["path"]
    content = path.read_bytes()
    if len(content) != record["bytes"] or sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"artifact changed while reproducing the experiment: {path}")
    return content


def _digests(records):
    return [(item["bytes"], item["sha256"]) for item in records]


def _compare_runtime(original, reproduced):
    differences = None
    if isinstance(original, dict) and isinstance(reproduced, dict):
        differences = {
            name: {"original": original.get(name), "reproduced": reproduced.get(name)}
            for name in sorted(original.keys() | reproduced.keys())
            if original.get(name) != reproduced.get(name)
        }
    return {"original": original, "reproduced": reproduced, "differences": differences}


def _recorded_torch_threads(manifest):
    runtime = manifest.get("runtime")
    threads = runtime.get("torch_threads") if isinstance(runtime, dict) else None
    if type(threads) is not int or threads < 1:
        raise ValueError("manifest has no valid PyTorch thread count to match")
    return threads


@contextmanager
def _temporary_torch_threads(threads):
    if threads is None:
        yield
        return

    import torch

    previous = torch.get_num_threads()
    if threads == previous:
        yield
        return
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _compare_runtime(original, reproduced):
    differences = None
    if isinstance(original, dict) and isinstance(reproduced, dict):
        differences = {
            name: {"original": original.get(name), "reproduced": reproduced.get(name)}
            for name in sorted(original.keys() | reproduced.keys())
            if original.get(name) != reproduced.get(name)
        }
    return {"original": original, "reproduced": reproduced, "differences": differences}


def _checkpoint_weights(directory, records):
    import torch

    record, = records
    content = _checked_bytes(directory, record)
    return torch.load(BytesIO(content), map_location="cpu", weights_only=True)["model_state"]


def _same_weights(original, rebuilt):
    return original.keys() == rebuilt.keys() and all(
        tensor.dtype == rebuilt[name].dtype and tensor.equal(rebuilt[name])
        for name, tensor in original.items()
    )


def _normalized_reports(directory, records):
    reports = []
    for record in records:
        content = _checked_bytes(directory, record).decode("utf-8")
        suffix = Path(record["path"]).suffix
        if suffix == ".json":
            data = json.loads(content)
            data["solver"].pop("average_elapsed_seconds", None)
            data["learned_policy"].pop("model_path", None)
        else:
            data = [line for line in content.splitlines() if not line.startswith(("average_elapsed_seconds:", "model_path:"))]
        reports.append((suffix, data))
    return reports


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Reproduce a FreeCell experiment and compare its results.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory for the reproduced experiment.")
    parser.add_argument("--match-torch-threads", action="store_true", help="Use the recorded PyTorch thread count for the rerun.")
    args = parser.parse_args(argv)
    try:
        result = reproduce_experiment(args.manifest, args.output_dir, match_torch_threads=args.match_torch_threads)
    except (OSError, ValueError, RuntimeError, ModuleNotFoundError, pickle.UnpicklingError, KeyError, TypeError) as exc:
        print(f"failed to reproduce experiment: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["matched"] else 1


if __name__ == "__main__":
    sys.exit(main())
