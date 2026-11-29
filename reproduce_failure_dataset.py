import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from failure_dataset_builder import build_failure_dataset
from failure_manifest import load_failure_manifest


def reproduce_failure_dataset(manifest_path, output_path, *, model_path=None, device=None) -> dict:
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    manifest = load_failure_manifest(manifest_path)
    checkpoint, dataset, config = manifest["checkpoint"], manifest["dataset"], manifest["config"]
    recorded_model = (manifest_path.parent / checkpoint["path"]).resolve()
    model_path = recorded_model if model_path is None else Path(model_path).resolve()
    if output_path in (model_path, recorded_model, manifest_path):
        raise ValueError("output must be distinct from the checkpoint and manifest")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".failure-reproduction-", dir=output_path.parent) as directory:
        staged_dataset = Path(directory) / "windows.jsonl"
        staged_manifest = Path(directory) / "manifest.json"
        summary = build_failure_dataset(
            model_path,
            config["seeds"],
            staged_dataset,
            max_steps=config["max_steps"],
            window_size=config["window_size"],
            device=config["device_resolved"] if device is None else device,
            manifest_path=staged_manifest,
            expected_checkpoint_sha256=checkpoint["sha256"],
        )
        actual = load_failure_manifest(staged_manifest)
        digest = actual["dataset"]["sha256"]
        if digest != dataset["sha256"]:
            raise ValueError(f"dataset SHA-256 mismatch: expected {dataset['sha256']}, got {digest}")
        if summary != manifest["summary"]:
            raise ValueError("reproduced summary does not match the manifest")
        staged_dataset.replace(output_path)
    return {"dataset_sha256": digest, "summary": summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild and verify FreeCell failure windows from a run manifest.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Override the checkpoint path recorded in the manifest.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override the recorded device.")
    args = parser.parse_args(argv)
    try:
        result = reproduce_failure_dataset(args.manifest, args.output, model_path=args.model, device=args.device)
    except (OSError, ValueError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"failed to reproduce failure dataset: {exc}", file=sys.stderr)
        return 1

    print("verified: True")
    print(f"dataset_sha256: {result['dataset_sha256']}")
    print(f"samples_written: {result['summary']['samples_written']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
