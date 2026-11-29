import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from failure_dataset_builder import FAILURE_DATASET_VERSION, FAILURE_MANIFEST_VERSION, build_failure_dataset


def reproduce_failure_dataset(manifest_path, output_path, *, model_path=None, device=None) -> dict:
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    manifest = _load_manifest(manifest_path)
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
        actual = _load_manifest(staged_manifest)
        digest = actual["dataset"]["sha256"]
        if digest != dataset["sha256"]:
            raise ValueError(f"dataset SHA-256 mismatch: expected {dataset['sha256']}, got {digest}")
        if summary != manifest["summary"]:
            raise ValueError("reproduced summary does not match the manifest")
        staged_dataset.replace(output_path)
    return {"dataset_sha256": digest, "summary": summary}


def _load_manifest(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("version") != FAILURE_MANIFEST_VERSION:
        raise ValueError("unsupported failure manifest version")
    if manifest.get("dataset_version") != FAILURE_DATASET_VERSION:
        raise ValueError("unsupported failure dataset version")
    for field in ("checkpoint", "dataset"):
        record = manifest.get(field)
        if not isinstance(record, dict) or not isinstance(record.get("path"), str) or not record["path"]:
            raise ValueError(f"manifest has no {field} path")
        digest = record.get("sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"manifest has no valid {field} SHA-256")

    config = manifest.get("config")
    if not isinstance(config, dict) or config.get("scoring") != "combined" or config.get("visit_key") != "exact":
        raise ValueError("manifest does not record supported play settings")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or any(type(seed) is not int for seed in seeds):
        raise ValueError("manifest has no valid seed list")
    max_steps, window_size = config.get("max_steps"), config.get("window_size")
    if type(max_steps) is not int or max_steps < 0 or type(window_size) is not int or window_size < 1:
        raise ValueError("manifest has no valid step limit or window size")
    if config.get("device_resolved") not in ("cpu", "cuda"):
        raise ValueError("manifest has no supported resolved device")
    if not isinstance(manifest.get("summary"), dict):
        raise ValueError("manifest has no valid summary")
    return manifest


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
