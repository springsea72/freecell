import json
import re
from pathlib import Path


FAILURE_DATASET_VERSION = 1
FAILURE_MANIFEST_VERSION = 1


def add_failure_source_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--failure-dataset", type=Path)
    source.add_argument("--failure-manifest", type=Path, help="Verify the failure JSONL recorded in a run manifest.")


def resolve_failure_source(dataset_path, manifest_path, *, output_path=None) -> tuple[Path, str | None]:
    if manifest_path is None:
        return Path(dataset_path), None

    manifest_path = Path(manifest_path).resolve()
    manifest = load_failure_manifest(manifest_path)
    dataset = manifest["dataset"]
    dataset_path = (manifest_path.parent / dataset["path"]).resolve()
    if output_path is not None:
        checkpoint_path = (manifest_path.parent / manifest["checkpoint"]["path"]).resolve()
        if Path(output_path).resolve() in (manifest_path, dataset_path, checkpoint_path):
            raise ValueError("output must be distinct from the manifest, failure dataset, and checkpoint")
    return dataset_path, dataset["sha256"]


def load_failure_manifest(path: Path) -> dict:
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
