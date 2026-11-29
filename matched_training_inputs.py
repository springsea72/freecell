import argparse
import json
import re
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from dataset_jsonl import iter_jsonl


SUPERVISION_FILES = {"control": "matched_repeats.jsonl", "candidate": "combined.jsonl"}
COMPARISON_FILE = "common_comparison.jsonl"


@dataclass(frozen=True)
class MatchedTrainingInputs:
    arm: str
    manifest_path: Path
    manifest_sha256: str
    supervision_path: Path
    supervision_sha256: str
    supervision_rows: int
    comparison_path: Path
    comparison_sha256: str
    comparison_rows: int


def load_matched_training_inputs(manifest_path, arm) -> MatchedTrainingInputs:
    if arm not in SUPERVISION_FILES:
        raise ValueError(f"unknown matched training arm: {arm}")
    path = Path(manifest_path).resolve()
    payload = path.read_bytes()
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("sha256"), dict):
        raise ValueError(f"{path}: no matched training file checksums")
    supervision_rows = data.get("rows")
    comparison_rows = data.get("common_comparison_rows")
    if type(supervision_rows) is not int or supervision_rows < 1:
        raise ValueError(f"{path}: invalid supervision row count")
    if type(comparison_rows) is not int or comparison_rows < 0:
        raise ValueError(f"{path}: invalid common comparison row count")

    supervision = SUPERVISION_FILES[arm]
    return MatchedTrainingInputs(
        arm=arm,
        manifest_path=path,
        manifest_sha256=sha256(payload).hexdigest(),
        supervision_path=path.parent / supervision,
        supervision_sha256=_required_digest(data["sha256"], supervision),
        supervision_rows=supervision_rows,
        comparison_path=path.parent / COMPARISON_FILE,
        comparison_sha256=_required_digest(data["sha256"], COMPARISON_FILE),
        comparison_rows=comparison_rows,
    )


def _required_digest(checksums, name):
    value = checksums.get(name)
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"manifest has no valid SHA-256 for {name}")
    return value


def verify_matched_training_inputs(inputs: MatchedTrainingInputs) -> None:
    for path, checksum, expected_rows in (
        (inputs.supervision_path, inputs.supervision_sha256, inputs.supervision_rows),
        (inputs.comparison_path, inputs.comparison_sha256, inputs.comparison_rows),
    ):
        rows = sum(1 for _ in iter_jsonl(path, expected_sha256=checksum))
        if rows != expected_rows:
            raise ValueError(f"{path}: expected {expected_rows} rows in the manifest, got {rows}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify the supervision and shared comparison for a matched training arm.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=tuple(SUPERVISION_FILES))
    args = parser.parse_args(argv)
    try:
        inputs = load_matched_training_inputs(args.manifest, args.arm)
        verify_matched_training_inputs(inputs)
    except (OSError, ValueError) as exc:
        print(f"matched training input verification failed: {exc}", file=sys.stderr)
        return 1

    print("verified: True")
    print(f"supervision_rows: {inputs.supervision_rows}")
    print(f"comparison_rows: {inputs.comparison_rows}")
    print(f"manifest_sha256: {inputs.manifest_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
