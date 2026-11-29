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


def verify_experiment_artifacts(manifest_path, *, reproduce_search=False) -> dict:
    manifest_path = Path(manifest_path).resolve()
    with manifest_path.open(encoding="utf-8") as handle:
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

    file_count = 0
    issues = []
    for role, records in artifacts.items():
        if not isinstance(records, list):
            raise ValueError(f"invalid artifact list for {role}")
        for record in records:
            file_count += 1
            name, expected_size, expected_digest = _read_artifact_record(role, record)
            path = manifest_path.parent / name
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
    result = {"verified": not issues, "files": file_count, "verified_files": file_count - len(issues), "issues": issues}
    if reproduce_search and not issues:
        result["search_reproduction"] = _reproduce_searches(artifacts["solver_traces"], manifest_path.parent)
    return result


def _read_artifact_record(role, record):
    if not isinstance(record, dict):
        raise ValueError(f"invalid artifact record for {role}")
    name, size, digest = record.get("path"), record.get("bytes"), record.get("sha256")
    if not isinstance(name, str) or not name:
        raise ValueError(f"invalid artifact path for {role}")
    if type(size) is not int or size < 0 or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"invalid artifact fingerprint for {role}: {name}")
    return name, size, digest


def _reproduce_searches(records, directory):
    from replay import reproduce_search
    from trace_io import moves_from_trace, verify_trace

    checks = []
    for record in records:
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
            if not check["same_path"]:
                check["reason"] = "path_mismatch" if search.solved else "search_not_solved"
        except (OSError, ValueError) as exc:
            check["reason"] = "reproduction_failed"
            check["detail"] = str(exc)
    return {"traces": len(checks), "matched": sum(item["same_path"] for item in checks), "results": checks}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify the files recorded in a FreeCell experiment manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reproduce-search", action="store_true", help="Rerun every recorded solver trace after verifying files.")
    args = parser.parse_args(argv)
    try:
        result = verify_experiment_artifacts(args.manifest, reproduce_search=args.reproduce_search)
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
