import argparse
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

from artifact_integrity import file_fingerprint
from compare_policy import ARMS
from trace_io import verify_trace


def verify_comparison(report_path) -> dict:
    report_path = Path(report_path).resolve()
    directory = report_path.parent
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or type(report.get("version")) is not int or report["version"] != 1:
        raise ValueError("unsupported policy comparison report")
    settings, checkpoints, deals, rows = (report.get(name) for name in ("settings", "checkpoints", "deals", "rows"))
    if not isinstance(settings, dict) or not isinstance(checkpoints, dict):
        raise ValueError("comparison report is missing settings or checkpoints")
    if (not isinstance(deals, list) or not deals or any(type(seed) is not int for seed in deals)
            or len(set(deals)) != len(deals) or not isinstance(rows, list) or len(rows) != len(deals)):
        raise ValueError("comparison report must have one row per distinct integer deal seed")

    issues = []
    for arm in ARMS:
        checkpoint = checkpoints.get(arm)
        reference = checkpoint.get("reference") if isinstance(checkpoint, dict) else None
        if not isinstance(reference, str) or not reference:
            raise ValueError(f"missing portable checkpoint reference for {arm}")
        checksum = _read_digest(checkpoint)
        issue = {"role": "checkpoint", "arm": arm, "path": reference}
        try:
            _, actual = file_fingerprint(directory / reference)
        except FileNotFoundError:
            issues.append({**issue, "reason": "missing"})
        except OSError:
            issues.append({**issue, "reason": "unreadable"})
        else:
            if checksum != actual:
                issues.append({**issue, "reason": "content_mismatch"})

    traces = 0
    for seed, row in zip(deals, rows, strict=True):
        if not isinstance(row, dict) or type(row.get("deal_seed")) is not int or row["deal_seed"] != seed:
            raise ValueError(f"comparison row does not match deal seed {seed}")
        for arm in ARMS:
            result = row.get(arm)
            if not isinstance(result, dict) or type(result.get("won")) is not bool:
                raise ValueError(f"missing {arm} result for deal seed {seed}")
            if not result["won"]:
                if result.get("won_trace") is not None:
                    raise ValueError(f"non-winning {arm} result has a trace for deal seed {seed}")
                continue
            traces += 1
            reference = result.get("won_trace")
            if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
                raise ValueError(f"missing relative trace reference for {arm}, deal seed {seed}")
            path = (directory / reference).resolve()
            if directory not in path.parents:
                raise ValueError(f"trace reference escapes comparison directory: {reference}")
            reason = _inspect_trace(path, seed, result, checkpoints[arm]["sha256"], settings)
            if reason is not None:
                issues.append({"role": "trace", "arm": arm, "deal_seed": seed, "path": reference, "reason": reason})

    files = len(ARMS) + traces
    return {"verified": not issues, "files": files, "win_traces": traces, "verified_files": files - len(issues), "issues": issues}


def _read_digest(record):
    digest = record.get("sha256") if isinstance(record, dict) else None
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("comparison report has a missing or invalid SHA-256 fingerprint")
    return digest


def _inspect_trace(path, seed, result, model_digest, settings):
    fingerprint = result.get("won_trace_fingerprint")
    digest = _read_digest(fingerprint)
    size = fingerprint.get("bytes")
    if type(size) is not int or size < 0:
        raise ValueError(f"invalid byte count for trace: {path}")
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"
    if len(data) != size or sha256(data).hexdigest() != digest:
        return "content_mismatch"

    try:
        trace = json.loads(data.decode("utf-8"))
    except ValueError:
        return "invalid_trace"
    if not verify_trace(trace):
        return "invalid_trace"
    policy = trace.get("policy_play")
    expected = {
        "checkpoint_sha256": model_digest, "played_steps": result.get("steps"), "backtracks": result.get("backtracks"),
        **{name: settings.get(name) for name in ("max_steps", "max_backtracks", "visited_identity", "backtrack_extension")},
    }
    if (trace["seed"] != seed or not isinstance(policy, dict)
            or any(policy.get(name) != value for name, value in expected.items())
            or policy.get("scoring", "combined") != settings.get("scoring")):
        return "trace_metadata_mismatch"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify a FreeCell policy comparison and its winning traces.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = verify_comparison(args.report)
    except (OSError, ValueError) as exc:
        print(f"failed to verify policy comparison: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
