"""Reproduce the paths and search counts of committed FreeCell search traces."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from artifact_integrity import manifest_file_reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from trace_io import has_trace_fields


ROOT = Path(__file__).resolve().parents[1]


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _looks_like_trace(data):
    return has_trace_fields(data) or (
        isinstance(data, dict) and {"version", "seed"} <= data.keys() and ("moves" in data or "solved" in data)
    )


def _match(lines, field):
    if f"{field}: True" in lines:
        return True
    if f"{field}: False" in lines:
        return False
    return None


def _audit_trace(path, archived, checkout_autocrlf_off, trace, target):
    ref = {"path": manifest_file_reference(path, target), "size_bytes": len(archived),
           "sha256": sha256(archived).hexdigest()}
    result = {"trace": ref, "repository_path": path.relative_to(ROOT).as_posix(),
              "seed": trace.get("seed"), "max_nodes": trace.get("max_nodes"), "max_depth": trace.get("max_depth"),
              "search_priority": trace.get("search_priority", "default"),
              "search_start_step": trace.get("search_start_step"),
              "checkout_modes_match": archived == checkout_autocrlf_off}
    if not result["checkout_modes_match"] or not path.is_file() or path.read_bytes() != archived:
        return {**result, "status": "archive_bytes_differ"}

    process = subprocess.run(
        [sys.executable, "-B", "-S", "replay.py", str(path), "--reproduce-search", "--check-search-counts"],
        cwd=ROOT, capture_output=True, encoding="utf-8",
    )
    lines = process.stdout.splitlines()
    same_path = _match(lines, "same_path")
    same_counts = _match(lines, "same_search_counts")
    intact = path.is_file() and path.read_bytes() == archived
    if not intact:
        status = "archive_bytes_differ"
    elif process.returncode == 0 and same_path is True and same_counts is True:
        status = "matched"
    elif same_path is False and same_counts is False:
        status = "path_and_counts_differ"
    elif same_path is False:
        status = "path_differs"
    elif same_counts is False:
        status = "counts_differ"
    else:
        status = "verification_failed"
    return {**result, "status": status, "exit_code": process.returncode, "same_path": same_path,
            "same_search_counts": same_counts, "bytes_unchanged_after_replay": intact,
            "stdout": lines, "stderr": process.stderr.splitlines()}


def run(revision, target):
    commit = _git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    paths = [name.decode("utf-8") for name in _git("ls-tree", "-r", "--name-only", "-z", commit).split(b"\0")
             if name.endswith(b".json")]
    cases, unreadable = [], []
    policy_count = 0
    for name in paths:
        spec = f"{commit}:{name}"
        archived = _git("-c", "core.autocrlf=true", "cat-file", "--filters", spec)
        try:
            trace = json.loads(archived)
        except ValueError as exc:
            unreadable.append({"repository_path": name, "error": str(exc)})
            continue
        if not _looks_like_trace(trace):
            continue
        if "policy_play" in trace:
            policy_count += 1
            continue
        checkout_autocrlf_off = _git("-c", "core.autocrlf=false", "cat-file", "--filters", spec)
        cases.append(_audit_trace(ROOT / name, archived, checkout_autocrlf_off, trace, target))
        if len(cases) % 25 == 0:
            print(f"checked {len(cases)} search traces", file=sys.stderr, flush=True)

    summary = {"statuses": dict(Counter(row["status"] for row in cases)),
               "priorities": dict(Counter(str(row["search_priority"]) for row in cases)),
               "max_nodes": dict(Counter(str(row["max_nodes"]) for row in cases)),
               "positive_search_start_steps": sum(type(row["search_start_step"]) is int and row["search_start_step"] > 0
                                                  for row in cases)}
    return {"source_commit": commit, "tracked_json_count": len(paths), "search_trace_count": len(cases),
            "policy_trace_count": policy_count, "unreadable_json": unreadable,
            "summary": summary, "cases": cases}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD", help="Git commit that defines the archive inventory.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists")
        report = run(args.revision, args.output)
        write_json(args.output, report)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"tracked search trace verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    matched = report["summary"]["statuses"].get("matched", 0)
    return 0 if matched and matched == report["search_trace_count"] and not report["unreadable_json"] else 1


if __name__ == "__main__":
    sys.exit(main())
