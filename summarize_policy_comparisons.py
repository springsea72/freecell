import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from artifact_integrity import file_fingerprint, same_file_path
from compare_policy import ARMS, WIN_OUTCOMES
from dataset_jsonl import write_json
from verify_policy_comparison import comparison_artifact_paths, verify_comparison_data


def summarize_policy_comparisons(paths, *, verify_archives=False, output_path=None) -> dict:
    paths = [Path(path) for path in paths]
    output = Path(output_path).resolve() if output_path is not None else None
    if output is not None and any(same_file_path(output, path) for path in paths):
        raise ValueError("output must be distinct from the comparison reports")
    groups = {}
    snapshots = {}
    for path in paths:
        resolved_path = path.resolve()
        content = resolved_path.read_bytes()
        size, digest = len(content), sha256(content).hexdigest()
        snapshot = (resolved_path, size, digest)
        if snapshots.setdefault(path, snapshot) != snapshot:
            raise ValueError(f"source comparison report changed during summarizing: {path}")
        report = json.loads(content.decode("utf-8"))
        settings, checkpoints = _report_identity(report, path)
        if output is not None and any(
            same_file_path(output, artifact) for artifact in comparison_artifact_paths(report, resolved_path.parent)
        ):
            raise ValueError(f"output must be distinct from the checkpoints and winning traces referenced by {path}")
        source = {
            "path": str(path), "report_size_bytes": size, "report_sha256": digest,
            "checkpoint_sha256": dict(zip(ARMS, checkpoints, strict=True)),
        }
        if verify_archives:
            try:
                verified = verify_comparison_data(report, resolved_path.parent)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            if not verified["verified"]:
                first = verified["issues"][0]
                raise ValueError(f"{path}: archive verification failed for {first['path']}: {first['reason']}")
            source["archive_verification"] = verified
        identity = json.dumps(settings, sort_keys=True)
        group = groups.setdefault(identity, {
            "settings": settings, "sources": [], "deals": defaultdict(dict), "checkpoint_pairs": set(),
        })
        if checkpoints[0] != checkpoints[1] and checkpoints[::-1] in group["checkpoint_pairs"]:
            raise ValueError(f"{path}: control and candidate are reversed for an existing checkpoint pair")
        group["sources"].append(source)
        group["checkpoint_pairs"].add(checkpoints)
        for seed, outcome in _report_outcomes(report, path):
            observations = group["deals"][seed]
            if checkpoints in observations:
                raise ValueError(f"{path}: checkpoint pair already counted for deal seed {seed} and these settings")
            observations[checkpoints] = outcome
    if not groups:
        raise ValueError("at least one comparison report is required")
    result = {"version": 1, "groups": [_summarize_group(group) for group in groups.values()]}
    for path, (resolved_path, size, digest) in snapshots.items():
        if path.resolve() != resolved_path or file_fingerprint(resolved_path) != (size, digest):
            raise ValueError(f"source comparison report changed during summarizing: {path}")
    return result


def _report_identity(report, path):
    if not isinstance(report, dict) or report.get("version") != 1:
        raise ValueError(f"{path}: unsupported comparison report version")
    settings = report.get("settings")
    checkpoints = report.get("checkpoints")
    if not isinstance(settings, dict) or not settings or not isinstance(checkpoints, dict):
        raise ValueError(f"{path}: missing comparison settings or checkpoints")
    digests = []
    for arm in ARMS:
        record = checkpoints.get(arm)
        digest = record.get("sha256") if isinstance(record, dict) else None
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"{path}: invalid {arm} checkpoint SHA-256")
        digests.append(digest)
    return settings, tuple(digests)


def _report_outcomes(report, path):
    seeds, rows = report.get("deals"), report.get("rows")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError(f"{path}: invalid deal seeds")
    if len(set(seeds)) != len(seeds) or not isinstance(rows, list) or len(rows) != len(seeds):
        raise ValueError(f"{path}: expected exactly one row for each distinct deal seed")
    for seed, row in zip(seeds, rows, strict=True):
        if not isinstance(row, dict) or row.get("deal_seed") != seed:
            raise ValueError(f"{path}: row does not match deal seed {seed}")
        wins = []
        for arm in ARMS:
            result = row.get(arm)
            won = result.get("won") if isinstance(result, dict) else None
            if type(won) is not bool:
                raise ValueError(f"{path}: missing {arm} win result for deal seed {seed}")
            wins.append(won)
        yield seed, WIN_OUTCOMES[tuple(wins)]


def _summarize_group(group):
    deals = []
    outcomes = Counter()
    for seed, observations in sorted(group["deals"].items()):
        wins = Counter(observations.values())
        outcomes.update(wins)
        counts = {outcome: wins[outcome] for outcome in WIN_OUTCOMES.values()}
        difference = counts["candidate_only"] - counts["control_only"]
        deals.append({
            "deal_seed": seed,
            "checkpoint_pairs": len(observations),
            "paired_wins": counts,
            "candidate_minus_control_wins": difference,
            "candidate_minus_control_win_rate": difference / len(observations),
        })
    paired_observations = sum(outcomes.values())
    both_won = outcomes[WIN_OUTCOMES[True, True]]
    control_wins = outcomes[WIN_OUTCOMES[True, False]] + both_won
    candidate_wins = outcomes[WIN_OUTCOMES[False, True]] + both_won
    return {
        "settings": group["settings"],
        "sources": group["sources"],
        "summary": {
            "distinct_deals": len(deals),
            "distinct_checkpoint_pairs": len(group["checkpoint_pairs"]),
            "paired_observations": paired_observations,
            "control_wins": control_wins,
            "candidate_wins": candidate_wins,
            "control_win_rate": control_wins / paired_observations,
            "candidate_win_rate": candidate_wins / paired_observations,
            "deals_with_more_candidate_wins": sum(deal["candidate_minus_control_wins"] > 0 for deal in deals),
            "deals_with_more_control_wins": sum(deal["candidate_minus_control_wins"] < 0 for deal in deals),
            "deals_with_equal_wins": sum(deal["candidate_minus_control_wins"] == 0 for deal in deals),
            "deals_with_both_exclusive_win_directions": sum(
                bool(deal["paired_wins"]["candidate_only"] and deal["paired_wins"]["control_only"]) for deal in deals
            ),
            "mean_deal_win_rate_difference": mean(deal["candidate_minus_control_win_rate"] for deal in deals),
        },
        "deals": deals,
    }


def verify_policy_summary(summary_path, *, source_root=None, verify_archives=False):
    summary = json.loads(Path(summary_path).read_bytes().decode("utf-8"))
    if not isinstance(summary, dict) or type(summary.get("version")) is not int or summary["version"] != 1:
        raise ValueError("unsupported policy summary version")
    groups = summary.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("policy summary has no groups")
    root = Path.cwd() if source_root is None else Path(source_root).resolve()
    paths = []
    issues = []
    for group in groups:
        sources = group.get("sources") if isinstance(group, dict) else None
        if not isinstance(sources, list) or not sources:
            raise ValueError("policy summary group has no sources")
        for source in sources:
            reference = source.get("path") if isinstance(source, dict) else None
            if not isinstance(reference, str) or not reference or "\0" in reference:
                raise ValueError("policy summary source has an invalid path")
            path = root / reference
            paths.append(path)
            size, digest = source.get("report_size_bytes"), source.get("report_sha256")
            if type(size) is not int or size < 0 or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                issues.append({"path": reference, "reason": "missing_or_invalid_report_fingerprint"})
                continue
            try:
                actual = file_fingerprint(path)
            except OSError as exc:
                issues.append({"path": reference, "reason": "source_unreadable", "detail": str(exc)})
            else:
                if actual != (size, digest):
                    issues.append({"path": reference, "reason": "source_fingerprint_mismatch"})

    if not issues:
        rebuilt = summarize_policy_comparisons(paths, verify_archives=verify_archives)["groups"]
        if len(groups) != len(rebuilt):
            issues.append({"reason": "group_count_mismatch", "expected": len(groups), "actual": len(rebuilt)})
        else:
            for index, (expected, actual) in enumerate(zip(groups, rebuilt, strict=True), start=1):
                for field in ("settings", "summary", "deals"):
                    if json.dumps(expected.get(field), sort_keys=True) != json.dumps(actual[field], sort_keys=True):
                        issues.append({"group": index, "reason": f"{field}_mismatch"})
                source_fields = ("report_size_bytes", "report_sha256", "checkpoint_sha256")
                expected_sources = [{field: source.get(field) for field in source_fields} for source in expected["sources"]]
                actual_sources = [{field: source[field] for field in source_fields} for source in actual["sources"]]
                if expected_sources != actual_sources:
                    issues.append({"group": index, "reason": "sources_mismatch"})

    return {"verified": not issues, "groups": len(groups), "sources": len(paths), "issues": issues}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize repeated policy comparisons by their distinct deals.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--comparison", type=Path, action="append")
    mode.add_argument("--verify-summary", type=Path, help="Check a saved summary against its recorded source reports.")
    parser.add_argument("--verify-archives", action="store_true", help="Verify the source checkpoints and winning traces.")
    parser.add_argument("--source-root", type=Path, help="Base for relative sources during --verify-summary, default current directory.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.verify_summary is None and args.output is None:
        parser.error("--comparison requires --output")
    if args.verify_summary is None and args.source_root is not None:
        parser.error("--source-root requires --verify-summary")
    if args.verify_summary is not None and args.output is not None:
        parser.error("--verify-summary writes its result to standard output")
    try:
        if args.verify_summary is not None:
            result = verify_policy_summary(args.verify_summary, source_root=args.source_root, verify_archives=args.verify_archives)
            print(json.dumps(result, indent=2))
            return 0 if result["verified"] else 1
        output = args.output.resolve()
        result = summarize_policy_comparisons(args.comparison, verify_archives=args.verify_archives, output_path=output)
        write_json(output, result)
    except (OSError, ValueError) as exc:
        print(f"failed to summarize policy comparisons: {exc}", file=sys.stderr)
        return 1
    print(f"settings_groups: {len(result['groups'])}")
    print(f"output: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
