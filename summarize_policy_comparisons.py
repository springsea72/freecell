import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from artifact_integrity import file_fingerprint
from compare_policy import ARMS, WIN_OUTCOMES
from dataset_jsonl import write_json
from verify_policy_comparison import comparison_artifact_paths, verify_comparison_data


def summarize_policy_comparisons(paths, *, verify_archives=False, output_path=None) -> dict:
    paths = [Path(path) for path in paths]
    output = Path(output_path).resolve() if output_path is not None else None
    if output is not None and output in {path.resolve() for path in paths}:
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
        if output is not None and output in comparison_artifact_paths(report, resolved_path.parent):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize repeated policy comparisons by their distinct deals.")
    parser.add_argument("--comparison", type=Path, action="append", required=True)
    parser.add_argument("--verify-archives", action="store_true", help="Verify checkpoints and winning traces before including a report.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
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
