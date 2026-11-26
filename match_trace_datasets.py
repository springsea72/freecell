import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import cycle, islice
from pathlib import Path

from comparison_dataset_builder import build_comparison_samples, load_samples
from dataset_builder import sample_state_key, write_jsonl


def _trace_id(row):
    return row["trace_provenance"]["id"]


def make_matched_rows(primary, alternative):
    primary_by_seed = defaultdict(list)
    for row in primary:
        primary_by_seed[row["seed"]].append(row)

    repeats_by_seed = {}
    for seed, rows in primary_by_seed.items():
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        repeats_by_seed[seed] = cycle(shuffled)

    baseline = list(primary)
    for row in alternative:
        repeats = repeats_by_seed.get(row["seed"])
        baseline.append(next(repeats) if repeats is not None else row)
    return baseline, primary + alternative


def make_coverage_rows(primary, alternative):
    overlap = {row["seed"] for row in primary} & {row["seed"] for row in alternative}
    if overlap:
        raise ValueError(f"matching total rows for a coverage comparison requires new deal seeds: {sorted(overlap)}")
    repeated = list(primary)
    random.Random(123).shuffle(repeated)
    return primary + list(islice(cycle(repeated), len(alternative))), primary + alternative


def prepare(primary_path, alternative_path, output_dir, *, match_total_rows=False):
    primary = load_samples(primary_path)
    alternative = load_samples(alternative_path)
    if not primary or not alternative:
        raise ValueError("both input datasets must contain samples")

    match_rows = make_coverage_rows if match_total_rows else make_matched_rows
    baseline, combined = match_rows(primary, alternative)
    counts = Counter(row["seed"] for row in combined)
    baseline_counts = Counter(row["seed"] for row in baseline)
    if not match_total_rows and counts != baseline_counts:
        raise ValueError("the two datasets do not have the same deal-seed row counts")

    baseline_ids = {_trace_id(row) for row in baseline}
    pairs, pair_summary = build_comparison_samples(
        combined, negatives_per_sample=1, negative_strategy="heuristic_bad", seed=123,
        exclude_known_winning_actions=True,
    )
    common_pairs = [pair for pair in pairs if _trace_id(pair) in baseline_ids]
    summary = {
        "input_paths": {"primary": str(primary_path), "alternative": str(alternative_path)},
        "matching": "total_rows" if match_total_rows else "per_deal",
        "rows": len(combined),
        "rows_by_seed": dict(sorted(counts.items())),
        "matched_repeats_rows_by_seed": dict(sorted(baseline_counts.items())),
        "states": {
            "matched_repeats": len({sample_state_key(row) for row in baseline}),
            "combined": len({sample_state_key(row) for row in combined}),
        },
        "comparison_generation": pair_summary,
        "common_comparison_rows": len(common_pairs),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "matched_repeats.jsonl": baseline,
        "combined.jsonl": combined,
        "common_comparison.jsonl": common_pairs,
    }
    hashes = {}
    for name, rows in outputs.items():
        path = output_dir / name
        write_jsonl(path, rows)
        hashes[name] = sha256(path.read_bytes()).hexdigest()
    summary["sha256"] = hashes
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare a per-deal matched control for FreeCell trajectory training.")
    parser.add_argument("--primary", required=True)
    parser.add_argument("--alternative", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--match-total-rows", action="store_true",
        help="Compare disjoint deal seeds by repeating only existing rows in the control.",
    )
    args = parser.parse_args(argv)
    try:
        summary = prepare(args.primary, args.alternative, args.output_dir, match_total_rows=args.match_total_rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"dataset preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"rows per arm: {summary['rows']}")
    print(f"common comparison rows: {summary['common_comparison_rows']}")
    print(f"manifest: {args.output_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
