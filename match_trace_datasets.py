import argparse
import json
import random
import sys
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import cycle, islice
from pathlib import Path

from comparison_dataset_builder import build_comparison_samples, load_samples
from dataset_builder import sample_state_key, write_jsonl
from trace_io import move_from_dict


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


def _require_new_deals(primary, alternative):
    overlap = {row["seed"] for row in primary} & {row["seed"] for row in alternative}
    if overlap:
        raise ValueError(f"matching total rows for a coverage comparison requires new deal seeds: {sorted(overlap)}")


def make_coverage_rows(primary, alternative):
    _require_new_deals(primary, alternative)
    repeated = list(primary)
    random.Random(123).shuffle(repeated)
    return primary + list(islice(cycle(repeated), len(alternative))), primary + alternative


def _progress_action_group(row):
    home_cells = row["state"]["home_cells"]
    if not isinstance(home_cells, dict) or any(not isinstance(pile, list) for pile in home_cells.values()):
        raise ValueError("matching progress requires home-cell piles in the sample state")
    action = move_from_dict(row["action"])
    if type(action.count) is not int or action.count < 1:
        raise ValueError("matching actions requires a positive move count")
    return sum(map(len, home_cells.values())), action.move_type.name, action.count


def _row_reference(row):
    return {"seed": row["seed"], "step_index": row["step_index"], "trace_id": _trace_id(row)}


def make_progress_matched_rows(primary, alternative, selection_seed):
    _require_new_deals(primary, alternative)
    pools = defaultdict(list)
    for row in primary:
        pools[_progress_action_group(row)].append(row)

    groups = [_progress_action_group(row) for row in alternative]
    rng = random.Random(selection_seed)
    matched = {
        group: deque(rng.sample(pools[group], min(len(pools[group]), count)))
        for group, count in sorted(Counter(groups).items()) if group in pools
    }
    control, candidate = list(primary), list(primary)
    pairs, excluded = [], []
    for row, group in zip(alternative, groups, strict=True):
        available = matched.get(group)
        if not available:
            excluded.append({**_row_reference(row), "group": group})
            continue
        baseline_row = available.popleft()
        pairs.append({
            "append_index": len(pairs), "group": group,
            "control": _row_reference(baseline_row), "candidate": _row_reference(row),
        })
        control.append(baseline_row)
        candidate.append(row)
    if not pairs:
        raise ValueError("no alternative rows have a control with matching progress and action")
    return control, candidate, {
        "selection_seed": selection_seed, "keys": ["home_cards", "move_type", "move_count"],
        "pairs": pairs, "excluded": excluded,
    }


def prepare(
    primary_path, alternative_path, output_dir, *, match_total_rows=False, match_progress_actions=False, selection_seed=123,
):
    primary = load_samples(primary_path)
    alternative = load_samples(alternative_path)
    if not primary or not alternative:
        raise ValueError("both input datasets must contain samples")

    if match_total_rows and match_progress_actions:
        raise ValueError("choose one coverage matching mode")
    match_details = None
    if match_progress_actions:
        baseline, combined, match_details = make_progress_matched_rows(primary, alternative, selection_seed)
        matching = "progress_actions"
    elif match_total_rows:
        baseline, combined = make_coverage_rows(primary, alternative)
        matching = "total_rows"
    else:
        baseline, combined = make_matched_rows(primary, alternative)
        matching = "per_deal"
    counts = Counter(row["seed"] for row in combined)
    baseline_counts = Counter(row["seed"] for row in baseline)
    if matching == "per_deal" and counts != baseline_counts:
        raise ValueError("the two datasets do not have the same deal-seed row counts")

    baseline_ids = {_trace_id(row) for row in baseline}
    pairs, pair_summary = build_comparison_samples(
        combined, negatives_per_sample=1, negative_strategy="heuristic_bad", seed=123,
        exclude_known_winning_actions=True,
    )
    common_pairs = [pair for pair in pairs if _trace_id(pair) in baseline_ids]
    summary = {
        "input_paths": {"primary": str(primary_path), "alternative": str(alternative_path)},
        "matching": matching,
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
    if match_details is not None:
        summary["progress_action_matches"] = match_details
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
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument(
        "--match-total-rows", action="store_true",
        help="Compare disjoint deal seeds by repeating only existing rows in the control.",
    )
    coverage.add_argument(
        "--match-progress-actions", action="store_true",
        help="Compare disjoint deal seeds with the same home-card count, action type, and move count per added row.",
    )
    parser.add_argument("--selection-seed", type=int, help="Seed for progress and action matching (default: 123).")
    args = parser.parse_args(argv)
    if args.selection_seed is not None and not args.match_progress_actions:
        parser.error("--selection-seed requires --match-progress-actions")
    try:
        summary = prepare(
            args.primary, args.alternative, args.output_dir,
            match_total_rows=args.match_total_rows, match_progress_actions=args.match_progress_actions,
            selection_seed=123 if args.selection_seed is None else args.selection_seed,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"dataset preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"rows per arm: {summary['rows']}")
    print(f"common comparison rows: {summary['common_comparison_rows']}")
    print(f"manifest: {args.output_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
