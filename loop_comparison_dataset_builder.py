import argparse
import sys
from contextlib import closing
from pathlib import Path

from dataset_jsonl import iter_jsonl, write_jsonl
from failure_manifest import load_failure_manifest


LOOP_COMPARISON_VERSION = 1
DEFAULT_MAX_PAIRS_PER_SAMPLE = 1
SOURCE = "failure_window"
REASON = "avoid_loop_action"
POLICY = "learned"


def load_jsonl(path) -> list[dict]:
    return list(iter_jsonl(path))


def build_loop_comparison_samples(rows, max_pairs_per_sample=DEFAULT_MAX_PAIRS_PER_SAMPLE) -> tuple[list[dict], dict]:
    pairs, summary = _prepare_pairs(rows, max_pairs_per_sample)
    return list(pairs), summary


def _prepare_pairs(rows, max_pairs_per_sample):
    if max_pairs_per_sample < 1:
        raise ValueError("max_pairs_per_sample must be >= 1")

    summary = {
        "rows_read": 0,
        "loop_rows": 0,
        "pairs_written": 0,
        "skipped_no_alternative": 0,
        "rows_without_evidence": 0,
        "skipped_invalid_evidence": 0,
    }
    return _iter_pairs(rows, max_pairs_per_sample, summary), summary


def _iter_pairs(rows, max_pairs_per_sample, summary):
    for row in rows:
        summary["rows_read"] += 1
        if "loop_rejected_action_indices" not in row:
            summary["rows_without_evidence"] += 1
        if row.get("would_loop"):
            summary["loop_rows"] += 1
            summary["skipped_no_alternative"] += 1
            continue

        rejected_indices = row.get("loop_rejected_action_indices", [])
        if not isinstance(rejected_indices, list):
            summary["skipped_invalid_evidence"] += 1
            continue
        if not rejected_indices:
            continue

        summary["loop_rows"] += 1
        legal_moves = row.get("legal_moves") or []
        preferred_index = row.get("chosen_action_index")
        if (
            not _valid_index(preferred_index, legal_moves)
            or row.get("chosen_action") != legal_moves[preferred_index]
            or any(not _valid_index(index, legal_moves) or index == preferred_index for index in rejected_indices)
            or len(set(rejected_indices)) != len(rejected_indices)
        ):
            summary["skipped_invalid_evidence"] += 1
            continue

        for rejected_index in rejected_indices[:max_pairs_per_sample]:
            yield pair_from_row(row, preferred_index, rejected_index)
            summary["pairs_written"] += 1


def pair_from_row(row: dict, preferred_index: int, rejected_index: int) -> dict:
    legal_moves = row["legal_moves"]
    model_scores = row.get("model_scores") or []
    return {
        "version": LOOP_COMPARISON_VERSION,
        "source": SOURCE,
        "seed": row.get("seed"),
        "step_index": row.get("step_index"),
        "terminal_reason": row.get("terminal_reason"),
        "terminal_step": row.get("terminal_step"),
        "state": row.get("state"),
        "preferred_action": legal_moves[preferred_index],
        "rejected_action": legal_moves[rejected_index],
        "preferred_action_index": preferred_index,
        "rejected_action_index": rejected_index,
        "preferred_model_score": _score_at(model_scores, preferred_index),
        "rejected_model_score": _score_at(model_scores, rejected_index),
        "reason": REASON,
        "policy": POLICY,
        "home_cards": row.get("home_cards"),
        "window_index": row.get("window_index"),
    }


def build_loop_comparison_dataset(
    failure_dataset_path,
    output_path,
    max_pairs_per_sample=DEFAULT_MAX_PAIRS_PER_SAMPLE,
    *,
    expected_sha256=None,
) -> dict:
    with closing(iter_jsonl(failure_dataset_path, expected_sha256=expected_sha256)) as rows:
        pairs, summary = _prepare_pairs(rows, max_pairs_per_sample)
        write_jsonl(output_path, pairs)
    return summary


def _score_at(model_scores, index: int) -> float:
    if not isinstance(index, int) or index < 0 or index >= len(model_scores):
        return float("-inf")
    return float(model_scores[index])


def _valid_index(index, items) -> bool:
    return type(index) is int and 0 <= index < len(items)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build loop-avoidance comparison pairs from failure-window JSONL.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--failure-dataset", type=Path)
    source.add_argument("--failure-manifest", type=Path, help="Verify the failure JSONL recorded in a run manifest.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-pairs-per-sample", type=int, default=DEFAULT_MAX_PAIRS_PER_SAMPLE)
    args = parser.parse_args(argv)

    if args.max_pairs_per_sample < 1:
        parser.error("--max-pairs-per-sample must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        failure_dataset = args.failure_dataset
        expected_sha256 = None
        if args.failure_manifest is not None:
            manifest_path = args.failure_manifest.resolve()
            manifest = load_failure_manifest(manifest_path)
            failure_dataset = (manifest_path.parent / manifest["dataset"]["path"]).resolve()
            checkpoint = (manifest_path.parent / manifest["checkpoint"]["path"]).resolve()
            if Path(args.output).resolve() in (manifest_path, failure_dataset, checkpoint):
                raise ValueError("output must be distinct from the manifest, failure dataset, and checkpoint")
            expected_sha256 = manifest["dataset"]["sha256"]

        if not failure_dataset.exists():
            print(f"failure dataset does not exist: {failure_dataset}", file=sys.stderr)
            return 1
        summary = build_loop_comparison_dataset(
            failure_dataset,
            args.output,
            max_pairs_per_sample=args.max_pairs_per_sample,
            expected_sha256=expected_sha256,
        )
    except (OSError, ValueError) as exc:
        print(f"failed to build loop comparison dataset: {exc}", file=sys.stderr)
        return 1

    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
