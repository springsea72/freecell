import argparse
import json
import sys
from collections import defaultdict
from contextlib import closing

from dataset_jsonl import iter_jsonl, write_jsonl
from failure_manifest import add_failure_source_arguments, resolve_failure_source


DEGRADATION_COMPARISON_VERSION = 1
DEFAULT_MAX_PAIRS_PER_SAMPLE = 1
SOURCE = "failure_window"
REASON = "avoid_structural_degradation"
POLICY = "learned"


def load_jsonl(path) -> list[dict]:
    return list(iter_jsonl(path))


def build_degradation_comparison_samples(
    rows,
    max_pairs_per_sample=DEFAULT_MAX_PAIRS_PER_SAMPLE,
) -> tuple[list[dict], dict]:
    pairs, summary = _prepare_pairs(rows, max_pairs_per_sample)
    return list(pairs), summary


def _prepare_pairs(rows, max_pairs_per_sample):
    if max_pairs_per_sample < 1:
        raise ValueError("max_pairs_per_sample must be >= 1")

    summary = {
        "rows_read": 0,
        "candidate_rows": 0,
        "pairs_written": 0,
        "skipped_no_alternative": 0,
        "by_terminal_reason": {},
    }
    return _iter_pairs(rows, max_pairs_per_sample, summary), summary


def _iter_pairs(rows, max_pairs_per_sample, summary):
    by_terminal_reason = defaultdict(lambda: {"candidate_rows": 0, "pairs_written": 0, "skipped_no_alternative": 0})
    for row in rows:
        summary["rows_read"] += 1
        if not is_degradation_candidate(row):
            continue

        summary["candidate_rows"] += 1
        reason_counts = by_terminal_reason[row.get("terminal_reason", "unknown")]
        reason_counts["candidate_rows"] += 1

        legal_moves = row.get("legal_moves") or []
        model_scores = row.get("model_scores") or []
        rejected_index = row.get("chosen_action_index")
        preferred_indices = (
            _preferred_indices(legal_moves, model_scores, rejected_index)
            if _valid_index(rejected_index, legal_moves)
            else []
        )
        if not preferred_indices:
            summary["skipped_no_alternative"] += 1
            reason_counts["skipped_no_alternative"] += 1
            continue

        for preferred_index in preferred_indices[:max_pairs_per_sample]:
            yield pair_from_row(row, preferred_index, rejected_index)
            summary["pairs_written"] += 1
            reason_counts["pairs_written"] += 1

    summary["by_terminal_reason"] = dict(sorted(by_terminal_reason.items()))


def is_degradation_candidate(row: dict) -> bool:
    return (
        row.get("chosen_reduces_buffer") is True
        and row.get("chosen_releases_low_card") is False
        and row.get("chosen_is_home_move") is False
    )


def pair_from_row(row: dict, preferred_index: int, rejected_index: int) -> dict:
    legal_moves = row["legal_moves"]
    model_scores = row.get("model_scores") or []
    return {
        "version": DEGRADATION_COMPARISON_VERSION,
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
        "buffer_slots": row.get("buffer_slots"),
        "buried_low_cards": row.get("buried_low_cards"),
        "movable_suffix_total": row.get("movable_suffix_total"),
        "window_index": row.get("window_index"),
    }


def build_degradation_comparison_dataset(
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


def _preferred_indices(legal_moves, model_scores, rejected_index: int) -> list[int]:
    candidates = [index for index in range(len(legal_moves)) if index != rejected_index]
    return sorted(
        candidates,
        key=lambda index: (_move_priority(legal_moves[index]), -_score_at(model_scores, index), index),
    )


def _move_priority(move: dict) -> int:
    move_type = move.get("move_type")
    if move_type in ("FREE_TO_HOME", "COL_TO_HOME"):
        return 0
    if move_type == "FREE_TO_COL":
        return 1
    if move_type == "COL_TO_COL":
        return 2
    if move_type == "COL_TO_FREE":
        return 3
    return 4


def _score_at(model_scores, index: int) -> float:
    if not isinstance(index, int) or index < 0 or index >= len(model_scores):
        return float("-inf")
    return float(model_scores[index])


def _valid_index(index, items) -> bool:
    return isinstance(index, int) and 0 <= index < len(items)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build structural-degradation comparison pairs from failure windows.")
    add_failure_source_arguments(parser)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-pairs-per-sample", type=int, default=DEFAULT_MAX_PAIRS_PER_SAMPLE)
    args = parser.parse_args(argv)

    if args.max_pairs_per_sample < 1:
        parser.error("--max-pairs-per-sample must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        failure_dataset, expected_sha256 = resolve_failure_source(
            args.failure_dataset, args.failure_manifest, output_path=args.output,
        )
        if not failure_dataset.exists():
            print(f"failure dataset does not exist: {failure_dataset}", file=sys.stderr)
            return 1
        summary = build_degradation_comparison_dataset(
            failure_dataset,
            args.output,
            max_pairs_per_sample=args.max_pairs_per_sample,
            expected_sha256=expected_sha256,
        )
    except (OSError, ValueError) as exc:
        print(f"failed to build degradation comparison dataset: {exc}", file=sys.stderr)
        return 1

    for key in ("rows_read", "candidate_rows", "pairs_written", "skipped_no_alternative"):
        print(f"{key}: {summary[key]}")
    print(f"by_terminal_reason: {json.dumps(summary['by_terminal_reason'], sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
