import argparse
import json
import sys
from pathlib import Path


LOOP_COMPARISON_VERSION = 1
DEFAULT_MAX_PAIRS_PER_SAMPLE = 1
SOURCE = "failure_window"
REASON = "avoid_loop_action"
POLICY = "learned"


def load_jsonl(path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_number}: {exc}") from exc
    return rows


def build_loop_comparison_samples(rows, max_pairs_per_sample=DEFAULT_MAX_PAIRS_PER_SAMPLE) -> tuple[list[dict], dict]:
    if max_pairs_per_sample < 1:
        raise ValueError("max_pairs_per_sample must be >= 1")

    pairs = []
    loop_rows = 0
    skipped_no_alternative = 0
    rows_without_evidence = 0
    skipped_invalid_evidence = 0

    for row in rows:
        if "loop_rejected_action_indices" not in row:
            rows_without_evidence += 1
        if row.get("would_loop"):
            loop_rows += 1
            skipped_no_alternative += 1
            continue

        rejected_indices = row.get("loop_rejected_action_indices", [])
        if not isinstance(rejected_indices, list):
            skipped_invalid_evidence += 1
            continue
        if not rejected_indices:
            continue

        loop_rows += 1
        legal_moves = row.get("legal_moves") or []
        preferred_index = row.get("chosen_action_index")
        if (
            not _valid_index(preferred_index, legal_moves)
            or row.get("chosen_action") != legal_moves[preferred_index]
            or any(not _valid_index(index, legal_moves) or index == preferred_index for index in rejected_indices)
            or len(set(rejected_indices)) != len(rejected_indices)
        ):
            skipped_invalid_evidence += 1
            continue

        for rejected_index in rejected_indices[:max_pairs_per_sample]:
            pairs.append(pair_from_row(row, preferred_index, rejected_index))

    return pairs, {
        "rows_read": len(rows),
        "loop_rows": loop_rows,
        "pairs_written": len(pairs),
        "skipped_no_alternative": skipped_no_alternative,
        "rows_without_evidence": rows_without_evidence,
        "skipped_invalid_evidence": skipped_invalid_evidence,
    }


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
) -> dict:
    rows = load_jsonl(failure_dataset_path)
    pairs, summary = build_loop_comparison_samples(rows, max_pairs_per_sample=max_pairs_per_sample)
    write_jsonl(output_path, pairs)
    return summary


def write_jsonl(path, rows) -> None:
    target = Path(path)
    if target.parent != Path("."):
        target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _score_at(model_scores, index: int) -> float:
    if not isinstance(index, int) or index < 0 or index >= len(model_scores):
        return float("-inf")
    return float(model_scores[index])


def _valid_index(index, items) -> bool:
    return type(index) is int and 0 <= index < len(items)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build loop-avoidance comparison pairs from failure-window JSONL.")
    parser.add_argument("--failure-dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-pairs-per-sample", type=int, default=DEFAULT_MAX_PAIRS_PER_SAMPLE)
    args = parser.parse_args(argv)

    if args.max_pairs_per_sample < 1:
        parser.error("--max-pairs-per-sample must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    failure_dataset = Path(args.failure_dataset)
    if not failure_dataset.exists():
        print(f"failure dataset does not exist: {failure_dataset}", file=sys.stderr)
        return 1

    try:
        summary = build_loop_comparison_dataset(
            failure_dataset,
            args.output,
            max_pairs_per_sample=args.max_pairs_per_sample,
        )
    except (OSError, ValueError) as exc:
        print(f"failed to build loop comparison dataset: {exc}", file=sys.stderr)
        return 1

    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
