import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable

from dataset_jsonl import iter_jsonl
from failure_manifest import add_failure_source_arguments, resolve_failure_source


DIAGNOSTIC_AVERAGE_FIELDS = (
    "buffer_slots",
    "buried_low_cards",
    "movable_suffix_total",
    "top_cards_to_home",
)


ACTION_AVERAGE_FIELDS = ("chosen_action_score", "chosen_action_rank")
LAYOUT_AVERAGE_FIELDS = ("home_cards", "legal_moves")


def load_jsonl(path) -> list[dict]:
    return list(iter_jsonl(path))


def chosen_action_rank(row: dict) -> int:
    scores = row.get("model_scores") or []
    chosen_index = row.get("chosen_action_index")
    if not isinstance(chosen_index, int) or chosen_index < 0 or chosen_index >= len(scores):
        return -1
    ranked_indices = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))
    return ranked_indices.index(chosen_index)


def chosen_action_score(row: dict):
    scores = row.get("model_scores") or []
    chosen_index = row.get("chosen_action_index")
    if not isinstance(chosen_index, int) or chosen_index < 0 or chosen_index >= len(scores):
        return None
    return float(scores[chosen_index])


def build_report(rows: Iterable[dict]) -> dict:
    metrics = []
    grouped = defaultdict(list)
    terminal_reasons = Counter()
    chosen_moves = Counter()
    terminal_moves = Counter()
    loop_terminal_moves = Counter()
    no_legal_terminal_moves = Counter()
    patterns = Counter()
    would_loop_count = 0
    terminal_samples = 0

    for row in rows:
        reason = row.get("terminal_reason", "unknown")
        move_type = _chosen_move_type(row)
        sample_metrics = _extract_metrics(row)
        metrics.append(sample_metrics)
        grouped[reason].append(sample_metrics)
        chosen_moves[move_type] += 1
        would_loop_count += bool(row.get("would_loop"))
        if row.get("is_terminal_step"):
            terminal_samples += 1
            terminal_reasons[reason] += 1
            terminal_moves[move_type] += 1
            if reason == "loop_detected":
                loop_terminal_moves[move_type] += 1
            elif reason == "no_legal_moves":
                no_legal_terminal_moves[move_type] += 1

        for field in ("chosen_reduces_buffer", "chosen_is_home_move", "chosen_releases_low_card"):
            patterns[field] += bool(row.get(field))

    samples = len(metrics)
    average_fields = ACTION_AVERAGE_FIELDS + DIAGNOSTIC_AVERAGE_FIELDS
    return {
        "samples": samples,
        "terminal_samples": terminal_samples,
        "terminal_reasons": _sorted_counts(terminal_reasons),
        "chosen_move_types": _sorted_counts(chosen_moves),
        "terminal_step_chosen_move_types": _sorted_counts(terminal_moves),
        "would_loop_count": would_loop_count,
        "would_loop_ratio": would_loop_count / samples if samples else 0.0,
        **_averages(metrics, average_fields),
        "by_terminal_reason": {
            reason: {
                "samples": len(reason_metrics),
                **_averages(reason_metrics, LAYOUT_AVERAGE_FIELDS + average_fields),
            }
            for reason, reason_metrics in sorted(grouped.items())
        },
        "top_bad_patterns": {
            "loop_terminal_chosen_move_types": _sorted_counts(loop_terminal_moves),
            "no_legal_previous_window_chosen_move_types": _sorted_counts(no_legal_terminal_moves),
            "col_to_free_chosen_count": chosen_moves["COL_TO_FREE"],
            "chosen_reduces_buffer_count": patterns["chosen_reduces_buffer"],
            "chosen_is_home_move_count": patterns["chosen_is_home_move"],
            "chosen_releases_low_card_count": patterns["chosen_releases_low_card"],
        },
    }


def render_text(report: dict) -> str:
    lines = [
        f"samples: {report['samples']}",
        f"terminal_samples: {report['terminal_samples']}",
        f"terminal_reasons: {json.dumps(report['terminal_reasons'], sort_keys=True)}",
        f"chosen_move_types: {json.dumps(report['chosen_move_types'], sort_keys=True)}",
        f"terminal_step_chosen_move_types: {json.dumps(report['terminal_step_chosen_move_types'], sort_keys=True)}",
        f"would_loop: {report['would_loop_count']} ({report['would_loop_ratio']:.6f})",
        f"average_chosen_action_score: {report['average_chosen_action_score']:.6f}",
        f"average_chosen_action_rank: {report['average_chosen_action_rank']:.6f}",
        f"average_buffer_slots: {report['average_buffer_slots']:.6f}",
        f"average_buried_low_cards: {report['average_buried_low_cards']:.6f}",
        f"average_movable_suffix_total: {report['average_movable_suffix_total']:.6f}",
        f"average_top_cards_to_home: {report['average_top_cards_to_home']:.6f}",
        "by_terminal_reason:",
    ]
    for reason, summary in report["by_terminal_reason"].items():
        lines.append(
            "  "
            f"{reason}: samples={summary['samples']} "
            f"avg_home={summary['average_home_cards']:.2f} "
            f"avg_legal_moves={summary['average_legal_moves']:.2f} "
            f"avg_score={summary['average_chosen_action_score']:.6f} "
            f"avg_rank={summary['average_chosen_action_rank']:.6f} "
            f"avg_buffer={summary['average_buffer_slots']:.2f} "
            f"avg_buried_low={summary['average_buried_low_cards']:.2f} "
            f"avg_suffix={summary['average_movable_suffix_total']:.2f} "
            f"avg_top_home={summary['average_top_cards_to_home']:.2f}"
        )
    patterns = report["top_bad_patterns"]
    lines.extend(
        [
            "top_bad_patterns:",
            f"  loop_terminal_chosen_move_types: {json.dumps(patterns['loop_terminal_chosen_move_types'], sort_keys=True)}",
            f"  no_legal_previous_window_chosen_move_types: {json.dumps(patterns['no_legal_previous_window_chosen_move_types'], sort_keys=True)}",
            f"  col_to_free_chosen_count: {patterns['col_to_free_chosen_count']}",
            f"  chosen_reduces_buffer_count: {patterns['chosen_reduces_buffer_count']}",
            f"  chosen_is_home_move_count: {patterns['chosen_is_home_move_count']}",
            f"  chosen_releases_low_card_count: {patterns['chosen_releases_low_card_count']}",
        ]
    )
    return "\n".join(lines)


def render_json(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)


def _extract_metrics(row: dict) -> dict:
    rank = chosen_action_rank(row)
    return {
        "home_cards": row.get("home_cards", 0),
        "legal_moves": len(row.get("legal_moves") or []),
        "chosen_action_score": chosen_action_score(row),
        "chosen_action_rank": rank if rank >= 0 else None,
        **{field: row.get(field, 0) for field in DIAGNOSTIC_AVERAGE_FIELDS},
    }


def _averages(rows, fields) -> dict:
    return {f"average_{field}": _average(row[field] for row in rows) for field in fields}


def _average(values) -> float:
    numeric = [float(value) for value in values if value is not None]
    return sum(numeric) / len(numeric) if numeric else 0.0


def _sorted_counts(counts) -> dict:
    return dict(sorted((value, count) for value, count in counts.items() if value is not None))


def _chosen_move_type(row: dict):
    action = row.get("chosen_action") or {}
    return action.get("move_type")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Summarize learned-policy failure-window JSONL.")
    add_failure_source_arguments(parser)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        path, expected_sha256 = resolve_failure_source(args.failure_dataset, args.failure_manifest)
        if not path.exists():
            print(f"failure dataset does not exist: {path}", file=sys.stderr)
            return 1
        report = build_report(iter_jsonl(path, expected_sha256=expected_sha256))
    except (OSError, ValueError) as exc:
        print(f"failed to read failure dataset: {exc}", file=sys.stderr)
        return 1

    if args.format == "json":
        print(render_json(report))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
