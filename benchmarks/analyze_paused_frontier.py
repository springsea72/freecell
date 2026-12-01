"""Inspect pending search positions and winning paths on the archived first-stage misses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import manifest_file_reference, read_file_reference
from benchmarks.compare_tail_progress_routing import DEALS, REPLICATION_DEALS, TOTAL_NODES, _settings
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_foundation_routing import _verified_report
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, Suit
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


TOP_PENDING = 20


def _foundation_cards(state):
    return sum(map(len, state[2]))


def _can_move_home(state):
    columns, free_cells, foundations = state
    next_rank = {suit.name: len(pile) + 1 for suit, pile in zip(Suit, foundations, strict=True)}
    exposed = [column[-1] for column in columns if column] + [card for card in free_cells if card is not None]
    return any(rank == next_rank[suit] for suit, rank in exposed)


def _describe_node(node):
    return {"node_id": node.node_id, "depth": node.depth, "priority": list(node.priority),
            "foundation_cards": _foundation_cards(node.state_key), "can_move_home": _can_move_home(node.state_key)}


def _resume_milestones(counts, cut, peak):
    milestones = []
    for expansion, cards in enumerate(counts[cut:], cut + 1):
        if cards > peak:
            milestones.append({"expansion": expansion, "foundation_cards": cards})
            peak = cards
    return milestones


def _winning_path(source, case, target, board, result, pause, observed):
    reference = case["methods"]["direct"]["outcome"]["trace"]
    path, payload = read_file_reference(source, reference)
    trace = json.loads(payload)
    if (trace["seed"] != case["seed"] or trace["max_nodes"] != TOTAL_NODES or trace["max_depth"] != INITIAL_DEPTH
            or trace["collapse_symmetries"] is not True or trace.get("search_start_step", 0) != 0
            or trace["moves"] != [move_to_dict(move) for move in result.moves]):
        raise ValueError("winning trace differs from the resumed path")

    first_expansion = {}
    for expansion, (key, depth) in enumerate(observed, 1):
        first_expansion.setdefault((key, depth), expansion)
    pending = {(node.state_key, node.depth): rank for rank, node in enumerate(pause.frontier, 1)}
    board = board.clone()
    steps = []
    for step in range(len(result.moves) + 1):
        key = board.state_key()
        is_active = (key, step) == (pause.active.state_key, pause.active.depth)
        steps.append({"step": step, "foundation_cards": board.home_card_count(),
                      "first_expansion": first_expansion.get((key, step)), "active_at_pause": is_active,
                      "heap_rank_at_pause": pending.get((key, step))})
        if step < len(result.moves) and not board.apply_move(result.moves[step]):
            raise ValueError("winning trace contains an illegal move")
    if not board.is_won():
        raise ValueError("winning trace does not win")
    return {"trace": {**reference, "path": manifest_file_reference(path, target)}, "steps": steps}


def _measure(source, case, target):
    board = FreeCellGame(seed=case["seed"])
    options = {"max_depth": INITIAL_DEPTH, "collapse_symmetries": True}
    plain_first, plain_queue = solve_with_continuation(board, FIRST_STAGE_NODES, **options)
    stats = FoundationStats()
    pauses = []
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, foundation_stats=stats, on_pause=pauses.append, **options)
    if (plain_queue is None or queue is None or len(pauses) != 1 or first != plain_first or first.solved
            or first.expanded_nodes != case["first_stage_expanded_nodes"] or stats.peak_cards != case["peak_foundation_cards"]
            or stats.first_peak_expansion != case["first_peak_expansion"]):
        raise ValueError("first-stage result or pause differs from the archived search")
    pause = pauses[0]
    peak, peak_at = stats.peak_cards, stats.first_peak_expansion
    if pause.expanded_nodes != first.expanded_nodes:
        raise ValueError("pause expansion count differs from first-stage result")

    final = queue.resume(TOTAL_NODES)
    if final != plain_queue.resume(TOTAL_NODES):
        raise ValueError("recording the pause changed the continuation result")
    _check_result(final, case["methods"]["direct"]["outcome"])
    observed = []

    def record(_node, key, depth, _moves):
        observed.append((key, depth))

    replayed = solve(board, TOTAL_NODES, observer={"on_expand": record}, **options)
    if replayed != final or len(observed) != final.expanded_nodes:
        raise ValueError("expansion observer changed the direct search result")
    counts = [_foundation_cards(key) for key, _depth in observed]
    before = counts[:pause.expanded_nodes]
    if max(before) != peak or before.index(peak) + 1 != peak_at:
        raise ValueError("observed first-stage peak differs from the pause")

    heap_head = [_describe_node(node) for node in pause.frontier[:TOP_PENDING]]
    active = _describe_node(pause.active)
    ready = heap_head if pause.during_expansion else [active, *heap_head][:TOP_PENDING]
    ahead = ready[0]["foundation_cards"] if ready else 0
    signals = {
        "tail_peak": tail_peak_improved(peak, peak_at, pause.expanded_nodes),
        "new_pending_peak": ahead > peak,
        "pending_at_peak": ahead >= peak,
        "pending_within_one": ahead >= peak - 1,
        "near_peak_with_home_move": any(row["foundation_cards"] >= peak - 1 and row["can_move_home"] for row in ready),
    }
    if signals["tail_peak"] != case["tail_peak_improved"]:
        raise ValueError("existing tail signal differs from the archive")
    return {
        "seed": case["seed"], "first_stage_expanded_nodes": pause.expanded_nodes,
        "first_stage_peak": peak, "first_peak_expansion": peak_at, "expansions_since_first_peak": pause.expanded_nodes - peak_at,
        "active": {**active, "during_expansion": pause.during_expansion},
        "pending_heap_size": len(pause.frontier), "pending_heap_head": heap_head, "top_pending_foundation_cards": ahead,
        "continued_solved": final.solved, "continued_expanded_nodes": final.expanded_nodes,
        "new_peak_milestones_after_pause": _resume_milestones(counts, pause.expanded_nodes, peak),
        "signals": signals,
        "winning_path": _winning_path(source, case, target, board, final, pause, observed) if final.solved else None,
    }


def _summarize(rows):
    def evaluate(selected):
        return {"triggered": len(selected),
                "won_seeds": [row["seed"] for row in selected if row["continued_solved"]],
                "unsolved_seeds": [row["seed"] for row in selected if not row["continued_solved"]]}

    baseline = [row for row in rows if row["signals"]["tail_peak"]]
    signals = {"tail_peak": evaluate(baseline)}
    for name in rows[0]["signals"]:
        if name == "tail_peak":
            continue
        signals[name] = {"standalone": evaluate([row for row in rows if row["signals"][name]]),
                         "with_tail_peak": evaluate([row for row in rows if row["signals"][name] or row["signals"]["tail_peak"]])}
    return {"deals": len(rows), "continued_solved": [row["seed"] for row in rows if row["continued_solved"]],
            "snapshots_during_expansion": sum(row["active"]["during_expansion"] for row in rows), "signals": signals}


def run(verification, output):
    target = output / "analysis.json"
    source, archive, references = _verified_report(verification, target)
    deals = DEALS + REPLICATION_DEALS
    cases = [case for case in archive["cases"] if not case["first_stage_solved"]]
    if (archive["deals"] != deals or [case["seed"] for case in archive["cases"]] != deals or archive["settings"] != _settings()
            or len(cases) != 35):
        raise ValueError("expected 35 first-stage misses from the verified 100-deal comparison")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(source, case, target))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
    return {"source": references, "settings": {**archive["settings"], "pending_head_limit": TOP_PENDING},
            "cases": rows, "summary": _summarize(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="Verified 100-deal comparison")
    parser.add_argument("--output-dir", type=Path, required=True, help="New report directory")
    args = parser.parse_args(argv)
    target = args.output_dir / "analysis.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"paused frontier analysis failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
