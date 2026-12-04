"""Locate missed wins before and after promotion on the verified training model routes."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_backup_scores as backup
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


collection, limits = backup.collection, backup.limits
TOTAL = FIRST_STAGE_NODES + FALLBACK_NODES
SETTINGS = {"search": collection.SETTINGS, "scope": "verified_actual_model_routes_9501_11500",
            "root_cap": TOTAL, "shortlist_candidate_cap": limits.CAP,
            "shortlist_candidate_cost": "each_candidate_measured_in_isolation",
            "observation_usage": "none"}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["extended_collection"]["verification"])
    first, extended, budget, reserved, refs = backup._inputs(previous, target)
    training = [row["seed"] for _, archive in (first, extended) for row in archive["cases"]]
    runtime, same_reserved, _, _ = collection._inputs(budget, target, training)
    routed = [(origin, row) for origin, archive in (first, extended) for row in archive["cases"] if row["route"] == collection.peak.MODEL]
    if (report["settings"] != backup.SETTINGS or report["reserved_validation_deals"] != reserved or reserved != same_reserved
            or receipt["held_out_blocks_reproduced"] != len(backup.BLOCKS) or receipt["model_panels_reproduced"] != len(routed)
            or receipt["reserved_deals_used"] is not False or set(training) & set(reserved)
            or [row["seed"] for _, row in routed] != [row["seed"] for row in report["cases"]]
            or any("finalists" not in row for _, row in routed)):
        raise ValueError("expected the verified inventory of actual model routes and the original reservation")
    return routed, runtime, reserved, {"verified_backup_scores": reference, **refs}


def _root(archived, output, *, audit):
    seed = archived["seed"]
    board, stats = FreeCellGame(seed=seed), FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if (queue is None or collection._head(first) != archived["first"] or stats.peak_cards != archived["peak_cards"]
            or stats.first_peak_expansion != archived["first_peak_expansion"]
            or tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes,
                                   tail_expansions=collection.peak.WINDOW)):
        raise ValueError(f"the verified first stage or model routing changed on {seed}")
    result = queue.resume(TOTAL, on_pause=None)
    if audit:
        standalone_first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
        standalone_full = solve(board, TOTAL, INITIAL_DEPTH, collapse_symmetries=True)
        if standalone_first != first or standalone_full != result:
            raise ValueError(f"a fixed-cap root search differs from the retained queue on {seed}")
    outcome = collection._head(result)
    if result.solved:
        outcome["trace"] = _arm(seed, result, output, "original_queue.json", TOTAL, INITIAL_DEPTH)["trace"]
    return outcome


def _outside(seed, choice, first, output, *, audit):
    paused, queue = solve_with_continuation(choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True)
    if paused != first.result:
        raise ValueError(f"the excluded first probe differs from the live shortlist on {seed}/{choice.index}")
    result = paused if queue is None else queue.resume(limits.CAP, on_pause=None)
    if audit and solve(choice.board, limits.CAP, PROBE_DEPTH, collapse_symmetries=True) != result:
        raise ValueError(f"an independently capped nonfinalist differs on {seed}/{choice.index}")
    outcome = collection._head(result)
    if result.solved:
        saved = _arm(seed, result, output, f"opening_{choice.index}.json", limits.CAP, PROBE_DEPTH, opening=choice.move)
        outcome["trace"] = saved["trace"]
    return outcome


def _finalist(source, archived, choice, retained, probe, target, *, audit):
    result = probe.result if probe.pending is None else retained.resume(limits.CAP, on_pause=None)
    outcome = collection._head(result)
    seed = archived["seed"]
    record = next(item for item in archived["finalists"] if item["index"] == choice.index)
    if outcome != record["outcome"]:
        raise ValueError(f"the retained finalist differs from the verified outcome on {seed}/{choice.index}")
    if audit and solve(choice.board, limits.CAP, PROBE_DEPTH, collapse_symmetries=True) != result:
        raise ValueError(f"an independently capped finalist differs on {seed}/{choice.index}")
    if result.solved:
        path, payload = read_file_reference(source, archived["minimum_caps"][str(choice.index)]["winning_trace"])
        if json.loads(payload)["moves"] != [move_to_dict(move) for move in (choice.move, *result.moves)]:
            raise ValueError(f"the resumed finalist changed the verified winning path on {seed}/{choice.index}")
        outcome["trace"] = _reference(path, payload, target)
    return outcome


def _case(source, archived, runtime, output, *, audit):
    seed, incumbent = archived["seed"], archived["incumbent"]
    root = _root(archived, output, audit=audit)
    choices = collection.correction.promotion._choices(seed, runtime)
    paused = backup._prepare(choices, runtime, archived)
    finalists = {probe.position: probe for probe in paused.second}
    outcomes = []
    for first in paused.first:
        position = first.position
        choice = choices[position]
        if position in finalists:
            trial = _finalist(source, archived, choice, paused.finalist_continuations.get(position), finalists[position],
                              output / "comparison.json", audit=audit)
        else:
            trial = _outside(seed, choice, first, output, audit=audit)
        outcomes.append({"index": choice.index, "position": position + 1, "promoted": position in finalists,
                         "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class, "outcome": trial})
    if [row["index"] for row in outcomes] != archived["shortlist"] or sum(row["promoted"] for row in outcomes) != 3:
        raise ValueError(f"not all eight original opening candidates were searched on {seed}")
    return {"seed": seed, "first": archived["first"], "first_peak_expansion": archived["first_peak_expansion"],
            "incumbent": incumbent, "incumbent_won": archived["won"], "original_queue": root, "candidates": outcomes}


def _summary(rows):
    counts = {key: [] for key in ("incumbent_wins", "original_queue_wins", "original_queue_adds",
                                "original_queue_loses", "promotion_misses", "terminal_misses",
                                "unpromoted_solutions", "no_shortlisted_solution", "neither_route_within_caps")}
    for row in rows:
        seed = row["seed"]
        incumbent, root = row["incumbent_won"], row["original_queue"]["solved"]
        promoted = any(item["outcome"]["solved"] for item in row["candidates"] if item["promoted"])
        outside = any(item["outcome"]["solved"] for item in row["candidates"] if not item["promoted"])
        flags = (incumbent, root, root and not incumbent, incumbent and not root, outside and not promoted,
                 promoted and not incumbent, outside, not (outside or promoted), not (root or outside or promoted))
        for key, flag in zip(counts, flags, strict=True):
            if flag:
                counts[key].append(seed)
    gains = set(counts["original_queue_adds"])
    return {"model_routed_deals": len(rows), **counts,
            "promotion_misses_without_original_queue_win": [seed for seed in counts["promotion_misses"] if seed not in gains],
            "terminal_misses_without_original_queue_win": [seed for seed in counts["terminal_misses"] if seed not in gains]}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    routed, runtime, reserved, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for source, archived in routed:
        rows.append(_case(source, archived, runtime, output, audit=audit))
        if len(rows) % 25 == 0 or len(rows) == len(routed):
            print(f"examined original queue and eight openings on {len(rows)}/{len(routed)} training model routes", file=sys.stderr, flush=True)
    blocks = [{"first_seed": block[0], "last_seed": block[-1],
               "summary": _summary([row for row in rows if row["seed"] in block])} for block in backup.BLOCKS]
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved,
            "blocks": blocks, "summary": _summary(rows), "cases": rows}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separately produced byte-identical routed opening inventory")
    original = json.loads(raw)
    proof, _ = read_file_reference(comparison, original["inputs"]["verified_backup_scores"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        rebuilt = _run(proof, output, audit=True)
        write_json(output / comparison.name, rebuilt)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (comparison.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the verified winning trace inventory changed")
        for name in {Path(comparison.name), *traces}:
            primary = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent fixed-budget replay differs for {name}")
    rows = rebuilt["cases"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "original_queues_reproduced": len(rows), "finalists_reproduced": sum(item["promoted"] for row in rows for item in row["candidates"]),
            "unpromoted_reproduced": sum(not item["promoted"] for row in rows for item in row["candidates"]),
            "new_winning_traces_reproduced": len(traces), "observation_deals_used": False,
            "training_reservation_disjointness_verified": True}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"routed opening opportunity measurement failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
