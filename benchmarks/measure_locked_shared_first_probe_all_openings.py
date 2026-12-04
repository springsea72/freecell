"""Measure every legal opening on the six switched shared-probe misses."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import measure_locked_shared_first_probe_misses as prior
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.measure_locked_root_first_all_openings import OTHER_CLASS, SAME_CLASS, SHORTLIST
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_fusion import fuse_classes, opening_class_ranks, rank_classes, score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, paused_opening_node
from solver import solve_with_continuation
from trace_io import move_to_dict


CAPS = prior.CAPS
GROUPS = (SHORTLIST, SAME_CLASS, OTHER_CLASS)
SETTINGS = {
    "deals": prior.MISSES, "opening_caps": list(CAPS), "opening_depth": PROBE_DEPTH,
    "priority": prior.measurement.DEFAULT, "collapse_symmetries": True, "groups": list(GROUPS),
    "rankings": ["pre_probe_action_class", "pre_probe_value_class", "pre_probe_fused_class",
                 "first_probe_frozen_coordinate", "first_probe_frozen_class_by_best_coordinate"],
    "ranking_probe_limit": FIRST_PROBE_NODES, "shortlist_width": OPENING_CANDIDATE_LIMIT,
    "scope": "all_legal_move_coordinates_on_the_six_observation_only_misses",
}


def _inputs(proof, target):
    path, report, reference = _archive(proof, target, summary_key="byte_identical_reproduction")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(path, report["inputs"]["verified_locked_holdout"]["verification"])
    known, runtime, _, excluded, refs = prior._inputs(previous, path)
    cases = report["cases"]
    trace_count = len(prior._minimum_traces(report, path))
    if (report["settings"] != prior.SETTINGS or report["inputs"] != refs or report["summary"] != prior._summary(cases)
            or report["excluded_observation_deals"] != excluded or not set(prior.MISSES) <= set(excluded)
            or [row["seed"] for row in cases] != [row["seed"] for row in known] or len(cases) != len(prior.MISSES)
            or receipt["observed_deals_reproduced"] != len(cases) or receipt["actual_route_results_bound"] != 2 * len(cases)
            or receipt["capped_openings_cold_checked"] != len(cases) * OPENING_CANDIDATE_LIMIT * len(CAPS)
            or receipt["minimum_winning_traces_reproduced"] != trace_count or receipt["observation_deals_used_for_fitting"] is not False):
        raise ValueError("expected the six verified shortlist diagnostics and observation-only scope")
    return cases, runtime, excluded, path, {"verified_shortlist_misses": reference}


def _first_probe_ranks(children, groups, bundle, torch):
    positions, pending, sources = [], [], {}
    for position, child in enumerate(children, 1):
        pauses = []
        result, _ = solve_with_continuation(child, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True,
                                            on_pause=pauses.append, pause_frontier_limit=1)
        node, source = paused_opening_node(result, pauses)
        if node is not None:
            positions.append(position)
            pending.append(node)
            sources[position] = source
    scores = score_pending_openings(pending, bundle, torch)
    by_coordinate = dict(zip(positions, scores, strict=True))
    coordinate_ranks = {index: rank for rank, index in enumerate(sorted(positions, key=lambda i: (-by_coordinate[i], i)), 1)}
    class_ranks = rank_classes(scores, [groups[index - 1] for index in positions])
    return {
        index: {"score": by_coordinate[index], "source": sources[index], "coordinate_rank": coordinate_ranks[index],
                "class_rank": class_ranks[groups[index - 1]][0],
                "best_in_class": positions[class_ranks[groups[index - 1]][1] - 1]}
        for index in positions
    }


def _bind_shortlist(saved, measured, source, scratch, target):
    if any(saved[name] != measured[name] for name in ("minimum_nodes", "budgets")):
        raise ValueError("a shortlisted coordinate changed its verified budget results")
    if saved["minimum_trace"] is not None:
        path, expected = read_file_reference(source, saved["minimum_trace"])
        _, actual = read_file_reference(scratch / target.name, measured["minimum_trace"])
        if expected != actual:
            raise ValueError("a shortlisted coordinate changed its minimum winning trace")
        measured["minimum_trace"] = _reference(path, expected, target)


def _case(row, runtime, source, output, scratch, *, audit):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    moves = board.generate_legal_moves()
    bundle, scorer, torch = runtime[0]._opening_models()
    children, groups, _, action, value = opening_class_ranks(board, moves, bundle, scorer, torch)
    fused = {entry["symmetry_class"]: rank for rank, entry in enumerate(fuse_classes(action, value), 1)}
    probe_ranks = _first_probe_ranks(children, groups, bundle, torch)
    archived = {entry["index"]: entry for entry in row["openings"]}
    classes = {entry["symmetry_class"] for entry in archived.values()}
    if (len(archived) != OPENING_CANDIDATE_LIMIT or len(classes) != len(archived)
            or not archived.keys() <= set(range(1, len(moves) + 1))):
        raise ValueError("the original shortlist is missing legal coordinates or classes")
    entries = []
    target = output / "comparison.json"
    for index, (move, child, group) in enumerate(zip(moves, children, groups, strict=True), 1):
        identity = {"index": index, "move": move_to_dict(move), "symmetry_class": group}
        saved = archived.get(index)
        probe = probe_ranks.get(index)
        origin = SHORTLIST if saved is not None else SAME_CLASS if group in classes else OTHER_CLASS
        measured = prior.measurement._measure(child, PROBE_DEPTH, CAPS, prior.measurement.DEFAULT, seed, f"opening_{index}",
                                              scratch if saved is not None else output, audit=audit, prefix=(move,))
        if saved is not None:
            if (any(saved[key] != actual for key, actual in identity.items()) or probe is None
                    or not isclose(saved["frozen_20_score"], probe["score"], rel_tol=0.0, abs_tol=1e-6)):
                raise ValueError("a shortlisted move changed its coordinate, class, or probe score")
            _bind_shortlist(saved, measured, source, scratch, target)
        entries.append({**identity, "group": origin, "action_class_rank": action[group][0],
                        "value_class_rank": value[group][0], "fused_class_rank": fused[group], "first_probe": probe,
                        "shortlist_position": saved["position"] if saved is not None else None,
                        "shortlist_probe_rank": saved["frozen_20_rank"] if saved is not None else None, **measured})
    return {"seed": seed, "actual": row["actual"], "openings": entries,
            "symmetry_classes": len(set(groups)), "unlisted_classes": sorted(set(groups) - classes)}


def _summary(rows):
    inventory = Counter(candidate["group"] for row in rows for candidate in row["openings"])
    winners = {str(cap): {group: [] for group in GROUPS} for cap in CAPS}
    for row in rows:
        for cap, by_group in winners.items():
            for group, deals in by_group.items():
                indices = [item["index"] for item in row["openings"] if item["group"] == group and item["budgets"][cap]["solved"]]
                if indices:
                    deals.append({"seed": row["seed"], "indices": indices})
    deepest = winners[str(CAPS[-1])]
    shortlisted_wins = {deal["seed"] for deal in deepest[SHORTLIST]}
    alternate_wins = {deal["seed"] for deal in deepest[SAME_CLASS] + deepest[OTHER_CLASS]}
    return {"legal_openings": sum(inventory.values()), "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
            "unlisted_classes": sum(len(row["unlisted_classes"]) for row in rows), "move_groups": dict(inventory),
            "new_budget_results": (inventory[SAME_CLASS] + inventory[OTHER_CLASS]) * len(CAPS),
            "rechecked_shortlist_budget_results": inventory[SHORTLIST] * len(CAPS),
            "wins_by_cap_and_group": winners, "first_wins_outside_shortlist": sorted(alternate_wins - shortlisted_wins),
            "no_win_at_full_cap": [row["seed"] for row in rows if row["seed"] not in shortlisted_wins | alternate_wins]}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    archived, runtime, excluded, source, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    with TemporaryDirectory(dir=output.parent) as folder:
        scratch = Path(folder)
        for row in archived:
            try:
                rows.append(_case(row, runtime, source, output, scratch, audit=audit))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {row['seed']}: {exc}") from exc
            print(f"measured all {len(rows[-1]['openings'])} legal first moves on {row['seed']}", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "cases": rows,
            "excluded_observation_deals": excluded, "summary": _summary(rows)}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical all-opening reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_shortlist_misses"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        generated = output / primary.name
        write_json(generated, report)
        all_traces = prior._minimum_traces(report, generated)
        traces = {path for path in all_traces if path.parts[0] == "traces"}
        for root in (primary.parent, duplicate.parent, output):
            if traces != {path.relative_to(root) for path in (root / "traces").rglob("*.json")}:
                raise ValueError("the independently reproduced minimum traces differ")
        for path in (Path(primary.name), *sorted(traces)):
            canonical = primary.parent / path
            replayed = duplicate if path == Path(primary.name) else duplicate.parent / path
            if same_file_path(canonical, replayed) or canonical.read_bytes() != replayed.read_bytes() or canonical.read_bytes() != (output / path).read_bytes():
                raise ValueError(f"cold search changed {path}")
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "observed_deals_reproduced": len(report["cases"]), "legal_openings_reproduced": summary["legal_openings"],
            "new_budget_results_cold_checked": summary["new_budget_results"],
            "shortlist_budget_results_cold_checked": summary["rechecked_shortlist_budget_results"],
            "minimum_winning_traces_reproduced": len(all_traces), "new_minimum_winning_traces_reproduced": len(traces),
            "observation_deals_used_for_fitting": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = primary, _run(args.verification.resolve(), output)
        else:
            duplicate = args.compare_to.resolve()
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, duplicate)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, duplicate, target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"all-opening shared probe diagnosis failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
