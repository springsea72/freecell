"""Measure every legal opening on the 17 independent root-first misses."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import measure_locked_root_first_misses as misses
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_fusion import OpeningCandidate, fuse_classes, opening_class_ranks
from opening_probe_search import PROBE_DEPTH
from solver import solve
from trace_io import move_to_dict


paired = misses.paired
CAPS = (misses.holdout.OPENING_CAP, paired.CAP)
SHORTLIST, SAME_CLASS, OTHER_CLASS = "archived_shortlist", "other_coordinate", "outside_shortlist_class"
SETTINGS = {
    "caps": list(CAPS), "depth": PROBE_DEPTH, "collapse_symmetries": True,
    "scope": "all_legal_move_coordinates_on_the_17_observation_only_misses",
    "groups": [SHORTLIST, SAME_CLASS, OTHER_CLASS], "existing_results": "two_verified_exact_coordinate_caps",
    "new_results": "resume_each_exact_coordinate_from_900_to_910_and_recheck_cold",
}


def _inputs(proof, target):
    source, report, refs = _archive(proof, target, summary_key="byte_identical_reproduction")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_locked_holdout"]["verification"])
    observed, runtime, _, excluded, earlier_refs = misses._inputs(previous, source)
    rows = report["cases"]
    seeds = [row["seed"] for row in rows]
    if (report["settings"] != misses.SETTINGS or report["focus_deal"] != misses.FOCUS or report["inputs"] != earlier_refs
            or report["excluded_observation_deals"] != excluded or not set(misses.holdout.DEALS) <= set(excluded)
            or seeds != report["diagnostic_deals"] or seeds != [row["seed"] for row in observed]
            or seeds != report["summary"]["without_tested_winning_queue"] or report["summary"] != misses._summary(rows)
            or receipt["original_queues_reproduced"] != len(rows) or receipt["candidate_queues_reproduced"] != 136
            or receipt["candidate_budget_results_reproduced"] != 544 or receipt["diagnostic_deals_used_for_fitting"] is not False):
        raise ValueError("expected the independently verified failed shortlist and its observation-only scope")
    return rows, runtime, excluded, {"verified_shortlist_misses": refs}


def _reuse(choice, saved, *, audit):
    readings = {str(cap): saved["budgets"][str(cap)] for cap in CAPS}
    if saved["minimum_nodes"] is not None or any(result["solved"] for result in readings.values()):
        raise ValueError("the verified failed shortlist unexpectedly includes a positive result")
    if audit and saved["position"] == 1:
        for cap in CAPS:
            result = solve(choice.board, cap, PROBE_DEPTH, collapse_symmetries=True)
            if paired.collection._head(result) != readings[str(cap)]:
                raise ValueError("a cold shortlist witness changed its archived budget result")
    return None, None, readings


def _case(row, runtime, output, *, audit):
    seed = row["seed"]
    initial = FreeCellGame(seed=seed)
    moves = initial.generate_legal_moves()
    models = runtime[0]._opening_models()
    children, groups, _, action, value = opening_class_ranks(initial, moves, *models)
    fused = {item["symmetry_class"]: rank for rank, item in enumerate(fuse_classes(action, value), 1)}
    archived = {item["index"]: item for item in row["openings"]}
    old_groups = {item["symmetry_class"] for item in archived.values()}
    if len(archived) != paired.OPENING_CANDIDATE_LIMIT or len(old_groups) != len(archived) or not archived.keys() <= set(range(1, len(moves) + 1)):
        raise ValueError("an archived shortlist entry is missing, duplicated, or outside the legal root moves")
    entries = []
    for index, (move, child, group) in enumerate(zip(moves, children, groups, strict=True), 1):
        choice = OpeningCandidate(index, move, child, group, value[group][0])
        identity = {"index": index, "move": move_to_dict(move), "symmetry_class": group}
        if index in archived:
            old = archived[index]
            if any(old[key] != current for key, current in identity.items()):
                raise ValueError("the archived opening differs from its generated move and symmetry class")
            kind, position = SHORTLIST, old["position"]
            minimum, winner, budgets = _reuse(choice, old, audit=audit)
        else:
            kind, position = (SAME_CLASS if group in old_groups else OTHER_CLASS), None
            minimum, winner, budgets = misses.collection._measure(choice, caps=CAPS, audit=audit)
        trace = None
        if winner is not None:
            if [budgets[str(cap)]["solved"] for cap in CAPS] != [minimum <= cap for cap in CAPS]:
                raise ValueError("the tested budgets disagree with the winning-node boundary")
            trace = paired._arm(seed, winner, output, f"opening_{index}_minimum_{minimum}.json", minimum, PROBE_DEPTH,
                                opening=move)["trace"]
        entries.append({**identity, "group": kind, "shortlist_position": position, "action_rank": action[group][0],
                        "value_rank": choice.value_rank, "fused_rank": fused[group], "minimum_nodes": minimum,
                        "minimum_trace": trace, "budgets": budgets})
    return {"seed": seed, "incumbent_route": row["incumbent_route"], "locked_decision": row["locked_decision"],
            "symmetry_classes": len(set(groups)), "unlisted_classes": sorted(set(groups) - old_groups), "openings": entries}


def _summary(rows):
    groups = Counter(move["group"] for row in rows for move in row["openings"])
    winners = {str(cap): {group: [] for group in (SHORTLIST, SAME_CLASS, OTHER_CLASS)} for cap in CAPS}
    for row in rows:
        for cap, by_group in winners.items():
            for group, deals in by_group.items():
                indices = [move["index"] for move in row["openings"] if move["group"] == group and move["budgets"][cap]["solved"]]
                if indices:
                    deals.append({"seed": row["seed"], "indices": indices})
    return {"legal_openings": sum(groups.values()), "symmetry_classes": sum(row["symmetry_classes"] for row in rows),
            "unlisted_classes": sum(len(row["unlisted_classes"]) for row in rows), "move_groups": dict(groups),
            "new_budget_results": (groups[SAME_CLASS] + groups[OTHER_CLASS]) * len(CAPS), "reused_budget_results": groups[SHORTLIST] * len(CAPS),
            "wins_by_cap_and_group": winners, "minimum_winning_limits": sum(move["minimum_nodes"] is not None
            for row in rows for move in row["openings"])}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    prior, runtime, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for row in prior:
        try:
            rows.append(_case(row, runtime, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {row['seed']}: {exc}") from exc
        print(f"checked all {len(rows[-1]['openings'])} legal first moves on {row['seed']}", file=sys.stderr, flush=True)
    summary = _summary(rows)
    if (summary["legal_openings"], summary["symmetry_classes"], summary["unlisted_classes"], summary["reused_budget_results"]) != (585, 177, 41, 272):
        raise ValueError("the diagnostic legal coordinate or symmetry-class inventory changed")
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "cases": rows,
            "focus_deal": misses.FOCUS, "summary": summary}


def _verify(primary, duplicate, target):
    data = primary.read_bytes()
    if same_file_path(primary, duplicate) or data != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical all-opening reports")
    proof, _ = read_file_reference(primary, json.loads(data)["inputs"]["verified_shortlist_misses"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (primary.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the independently reproduced minimum-trace inventories differ")
        for path in (Path(primary.name), *sorted(traces)):
            original = primary.parent / path
            copy = duplicate if path == Path(primary.name) else duplicate.parent / path
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / path).read_bytes():
                raise ValueError(f"the independent fixed-budget result changed {path}")
    stats = report["summary"]
    return {"report": _reference(primary, data, target), "byte_identical_reproduction": True,
            "observed_deals_reproduced": len(report["cases"]), "legal_openings_reproduced": stats["legal_openings"],
            "new_budget_results_reproduced": stats["new_budget_results"], "reused_budget_results_verified": stats["reused_budget_results"],
            "cold_shortlist_witnesses_reproduced": len(report["cases"]) * len(CAPS), "minimum_traces_reproduced": len(traces),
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
        print(f"all-opening diagnostic failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
