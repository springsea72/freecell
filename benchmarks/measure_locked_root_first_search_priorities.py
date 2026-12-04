"""Separate budget and search-priority effects on the observation-only misses."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import measure_locked_root_first_all_openings as openings
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_fusion import opening_children
from opening_probe_search import PROBE_DEPTH
from solver import BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


paired, collection = openings.paired, openings.misses.collection
DEFAULT, BURIED = DEFAULT_SEARCH_PRIORITY, BURIED_FIRST_SEARCH_PRIORITY
SMALL, LARGE, TOTAL = paired.CAP, FALLBACK_NODES, paired.TOTAL
OPENING_CAPS = {DEFAULT: (LARGE,), BURIED: (SMALL, LARGE)}
SETTINGS = {
    "root_caps": {DEFAULT: TOTAL, BURIED: TOTAL}, "root_depth": INITIAL_DEPTH, "opening_depth": PROBE_DEPTH,
    "measured_opening_caps": {name: list(caps) for name, caps in OPENING_CAPS.items()}, "reused_default_opening_cap": SMALL,
    "scope": "same_all_legal_coordinates_in_the_17_observation_only_misses", "collapse_symmetries": True,
    "remaining_budget_after_first_stage": TOTAL - FIRST_STAGE_NODES,
}


def _inputs(proof, target):
    source, report, refs = _archive(proof, target, summary_key="byte_identical_reproduction")
    receipt = json.loads(proof.read_bytes())
    prior, _ = read_file_reference(source, report["inputs"]["verified_shortlist_misses"]["verification"])
    old_rows, _, excluded, input_refs = openings._inputs(prior, source)
    rows = report["cases"]
    seeds = [row["seed"] for row in rows]
    stats = openings._summary(rows)
    if (report["settings"] != openings.SETTINGS or report["inputs"] != input_refs or report["excluded_observation_deals"] != excluded
            or report["focus_deal"] != openings.misses.FOCUS or seeds != [row["seed"] for row in old_rows]
            or len(seeds) != 17 or not set(seeds) <= set(excluded) or report["summary"] != stats or stats["legal_openings"] != 585
            or stats["minimum_winning_limits"] != 0 or receipt["legal_openings_reproduced"] != stats["legal_openings"]
            or receipt["observed_deals_reproduced"] != len(seeds) or receipt["observation_deals_used_for_fitting"] is not False):
        raise ValueError("expected the verified default opening inventory with all observations isolated")
    return rows, old_rows, excluded, {"verified_all_opening_misses": refs}


def _measure(board, depth, caps, priority, seed, filename, output, *, audit, prefix=()):
    minimum, winner, outcomes = collection._measure_budgets(board, depth, caps, audit=audit, search_priority=priority)
    trace = None
    if minimum is not None:
        path = output / "traces" / f"seed_{seed:06d}" / f"{filename}_{priority}_{minimum}.json"
        trace = _result(winner, path, output, seed, minimum, depth, priority=priority, prefix=prefix)["trace"]
    if any(outcomes[str(cap)]["solved"] != (minimum is not None and minimum <= cap) for cap in caps):
        raise ValueError("the measured cap outcomes do not agree with their minimum boundary")
    return {"minimum_nodes": minimum, "minimum_trace": trace, "budgets": outcomes}


def _case(row, old, output, *, audit):
    seed = row["seed"]
    if old["seed"] != seed or old["incumbent_route"] != row["incumbent_route"]:
        raise ValueError("the root and opening observations have different seeds or routes")
    board = FreeCellGame(seed=seed)
    default_root = old["original_queue"]["direct"]["outcome"]
    if default_root["solved"] or audit and paired.collection._head(solve(board, TOTAL, INITIAL_DEPTH, collapse_symmetries=True,
                                                                        search_priority=DEFAULT)) != default_root:
        raise ValueError("the reused default root changed at the common whole-game budget")
    root = {DEFAULT: {"minimum_nodes": None, "minimum_trace": None, "budgets": {str(TOTAL): default_root}},
            BURIED: _measure(board, INITIAL_DEPTH, (TOTAL,), BURIED, seed, "root", output, audit=audit)}
    legal = board.generate_legal_moves()
    children = opening_children(board, legal)
    classes, results = {}, []
    for index, (move, child, previous) in enumerate(zip(legal, children, row["openings"], strict=True), 1):
        group = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        if (previous["index"], previous["move"], previous["symmetry_class"]) != (index, move_to_dict(move), group):
            raise ValueError("a compared search no longer starts from the verified exact coordinate")
        measured = {priority: _measure(child, PROBE_DEPTH, caps, priority, seed, f"opening_{index}", output, audit=audit, prefix=(move,))
                    for priority, caps in OPENING_CAPS.items()}
        prior = previous["budgets"][str(SMALL)]
        minimum = measured[DEFAULT]["minimum_nodes"]
        if prior["solved"] or minimum is not None and minimum <= SMALL:
            raise ValueError("the extended default queue contradicts the earlier fixed-cap miss")
        measured[DEFAULT]["budgets"][str(SMALL)] = prior
        record = {key: previous[key] for key in ("index", "move", "symmetry_class", "group", "action_rank", "value_rank", "fused_rank")}
        results.append({**record, "priorities": measured})
    if len(classes) != row["symmetry_classes"]:
        raise ValueError("the priority experiment changed the full symmetry inventory")
    return {"seed": seed, "incumbent_route": row["incumbent_route"], "locked_decision": row["locked_decision"], "root": root, "openings": results}


def _summary(rows):
    comparison = {"default_when_extended": [], "buried_at_same_910": [], "buried_only_at_1250": [],
                  "default_only_at_1250": [], "both_at_1250": []}
    at_large = {(True, True): "both_at_1250", (True, False): "default_only_at_1250", (False, True): "buried_only_at_1250"}
    root_wins = [row["seed"] for row in rows if row["root"][BURIED]["budgets"][str(TOTAL)]["solved"]]
    for row in rows:
        by_condition = {key: [] for key in comparison}
        for opening in row["openings"]:
            default, buried = (opening["priorities"][priority] for priority in (DEFAULT, BURIED))
            first, second = default["minimum_nodes"], buried["minimum_nodes"]
            index = opening["index"]
            if first is not None:
                by_condition["default_when_extended"].append(index)
            if second is not None and second <= SMALL:
                by_condition["buried_at_same_910"].append(index)
            if first is not None or second is not None:
                by_condition[at_large[first is not None, second is not None]].append(index)
        for name, indices in by_condition.items():
            if indices:
                comparison[name].append({"seed": row["seed"], "indices": indices})
    return {"openings": sum(len(row["openings"]) for row in rows), "buried_root_wins": root_wins, **comparison}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    prior, old, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for seed, root in zip(prior, old, strict=True):
        try:
            rows.append(_case(seed, root, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed['seed']}: {exc}") from exc
        print(f"checked both search orders on {seed['seed']} and {len(seed['openings'])} first moves", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "focus_deal": openings.misses.FOCUS,
            "summary": _summary(rows), "cases": rows}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical budget and priority reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_all_opening_misses"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for root in (primary.parent, duplicate.parent):
            if traces != {path.relative_to(root) for path in (root / "traces").rglob("*.json")}:
                raise ValueError("the independently reproduced minimum-trace inventories differ")
        for name in (Path(primary.name), *sorted(traces)):
            first = primary.parent / name
            second = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(first, second) or first.read_bytes() != second.read_bytes() or first.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent fixed-budget result changed {name}")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "root_outcomes_reproduced": 2 * len(report["cases"]), "reused_default_910_results_verified": report["summary"]["openings"],
            "new_opening_results_reproduced": report["summary"]["openings"] * sum(map(len, OPENING_CAPS.values())),
            "minimum_winning_traces_reproduced": len(traces), "observation_deals_used_for_fitting": False}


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
        print(f"opening budget and priority comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
