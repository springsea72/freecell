"""Measure three budgets for each shortlisted opening in the six switched misses."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_locked_shared_first_probe_model_gates as holdout
from benchmarks import measure_locked_root_first_search_priorities as measurement
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from trace_io import move_to_dict, trace_search_start_step, verify_trace


paired, study = holdout.paired, holdout.study
INCUMBENT, LOCKED = holdout.INCUMBENT, holdout.LOCKED
CAPS = (study.previous.labels.CAPS[0], study.CAP, FALLBACK_NODES)
MISSES = [12666, 12688, 12691, 12692, 12695, 12699]
RANK_MISS, BUDGET_MISS, NO_WIN = "available_at_shared_cap", "requires_more_than_shared_cap", "no_shortlisted_win_at_full_cap"
SETTINGS = {
    "deals": MISSES, "caps": list(CAPS), "opening_depth": PROBE_DEPTH, "collapse_symmetries": True,
    "priority": measurement.DEFAULT, "shortlist_width": OPENING_CANDIDATE_LIMIT,
    "scope": "switched_misses_from_reserved_deals_for_diagnosis_only",
    "standalone_caps_exclude_other_opening_probes": True,
}


def _inputs(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="locked_readouts_used_without_refitting")
    receipt = json.loads(proof.read_bytes())
    training_proof, _ = read_file_reference(source, report["inputs"]["verified_locked_candidate"]["verification"])
    runtime, gate, excluded, refs = holdout._inputs(training_proof, source)
    excluded = sorted(set(excluded) | set(holdout.DEALS))
    summary = holdout._summary(report["cases"])
    rows = [row for row in report["cases"]
            if row["methods"][LOCKED]["route"] == study.earlier.OPENING
            and not any(arm["outcome"]["solved"] for arm in row["methods"].values())]
    if (report["settings"] != holdout.SETTINGS or report["inputs"] != refs
            or report["deals"] != holdout.DEALS or [row["seed"] for row in report["cases"]] != holdout.DEALS
            or report["excluded_observation_deals"] != excluded or report["summary"] != summary
            or summary["qualifies"] or summary["added"] or summary["lost"]
            or [row["seed"] for row in rows] != MISSES or summary["switched"] != MISSES
            or not receipt["byte_identical_reproduction"] or not receipt["training_reservation_disjointness_verified"]
            or receipt["deals_reproduced"] != len(holdout.DEALS) or receipt["full_game_arms_reproduced"] != 2 * len(holdout.DEALS)
            or receipt["switches_reproduced"] != len(rows) or receipt["first_probes_cold_checked"] != len(rows) * OPENING_CANDIDATE_LIMIT):
        raise ValueError("expected the six verified switched misses from the independent 50-deal comparison")
    return rows, runtime, gate, excluded, {"verified_locked_holdout": evidence}


def _case(archived, runtime, gate, output, *, audit):
    seed, arms = archived["seed"], archived["methods"]
    if holdout._case(seed, runtime, gate, output, audit=audit) != archived:
        raise ValueError("the actual incumbent or locked path changed since the independent comparison")
    prefix = arms[LOCKED]["shared_probe"]["attempts"]
    choices = paired.promotion._choices(seed, runtime)
    if len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != OPENING_CANDIDATE_LIMIT:
        raise ValueError("the diagnostic requires the original eight distinct shortlist classes")
    ranks = {attempt["index"]: rank for rank, attempt in enumerate(sorted(prefix, key=lambda p: (-p["score"], p["position"])), 1)}
    candidates = []
    for position, (choice, saved) in enumerate(zip(choices, prefix, strict=True), 1):
        if (choice.index, move_to_dict(choice.move), choice.symmetry_class, position) != (
            saved["index"], saved["move"], saved["symmetry_class"], saved["position"]
        ):
            raise ValueError("a measured opening changed its actual shortlist coordinates")
        outcome = measurement._measure(choice.board, PROBE_DEPTH, CAPS, measurement.DEFAULT, seed, f"opening_{choice.index}",
                                       output, audit=audit, prefix=(choice.move,))
        candidates.append({"index": choice.index, "move": saved["move"], "symmetry_class": choice.symmetry_class,
                           "position": position, "frozen_20_score": saved["score"], "frozen_20_rank": ranks[choice.index], **outcome})
    lookup = {candidate["index"]: candidate for candidate in candidates}
    actual = {}
    for method, cap in ((INCUMBENT, CAPS[0]), (LOCKED, CAPS[1])):
        arm = arms[method]
        index = arm["selected"]
        if arm["terminal_cap"] != cap or lookup[index]["budgets"][str(cap)] != arm["outcome"]:
            raise ValueError("a fixed-budget measurement differs from the actual selected live queue")
        actual[method] = {"index": index, "budget": cap, "outcome": arm["outcome"]}
    if ranks[actual[LOCKED]["index"]] != 1:
        raise ValueError("the archived locked gate did not choose the leading 20-node frozen score")
    winners = {str(cap): [candidate["index"] for candidate in candidates if candidate["budgets"][str(cap)]["solved"]]
               for cap in CAPS}
    if winners[str(CAPS[1])]:
        cause = RANK_MISS
    elif winners[str(CAPS[2])]:
        cause = BUDGET_MISS
    else:
        cause = NO_WIN
    return {"seed": seed, "actual": actual, "locked_decision": arms[LOCKED]["decision"],
            "openings": candidates, "winning_openings": winners, "diagnosis": cause}


def _summary(rows):
    budgets = {}
    for cap in map(str, CAPS):
        hits = [{"seed": row["seed"], "indices": row["winning_openings"][cap]}
                for row in rows if row["winning_openings"][cap]]
        budgets[cap] = {"deals": hits, "winning_openings": sum(len(hit["indices"]) for hit in hits)}
    return {"deals": len(rows), "shortlist_openings": sum(len(row["openings"]) for row in rows),
            "budgets": budgets,
            "diagnoses": {kind: [row["seed"] for row in rows if row["diagnosis"] == kind] for kind in (RANK_MISS, BUDGET_MISS, NO_WIN)},
            "actual_route_results_bound": 2 * len(rows)}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    archived, runtime, gate, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    cases = []
    for row in archived:
        try:
            cases.append(_case(row, runtime, gate, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {row['seed']}: {exc}") from exc
        print(f"measured all three limits on the eight openings of {row['seed']}", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded,
            "summary": _summary(cases), "cases": cases}


def _minimum_traces(report, container):
    paths = set()
    for row in report["cases"]:
        for opening in row["openings"]:
            minimum, reference = opening["minimum_nodes"], opening["minimum_trace"]
            if (minimum is None) != (reference is None):
                raise ValueError("each positive boundary must have a minimum trace")
            if reference is None:
                continue
            path, raw = read_file_reference(container, reference)
            trace = json.loads(raw)
            if (trace["seed"] != row["seed"] or trace["max_nodes"] != minimum or trace["moves"][:1] != [opening["move"]]
                    or trace_search_start_step(trace, len(trace["moves"])) != 1 or not verify_trace(trace)):
                raise ValueError("an archived minimum win does not replay from its opening")
            paths.add(path.relative_to(container.parent))
    return paths


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical budget diagnostic reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_locked_holdout"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        generated = output / primary.name
        write_json(generated, report)
        traces = _minimum_traces(report, generated)
        for root in (primary.parent, duplicate.parent, output):
            if traces != {path.relative_to(root) for path in (root / "traces").rglob("*.json")}:
                raise ValueError("the independently reproduced minimum traces differ")
        for name in (Path(primary.name), *sorted(traces)):
            canonical = primary.parent / name
            replayed = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(canonical, replayed) or canonical.read_bytes() != replayed.read_bytes() or canonical.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independently capped search changed {name}")
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "observed_deals_reproduced": summary["deals"], "capped_openings_cold_checked": len(CAPS) * summary["shortlist_openings"],
            "actual_route_results_bound": summary["actual_route_results_bound"], "minimum_winning_traces_reproduced": len(traces),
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
        print(f"locked shared probe misses failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
