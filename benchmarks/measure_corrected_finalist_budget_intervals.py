"""Measure whether the incumbent and corrected finalists can share the fixed budget."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_augmented_terminal_corrections as correction
from benchmarks import compare_finalist_continuation_splits as previous
from benchmarks.analyze_opening_finalist_joint_holdout_successors import _shortest_win
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.measure_winning_node_limits import _scan_to_win
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import PROBE_DEPTH


peak = correction.peak
CONTROL = correction.CONTROL
ALTERNATIVES = (correction.AUGMENTED, f"{correction.AUGMENTED}_gate")
PROBE, CAP, REMAINDER = previous.PROBE, previous.CAP, previous.REMAINDER
SETTINGS = {"first_stage_cap": FIRST_STAGE_NODES, "full_game_cap": FIRST_STAGE_NODES + FALLBACK_NODES,
            "stage_probe_cost": previous.PROBE_COST, "promoted_queue_probe": PROBE, "single_queue_cap": CAP,
            "shared_continuation_budget": REMAINDER, "alternatives": list(ALTERNATIVES),
            "allocation": "continue_incumbent_first_then_corrected_selection_using_reserved_nodes",
            "minimum": "reuse_verified_historical_minima_scan_new_live_retained_queue_a_node_at_a_time",
            "sweep": "diagnostic_model_and_routed_splits_preserving_all_incumbent_wins",
            "reservation_usage": "none"}


def _inputs(proof, historical_proof, target):
    source, current, reference = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    anchor, _ = read_file_reference(source, current["inputs"]["verified_independent_scores"]["verification"])
    data, _, _, _, _, _ = correction._inputs(anchor, target)
    historical_source, old, old_reference = _archive(historical_proof, target, summary_key="lock_reproduced_before_observation")
    old_receipt = json.loads(historical_proof.read_bytes())
    _, archive, _ = _linked_archive(historical_source, old["inputs"]["staged_comparison"], target,
                                    summary_key="summary_independently_recounted")
    _, fixed_raw = read_file_reference(historical_source, old["inputs"]["fixed_outcomes"])
    fixed = json.loads(fixed_raw)
    _, groups, known, _, _, runtimes, reserved, _, _, _, routes, older, _ = data
    if (current["settings"] != correction.SETTINGS or receipt["training_live_searches"] != 2100 or receipt["observation_live_searches"] != 462
            or old["settings"] != previous.SETTINGS or old_receipt["minimum_caps_verified"] != 17
            or old_receipt["live_finalist_pauses_reproduced"] != 276 or old["reserved_validation_deals"] != reserved
            or current["reserved_validation_deals"] != reserved or receipt["reserved_deals_used"] is not False or old_receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified fixed-budget selectors, retained finalist minima, and original reservation")
    old_cases = {name: {row["seed"]: row for row in group["cases"]} for name, group in old["partitions"].items()}
    staged = {name: {row["seed"]: row for row in archive[name]["cases"]} for name in old_cases}
    observe = {name: {row["seed"]: row for row in section["cases"]} for name, section in older["observed"].items()}
    new_labels = {name: {seed: {str(row["index"]): row["outcomes"][str(CAP)] for row in rows} for seed, rows in cases.items()}
                  for name, cases in known.items() if name not in old_cases}
    full = {**{name: {int(seed): entries for seed, entries in section.items()} for name, section in fixed.items()}, **new_labels}
    cases = {**staged, **{name: {row["seed"]: row for row in entries} for name, entries in groups.items() if name not in staged}}
    results = {**current["folds_out"], **current["observed"]}
    training = {row["seed"] for section in current["folds_out"].values() for row in section["cases"]}
    seen = {row["seed"] for section in current["observed"].values() for row in section["cases"]}
    if (len(training) != 350 or len(seen) != 77 or training & seen or (training | seen) & set(reserved)
            or set(results) != cases.keys() or set(results) != full.keys()
            or any({row["seed"] for row in result["cases"]} != cases[name].keys() or cases[name].keys() != full[name].keys()
                   for name, result in results.items())):
        raise ValueError("the fixed-label, roster and score inputs do not cover the same disjoint 427 pauses")
    return (current, full, cases, runtimes, routes | observe, historical_source, old_cases, reserved), {
        "verified_corrected_finalists": reference, "verified_prior_minima": old_reference,
    }


def _new_minima(seed, case, runtime, outcomes, winners, roster, output, *, audit):
    if not winners:
        return {}
    paused, choices = previous._prepare(case, runtime)
    by_index = {choices[probe.position].index: probe for probe in paused.second}
    if list(by_index) != roster:
        raise ValueError(f"the retained finalist queues changed on {seed}")
    minima = {}
    for index in sorted(winners):
        probe = by_index[index]
        choice = choices[probe.position]
        queue = paused.finalist_continuations[probe.position]
        cap, below, won = _scan_to_win(probe.result, queue, PROBE, CAP)
        expected = outcomes[str(index)]
        _check_result(won, expected)
        if cap != won.generated_nodes + 1 or below.solved:
            raise ValueError(f"the resumed queue did not stop at its first winning limit on {seed}/{index}")
        if audit:
            fixed = _shortest_win(choice.board, expected, CAP, PROBE)
            if (fixed["minimum_nodes"], fixed["one_below_reason"]) != (cap, below.reason):
                raise ValueError(f"the independent fixed-cap minimum differs on {seed}/{index}")
        saved = _arm(seed, won, output, f"index_{index}_minimum.json", cap, PROBE_DEPTH, opening=choice.move)
        minima[str(index)] = {"minimum_nodes": cap, "one_below_reason": below.reason, "source": "new_live_retained_queue", "winning_trace": saved["trace"]}
    return minima


def _archived_minima(source, archived, outcomes, winners, target):
    if winners != set(map(int, archived["minimum_caps"])) or any(not outcomes[str(index)]["solved"] for index in winners):
        raise ValueError(f"the prior minimum inventory changed for {archived['seed']}")
    result = {}
    for index, entry in archived["minimum_caps"].items():
        path, payload = read_file_reference(source, entry["fixed_cap_winning_path"])
        result[index] = {"minimum_nodes": entry["minimum_nodes"], "one_below_reason": entry["one_below_reason"],
                         "source": "previously_verified", "winning_trace": _reference(path, payload, target)}
    return result


def _bounds(incumbent, backup, minima):
    first = minima.get(str(incumbent), {}).get("minimum_nodes")
    second = minima.get(str(backup), {}).get("minimum_nodes")
    if incumbent == backup:
        return {"agreed": True, "incumbent_minimum": first, "alternative_minimum": second}
    ceiling = CAP - first if first is not None else None
    floor = second - PROBE if second is not None else None
    overlap = [floor, ceiling] if floor is not None and ceiling is not None and floor <= ceiling else None
    return {"agreed": False, "incumbent_minimum": first, "alternative_minimum": second,
            "reserve_ceiling_keep_incumbent": ceiling, "reserve_floor_reach_alternative": floor,
            "reserve_interval_for_both": overlap}


def _wins(bounds, reserve):
    if bounds["agreed"]:
        return bounds["incumbent_minimum"] is not None
    ceiling, floor = bounds["reserve_ceiling_keep_incumbent"], bounds["reserve_floor_reach_alternative"]
    return (ceiling is not None and reserve <= ceiling) or (floor is not None and floor <= reserve)


def _audit_boundaries(case, runtime, row, outcomes):
    total = 0
    for name, bounds in row["alternatives"].items():
        if bounds["agreed"]:
            continue
        ceiling, floor = bounds["reserve_ceiling_keep_incumbent"], bounds["reserve_floor_reach_alternative"]
        reserves = set()
        if ceiling is not None:
            reserves.update((ceiling, ceiling + 1))
        if floor is not None:
            reserves.update((floor - 1, floor))
        for reserve in sorted(value for value in reserves if 0 <= value <= REMAINDER):
            paused, choices = previous._prepare(case, runtime)
            by_index = {choices[probe.position].index: probe for probe in paused.second}
            schedule = ((row["current_selected"], CAP - reserve), (row["selectors"][name], PROBE + reserve))
            allocated, expanded, won = paused.spent, paused.expanded, False
            for index, cap in schedule:
                probe = by_index[index]
                budget_growth = cap - PROBE
                allocated += budget_growth
                if budget_growth:
                    result = paused.finalist_continuations[probe.position].resume(cap, on_pause=None)
                else:
                    result = probe.result
                expanded += result.expanded_nodes - probe.result.expanded_nodes
                minimum = row["minimum_caps"].get(str(index), {}).get("minimum_nodes")
                if result.solved != (minimum is not None and cap >= minimum):
                    raise ValueError(f"the fixed-budget live endpoint disagrees on {row['seed']}/{index}/{cap}")
                if result.solved:
                    _check_result(result, outcomes[str(index)])
                    won = True
                    break
            if expanded > allocated or allocated > FALLBACK_NODES or won != _wins(bounds, reserve):
                raise ValueError("the boundary replay did not match the fixed-budget two-queue outcome")
            total += 1
    return total


def _collect(data, output, *, audit):
    report, full, cases, runtimes, routes, old_source, old_cases, _ = data
    target = output / "comparison.json"
    groups, audits = {}, {}
    for name, section in (report["folds_out"] | report["observed"]).items():
        rows, replays = [], 0
        for entry in section["cases"]:
            seed = entry["seed"]
            outcomes = full[name][seed]
            case = cases[name][seed]
            route = routes[name][seed]
            scores = entry["methods"]
            current = scores[CONTROL]
            roster = current["finalists"]
            if len(roster) != 3 or any(scores[key]["finalists"] != roster for key in ALTERNATIVES) or set(map(str, roster)) - outcomes.keys():
                raise ValueError(f"the compared selectors changed the fixed finalist roster on {seed}")
            winners = {index for index in roster if outcomes[str(index)]["solved"]}
            for method in (CONTROL, *ALTERNATIVES):
                result = scores[method]
                if result["covered"] != sorted(winners) or result["outcome"]["solved"] != (result["selected"] in winners):
                    raise ValueError(f"the fixed 910-node outcomes changed on {seed}/{method}")
            if name in old_cases:
                minima = _archived_minima(old_source, old_cases[name][seed], outcomes, winners, target)
            else:
                minima = _new_minima(seed, case, runtimes[name], outcomes, winners, roster, output, audit=audit)
            selectors = {method: scores[method]["selected"] for method in ALTERNATIVES}
            row = {"seed": seed, "finalists": roster, "route": peak._decision(route, peak.BASELINE)[0],
                   "root_won": route["root"]["solved"], "current_selected": current["selected"], "selectors": selectors,
                   "minimum_caps": minima, "alternatives": {method: _bounds(current["selected"], index, minima) for method, index in selectors.items()}}
            if audit:
                replays += _audit_boundaries(case, runtimes[name], row, outcomes)
            rows.append(row)
        groups[name], audits[name] = rows, replays
        print(f"bound fixed-budget minima and split intervals for {len(rows)} deals in {name}", file=sys.stderr, flush=True)
    return groups, audits


def _method_summary(rows, method):
    agreements, disagreement, conflicts, shared = [], [], [], []
    for row in rows:
        bound = row["alternatives"][method]
        if bound["agreed"]:
            agreements.append(row["seed"])
        else:
            disagreement.append(row["seed"])
            if bound["reserve_interval_for_both"] is not None:
                shared.append(row["seed"])
            elif bound["incumbent_minimum"] is not None and bound["alternative_minimum"] is not None:
                conflicts.append(row["seed"])
    aggregate = {"agree": len(agreements), "differ": len(disagreement), "two_winning_queues_fit": shared,
                 "two_winning_queues_exceed_remainder": conflicts}
    for kind in ("model", "routed"):
        # Original-queue outcomes are untouched by any finalist split.
        scope = rows if kind == "model" else [row for row in rows if row["route"] == peak.MODEL]
        present = {row["seed"] for row in scope if row["alternatives"][method]["incumbent_minimum"] is not None}
        gains = [row["seed"] for row in scope if row["alternatives"][method]["incumbent_minimum"] is None
                 and row["alternatives"][method]["alternative_minimum"] is not None]
        relevant = [row for row in scope if row["alternatives"][method]["incumbent_minimum"] is not None
                    or row["alternatives"][method]["alternative_minimum"] is not None]
        safe = []
        # Endpoints have only one queue receiving additional nodes.
        for budget in range(REMAINDER + 1):
            won = {row["seed"] for row in relevant if _wins(row["alternatives"][method], budget)}
            if present < won:
                safe.append((len(won), budget, sorted(won - present)))
        best = min(safe, default=None, key=lambda entry: (-entry[0], entry[1]))
        aggregate[kind] = {"reachable_alternative_gains": sorted(gains), "safe_positive_reserve_count": sum(0 < v[1] < REMAINDER for v in safe),
                           "best_constant_reserve": None if best is None else {"reserve": best[1], "added": best[2]}}
    return aggregate


def _run(proof, historical, output, *, audit=False):
    target = output / "comparison.json"
    data, refs = _inputs(proof, historical, target)
    output.mkdir(parents=True, exist_ok=audit)
    groups, audited = _collect(data, output, audit=audit)
    current, *_, reserved = data
    fitting = [row for name in current["folds_out"] for row in groups[name]]
    observed = [row for name in current["observed"] for row in groups[name]]
    budgets = {name: {method: _method_summary(rows, method) for method in ALTERNATIVES}
               for name, rows in (("training", fitting), ("observed", observed))}
    return {"settings": SETTINGS, "inputs": refs, "groups": groups, "budgets": budgets, "reserved_validation_deals": reserved}, audited


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical terminal budget interval reports")
    report = json.loads(raw)
    proofs = [read_file_reference(comparison, report["inputs"][name]["verification"])[0]
              for name in ("verified_corrected_finalists", "verified_prior_minima")]
    with TemporaryDirectory(dir=comparison.parent.parent) as folder:
        output = Path(folder)
        rebuilt, audits = _run(*proofs, output, audit=True)
        write_json(output / comparison.name, rebuilt)
        traces = {p.relative_to(output) for p in (output / "traces").rglob("*.json")}
        for directory in (comparison.parent, duplicate.parent):
            if {p.relative_to(directory) for p in (directory / "traces").rglob("*.json")} != traces:
                raise ValueError("the minimum trace inventory changed")
        for name in {Path(comparison.name), *traces}:
            path = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent budget or retained trace changed {name}")
    minima = [item for rows in report["groups"].values() for row in rows for item in row["minimum_caps"].values()]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "disjoint_training_and_reservation_verified": True, "aligned_prior_minima": len(minima) - len(traces),
            "new_fixed_and_resumed_minima_reproduced": len(traces), "live_reserve_boundaries_reproduced": audits,
            "matched_deals": sum(map(len, report["groups"].values())), "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--historical-verification", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if bool(args.verification) != bool(args.historical_verification):
        parser.error("--historical-verification is required with --verification only")
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data, _ = _run(args.verification.resolve(), args.historical_verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"corrected finalist budget interval measurement failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
