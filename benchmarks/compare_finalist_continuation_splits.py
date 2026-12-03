"""Spend the same terminal budget on two finalists when verified scores disagree."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_pause_changes as change
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks.analyze_opening_finalist_joint_holdout_successors import _shortest_win
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import solve


current, staged = change.current, change.staged
CONTROL, SCOPE = current.CONTROL, change.expanded.EIGHT
ALTERNATIVES = (change.JOINT, change.CORRECTION)
PROBE, CAP = int(change.LATE), change.CAP
PROBE_COST = OPENING_CANDIDATE_LIMIT * FIRST_PROBE_NODES + staged.WIDTH * (PROBE - FIRST_PROBE_NODES)
REMAINDER = FALLBACK_NODES - PROBE_COST
RESERVES = (100, 200, 350, 500, 650, 750)
SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES,
            "shortlist_width": OPENING_CANDIDATE_LIMIT, "probe_limit": PROBE, "finalists": staged.WIDTH,
            "probe_cost": PROBE_COST, "continuation_remainder": REMAINDER, "control_cap": CAP,
            "alternatives": list(ALTERNATIVES), "fixed_alternate_reserves": list(RESERVES),
            "allocation": "continue_current_first_then_try_alternate_on_failure_with_full_current_cap_on_agreement",
            "historical_scan": "all_positive_integer_splits_with_control_wins_retained_then_maximize_added_wins_then_smaller_reserve",
            "observation_gate": "retain_all_current_routed_wins_and_add_one"}


def _inputs(proof, target):
    path, change_report, evidence = _archive(proof, target, summary_key="lock_reproduced_before_observation")
    receipt = json.loads(proof.read_bytes())
    expected = {scope: {method: 276 for method in (change.CORRECTION, change.JOINT)} for scope in change.SCOPES}
    trials = {scope: {method: counts["trials"] for method, counts in methods.items()}
              for scope, methods in receipt["live_opening_branches"].items()}
    if (change_report["settings"] != change.SETTINGS or trials != expected or receipt["reserved_deals_used"] is not False
            or CAP != PROBE + REMAINDER):
        raise ValueError("expected verified pause-change scoring and the original 910-node budget")
    expanded, expanded_raw = read_file_reference(path, change_report["inputs"]["expanded_training"]["report"])
    previous = json.loads(expanded_raw)
    budget, budget_raw = read_file_reference(expanded, previous["inputs"]["current_budget"]["report"])
    fixed, fixed_raw = read_file_reference(budget, json.loads(budget_raw)["inputs"]["outcomes"])
    labels, labels_raw = read_file_reference(expanded, previous["inputs"]["finalist_labels"]["labels"])
    staged_ref = json.loads(labels_raw)["inputs"]["staged_comparison"]
    staged_proof, _ = read_file_reference(labels, staged_ref["verification"])
    _, archive, archive_refs = _archive(staged_proof, target, summary_key="summary_independently_recounted")
    if archive["settings"] != staged.SETTINGS or archive["reserved_validation_deals"] != change_report["reserved_validation_deals"]:
        raise ValueError("staged controls or reserved deals disagree with the verified correction study")
    refs = {"pause_changes": evidence, "staged_comparison": archive_refs, "fixed_outcomes": _reference(fixed, fixed_raw, target)}
    return change_report, archive, fixed, json.loads(fixed_raw), staged_proof, refs


def _minima(seed, children, fixed_path, fixed, target, *, recorded):
    result = {}
    for key, outcome in fixed.items():
        if outcome["solved"]:
            trace, raw = read_file_reference(fixed_path, outcome["trace"])
            child, _ = children[int(key)]
            known = None if recorded is None else recorded[key]["minimum_nodes"]
            result[key] = {**_shortest_win(child, outcome, CAP, PROBE, recorded=known),
                           "fixed_cap_winning_path": _reference(trace, raw, target)}
    if recorded is not None and result != recorded:
        raise ValueError(f"seed {seed} changed its minimum success limits or trace references")
    return result


def _plans(rows, methods):
    selected = rows[CONTROL]
    return {name: [(selected, CAP)] if name == CONTROL or selected == rows[alternative]
            else [(selected, CAP - reserve), (rows[alternative], PROBE + reserve)]
            for name, (alternative, reserve) in methods.items()}


def _prepare(archive, runtime):
    routing, model, previous = runtime
    value, torch, _ = model
    seed = archive["seed"]
    choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
    search = ranks._search(model, previous, {}, second_probe_nodes=PROBE)
    paused = search((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                    pause_at_finalists=True)
    base = archive["methods"][staged.BASELINE]["probes"]
    if ((paused.phase, paused.limit, paused.spent) != ("finalist_pause", PROBE, PROBE_COST)
            or [choice.index for choice in choices] != base["shortlist"]
            or [choices[attempt.position].index for attempt in paused.second] != [row["opening_index"] for row in base["second_attempts"]]
            or choices[paused.chosen].index != base["selected_index"]):
        raise ValueError(f"live finalist pause changed the original shortlist or selector for {seed}")
    return paused, choices


def _replay(archive, runtime, plans, recorded):
    paused, choices = _prepare(archive, runtime)
    if paused.expanded != recorded["probe_expansions"]:
        raise ValueError("actual pre-continuation expansions differ from the verified control")
    requested = defaultdict(set)
    for name, plan in plans.items():
        applied = recorded["trials"][name]["attempts"]
        for index, cap in plan[:len(applied)]:
            requested[index].add(cap)
    profiles = {}
    for probe in paused.second:
        index = choices[probe.position].index
        if index not in requested:
            continue
        queue = paused.finalist_continuations[probe.position]
        result = probe.result
        for cap in sorted(requested[index]):
            if result.reason == "max_nodes_exceeded":
                result = queue.resume(cap, on_pause=None)
            profiles[index, cap] = _result_fields(result)
    return profiles


def _confirm_chronology(case, runtime, row, selected, methods):
    plan = _plans(row["selectors"], {selected: methods[selected]})[selected]
    if len(plan) == 1:
        return False
    paused, choices = _prepare(case, runtime)
    queues = {choices[position].index: queue for position, queue in paused.finalist_continuations.items()}
    attempts = []
    for index, cap in plan:
        result = queues[index].resume(cap, on_pause=None)
        _check_result(result, row["searches"][f"{index}/{cap}"])
        attempts.append({"index": index, "cap": cap})
        if result.solved:
            break
    if attempts != row["trials"][selected]["attempts"]:
        raise ValueError("the locked schedule did not reproduce its real attempt order")
    return True


def _measure(row, archive, fixed, methods, *, runtime=None, recorded=None):
    plans = _plans(row["selectors"], methods)
    cache = _replay(archive, runtime, plans, recorded) if runtime is not None else {}
    trials, applied = {}, {}
    for name, plan in plans.items():
        attempts, allocated, expanded = [], PROBE_COST, row["probe_expansions"]
        for index, cap in plan:
            if (index, cap) not in cache:
                child, _ = row["children"][index]
                if runtime is not None:
                    raise ValueError("independent live replay needed an unrecorded continuation")
                cache[index, cap] = _result_fields(solve(child, cap, PROBE_DEPTH, collapse_symmetries=True))
            result = cache[index, cap]
            minimum = row["minimum_caps"].get(str(index))
            if (result["solved"] != (minimum is not None and cap >= minimum["minimum_nodes"])
                    or cap == CAP and result != {key: item for key, item in fixed[str(index)].items() if key != "trace"}):
                raise ValueError(f"solver outcome differs from verified labels for {row['seed']}/{index}/{cap}")
            if result["solved"] and result != {key: item for key, item in fixed[str(index)].items() if key != "trace"}:
                raise ValueError("a lower-budget victory changed the verified full-cap path")
            allocated += cap - PROBE
            expanded += result["expanded_nodes"] - row["probe_expansions_by_index"][index]
            if expanded > allocated or allocated > FALLBACK_NODES:
                raise ValueError("two continuations exceeded the original shared budget")
            attempts.append({"index": index, "cap": cap})
            applied[f"{index}/{cap}"] = result
            if result["solved"]:
                break
        trials[name] = {"attempts": attempts, "allocation": allocated, "expanded": expanded, "solved": result["solved"],
                        "winning_index": index if result["solved"] else None}
    return {key: val for key, val in row.items() if key != "children"} | {"trials": trials, "searches": applied}


def _case(archive, prediction, fixed_path, fixed, target, recorded):
    seed = archive["seed"]
    control = archive["methods"][staged.BASELINE]
    probes = control["probes"]
    entries = probes["second_attempts"]
    finalists = [item["opening_index"] for item in entries]
    selectors = {name: prediction["methods"][name]["selected"] for name in (CONTROL, *ALTERNATIVES)}
    if (len(set(finalists)) != staged.WIDTH or set(finalists) != set(map(int, fixed))
            or selectors[CONTROL] != probes["selected_index"] or not set(selectors.values()) <= set(finalists)):
        raise ValueError(f"the verified scorer selection is outside the original panel for {seed}")
    children = pauses._children(FreeCellGame(seed=seed), finalists)
    minima = _minima(seed, children, fixed_path, fixed, target, recorded=None if recorded is None else recorded["minimum_caps"])
    expansions = {item["opening_index"]: item["expanded_nodes"] for item in entries}
    costs = {item["opening_index"]: item["expanded_nodes"] for item in probes["first_attempts"]} | expansions
    return {"seed": seed, "route": archive["route"], "continued_root_solved": archive["continued_root_solved"], "finalists": finalists,
            "selectors": selectors, "minimum_caps": minima, "children": children,
            "probe_expansions": sum(costs.values()), "probe_expansions_by_index": expansions}


def _predicted_win(row, alternative, reserve):
    primary, backup = (row["selectors"][method] for method in (CONTROL, alternative))
    minima = {int(index): item["minimum_nodes"] for index, item in row["minimum_caps"].items()}
    return (minima.get(primary, CAP + 1) <= (CAP if primary == backup else CAP - reserve)
            or primary != backup and minima.get(backup, CAP + 1) <= PROBE + reserve)


def _historical_splits(rows):
    base = {row["seed"] for row in rows if _predicted_win(row, ALTERNATIVES[0], 0)}
    best, safe = {}, {}
    # Rows without a winnable finalist cannot affect the paired victory set.
    relevant = [row for row in rows if row["minimum_caps"]]
    for alternative in ALTERNATIVES:
        for reserve in range(1, REMAINDER):
            victories = {row["seed"] for row in relevant if _predicted_win(row, alternative, reserve)}
            if base < victories:
                safe.setdefault(alternative, []).append(reserve)
                if alternative not in best or len(victories) > best[alternative]["wins"]:
                    best[alternative] = {"reserve": reserve, "wins": len(victories)}
    return best, safe


def _summary(rows, methods):
    route = staged.same.short.routes.MODEL
    wins = {name: {row["seed"] for row in rows if row["trials"][name]["solved"]} for name in methods}
    routed = {name: {row["seed"] for row in rows if (row["seed"] in wins[name] if row["route"] == route else row["continued_root_solved"])}
              for name in methods}
    return {name: {"wins": sorted(wins[name]), "added": sorted(wins[name] - wins[CONTROL]), "lost": sorted(wins[CONTROL] - wins[name]),
                   "routed_added": sorted(routed[name] - routed[CONTROL]), "routed_lost": sorted(routed[CONTROL] - routed[name]),
                   "two_queues_run": sum(len(row["trials"][name]["attempts"]) > 1 for row in rows)} for name in methods}


def _capacity(rows):
    counts = {}
    for method in ALTERNATIVES:
        different = [row for row in rows if row["selectors"][method] != row["selectors"][CONTROL]]
        both, primary, alternate = [], [], []
        for row in different:
            minima = row["minimum_caps"]
            left, right = (minima.get(str(row["selectors"][key])) for key in (CONTROL, method))
            if left and right and left["minimum_nodes"] + right["minimum_nodes"] <= CAP + PROBE:
                both.append(row["seed"])
            if left:
                primary.append(row["seed"])
            if right:
                alternate.append(row["seed"])
        counts[method] = {"disagreements": len(different), "current_can_win": primary, "alternate_can_win": alternate,
                          "both_minima_fit_shared_cap": both}
    return counts


def _run(proof, output, *, recorded=None, chronological=None):
    target = output / "comparison.json"
    changes, archive, fixed_path, fixed, staged_proof, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=recorded is not None)
    runtimes = {} if recorded is None else {name: entry[0] for name, entry in current.labels._cases(staged_proof, target)[0].items()}
    methods = {CONTROL: (CONTROL, 0), **{f"{method}_{reserve}": (method, reserve) for method in ALTERNATIVES for reserve in RESERVES}}
    sections = {}
    for name in staged.GROUPS:
        cases = archive[name]["cases"]
        preds = changes["historical"] if name == "historical" else changes["observed"][name]
        by_seed = {row["seed"]: row for row in recorded["partitions"][name]["cases"]} if recorded is not None else {}
        if {str(row["seed"]) for row in cases} != fixed[name].keys() or preds[SCOPE]["predictions"].keys() != fixed[name].keys():
            raise ValueError(f"verified deal coverage differs for {name}")
        evidence = [_case(row, preds[SCOPE]["predictions"][str(row["seed"])], fixed_path, fixed[name][str(row["seed"])], target,
                          by_seed.get(row["seed"])) for row in cases]
        if name == "historical":
            optimal, eligible_reserves = _historical_splits(evidence)
            for alternative, choice in optimal.items():
                reserve = choice["reserve"]
                methods.setdefault(f"{alternative}_{reserve}", (alternative, reserve))
        rows = []
        for count, (row, case) in enumerate(zip(evidence, cases, strict=True), 1):
            result = _measure(row, case, fixed[name][str(row["seed"])], methods, runtime=runtimes.get(name), recorded=by_seed.get(row["seed"]))
            rows.append(result)
            if count % 25 == 0 or count == len(cases):
                print(f"measured two-queue schedules for {count}/{len(cases)} {name} deals", file=sys.stderr, flush=True)
        summary = _summary(rows, methods)
        sections[name] = {"cases": rows, "summary": summary, "capacity": _capacity(rows)}
        if name == "historical":
            eligible = [method for method in methods if summary[method]["added"] and not summary[method]["lost"]]
            selected = min(eligible, default=CONTROL, key=lambda method: (-len(summary[method]["added"]), methods[method][1]))
            lock = output / "selection.json"
            write_json(lock, {"selected": selected, "eligible": eligible, "methods": methods,
                              "all_eligible_alternate_reserves_by_scorer": eligible_reserves, "best_alternate_reserve_by_scorer": optimal})
            refs["selection"] = _reference(lock, lock.read_bytes(), target)
            print(f"locked {selected}; opening observed schedules", file=sys.stderr, flush=True)
        if chronological is not None:
            chronological[name] = sum(_confirm_chronology(case, runtimes[name], row, selected, methods)
                                      for case, row in zip(cases, rows, strict=True))
    outcomes = [sections[name]["summary"][selected] for name in staged.GROUPS[1:]]
    return {"inputs": refs, "settings": SETTINGS, "methods": methods, "selected": selected, "partitions": sections,
            "qualifies_for_fresh_validation": any(row["routed_added"] for row in outcomes) and not any(row["routed_lost"] for row in outcomes),
            "reserved_validation_deals": archive["reserved_validation_deals"]}


def _verify(comparison, copy, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, copy) or raw != copy.read_bytes():
        raise ValueError("expected two independent byte-identical split reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["pause_changes"]["verification"])
    lock, contents = read_file_reference(comparison, report["inputs"]["selection"])
    twin = copy.with_name(lock.name)
    if same_file_path(lock, twin) or twin.read_bytes() != contents:
        raise ValueError("expected a separate duplicate split lock")
    chronological = {}
    with TemporaryDirectory(dir=comparison.parent.parent) as name:
        location = Path(name)
        rebuilt = _run(proof, location, recorded=report, chronological=chronological)
        reconstructed = location / comparison.name
        write_json(reconstructed, rebuilt)
        if reconstructed.read_bytes() != raw or (location / lock.name).read_bytes() != contents:
            raise ValueError("reused live finalist queues did not reproduce the independent fixed searches or lock")
    rows = [row for section in report["partitions"].values() for row in section["cases"]]
    return {"report": _reference(comparison, raw, target), "selection": _reference(lock, contents, target),
            "byte_identical_reproduction": True, "lock_reproduced_before_observation": True,
            "live_finalist_pauses_reproduced": len(rows), "minimum_caps_verified": sum(len(row["minimum_caps"]) for row in rows),
            "distinct_terminal_results_reproduced": sum(len(row["searches"]) for row in rows),
            "policy_configurations_reproduced": sum(len(row["trials"]) for row in rows),
            "second_queue_attempts_reproduced": sum(len(trial["attempts"]) == 2 for row in rows for trial in row["trials"].values()),
            "locked_disagreements_replayed_in_order": chronological,
            "reserved_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verification", type=Path)
    group.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            report = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"finalist continuation split comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
