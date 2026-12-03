"""Choose a fixed pause-routing window on observed deals, then review it unchanged."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, tail_peak_improved


WINDOWS = (250, 1000, 1500, 2000, 2500, 3000)
BASELINE = routes.SETTINGS["tail_expansions"]
SELECTION_DEALS = splits.DEALS
REVIEW_DEALS = [seed for seed in routes.DEALS if seed not in SELECTION_DEALS]
RESERVED = routes.RESERVED
SETTINGS = {"source_routing": routes.SETTINGS, "windows": list(WINDOWS), "baseline_window": BASELINE,
            "rank_by": ["fewest_lost_wins", "most_new_wins", "fewest_expanded_nodes", "shortest_window"],
            "selection_deals": SELECTION_DEALS, "review_deals": REVIEW_DEALS}


def _inputs(verification, target):
    source, archive, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    recent_proof, _ = read_file_reference(source, archive["inputs"]["recent_budget_holdout"]["verification"])
    routing, paused, first_wins, refs = routes._inputs(recent_proof, source)
    branches = archive["cases"]
    if (archive["inputs"] != refs or archive["settings"] != routes.SETTINGS or archive["source_deals"] != routes.DEALS
            or archive["reserved_validation_deals"] != RESERVED or archive["first_stage_winning_seeds"] != first_wins
            or archive["summary"] != routes._summary(branches, first_wins)
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["source_deals_checked"] != len(routes.DEALS) or receipt["actual_window_routes_matched"] != len(paused)
            or receipt["route_trials_reproduced"] != len(paused) * len(routes.ROUTES)):
        raise ValueError("expected the independently verified two-route archive and untouched reservation")
    by_seed = {}
    for (_, seed, control), branch in zip(paused, branches, strict=True):
        if branch["seed"] != seed or branch["selected_route"] != control["route"] or set(branch["routes"]) != set(routes.ROUTES):
            raise ValueError("a paused case or its actual route differs from the verified controls")
        routes._check_trials(branch["routes"], control)
        by_seed[seed] = branch["routes"]

    rows = []
    for cohort in ("observed_budget_splits", "recent_budget_holdout"):
        _, raw = read_file_reference(source, refs[cohort]["report"])
        for row in json.loads(raw)["cases"]:
            seed, control = row["seed"], row["methods"][splits.CONTROL]
            if seed in by_seed:
                stage = control["first_stage"]
                peak, first_peak = (None if stage[key] == "None" else int(stage[key])
                                    for key in ("peak_foundation_cards", "first_peak_expansion"))
                expanded = control["first_stage_expanded_nodes"]
                if (peak is not None and peak < 0) or (first_peak is not None and not 0 <= first_peak <= expanded):
                    raise ValueError("invalid peak or pause coordinates")
                pause = peak, first_peak, expanded
                methods = by_seed[seed]
            else:
                if control["route"] != "first_stage" or control["outcome"]["solved"] != (seed in first_wins):
                    raise ValueError("a completed first stage differs from the archived route inventory")
                pause, methods = None, {"first_stage": control}
            rows.append({"seed": seed, "pause": pause, "routes": methods, "observed_route": control["route"]})
    if [row["seed"] for row in rows] != SELECTION_DEALS + REVIEW_DEALS:
        raise ValueError("the selection and review deals differ from the frozen archive order")
    return routing, source, rows, {"route_comparison": evidence}


def _apply(row, window):
    pause = row["pause"]
    if pause is None:
        return "first_stage"
    return routes.CONTINUE if tail_peak_improved(*pause, tail_expansions=window) else routes.MODEL


def _measure(rows, windows):
    baseline_wins = {row["seed"] for row in rows if row["routes"][row["observed_route"]]["outcome"]["solved"]}
    baseline_nodes = sum(row["routes"][row["observed_route"]]["outcome"]["total_expanded_nodes"] for row in rows)
    methods, decisions = {}, {row["seed"]: {} for row in rows if row["pause"] is not None}
    for window in windows:
        key = str(window)
        wins, changes, counts, expansions = set(), [], Counter(), 0
        for row in rows:
            seed, route = row["seed"], _apply(row, window)
            if seed in decisions:
                decisions[seed][key] = route
            if route != row["observed_route"]:
                changes.append(seed)
            outcome = row["routes"][route]["outcome"]
            if outcome["solved"]:
                wins.add(seed)
            expansions += outcome["total_expanded_nodes"]
            counts[route] += 1
        if window == BASELINE and (changes or wins != baseline_wins or expansions != baseline_nodes):
            raise ValueError("the original window did not reproduce the actual archived routes")
        methods[key] = {"winning_seeds": sorted(wins), "total_expanded_nodes": expansions, "route_counts": dict(counts),
                        "paired_vs_baseline": _paired(wins, baseline_wins), "changed_route_seeds": changes,
                        "expanded_nodes_delta": expansions - baseline_nodes}
    return {"deals": [row["seed"] for row in rows], "methods": methods,
            "paused_decisions": [{"seed": seed, "routes": selected} for seed, selected in decisions.items()]}


def _selection_order(selection):
    def key(window):
        method = selection["methods"][str(window)]
        paired = method["paired_vs_baseline"]
        return len(paired["control_only"]), -len(paired["candidate_only"]), method["total_expanded_nodes"], window

    return sorted(WINDOWS, key=key)


def run(verification, output):
    output = output.resolve()
    _, _, rows, refs = _inputs(verification, output / "comparison.json")
    selection = _measure(rows[:len(SELECTION_DEALS)], WINDOWS)
    order = _selection_order(selection)
    candidate = order[0]
    review = _measure(rows[len(SELECTION_DEALS):], (BASELINE,) if candidate == BASELINE else (BASELINE, candidate))
    output.mkdir(parents=True, exist_ok=False)
    return {"inputs": refs, "settings": SETTINGS, "reserved_validation_deals": RESERVED,
            "selection_order": order, "candidate_window": candidate, "selection": selection, "review": review}


def _audit_section(section, rows, windows):
    if (section["deals"] != [row["seed"] for row in rows] or set(section["methods"]) != set(map(str, windows))
            or [record["seed"] for record in section["paused_decisions"]] != [row["seed"] for row in rows if row["pause"] is not None]
            or any(record["routes"].keys() != section["methods"].keys() for record in section["paused_decisions"])):
        raise ValueError("the reviewed seeds or window decisions differ")
    pause_choices = {record["seed"]: record["routes"] for record in section["paused_decisions"]}
    controls = {row["seed"]: row["routes"][row["observed_route"]]["outcome"] for row in rows}
    baseline_wins = {seed for seed, outcome in controls.items() if outcome["solved"]}
    baseline_nodes = sum(outcome["total_expanded_nodes"] for outcome in controls.values())
    baseline_routes = Counter(row["observed_route"] for row in rows)
    for key, method in section["methods"].items():
        cutoff = int(key)
        gained, lost, changed, delta = set(), set(), [], 0
        counts = baseline_routes.copy()
        for row in rows:
            if row["pause"] is None:
                continue
            seed, previous = row["seed"], row["observed_route"]
            peak, first_peak, expanded = row["pause"]
            continued = peak is not None and peak > 0 and first_peak is not None and first_peak > expanded - cutoff
            expected = routes.CONTINUE if continued else routes.MODEL
            if pause_choices[seed][key] != expected or (cutoff == BASELINE and expected != previous):
                raise ValueError("a recorded window disagrees with the first peak and root pause")
            if expected == previous:
                continue
            changed.append(seed)
            counts[previous] -= 1
            counts[expected] += 1
            outcome, control = row["routes"][expected]["outcome"], controls[seed]
            delta += outcome["total_expanded_nodes"] - control["total_expanded_nodes"]
            if outcome["solved"] and seed not in baseline_wins:
                gained.add(seed)
            elif not outcome["solved"] and seed in baseline_wins:
                lost.add(seed)
        expected = {"winning_seeds": sorted((baseline_wins - lost) | gained), "total_expanded_nodes": baseline_nodes + delta,
                    "route_counts": {route: count for route, count in counts.items() if count},
                    "paired_vs_baseline": {"both": sorted(baseline_wins - lost),
                                           "candidate_only": sorted(gained), "control_only": sorted(lost)},
                    "changed_route_seeds": changed, "expanded_nodes_delta": delta}
        if method != expected:
            raise ValueError("the paired wins, routing changes or expansions do not match the archived route outcomes")


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical independent window reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["route_comparison"]["verification"])
    routing, source, rows, refs = _inputs(proof, comparison)
    if report["inputs"] != refs or report["settings"] != SETTINGS or report["reserved_validation_deals"] != RESERVED:
        raise ValueError("the window specification, inputs or unused seeds changed")
    selection, review = report["selection"], report["review"]
    _audit_section(selection, rows[:len(SELECTION_DEALS)], WINDOWS)
    order = _selection_order(selection)
    candidate = order[0]
    if report["selection_order"] != order or report["candidate_window"] != candidate:
        raise ValueError("the frozen window was not selected from the earlier cohort")
    _audit_section(review, rows[len(SELECTION_DEALS):], (BASELINE,) if candidate == BASELINE else (BASELINE, candidate))
    key = str(candidate)
    changed = set(selection["methods"][key]["changed_route_seeds"] + review["methods"][key]["changed_route_seeds"])
    decided = {entry["seed"]: entry["routes"][key] for cohort in (selection, review) for entry in cohort["paused_decisions"]}
    decision = partial(tail_peak_improved, tail_expansions=candidate)
    cited_paths = set()
    for row in rows:
        seed = row["seed"]
        if seed not in changed:
            continue
        trial = row["routes"][decided[seed]]
        result, opening = splits._audit_trial(FreeCellGame(seed=seed), trial, routing, FIRST_STAGE_NODES, should_continue=decision)
        if result.solved:
            path, payload = read_file_reference(source, trial["winning_path"])
            if json.loads(payload)["moves"] != splits._path_moves(result, opening):
                raise ValueError("a changed winning decision did not reproduce its archived move list")
            cited_paths.add(path.resolve())
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "selection_cases_checked": len(SELECTION_DEALS) * len(WINDOWS),
            "review_cases_checked": len(REVIEW_DEALS) * len(review["methods"]),
            "candidate_route_switches_replayed": len(changed), "changed_winning_paths_replayed": len(cited_paths)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8101–8250 paused route comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paused route window calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
