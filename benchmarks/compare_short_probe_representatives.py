"""Measure new winning budgets and compare short probes with fixed free-cell representatives."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_opening_finalist_joint_holdout_successors as minimum
from benchmarks import analyze_single_score_failed_openings as failed
from benchmarks import compare_joint_rank_paused_routes as paired_routes
from benchmarks import compare_wider_40_node_probes as wider
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, OpeningBranchResult
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve


partners = wider.partners
reps, splits, routes, ranks = partners.single.reps, wider.splits, failed.paired.routes, partners.history.late.ranks
BASELINE, COUNT = "right_120", 3
METHODS = {BASELINE: ("right", 120), "right_40": ("right", 40), "left_40": ("left", 40),
           "right_60": ("right", 60), "left_60": ("left", 60)}
CAPS = {method: FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - COUNT) * FIRST_PROBE_NODES - (COUNT - 1) * probe
        for method, (_, probe) in METHODS.items()}
BOUND = FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - 1) * FIRST_PROBE_NODES
SETTINGS = {
    "first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES,
    "first_probe_nodes": FIRST_PROBE_NODES, "shortlist_width": OPENING_CANDIDATE_LIMIT, "finalists": COUNT,
    "best_single_queue_cap_after_first_probes": BOUND, "caps": CAPS,
    "methods": {name: {"representative": side, "terminal_probe": nodes,
                       "terminal_selection": "learned_40" if nodes == 40 else "joint_40_and_frozen_terminal"}
                for name, (side, nodes) in METHODS.items()},
    "history_gate": "keep_all_baseline_wins_and_add_one", "observation_gate": "keep_all_existing_routed_wins_and_add_one",
}


def _bounds(report, recorded=None):
    outcomes = []
    for row in report["cases"]:
        seed = row["seed"]
        if seed not in report["summary"]["newly_recoverable_seeds"]:
            continue
        coordinates = {}
        for _, child, info in failed.scan._coordinates(seed):
            index = str(info["index"])
            outcome = row["successors"][info["index"] - 1]["outcomes"][failed.FULL]
            if outcome["solved"]:
                bound = None if recorded is None else recorded[str(seed)][index]["minimum_nodes"]
                coordinates[index] = minimum._shortest_win(child, outcome, int(failed.FULL), int(failed.CAP), recorded=bound)
        outcomes.append({"seed": seed, "coordinates": coordinates,
                         "best_minimum": min(item["minimum_nodes"] for item in coordinates.values()),
                         "within_first_probe_budget": [int(index) for index, item in coordinates.items() if item["minimum_nodes"] <= BOUND]})
    return outcomes


def _observed(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    receipt = json.loads(proof.read_bytes())
    if (report["settings"] != failed.SETTINGS or report["reserved_validation_deals"] != failed.paired.pooled.RESERVED
            or receipt["fixed_budget_outcomes_reproduced"] != 2 * sum(len(row["successors"]) for row in report["cases"])
            or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the verified full scan of both fixed budgets")
    dual_proof, _ = read_file_reference(source, report["inputs"]["dual_route_comparison"]["verification"])
    archived, runtime, failures, _, _, _ = failed._inputs(dual_proof, target)
    dual = json.loads(archived.read_bytes())
    if report["source_deals"] != [row["seed"] for row in failures]:
        raise ValueError("the exact-minimum audit requires the verified failed-deal inventory")
    cases = [(row["seed"], row["routes"][routes.MODEL], row["selected_route"], row["routes"][routes.CONTINUE]["outcome"]["solved"])
             for row in dual["cases"]]
    return runtime, cases, dual["summary"]["first_stage_wins"], report, evidence


def _trial(method, choices, model, readout, root_expanded, *, audit):
    _, probe = METHODS[method]
    if probe == 40:
        heads = ranks.heads
        run = partial(heads._search(model, heads.LEARNED_FINAL, {}, finalist_readout=readout),
                      advance=COUNT, second_probe_nodes=probe)
    else:
        run = ranks._search(model, readout, {}, second_probe_nodes=probe)
    value, torch, _ = model
    result = run((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch))
    if result.chosen is None:
        raise ValueError("a short schedule unexpectedly exhausted every nominated queue")
    if result.phase == "continuation" and (result.limit, result.spent) != (CAPS[method], FALLBACK_NODES):
        raise ValueError("the continuation does not use the shared fallback budget")
    chosen = choices[result.chosen]
    if audit and solve(chosen.board, result.limit, PROBE_DEPTH, collapse_symmetries=True) != result.result:
        raise ValueError("a finalist continuation differs from its independent fixed-cap search")
    probes = splits._describe_probes(choices, result)
    costs = {attempt.position: attempt.result.expanded_nodes for attempt in (*result.first, *result.second)}
    costs[result.chosen] = result.result.expanded_nodes
    if sum(costs.values()) != result.expanded or result.expanded > result.spent or result.spent > FALLBACK_NODES:
        raise ValueError("the spent budget did not account for all opening searches")
    outcome = splits._opening_outcome(OpeningBranchResult(result.result, chosen.move, result.phase, result.spent, result.limit,
                                                         result.expanded), root_expanded)
    return {"probes": probes, "outcome": outcome}, result.result, chosen.move


def _case(runtime, case, target, *, saved, duplicate, traces):
    seed, baseline, route, continued = case
    board = FreeCellGame(seed=seed)
    routing, model, readout = runtime
    root_expanded = baseline["first_stage_expanded_nodes"]
    if saved is not None:
        stats = FoundationStats()
        root = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
        if (root.expanded_nodes, splits._first_stage(root, stats.peak_cards, stats.first_peak_expansion)) != (
            root_expanded, baseline["first_stage"]
        ):
            raise ValueError("the independent first stage differs from the archived pause")
    models = routing._opening_models()
    choices = {"right": reps._rightmost_choices(board, *models), "left": reps._leftmost_choices(board, *models)}
    if [choice.symmetry_class for choice in choices["right"]] != [choice.symmetry_class for choice in choices["left"]]:
        raise ValueError("changing the free-cell representative altered the shortlisted classes")
    methods = {}
    for name, (side, _) in METHODS.items():
        arm, result, opening = _trial(name, choices[side], model, readout, root_expanded, audit=saved is not None)
        if name == BASELINE and any(arm[key] != baseline[key] for key in ("probes", "outcome")):
            raise ValueError("the released schedule did not reproduce the archived trial")
        if saved is not None:
            archived = saved["methods"][name]
            paired_routes._check_trace(target, target, duplicate, seed, name, archived, result, opening, None, traces)
            if result.solved:
                arm["winning_path"] = archived["winning_path"]
        elif result.solved:
            splits._record_path(target.parent, seed, name, arm, result, opening, [])
        methods[name] = arm
    return {"seed": seed, "route": route, "continued_root_solved": continued, "methods": methods}


def _rows(runtime, cases, target, name, *, saved, duplicate, traces):
    old = [None] * len(cases) if saved is None else saved["cases"]
    rows = []
    for case, archived in zip(cases, old, strict=True):
        rows.append(_case(runtime, case, target, saved=archived, duplicate=duplicate, traces=traces))
        if len(rows) % 25 == 0 or len(rows) == len(cases):
            print(f"compared short schedules on {len(rows)}/{len(cases)} {name} pauses", file=sys.stderr, flush=True)
    return rows


def _summary(rows):
    wins = {method: {row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]} for method in METHODS}
    actual = {method: {row["seed"] for row in rows if (row["methods"][method]["outcome"]["solved"] if row["route"] == routes.MODEL
                                                       else row["continued_root_solved"])} for method in METHODS}
    return {method: {"wins": sorted(wins[method]), "added": sorted(wins[method] - wins[BASELINE]),
                     "lost": sorted(wins[BASELINE] - wins[method]), "routed_wins": sorted(actual[method]),
                     "routed_added": sorted(actual[method] - actual[BASELINE]), "routed_lost": sorted(actual[BASELINE] - actual[method]),
                     "expanded_nodes": sum(row["methods"][method]["outcome"]["total_expanded_nodes"] for row in rows)}
            for method in METHODS}


def _build(partner_proof, scan_proof, target, *, recorded=None, duplicate=None):
    (historical_proof, review_proof, _), _, evidence = wider._plans(partner_proof, target)
    historical_model, hist, refs = partners._historical(historical_proof, target)
    historical = [(seed, baseline["trial"], route, continued) for seed, _, _, baseline, route, continued in hist]
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    traces = set()
    rows = _rows(historical_model, historical, target, "historical", saved=None if recorded is None else recorded["historical"],
                 duplicate=duplicate, traces=traces)
    summary = _summary(rows)
    eligible = [method for method, item in summary.items() if item["added"] and not item["lost"]]
    selected = min(eligible, default=BASELINE, key=lambda method: (-len(summary[method]["wins"]), summary[method]["expanded_nodes"], method))
    lock = {"eligible": eligible, "selected": selected}
    path = target.with_name("selection.json")
    if recorded is None:
        write_json(path, lock)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, recorded["selection"], path.name)
        if json.loads(raw) != lock:
            raise ValueError("the historical choice differs before reading observed deals")
    print(f"locked {selected}; opening observed protocols", file=sys.stderr, flush=True)
    review, review_ref = partners._review(review_proof, target, historical_proof, refs["locked_40_readout"])
    recent_model, recent, first_wins, scan, scan_ref = _observed(scan_proof, target)
    prior_bounds = None if recorded is None else {str(row["seed"]): row["coordinates"] for row in recorded["budget_minima"]}
    bounds = _bounds(scan, prior_bounds)
    review = [(seed, baseline["trial"], route, continued) for seed, _, _, baseline, route, continued in review]
    used = {case[0] for group in (historical, review, recent) for case in group}
    if len(used) != len(historical) + len(review) + len(recent) or used.intersection(failed.paired.pooled.RESERVED):
        raise ValueError("the historical and observation deals overlap each other or fresh validation")
    sections = {}
    for name, cases, model in (("review_8701_8800", review, historical_model), ("observed_8801_8900", recent, recent_model)):
        group = _rows(model, cases, target, name, saved=None if recorded is None else recorded[name], duplicate=duplicate, traces=traces)
        sections[name] = {"cases": group, "summary": _summary(group)}
    qualify = bool(sections["observed_8801_8900"]["summary"][selected]["routed_added"] and not any(
        section["summary"][selected]["routed_lost"] for section in sections.values()))
    return {"inputs": {"promotion_comparison": evidence, "review_120": review_ref, "all_openings": scan_ref},
            "settings": SETTINGS, "selection": _reference(path, raw, target), "selected": selected, "budget_minima": bounds,
            "historical": {"cases": rows, "summary": summary}, **sections, "observed_first_stage_wins": first_wins,
            "reserved_validation_deals": failed.paired.pooled.RESERVED, "qualifies_for_fresh_validation": qualify}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical representative comparisons")
    report = json.loads(raw)
    partner, scan = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                     for key in ("promotion_comparison", "all_openings"))
    rebuilt, traces = _build(partner, scan, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently reproduced minimum budgets, paired trials or winning traces differ")
    counts = {name: len(report[name]["cases"]) for name in ("historical", "review_8701_8800", "observed_8801_8900")}
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "selection_reproduced_before_observation": True, "first_stage_pauses_reproduced": counts,
            "schedule_trials_reproduced": sum(counts.values()) * len(METHODS),
            "minimum_caps_verified": sum(len(row["coordinates"]) for row in report["budget_minima"]),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 2}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--promotion-verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--scan-verification", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.promotion_verification is None) != (args.scan_verification is None):
        parser.error("supply both input verifications when generating the comparison")
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.promotion_verification is not None:
            target = comparison
            result, _ = _build(args.promotion_verification.resolve(), args.scan_verification.resolve(), target)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"short-probe representative comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
