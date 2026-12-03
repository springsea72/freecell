"""Compare 40-node triage followed by an 80- or 120-node finalist probe."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_same_pause_score_holdout_successors as fresh_audit
from benchmarks import compare_same_pause_finalist_scores as same
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, OpeningBranchResult
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, search_opening_probes
from solver import FoundationStats, solve


BASELINE, METHODS = same.BASELINE, {"staged_80": 80, "staged_120": 120}
EARLIER, WIDTH, FINALISTS = same.PROBE, same.short.COUNT, 2
CAPS = {
    method: FALLBACK_NODES - OPENING_CANDIDATE_LIMIT * FIRST_PROBE_NODES - WIDTH * (EARLIER - FIRST_PROBE_NODES)
    - FINALISTS * (later - EARLIER) + later for method, later in METHODS.items()
}
GROUPS = (*same.GROUPS, "observed_8901_8950")
SETTINGS = {
    "first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES,
    "first_probe_nodes": FIRST_PROBE_NODES, "shortlist_width": OPENING_CANDIDATE_LIMIT,
    "representative": "rightmost_free_cell", "baseline": BASELINE, "intermediate_nodes": EARLIER,
    "intermediate_width": WIDTH, "second_width": FINALISTS, "intermediate_score": "joint_40",
    "second_score": "frozen", "second_nodes": METHODS, "caps": CAPS,
    "history_gate": "retain_every_baseline_model_win_and_add_one",
    "observed_gate": "retain_every_window_routed_win_and_add_one_across_observed_groups",
}


def _inputs(proof, target):
    cap_source, cap_report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    hold_proof, _ = read_file_reference(cap_source, cap_report["inputs"]["independent_holdout"]["verification"])
    hold_source, hold_report, _ = _archive(hold_proof, target, summary_key="summary_independently_recounted")
    score_proof, _ = read_file_reference(hold_source, hold_report["inputs"]["history_selected_comparison"]["verification"])
    score_source, scores, _ = _archive(score_proof, target, summary_key="summary_independently_recounted")
    short_proof, _ = read_file_reference(score_source, scores["inputs"]["short_probe_comparison"]["verification"])
    partner, review, observed, _, _ = same._inputs(short_proof, target)
    _, latest_runtime, latest_models, _ = fresh_audit._inputs(hold_proof, target)
    receipt = json.loads(proof.read_bytes())
    if (cap_report["settings"] != fresh_audit.SETTINGS or cap_report["source_deals"] != fresh_audit.holdout.DEALS
            or cap_report["reserved_validation_deals"] != fresh_audit.holdout.RESERVED
            or [row["seed"] for row in cap_report["cases"]] != [row["seed"] for row in latest_models]
            or cap_report["summary"] != fresh_audit._summary(cap_report["cases"])
            or receipt["fixed_budget_outcomes_reproduced"] != cap_report["summary"]["shortlist_coordinates"] * len(fresh_audit.BUDGETS)
            or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("the verified independent 50-deal reference and model inventory differ")
    historical_model_proof, _, _ = same.short.wider._plans(partner, target)[0]
    return historical_model_proof, review, observed, scores, latest_runtime, latest_models, hold_report, evidence


def _trial(method, choices, model, readout, root_cost, *, audit):
    value, torch, _ = model
    diagnostics = {}
    promote, intermediate = same._scorers(same.JOINT, model, readout, diagnostics)
    later = METHODS[method]
    search = search_opening_probes(
        (choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
        advance=FINALISTS, second_probe_nodes=later, finalist_score_at=EARLIER, intermediate_advance=WIDTH,
        intermediate_scorer=intermediate, promote_finalists=promote,
    )
    if search.chosen is None:
        raise ValueError("all staged finalists unexpectedly exhausted their queues")
    result, chosen = search.result, choices[search.chosen]
    if search.phase == "continuation" and (search.limit, search.spent) != (CAPS[method], FALLBACK_NODES):
        raise ValueError("the staged search did not charge all probe allocations")
    costs = {a.position: a.result.expanded_nodes for a in (*search.first, *search.intermediate, *search.second)}
    costs[search.chosen] = result.expanded_nodes
    if sum(costs.values()) != search.expanded or search.expanded > search.spent or search.spent > FALLBACK_NODES:
        raise ValueError("the two stages disagree with the shared expansion and allocation totals")
    if audit and solve(chosen.board, search.limit, PROBE_DEPTH, collapse_symmetries=True) != result:
        raise ValueError("the selected continuation differs from its independent fixed-cap search")
    probes = same.short.splits._describe_probes(choices, search)
    mid = same.short.splits._probes(choices, search.intermediate)
    order = sorted((attempt for attempt in mid if attempt["score"] is not None),
                   key=lambda attempt: (-attempt["score"], probes["shortlist"].index(attempt["opening_index"])))
    expected = [attempt["opening_index"] for attempt in order[:FINALISTS]]
    actual = [attempt["opening_index"] for attempt in probes["second_attempts"]]
    if search.phase != "intermediate_probe_win" and actual != (expected[:len(actual)] if search.phase == "second_probe_win" else expected):
        raise ValueError("the later probe did not advance the top two 40-node scores")
    branch = OpeningBranchResult(result, chosen.move, search.phase, search.spent, search.limit, search.expanded)
    outcome = same.short.splits._opening_outcome(branch, root_cost)
    return {"probes": probes, "intermediate_attempts": mid, "outcome": outcome}, same._indexed_scores(probes["shortlist"], diagnostics), result, chosen.move


def _case(runtime, data, anchor, target, *, saved, duplicate, traces):
    routing, model, readout = runtime
    seed, baseline, route, continued = data
    seed_ref, anchor_control, anchor_candidate, scores = anchor
    if seed != seed_ref or any(baseline[key] != anchor_control[key] for key in ("probes", "outcome")):
        raise ValueError("the staged validation no longer uses the verified baseline and matched deal")
    board = FreeCellGame(seed=seed)
    root_expanded = baseline["first_stage_expanded_nodes"]
    if saved is not None:
        stats = FoundationStats()
        root = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
        first = same.short.splits._first_stage(root, stats.peak_cards, stats.first_peak_expansion)
        if (root.expanded_nodes, first) != (root_expanded, baseline["first_stage"]):
            raise ValueError("the independently replayed 3,750-node pause differs from the archive")
    choices = same.short.reps._rightmost_choices(board, *routing._opening_models())
    arms = {BASELINE: {key: baseline[key] for key in ("probes", "outcome")}}
    for method in METHODS:
        arm, measured, result, opening = _trial(method, choices, model, readout, root_expanded, audit=saved is not None)
        original = anchor_candidate["probes"]
        if (any(arm["probes"][key] != original[key] for key in ("shortlist", "first_attempts"))
                or arm["intermediate_attempts"] != original["second_attempts"] or measured != scores):
            raise ValueError("the two finalists must come from the verified same-pause 40-node observations")
        if saved is not None:
            old = saved["methods"][method]
            same.short.paired_routes._check_trace(target, target, duplicate, seed, method, old, result, opening, None, traces)
            if result.solved:
                arm["winning_path"] = old["winning_path"]
        elif result.solved:
            same.short.splits._record_path(target.parent, seed, method, arm, result, opening, [])
        arms[method] = arm
    return {"seed": seed, "route": route, "continued_root_solved": continued, "methods": arms}


def _section(runtime, cases, anchors, target, name, *, base_wins=0, recorded=None, duplicate=None, traces=None):
    old = [None] * len(cases) if recorded is None else recorded["cases"]
    rows = []
    for data, anchor, saved in zip(cases, anchors, old, strict=True):
        rows.append(_case(runtime, data, anchor, target, saved=saved, duplicate=duplicate, traces=traces))
        if len(rows) % 25 == 0 or len(rows) == len(cases):
            print(f"compared staged finalists on {len(rows)}/{len(cases)} {name} pauses", file=sys.stderr, flush=True)
    methods = (BASELINE, *METHODS)
    wins = {method: {row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]} for method in methods}
    routed = {method: {row["seed"] for row in rows if (row["methods"][method]["outcome"]["solved"]
                                                      if row["route"] == same.short.routes.MODEL else row["continued_root_solved"])}
              for method in methods}
    summary = {}
    for method in methods:
        info = {"wins": sorted(wins[method]), "added": sorted(wins[method] - wins[BASELINE]), "lost": sorted(wins[BASELINE] - wins[method]),
                "expanded_nodes": sum(row["methods"][method]["outcome"]["total_expanded_nodes"] for row in rows)}
        if name != "historical":
            info.update(routed_wins=sorted(routed[method]), routed_added=sorted(routed[method] - routed[BASELINE]),
                        routed_lost=sorted(routed[BASELINE] - routed[method]), total_routed_wins=base_wins + len(routed[method]))
        summary[method] = info
    return {"cases": rows, "summary": summary}


def _known(rows):
    return [(row["seed"], row["methods"][same.BASELINE], row["methods"][same.JOINT], row["same_pause_scores"]) for row in rows]


def _build(proof, target, *, recorded=None, duplicate=None):
    hist_proof, review_proof, observed_proof, scores, fresh_runtime, fresh_models, fresh_report, evidence = _inputs(proof, target)
    runtime, historical, refs = same.short.partners._historical(hist_proof, target)
    hist = [(seed, baseline["trial"], route, continued) for seed, _, _, baseline, route, continued in historical]
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    traces = set()
    options = {"duplicate": duplicate, "traces": traces}
    sections = {"historical": _section(runtime, hist, _known(scores["historical"]["cases"]), target, "historical",
                                       recorded=None if recorded is None else recorded["historical"], **options)}
    hist_summary = sections["historical"]["summary"]
    eligible = [method for method in METHODS if hist_summary[method]["added"] and not hist_summary[method]["lost"]]
    lock = {"selected": min(eligible, default=BASELINE, key=lambda method: (-len(hist_summary[method]["wins"]),
                                                                           hist_summary[method]["expanded_nodes"], METHODS[method])),
            "eligible": eligible}
    path = target.with_name("selection.json")
    if recorded is None:
        write_json(path, lock)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, recorded["selection"], path.name)
        if json.loads(raw) != lock:
            raise ValueError("the history-selected rule changed before reviewing the observed groups")
    print(f"locked {lock['selected']}; opening observed deals", file=sys.stderr, flush=True)
    review_cases, _ = same.short.partners._review(review_proof, target, hist_proof, refs["locked_40_readout"])
    review = [(seed, baseline["trial"], route, continued) for seed, _, _, baseline, route, continued in review_cases]
    old_model, recent, first_wins, _, _ = same.short._observed(observed_proof, target)
    hold = fresh_audit.holdout
    latest = [(row["seed"], row["methods"][hold.CONTROL], same.short.routes.MODEL, False) for row in fresh_models]
    latest_anchors = [(row["seed"], row["methods"][hold.CONTROL], row["methods"][hold.CANDIDATE], row["diagnostics"][hold.CANDIDATE])
                      for row in fresh_models]
    latest_other_wins = sum(row["methods"][hold.CONTROL]["outcome"]["solved"] for row in fresh_report["cases"]
                            if row["methods"][hold.CONTROL]["route"] != same.short.routes.MODEL)
    used = {case[0] for group in (hist, review, recent, latest) for case in group}
    if len(used) != len(hist) + len(review) + len(recent) + len(latest) or used.intersection(hold.RESERVED):
        raise ValueError("the historical and observed pause cohorts overlap the next reservation")
    for name, model, group, anchors, base_wins in (
        ("review_8701_8800", runtime, review, _known(scores["review_8701_8800"]["cases"]), 0),
        ("observed_8801_8900", old_model, recent, _known(scores["observed_8801_8900"]["cases"]), first_wins),
        ("observed_8901_8950", fresh_runtime, latest, latest_anchors, latest_other_wins),
    ):
        sections[name] = _section(model, group, anchors, target, name, base_wins=base_wins,
                                  recorded=None if recorded is None else recorded[name], **options)
    chosen = lock["selected"]
    actual = [sections[name]["summary"][chosen] for name in GROUPS[1:]]
    qualifies = any(info["routed_added"] for info in actual) and not any(info["routed_lost"] for info in actual)
    return {"inputs": {"verified_fresh_shortlist_audit": evidence}, "settings": SETTINGS, "selection": _reference(path, raw, target),
            "selected": chosen, **sections, "reserved_validation_deals": hold.RESERVED, "qualifies_for_fresh_validation": qualifies}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical staged comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_fresh_shortlist_audit"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently replayed branch budgets, outcomes or saved paths differ")
    counts = {section: len(report[section]["cases"]) for section in GROUPS}
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "selection_reproduced_before_observation": True, "first_stage_pauses_reproduced": counts,
            "staged_trials_reproduced": sum(counts.values()) * len(METHODS),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 2}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"staged finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
