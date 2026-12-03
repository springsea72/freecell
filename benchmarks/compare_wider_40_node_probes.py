"""Pair broader 40-node probes with the original finalists at the same continuation caps."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_joint_rank_paused_routes as archived_routes
from benchmarks import compare_narrow_window_promotion_partners as partners
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, OpeningBranchResult
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH
from solver import FoundationStats, solve


CONTROL = "current_910"
WIDTH, FINALISTS = 8, 3
EARLIER = partners.history.late.ranks.EARLIER
LATER = partners.PROBE
BASE_CAP = int(partners.CAP)
SCHEDULES = {
    CONTROL: (FINALISTS, BASE_CAP),
    "current_890": (FINALISTS, 890),
    "wider_4": (4, 890),
    "current_870": (FINALISTS, 870),
    "wider_5": (5, 870),
}
PAIRS = {"wider_4": "current_890", "wider_5": "current_870"}
SETTINGS = {
    "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "first_stage_nodes": FIRST_STAGE_NODES,
    "first_probe_nodes": FIRST_PROBE_NODES, "intermediate_nodes": EARLIER, "second_probe_nodes": LATER,
    "second_probe_width": FINALISTS, "shortlist_width": WIDTH,
    "schedules": {method: {"intermediate_width": width, "continuation_cap": cap} for method, (width, cap) in SCHEDULES.items()},
    "paired_controls": PAIRS, "additional_candidates": "remaining_frozen_20_order",
    "intermediate_promotion": "preserve_first_surviving_nomination_then_rank_by_40_node_readout",
    "terminal_choice": "unchanged_joint_40_120", "scope": "historical_and_observed_model_branch_panels",
}


def _plans(proof, target):
    receipt_bytes = proof.read_bytes()
    receipt = json.loads(receipt_bytes)
    source, report_bytes = read_file_reference(proof, receipt["report"])
    report = json.loads(report_bytes)
    evidence = {"report": _reference(source, report_bytes, target), "verification": _reference(proof, receipt_bytes, target)}
    sources = ("historical_joint_comparison", "review_120", "observed_cap_audit")
    if (report["settings"] != partners.SETTINGS or report["reserved_validation_deals"] != partners.cap_audit.pooled.RESERVED
            or receipt["selection_reproduced_before_observation"] is not True or receipt["summary_independently_recounted"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["byte_identical_files"] != 2
            or sum(receipt["independent_first_probe_replays"].values()) != 2000):
        raise ValueError("expected the independently verified historical and observed promotion inventories")
    references = [read_file_reference(source, report["inputs"][key]["verification"])[0] for key in sources]
    return references, [report[key]["cases"] for key in ("historical", "review_8701_8800", "observed_8801_8900")], evidence


def _labels(children, archived):
    positives = [int(index) for index, row in archived.items() if row["solved"]]
    winners = {BASE_CAP: positives}
    for cap in (890, 870):
        winners[cap] = [index for index in positives if solve(children[index], cap, PROBE_DEPTH, collapse_symmetries=True).solved]
    if not set(winners[870]) <= set(winners[890]) <= set(positives):
        raise ValueError("the fixed continuation labels did not remain monotone")
    return winners


def _run(method, choices, model, readout, initial, base_panel, pool, children, fixed_outcomes, labels, root_expanded, *, audit):
    width, cap = SCHEDULES[method]
    wider = method in PAIRS
    indices = [choice.index for choice in choices]
    nominations = pool[:width]
    measured = {}
    search = partners.history.late.ranks._search(
        model, readout, measured, promoted_positions=tuple(indices.index(index) for index in nominations),
        second_probe_nodes=LATER,
    )
    value, torch, _ = model
    allocation = FALLBACK_NODES if wider else FALLBACK_NODES - (BASE_CAP - cap)
    branch = search((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                    fallback_nodes=allocation, intermediate_advance=width if wider else None)
    probes = splits._describe_probes(choices, branch)
    if (any(probes[key] != initial["probes"][key] for key in ("shortlist", "first_attempts"))
            or {str(indices[position]): score for position, score in measured.items()} != initial["updated_20"]):
        raise ValueError("the schedule altered the original shortlist, probes or promotion scores")
    sampled = splits._probes(choices, branch.intermediate)
    sampled_indices = [item["opening_index"] for item in sampled]
    promoted = [item["opening_index"] for item in probes["second_attempts"]]
    if wider:
        if sampled_indices != nominations[:len(sampled_indices)]:
            raise ValueError("the intermediate probes differ from the expanded nominations")
        survivors = [item for item in sampled if item["score"] is not None]
        if survivors:
            leader, *remaining = survivors
            remaining.sort(key=lambda item: (-item["score"], indices.index(item["opening_index"])))
            expected = [item["opening_index"] for item in (leader, *remaining[:FINALISTS - 1])]
            if promoted != expected[:len(promoted)] or (branch.phase == "continuation" and len(promoted) != len(expected)):
                raise ValueError("the second probes differ from the 40-node ranking")
    elif sampled or promoted != base_panel[:len(promoted)]:
        raise ValueError("the cap-matched control did not keep the original panel")
    if branch.chosen is None:
        raise ValueError("the observed schedules must leave a selected queue")
    index, result = indices[branch.chosen], branch.result
    if branch.phase == "continuation":
        spent_before_resume = len(branch.first) * FIRST_PROBE_NODES
        spent_before_resume += len(sampled) * (EARLIER - FIRST_PROBE_NODES)
        spent_before_resume += len(promoted) * (LATER - (EARLIER if wider else FIRST_PROBE_NODES))
        if (branch.limit, branch.spent) != (LATER + allocation - spent_before_resume, allocation) or branch.limit != cap:
            raise ValueError("the selected queue did not keep the planned continuation cap")
        if result.solved != (index in labels[cap]):
            raise ValueError("the continuation disagrees with its fixed-cap label")
    if result.solved and index not in labels[cap]:
        raise ValueError("a probe win must be a fixed-cap win")
    expansions = {indices[item.position]: item.result.expanded_nodes for item in (*branch.first, *branch.intermediate, *branch.second)}
    expansions[index] = result.expanded_nodes
    if sum(expansions.values()) != branch.expanded or branch.expanded > branch.spent or branch.spent > allocation:
        raise ValueError("the schedule did not charge all probe and continuation work")
    if audit and result != solve(children[index], branch.limit, PROBE_DEPTH, collapse_symmetries=True):
        raise ValueError("the selected continuation disagrees with its independent search")
    if method == CONTROL and splits._result_fields(result) != fixed_outcomes[str(index)]:
        raise ValueError("the released branch changed its fixed-cap result")
    opening = choices[branch.chosen].move
    outcome = splits._opening_outcome(OpeningBranchResult(result, opening, branch.phase, branch.spent, branch.limit, branch.expanded),
                                      root_expanded)
    return {"sampled": sampled, "promoted": promoted, "selected": index, "covered": sorted(set(promoted) & set(labels[cap])),
            "outcome": outcome}, result, opening


def _case(case, source, runtime, target, *, recorded=None, duplicate=None, traces=None):
    seed, initial, fixed, baseline, _route, _continued = case
    routing, model, readout = runtime
    if source != partners._coverage(case):
        raise ValueError("the new schedule changed the verified shortlist selection inputs")
    board = FreeCellGame(seed=seed)
    if recorded is not None:
        stats = FoundationStats()
        result = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
        root = splits._first_stage(result, stats.peak_cards, stats.first_peak_expansion)
        if root != baseline["trial"]["first_stage"] or result.expanded_nodes != baseline["trial"]["first_stage_expanded_nodes"]:
            raise ValueError("the fixed search no longer starts from the same first-stage pause")
    choices = partners.single.reps._rightmost_choices(board, *routing._opening_models())
    children = {choice.index: choice.board for choice in choices}
    base = baseline["finalists"]
    nominees = [*base, *(index for index in source["frozen_ranking"] if index not in base)]
    labels = _labels(children, fixed)
    methods = {}
    for method in SCHEDULES:
        arm, result, opening = _run(method, choices, model, readout, initial, base, nominees, children, fixed, labels,
                                    baseline["trial"]["first_stage_expanded_nodes"], audit=recorded is not None)
        if method == CONTROL and (arm["outcome"], arm["selected"]) != (baseline["trial"]["outcome"], baseline["trial"]["probes"]["selected_index"]):
            raise ValueError("the original 5,000-node arm did not reproduce the archived trial")
        if recorded is not None:
            saved = recorded["methods"][method]
            archived_routes._check_trace(target, target, duplicate, seed, method, saved, result, opening, None, traces)
            if result.solved:
                arm["winning_path"] = saved["winning_path"]
        elif result.solved:
            splits._record_path(target.parent, seed, method, arm, result, opening, [])
        methods[method] = arm
    return {"seed": seed, "shortlist": list(children), "nominations_in_order": nominees,
            "winning_by_cap": {str(cap): sorted(winners) for cap, winners in labels.items()}, "methods": methods}


def _summary(rows):
    result = {}
    for method in SCHEDULES:
        arms = [(row["seed"], row["methods"][method]) for row in rows]
        result[method] = {"wins": [seed for seed, arm in arms if arm["outcome"]["solved"]],
                          "coverage": [seed for seed, arm in arms if arm["covered"]],
                          "expanded_nodes": sum(arm["outcome"]["total_expanded_nodes"] for _, arm in arms)}
    comparisons = {}
    for method, matched in PAIRS.items():
        comparisons[method] = {}
        for comparator in (matched, CONTROL):
            delta = {}
            for key in ("wins", "coverage"):
                before, after = set(result[comparator][key]), set(result[method][key])
                delta[key] = {"added": sorted(after - before), "lost": sorted(before - after)}
            comparisons[method][comparator] = delta
    return {"schedules": result, "paired_deltas": comparisons}


def _rows(cases, inventory, runtime, target, name, *, recorded=None, duplicate=None, traces=None):
    previous = [None] * len(cases) if recorded is None else recorded["cases"]
    rows = []
    for case, source, saved in zip(cases, inventory, previous, strict=True):
        rows.append(_case(case, source, runtime, target, recorded=saved, duplicate=duplicate, traces=traces))
        if len(rows) % 25 == 0 or len(rows) == len(cases):
            print(f"measured {name} on {len(rows)}/{len(cases)} pauses", file=sys.stderr, flush=True)
    return {"cases": rows, "summary": _summary(rows)}


def _build(proof, target, *, recorded=None, duplicate=None):
    (historical, review, observed), inventory, evidence = _plans(proof, target)
    runtime, cases, refs = partners._historical(historical, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    traces = set()
    history = _rows(cases, inventory[0], runtime, target, "historical",
                    recorded=None if recorded is None else recorded["historical"], duplicate=duplicate, traces=traces)
    results = history["summary"]
    eligible = [method for method in PAIRS if (pair := results["paired_deltas"][method][CONTROL]["wins"])["added"] and not pair["lost"]]
    policy = min(eligible, key=lambda method: (-len(results["schedules"][method]["wins"]),
                                               results["schedules"][method]["expanded_nodes"], SCHEDULES[method][0]), default=CONTROL)
    lock = {"selected": policy, "historically_eligible": eligible}
    path = target.with_name("selection.json")
    if recorded is None:
        write_json(path, lock)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, recorded["selection"], path.name)
        if json.loads(raw) != lock:
            raise ValueError("the historical selection changed before reading review results")
    print(f"locked {policy}; opening observed deals", file=sys.stderr, flush=True)
    review_cases, review_ref = partners._review(review, target, historical, refs["locked_40_readout"])
    later_runtime, later_cases, observed_ref = partners._observed(observed, target)
    seeds = {case[0] for group in (cases, review_cases, later_cases) for case in group}
    if len(seeds) != len(cases) + len(review_cases) + len(later_cases) or seeds.intersection(partners.cap_audit.pooled.RESERVED):
        raise ValueError("historical, observed and reserved seeds must remain disjoint")
    observed_reports = {}
    for name, group, manifest, models in (
        ("review_8701_8800", review_cases, inventory[1], runtime), ("observed_8801_8900", later_cases, inventory[2], later_runtime),
    ):
        observed_reports[name] = _rows(group, manifest, models, target, name,
                                       recorded=None if recorded is None else recorded[name], duplicate=duplicate, traces=traces)
    if policy == CONTROL:
        qualifies = False
    else:
        pairs = [section["summary"]["paired_deltas"][policy][CONTROL]["wins"] for section in observed_reports.values()]
        qualifies = bool(pairs[-1]["added"] and not any(pair["lost"] for pair in pairs))
    return {
        "settings": SETTINGS, "inputs": {"verified_promotion_comparison": evidence, "review_120": review_ref, "observed_cap_audit": observed_ref},
        "selection": _reference(path, raw, target), "selected": policy,
        "historical": history, **observed_reports, "reserved_validation_deals": partners.cap_audit.pooled.RESERVED,
        "qualifies_for_fresh_validation": qualifies,
    }, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_promotion_comparison"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently replayed trials or trace files differ")
    sizes = {name: len(report[name]["cases"]) for name in ("historical", "review_8701_8800", "observed_8801_8900")}
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "selection_reproduced_before_observation": True,
            "first_stage_pauses_reproduced": sizes, "schedule_trials_reproduced": sum(sizes.values()) * len(SCHEDULES),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 2}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--promotion-verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.promotion_verification is not None:
            target = comparison
            report, _ = _build(args.promotion_verification.resolve(), target)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"wider 40-node probes failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
