"""Compare two promotion partners with the frozen 20-node leader and search budget fixed."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_single_score_holdout_successors as cap_audit
from benchmarks import compare_historical_third_slot_finalists as history
from benchmarks import compare_single_score_finalists as single
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_probe_search import score_joint_opening_finalists


CONTROL, LEARNED_FIRST, FROZEN_FIRST, WORST_RANK, RANK_SUM = METHODS = (
    "current", "learned_then_frozen", "frozen_then_learned", "worst_rank", "rank_sum",
)
PROBE, CAP, STAGE = history.PROBE, cap_audit.CAP, history.labels.STAGE
PANEL = "archived_finalists"
SETTINGS = {
    "scope": "choose_two_partners_with_frozen_leader", "candidate_rule": history.SETTINGS["candidate_rule"],
    "methods": list(METHODS), "protected_slots": [1], "first_stage_nodes": history.late.FIRST_STAGE_NODES,
    "fallback_nodes": history.late.FALLBACK_NODES, "first_probe_nodes": int(STAGE),
    "terminal_probe_nodes": PROBE, "terminal_cap": int(CAP), "terminal_scoring": "unchanged_joint_40_and_120",
    "coverage_gate": "retain_all_original_covered_deals_and_cover_at_least_one_more",
    "replay_gate": "retain_all_original_winning_deals_and_win_at_least_one_more",
    "review_after_historical_selection": True,
    "rank_tie": "learned_rank_then_shortlist_order", "nomination_collision": "second_head_chooses_its_next_available_queue",
}


def _panels(shortlist, frozen, learned):
    positions = dict(zip(shortlist, range(len(shortlist)), strict=True))
    if {str(index) for index in frozen} != learned.keys() or len(frozen) < 3:
        raise ValueError("at least three pending queues scored by both heads are required")
    frozen_order = sorted(frozen, key=lambda index: (-frozen[index], positions[index]))
    leader, *frozen_partners = frozen_order
    learned_partners = sorted(frozen_partners, key=lambda index: (-learned[str(index)], positions[index]))
    frozen_pick, learned_pick = frozen_partners[0], learned_partners[0]
    frozen_ranks = {index: rank for rank, index in enumerate(frozen_partners, 1)}
    learned_ranks = {index: rank for rank, index in enumerate(learned_partners, 1)}
    joint = score_joint_opening_finalists(
        [positions[index] for index in frozen_partners],
        [learned[str(index)] for index in frozen_partners],
        [frozen[index] for index in frozen_partners],
    )
    joint_scores = dict(zip(frozen_partners, joint, strict=True))
    joint_order = sorted(frozen_partners, key=joint_scores.__getitem__, reverse=True)
    rank_sum = sorted(frozen_partners, key=lambda index: (
        frozen_ranks[index] + learned_ranks[index], learned_ranks[index], positions[index]))
    return {
        CONTROL: [leader, *learned_partners[:2]],
        LEARNED_FIRST: [leader, learned_pick, next(index for index in frozen_partners if index != learned_pick)],
        FROZEN_FIRST: [leader, frozen_pick, next(index for index in learned_partners if index != frozen_pick)],
        WORST_RANK: [leader, *joint_order[:2]],
        RANK_SUM: [leader, *rank_sum[:2]],
    }


def _coverage(case):
    seed, initial, labels, baseline, route, continued = case
    probes = initial["probes"]
    frozen = {item["opening_index"]: item["score"] for item in probes["first_attempts"] if item["score"] is not None}
    panels = _panels(probes["shortlist"], frozen, initial["updated_20"])
    if panels[CONTROL] != baseline["finalists"] or set(labels) != set(map(str, probes["shortlist"])):
        raise ValueError("the two scores or fixed-cap labels differ from the archived shortlist")
    winners = {int(index) for index, result in labels.items() if result["solved"]}
    return {"seed": seed, "route": route, "continued_root_solved": continued, "shortlist": probes["shortlist"],
            "frozen_ranking": sorted(frozen, key=lambda index: (-frozen[index], probes["shortlist"].index(index))),
            "learned_ranking": sorted(frozen, key=lambda index: (-initial["updated_20"][str(index)], probes["shortlist"].index(index))),
            "winning_indices": sorted(winners), "panels": {method: {"finalists": panel, "covered": sorted(winners.intersection(panel))}
                                                            for method, panel in panels.items()}}


def _historical(proof, target):
    routing, model, readout, batches, refs = single._history_inputs(proof, target)
    cases = [(seed, initial, fixed, panels[PANEL], route, continued)
             for seed, initial, fixed, panels, route, continued in batches]
    if len(cases) != 199 or not all(8101 <= case[0] <= 8700 for case in cases):
        raise ValueError("expected all 199 historical pauses")
    return (routing, model, readout), cases, refs


def _review(proof, target, historical, readout_ref):
    batches, evidence = single._review_inputs(proof, target, readout_ref)
    source, report, _ = _archive(historical, target, summary_key="summary_independently_recounted")
    fit, _ = read_file_reference(source, report["inputs"]["third_promotion_fit"]["report"])
    labels_proof, _ = read_file_reference(fit, json.loads(fit.read_bytes())["inputs"]["extended_labels"]["verification"])
    label_source, archive, *_ = history.trained._inputs(labels_proof, target)
    partition = archive["review"]
    groups = history.trained._partition_labels(label_source, [partition["labels"]], partition)
    if list(groups) != [case[0] for case in batches] or len(groups) != 38:
        raise ValueError("the review labels do not cover the 38 archived pauses")
    cases = []
    for seed, initial, _, panels, route, continued in batches:
        labels = {str(row["index"]): {key: value for key, value in row["outcome"].items() if key != "trace"} for row in groups[seed]}
        cases.append((seed, initial, labels, panels[PANEL], route, continued))
    return cases, evidence


def _observed(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    latest_proof, _ = read_file_reference(source, report["inputs"]["pooled_holdout"]["verification"])
    routing, model, readout, model_cases, refs = cap_audit._inputs(latest_proof, target)
    receipt, scanned = json.loads(proof.read_bytes()), report["cases"]
    if (report["settings"] != cap_audit.SETTINGS or report["inputs"] != refs
            or report["summary"] != cap_audit._summary(scanned) or report["source_deals"] != cap_audit.pooled.POOLED
            or report["reserved_validation_deals"] != cap_audit.pooled.RESERVED
            or receipt["fixed_budget_outcomes_reproduced"] != sum(len(row["successors"]) for row in scanned) * 2
            or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected both observed cohorts and their verified 910-node labels")
    cases = []
    for (_, archived), row in zip(model_cases, scanned, strict=True):
        trial = archived["methods"][cap_audit.first.CONTROL]
        seed = archived["seed"]
        if row["seed"] != seed or row["shortlist"] != trial["probes"]["shortlist"] or (
            row["finalists"] != [item["opening_index"] for item in trial["probes"]["second_attempts"]]
        ):
            raise ValueError("the observed finalists differ from the fixed-cap scan")
        fixed = {str(item["index"]): {key: value for key, value in item["outcomes"][CAP].items() if key != "trace"}
                 for item in row["successors"]}
        initial = {**trial, "seed": seed, "updated_20": archived["diagnostics"][cap_audit.first.CONTROL]["updated_20"]}
        cases.append((seed, initial, fixed, {"finalists": row["finalists"], "trial": trial}, trial["route"], None))
    return (routing, model, readout), cases, evidence


def _coverage_summary(rows):
    baseline = {row["seed"] for row in rows if row["panels"][CONTROL]["covered"]}
    result = {}
    for method in METHODS:
        covered = {row["seed"] for row in rows if row["panels"][method]["covered"]}
        result[method] = {"covered": sorted(covered), "added": sorted(covered - baseline), "lost": sorted(baseline - covered),
                          "changed_panels": [row["seed"] for row in rows if row["panels"][method]["finalists"] !=
                                             row["panels"][CONTROL]["finalists"]]}
    return result


def _check_scores(model, cases, rows):
    for (seed, initial, _, _, _, _), row in zip(cases, rows, strict=True):
        shortlist = row["shortlist"]
        board = FreeCellGame(seed=seed)
        observations = history.late.pauses._pauses(history.late.pauses._children(board, shortlist), shortlist, model,
                                                  independent=True, probe_limits=(int(STAGE),), finalist_readout=model[2][STAGE])[STAGE]
        frozen = {}
        learned = {}
        for attempt, measured in zip(initial["probes"]["first_attempts"], observations, strict=True):
            index = attempt["opening_index"]
            if (index != measured["opening_index"] or attempt["pause_source"] != measured["pause_source"]
                    or attempt["expanded_nodes"] != measured["expanded_nodes"] or attempt["reason"] != measured["reason"]):
                raise ValueError(f"seed {seed}: independent 20-node search differs")
            if measured["frozen"] is not None:
                if (not isclose(attempt["score"], measured["frozen"], rel_tol=0, abs_tol=1e-6)
                        or not isclose(initial["updated_20"][str(index)], measured["learned"], rel_tol=0, abs_tol=1e-6)):
                    raise ValueError(f"seed {seed}: independent 20-node scores differ")
                frozen[index] = measured["frozen"]
                learned[str(index)] = measured["learned"]
        if _panels(shortlist, frozen, learned) != {method: row["panels"][method]["finalists"] for method in METHODS}:
            raise ValueError(f"seed {seed}: independent scores change the archived nomination")
    return sum(len(row["shortlist"]) for row in rows)


def _replay(target, runtime, cases, rows, methods, *, saved=None, duplicate=None, traces=None):
    result = {}
    for method in methods:
        outcomes = []
        previous = [None] * len(cases) if saved is None else saved[method]
        for (seed, initial, fixed, baseline, _, _), row, recorded in zip(cases, rows, previous, strict=True):
            panel = row["panels"][method]["finalists"]
            if method == CONTROL or panel == baseline["finalists"]:
                outcomes.append({"seed": seed, "new_trial": None, **single._outcome(baseline)})
                continue
            arm = history.late._arm(FreeCellGame(seed=seed), target, *runtime, initial, method, panel, None, fixed, PROBE,
                                    saved=None if recorded is None else recorded["new_trial"], duplicate=duplicate, traces=traces)
            outcomes.append({"seed": seed, "new_trial": arm, **single._outcome(arm)})
        result[method] = outcomes
    return result


def _replay_summary(replayed):
    baseline = {row["seed"] for row in replayed[CONTROL] if row["solved"]}
    result = {}
    for method, rows in replayed.items():
        wins = {row["seed"] for row in rows if row["solved"]}
        result[method] = {"winning_seeds": sorted(wins), "added": sorted(wins - baseline), "lost": sorted(baseline - wins),
                          "expanded_nodes": sum(row["total_expanded_nodes"] for row in rows),
                          "new_searches": sum(row["new_trial"] is not None for row in rows)}
    return result


def _build(historical, review, observed, target, *, recorded=None, duplicate=None):
    runtime, cases, refs = _historical(historical, target)
    historical_rows = [_coverage(case) for case in cases]
    coverage = _coverage_summary(historical_rows)
    eligible = [method for method in METHODS[1:] if coverage[method]["added"] and not coverage[method]["lost"]]
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    traces, score_audits = set(), {}
    replayed = _replay(target, runtime, cases, historical_rows, (CONTROL, *eligible),
                       saved=None if recorded is None else recorded["historical"]["replayed"], duplicate=duplicate, traces=traces)
    summary = _replay_summary(replayed)
    selected = min((method for method in eligible if summary[method]["added"] and not summary[method]["lost"]),
                   key=lambda method: (-len(summary[method]["added"]), summary[method]["expanded_nodes"], METHODS.index(method)),
                   default=CONTROL)
    lock = {"eligible_for_search": eligible, "historical_search_summary": summary, "selected": selected}
    path = target.with_name("selection.json")
    if recorded is None:
        write_json(path, lock)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, recorded["selection"], path.name)
        if json.loads(raw) != lock:
            raise ValueError("the historical promotion selection differs before observation")
        score_audits["historical"] = _check_scores(runtime[1], cases, historical_rows)
    print(f"locked {selected}; live replayed historical promotion contenders: {eligible}", file=sys.stderr, flush=True)
    review_cases, review_ref = _review(review, target, historical, refs["locked_40_readout"])
    live_runtime, live_cases, observed_ref = _observed(observed, target)
    used = {case[0] for group in (cases, review_cases, live_cases) for case in group}
    if len(used) != len(cases) + len(review_cases) + len(live_cases) or used.intersection(cap_audit.pooled.RESERVED):
        raise ValueError("historical, observed and reserved deals must remain disjoint")
    sections = {}
    for name, inputs, group in (("review_8701_8800", runtime, review_cases), ("observed_8801_8900", live_runtime, live_cases)):
        rows = [_coverage(case) for case in group]
        arms = (CONTROL,) if selected == CONTROL else (CONTROL, selected)
        trials = _replay(target, inputs, group, rows, arms,
                         saved=None if recorded is None else recorded[name]["replayed"], duplicate=duplicate, traces=traces)
        sections[name] = {"cases": rows, "coverage": _coverage_summary(rows), "replayed": trials, "search_summary": _replay_summary(trials)}
        if recorded is not None:
            score_audits[name] = _check_scores(inputs[1], group, rows)
    observed_summary = sections["observed_8801_8900"]["search_summary"][selected]
    review_losses = sections["review_8701_8800"]["search_summary"][selected]["lost"]
    return {
        "settings": SETTINGS, "inputs": {**refs, "review_120": review_ref, "observed_cap_audit": observed_ref},
        "selection": _reference(path, raw, target), "selected": selected,
        "historical": {"cases": historical_rows, "coverage": coverage, "replayed": replayed, "search_summary": summary},
        **sections, "reserved_validation_deals": cap_audit.pooled.RESERVED,
        "qualifies_for_fresh_validation": bool(observed_summary["added"] and not observed_summary["lost"] and not review_losses),
    }, traces, score_audits


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical promotion comparisons")
    report = json.loads(raw)
    historical, review, observed = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                                    for key in ("historical_joint_comparison", "review_120", "observed_cap_audit"))
    rebuilt, traces, audited = _build(historical, review, observed, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently recomputed promotion decisions or track of winners differs")
    groups = ("historical", "review_8701_8800", "observed_8801_8900")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "selection_reproduced_before_observation": True, "reservation_disjointness_verified": True,
            "independent_first_probe_replays": audited,
            "changed_panels_reproduced": {name: sum(row["new_searches"] for row in report[name]["search_summary"].values()) for name in groups},
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 2}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--history-verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--review-verification", type=Path)
    parser.add_argument("--observed-cap-verification", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.compare_to is None and (args.review_verification is None or args.observed_cap_verification is None)
            or args.compare_to is not None and (args.review_verification is not None or args.observed_cap_verification is not None)):
        parser.error("supply both observational proofs for generation, or --compare-to for verification")
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            report, _, _ = _build(args.history_verification.resolve(), args.review_verification.resolve(),
                                  args.observed_cap_verification.resolve(), target)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"promotion-partner comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
