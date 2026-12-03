"""Lock a finalist score margin on historical deals and audit it on observed deals."""

import argparse
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_single_score_holdout_successors as successors
from benchmarks import compare_single_score_finalist_holdout as holdout
from benchmarks import compare_single_score_finalist_replication as pooled
from benchmarks import compare_single_score_finalists as single
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import score_joint_opening_finalists


JOINT, EARLY = holdout.CONTROL, holdout.CANDIDATE
EARLIER, LATER = str(holdout.ranks.EARLIER), str(holdout.PROBE)
PANEL = "archived_finalists"
MARGINS = {"gate_one_third": 1 / 3, "gate_one_half": 1 / 2, "gate_two_thirds": 2 / 3,
           "gate_three_quarters": 3 / 4, "gate_four_fifths": 4 / 5}
METHODS = (JOINT, EARLY, *MARGINS)
SETTINGS = {
    **holdout.SETTINGS, "scope": "historical_margin_selection_then_observed_replay",
    "methods": list(METHODS), "overrides": MARGINS, "observed_panel_scope": PANEL,
    "decision": "40_node_support_share_strictly_exceeds_threshold",
    "support": "positive_pair_gap_divided_by_pending_panel_score_range_for_each_readout",
    "history_gate": "retain_all_joint_wins_and_add_a_win",
    "lock_order": ["added_wins_descending", "total_expanded_nodes_ascending", "threshold_descending"],
    "observed_gate": "retain_8701_8800_routed_wins_and_retain_all_8801_8900_wins_and_add_a_win",
}


@dataclass
class Case:
    seed: int
    route: str
    continued_solved: bool | None
    joint_archive: Path
    early_archive: Path
    joint: dict
    early: dict
    observations: dict
    rankings: dict


def _relative_gap(scores, preferred, other):
    spread = max(scores) - min(scores)
    return max(0.0, scores[preferred] - scores[other]) / spread if spread else 0.0


def _preference(positions, earlier, later, joint):
    first = sorted(range(len(positions)), key=lambda n: (-earlier[n], positions[n]))[0]
    shared = sorted(range(len(positions)), key=lambda n: (-joint[n], positions[n]))[0]
    if first == shared:
        return None
    early_gap = _relative_gap(earlier, first, shared)
    late_gap = _relative_gap(later, shared, first)
    return {"score_40_support": early_gap, "score_120_support": late_gap,
            "score_40_share": early_gap / (early_gap + late_gap) if early_gap + late_gap else 0.0}


def _overrides(preference, threshold):
    return preference is not None and preference["score_40_share"] > threshold


def _combine(threshold, positions, earlier, later):
    joint = score_joint_opening_finalists(positions, earlier, later)
    return earlier if _overrides(_preference(positions, earlier, later, joint), threshold) else joint


def _panel_cases(rows, joint_rows, single_source, joint_source, *, review=False):
    for row, comparison in zip(rows, joint_rows, strict=True):
        if row["seed"] != comparison["seed"]:
            raise ValueError("the two controls have different deal inventories")
        panel = row["panels"][PANEL]
        baseline = comparison["panels"][PANEL]
        if review:
            baseline = {**baseline["probes"][LATER], "finalists": baseline["finalists"]}
        alternative = panel["alternatives"][EARLY]
        if (panel["finalists"] != baseline["finalists"] or panel["joint_control"] != single._outcome(baseline)
                or any(baseline[key] != alternative[key] for key in ("rankings", "observations"))):
            raise ValueError("the scorer comparison does not have identical promoted queues and pauses")
        yield Case(row["seed"], row["recorded_route"], row["recorded_continuation_solved"], joint_source, single_source,
                   baseline["trial"], alternative["trial"], baseline["observations"], baseline["rankings"])


def _history(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    receipt = json.loads(proof.read_bytes())
    history_proof, _ = read_file_reference(source, report["inputs"]["historical_joint_comparison"]["verification"])
    joint_source, joint, _ = _archive(history_proof, target, summary_key="summary_independently_recounted")
    routing, model, readout, cases, refs = single._history_inputs(history_proof, target)
    rows = report["historical"]["cases"]
    seeds = [row["seed"] for row in rows]
    if (report["settings"] != single.SETTINGS or report["historical"]["summary"] != single._summary(rows, single.METHODS)
            or len(seeds) != 199 or seeds != [case[0] for case in cases] or seeds != sorted(set(seeds))
            or seeds[0] < 8101 or seeds[-1] > 8700
            or receipt["historical_trials_reproduced"] != len(single.METHODS) * sum(len(row["panels"]) for row in rows)
            or receipt["selection_reproduced_before_observation"] is not True):
        raise ValueError("expected the independently verified historical panels and single-score readout")
    return (source, report, evidence, refs["locked_40_readout"], (routing, model, readout),
            list(_panel_cases(rows, joint["cases"], source, joint_source)))


def _observation(single_source, single_report, readout, target):
    earlier_proof, _ = read_file_reference(single_source, single_report["inputs"]["observation_joint_comparison"]["verification"])
    joint_source, joint, evidence = _archive(earlier_proof, target, summary_key="summary_independently_recounted")
    single._review_inputs(earlier_proof, target, readout)
    observed = single_report["observation"]
    rows = observed["cases"]
    if (observed["summary"] != single._summary(rows, (EARLY,)) or len(rows) != 38
            or not all(8701 <= row["seed"] <= 8800 for row in rows)):
        raise ValueError("the earlier observed comparison differs from the verified ordinary panels")
    return list(_panel_cases(rows, joint["cases"], single_source, joint_source, review=True)), evidence


def _independent(proof, target):
    routing, model, readout, model_cases, refs = successors._inputs(proof, target)
    source, report, _ = _archive(proof, target, summary_key="pooled_summary_independently_recounted")
    previous_source, raw = read_file_reference(source, report["inputs"]["first_holdout"]["report"])
    archived_models = {row["seed"]: path for path, row in model_cases}
    cases = []
    for path, rows in ((previous_source, json.loads(raw)["cases"]), (source, report["cases"])):
        for row in rows:
            joint, early = (row["methods"][method] for method in (JOINT, EARLY))
            if joint["route"] == holdout.routes.MODEL and archived_models[row["seed"]] != path:
                raise ValueError("the observed model route came from a different archive")
            record = row["diagnostics"][JOINT]
            cases.append(Case(row["seed"], joint["route"], None, path, path, joint, early,
                              record["observations"], record["rankings"]))
    if [case.seed for case in cases] != pooled.POOLED:
        raise ValueError("expected the two previously observed independent cohorts")
    return cases, (routing, model, readout), refs["pooled_holdout"]


def _diagnose(case):
    if case.joint["route"] != holdout.routes.MODEL or case.joint["outcome"]["opening_probe_phase"] != "continuation":
        if case.joint != case.early:
            raise ValueError("a finalist scorer changed a deal outside the terminal continuation")
        return None
    shortlist = case.joint["probes"]["shortlist"]
    pending = case.rankings["joint"]
    positions = [shortlist.index(index) for index in pending]
    scores = []
    for stage, field in ((EARLIER, "learned"), (LATER, "frozen")):
        stage_scores = {row["opening_index"]: row[field] for row in case.observations[stage]}
        scores.append([stage_scores[index] for index in pending])
    joint_scores = score_joint_opening_finalists(positions, *scores)
    if (not pending or pending[0] != case.joint["probes"]["selected_index"]
            or case.rankings[EARLIER][0] != case.early["probes"]["selected_index"]
            or joint_scores != list(range(-1, -len(pending) - 1, -1))):
        raise ValueError("the archived selection differs from the pending finalist scores")
    return _preference(positions, *scores, joint_scores)


def _arm(case, preference, method):
    return EARLY if method == EARLY or (method in MARGINS and _overrides(preference, MARGINS[method])) else JOINT


def _row(case, preference, methods):
    outcomes = {}
    for method in methods:
        arm = _arm(case, preference, method)
        trial = case.early if arm == EARLY else case.joint
        outcome = trial["outcome"]
        outcomes[method] = {"arm": arm, "selected_index": trial.get("probes", {}).get("selected_index"),
                            "solved": outcome["solved"], "expanded_nodes": outcome["total_expanded_nodes"]}
    return {"seed": case.seed, "recorded_route": case.route, "recorded_continuation_solved": case.continued_solved,
            "preference": preference, "methods": outcomes}


def _summary(rows, methods):
    baseline = {row["seed"] for row in rows if row["methods"][JOINT]["solved"]}
    summary = {}
    for method in methods:
        wins = {row["seed"] for row in rows if row["methods"][method]["solved"]}
        result = {"winning_seeds": sorted(wins), "added": sorted(wins - baseline), "lost": sorted(baseline - wins),
                  "expanded_nodes": sum(row["methods"][method]["expanded_nodes"] for row in rows),
                  "changed_seeds": [row["seed"] for row in rows if row["methods"][method]["selected_index"] !=
                                    row["methods"][JOINT]["selected_index"]]}
        if rows[0]["recorded_continuation_solved"] is not None:
            result["routed_winning_seeds"] = [row["seed"] for row in rows if (
                row["methods"][method]["solved"] if row["recorded_route"] == holdout.routes.MODEL
                else row["recorded_continuation_solved"])]
        summary[method] = result
    return summary


def _lock(summary):
    eligible = [method for method in MARGINS if summary[method]["added"] and not summary[method]["lost"]]
    selected = min(eligible, default=JOINT, key=lambda method: (
        -len(summary[method]["added"]), summary[method]["expanded_nodes"], -MARGINS[method]))
    return {"eligible": eligible, "selected": selected, "threshold": MARGINS.get(selected), "historical_summary": summary}


def _audit(cases, model_inputs, method, *, force_model=False):
    routing, model, readout = model_inputs
    trace_count = 0
    for case in cases:
        arm = _arm(case, _diagnose(case), method)
        source, trial = (case.early_archive, case.early) if arm == EARLY else (case.joint_archive, case.joint)
        combiner = partial(_combine, MARGINS[method]) if method in MARGINS else score_joint_opening_finalists
        search = holdout.ranks._search(model, readout, {}, second_probe_nodes=holdout.PROBE, combine_finalist_scores=combiner)
        probes = trial.get("probes")
        promoted = None if probes is None else [item["opening_index"] for item in probes["second_attempts"]]
        result, opening = holdout.splits._audit_trial(
            FreeCellGame(seed=case.seed), trial, routing, FIRST_STAGE_NODES,
            should_continue=single.reps.DECISION if force_model else None, run_probes=search,
            advance=holdout.ranks.three.COUNT, second_probe_nodes=holdout.PROBE, get_choices=single.reps._rightmost_choices,
            promoted_opening_indices=promoted,
        )
        if result.solved:
            path, raw = read_file_reference(source, trial["winning_path"])
            outcome = trial["outcome"]
            if json.loads(raw)["moves"] != holdout.splits._path_moves(result, opening):
                raise ValueError("the guarded scorer chose a different archived winning path")
            _replay_winner(path, case.seed, outcome["node_limit"], outcome["search_start_step"], outcome)
            trace_count += 1
    return {"trials": len(cases), "winning_paths_replayed": trace_count}


def _build(history_proof, pooled_proof, target, *, recorded=None, duplicate=None):
    source, prior, history_evidence, readout, historical_models, cases = _history(history_proof, target)
    rows = [_row(case, _diagnose(case), METHODS) for case in cases]
    history = {"cases": rows, "summary": _summary(rows, METHODS)}
    lock = _lock(history["summary"])
    lock_path = target.with_name("selection.json")
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
        write_json(lock_path, lock)
        raw = lock_path.read_bytes()
    else:
        lock_path, raw = _reproduction_file(target, duplicate, recorded["selection"], lock_path.name)
        if json.loads(raw) != lock:
            raise ValueError("the historical lock was not reproduced before reading observed outcomes")
    method = lock["selected"]
    print(f"locked {method} on {len(rows)} historical pauses; now reading observed pairs", file=sys.stderr, flush=True)
    methods = (JOINT,) if method == JOINT else (JOINT, method)
    review, review_evidence = _observation(source, prior, readout, target)
    observed, live_models, pooled_evidence = _independent(pooled_proof, target)
    seed_sets = [{case.seed for case in group} for group in (cases, review, observed)]
    used_seeds = set.union(*seed_sets)
    if used_seeds.intersection(pooled.RESERVED) or len(used_seeds) != len(cases) + len(review) + len(observed):
        raise ValueError("the historical, observed and reserved deal groups must be disjoint")
    sections = {}
    for name, group in (("review_8701_8800", review), ("observed_8801_8900", observed)):
        evaluated = [_row(case, _diagnose(case), methods) for case in group]
        sections[name] = {"cases": evaluated, "summary": _summary(evaluated, methods)}
    review_summary = sections["review_8701_8800"]["summary"]
    pooled_summary = sections["observed_8801_8900"]["summary"][method]
    review_lost = sorted(set(review_summary[JOINT]["routed_winning_seeds"]) - set(review_summary[method]["routed_winning_seeds"]))
    report = {"inputs": {"prior_single_score": history_evidence, "review": review_evidence, "pooled_holdout": pooled_evidence},
              "settings": SETTINGS, "selection": _reference(lock_path, raw, target), "historical": history, **sections,
              "reserved_validation_deals": pooled.RESERVED, "review_routed_losses": review_lost,
              "qualifies_for_fresh_validation": bool(pooled_summary["added"] and not pooled_summary["lost"] and not review_lost)}
    audits = {}
    if recorded is not None:
        if report != recorded:
            raise ValueError("the independently reconstructed guard margins, choices or outcomes differ")
        audits = {"historical": _audit(cases, historical_models, method, force_model=True),
                  "review_8701_8800": _audit(review, historical_models, method, force_model=True),
                  "observed_8801_8900": _audit(observed, live_models, method)}
    return report, audits


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical guarded comparisons")
    report = json.loads(raw)
    history, _ = read_file_reference(comparison, report["inputs"]["prior_single_score"]["verification"])
    observed, _ = read_file_reference(comparison, report["inputs"]["pooled_holdout"]["verification"])
    _, audited = _build(history, observed, comparison, recorded=report, duplicate=duplicate)
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "selection_reproduced_before_observation": True,
            "byte_identical_files": 2, "live_search_audits": audited}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--history-verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--pooled-verification", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.history_verification is None) != (args.pooled_verification is None):
        parser.error("--history-verification and --pooled-verification must be supplied together")
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.history_verification is not None:
            target = comparison
            result, _ = _build(args.history_verification.resolve(), args.pooled_verification.resolve(), target)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"guarded finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
