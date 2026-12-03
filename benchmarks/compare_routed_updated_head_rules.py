"""Cross updated-head promotion and terminal rules on the observed model branches."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_preserved_leader_heads as promotion
from benchmarks import compare_routed_refreshed_opening_heads as prior
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_head_agreement import _winning_references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import ADVANCE


CONTROL = prior.CONTROL
TOP_TWO, TOP_TWO_AGREEMENT = "updated_top_two_50", "updated_top_two_agreement"
KEEP_LEADER, KEEP_LEADER_AGREEMENT = "keep_frozen_leader_50", "keep_frozen_leader_agreement"
RULES = {TOP_TWO: (False, False), TOP_TWO_AGREEMENT: (False, True),
         KEEP_LEADER: (True, False), KEEP_LEADER_AGREEMENT: (True, True)}
BUDGETS = dict.fromkeys((CONTROL, *RULES), FIRST_STAGE_NODES)
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "finalist_cap": prior.SETTINGS["finalist_cap"],
            "promotion_and_final_selection": {
                CONTROL: {"promotion": "frozen_top_two", "final": "frozen_50"},
                **{method: {"promotion": "frozen_leader_plus_updated_partner" if keep else "updated_top_two",
                            "final": "updated_agreement_else_pending_frozen_leader_or_updated_50" if agree else "updated_50"}
                   for method, (keep, agree) in RULES.items()}},
            "qualify": "preserve_all_control_wins_and_add_at_least_one_outside_updated_fit"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key=prior.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    fit_proof, _ = read_file_reference(source, report["inputs"]["updated_fit"]["verification"])
    routing, archived, review, models, overlap, refs = prior._inputs(fit_proof, source)
    rows = report["cases"]
    model_count = sum(row["methods"][CONTROL]["route"] == "model_branch" for row in rows)
    if (report["inputs"] != refs or report["settings"] != prior.SETTINGS or report["deals"] != prior.DEALS
            or report["reserved_validation_deals"] != prior.RESERVED or report["later_observed_deals"] != prior.REVIEW
            or report["updated_fit_overlap"] != overlap or report["summary"] != prior._summary(rows, review)
            or [row["seed"] for row in rows] != prior.DEALS or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["observed_controls_reproduced"] != len(archived)
            or receipt["learned_model_trials_reproduced"] != model_count * len(prior.LEARNED)
            or receipt["observed_updated_fit_overlap_verified"] != len(overlap)
            or receipt["retrospective_model_branches_matched"] != len(review)):
        raise ValueError("expected the verified three-arm comparison and its frozen weights")
    branches, unchanged = [], []
    for (previous, seed, control), row in zip(archived, rows, strict=True):
        base = row["methods"][CONTROL]
        if (row["seed"] != seed or row["used_in_updated_fit"] is not (seed in overlap)
                or base["route"] != control["route"]):
            raise ValueError("an archived route or updated fitting label changed")
        if base["route"] == "model_branch":
            if base != promotion._reference_control(previous, control, source):
                raise ValueError(f"deal {seed}: frozen control differs from its source")
            branches.append(row)
        else:
            unchanged.append({"seed": seed, "used_in_updated_fit": False, "methods": dict.fromkeys(BUDGETS, base)})
    if any(row["used_in_updated_fit"] for row in rows if row["methods"][CONTROL]["route"] != "model_branch"):
        raise ValueError("an updated fitting deal was missing from the model branch cohort")
    return source, routing, models[prior.UPDATED], branches, unchanged, overlap, {"observed_comparison": evidence}


def _search(model, method, measured):
    keep, agree = RULES[method]
    return promotion._search(model, promotion.LEARNED_FINAL, measured, require_agreement=agree, preserve_frozen_leader=keep)


def _opening_scores(trial, measured):
    shortlist = trial["probes"]["shortlist"]
    return {str(shortlist[position]): score for position, score in measured.items()}


def _expected_promotion(control, learned, keep):
    probes = control["probes"]
    order = {index: position for position, index in enumerate(probes["shortlist"])}
    frozen = {probe["opening_index"]: probe["score"] for probe in probes["first_attempts"] if probe["score"] is not None}
    if {str(index) for index in frozen} != learned.keys():
        raise ValueError("the frozen and updated scores must cover the same pending queues")
    ranked = sorted(frozen, key=lambda index: (-learned[str(index)], order[index]))
    leader = min(frozen, key=lambda index: (-frozen[index], order[index])) if frozen else None
    if keep and leader is not None:
        ranked.remove(leader)
        ranked.insert(0, leader)
    return leader, ranked[:ADVANCE]


def _decision(trial, learned, leader, agree):
    if trial["outcome"]["opening_probe_phase"] != "continuation":
        return None
    probes = trial["probes"]
    order = {index: position for position, index in enumerate(probes["shortlist"])}
    pending = {probe["opening_index"]: probe["score"] for probe in probes["second_attempts"] if probe["score"] is not None}
    first = min(pending, key=lambda index: (-learned[str(index)], order[index]))
    second = min(pending, key=lambda index: (-pending[index], order[index]))
    preferred = leader if agree and first != second and leader in pending else None
    return {"updated_20_leader": first, "updated_50_leader": second, "frozen_20_leader": leader,
            "preferred_opening_index": preferred, "selected_index": second if preferred is None else preferred}


def _check_archived_update(prior_row, row):
    current = row["methods"][TOP_TWO]
    expected = prior_row["methods"][prior.UPDATED]
    probes = dict(current["probes"])
    probes["first_attempts"] = [{**probe, "score": row["updated_20"].get(str(probe["opening_index"]))}
                                for probe in probes["first_attempts"]]
    if {**_without_path(current), "probes": probes} != _without_path(expected):
        raise ValueError(f"deal {row['seed']}: the updated top-two configuration changed from its verified trial")


def _without_path(trial):
    return {key: value for key, value in trial.items() if key != "winning_path"}


def _case(source, previous, routing, model, output):
    seed = previous["seed"]
    target = output / "comparison.json"
    control = promotion._reference_control(source, previous["methods"][CONTROL], target)
    methods, learned = {CONTROL: control}, None
    board = FreeCellGame(seed=seed)
    paths = _winning_references(source, previous, target)
    for method in RULES:
        measured = {}
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured))
        scores = _opening_scores(trial, measured)
        if learned is not None and learned != scores:
            raise ValueError(f"deal {seed}: a rule changed the first-probe updated scores")
        if result.solved:
            splits._record_path(output, seed, method, trial, result, opening, paths)
        learned, methods[method] = scores, trial
    row = {"seed": seed, "used_in_updated_fit": previous["used_in_updated_fit"], "methods": methods, "updated_20": learned}
    _check_archived_update(previous, row)
    return row


def _validate_trials(rows):
    changes = {method: {"promotion": [], "opening": [], "disagreement": [], "frozen_fallback": []} for method in RULES}
    for row in rows:
        seed, methods, learned = row["seed"], row["methods"], row["updated_20"]
        control = methods[CONTROL]
        base_probes = control["probes"]
        base_advanced = prior._search_details(control)["advanced_indices"]
        if set(methods) != set(BUDGETS):
            raise ValueError(f"deal {seed}: the cross comparison is missing a method")
        for method, (keep, agree) in RULES.items():
            trial = methods[method]
            outcome, probes = trial["outcome"], trial["probes"]
            leader, expected = _expected_promotion(control, learned, keep)
            actual = prior._search_details(trial)["advanced_indices"]
            phase = outcome["opening_probe_phase"]
            if (any(control[key] != trial[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))
                    or any(base_probes[key] != probes[key] for key in ("shortlist", "first_attempts"))
                    or actual != (expected[:len(actual)] if phase == "second_probe_win" else expected)
                    or (phase == "continuation" and len(actual) == ADVANCE and outcome["node_limit"] != SETTINGS["finalist_cap"])):
                raise ValueError(f"deal {seed}: {method} changed the root search, probe order or continuation cap")
            decision = _decision(trial, learned, leader, agree)
            if decision is not None:
                if decision["selected_index"] != probes["selected_index"]:
                    raise ValueError(f"deal {seed}: {method} selected a different queue than its rule dictates")
                if decision["updated_20_leader"] != decision["updated_50_leader"]:
                    changes[method]["disagreement"].append(seed)
                if decision["preferred_opening_index"] is not None:
                    changes[method]["frozen_fallback"].append(seed)
            if actual != base_advanced:
                changes[method]["promotion"].append(seed)
            if probes["selected_index"] != base_probes["selected_index"]:
                changes[method]["opening"].append(seed)
        for a, b in ((TOP_TWO, TOP_TWO_AGREEMENT), (KEEP_LEADER, KEEP_LEADER_AGREEMENT)):
            if methods[a]["probes"]["second_attempts"] != methods[b]["probes"]["second_attempts"]:
                raise ValueError(f"deal {seed}: changing terminal selection changed the promoted probes")
    return changes


def _summarize(rows, unchanged):
    changes = _validate_trials(rows)
    cohort = sorted([*rows, *unchanged], key=lambda row: row["seed"])
    all_deals = splits._summary(cohort, splits=BUDGETS, control=CONTROL)
    outside = splits._summary([row for row in cohort if not row["used_in_updated_fit"]], splits=BUDGETS, control=CONTROL)
    fitted = splits._summary([row for row in rows if row["used_in_updated_fit"]], splits=BUDGETS, control=CONTROL)
    later = splits._summary([row for row in cohort if row["seed"] in prior.REVIEW], splits=BUDGETS, control=CONTROL)
    qualify = [name for name in RULES if not all_deals["pairs_vs_control"][name]["control_only"]
               and outside["pairs_vs_control"][name]["candidate_only"]]
    return {"whole_observed_cohort": all_deals, "observed_outside_updated_fit": outside, "updated_fit_subset": fitted,
            "later_observed_review": later, "changes_vs_frozen": changes, "qualifies_for_followup": qualify}


def run(verification, output):
    source, routing, model, cases, unchanged, overlap, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for previous in cases:
        rows.append(_case(source, previous, routing, model, output))
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": prior.DEALS, "deals": [row["seed"] for row in rows],
            "later_observed_deals": prior.REVIEW, "reserved_validation_deals": prior.RESERVED,
            "updated_fit_overlap": overlap, "cases": rows, "summary": _summarize(rows, unchanged)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent rule comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["observed_comparison"]["verification"])
    source, routing, model, cases, unchanged, overlap, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != prior.DEALS
            or report["deals"] != [row["seed"] for row in cases] or report["later_observed_deals"] != prior.REVIEW
            or report["reserved_validation_deals"] != prior.RESERVED or report["updated_fit_overlap"] != overlap
            or report["summary"] != _summarize(rows, unchanged)):
        raise ValueError("the rule settings, source cohort or paired results changed")
    new_traces, configs = set(), 0
    for position, (previous, row) in enumerate(zip(cases, rows, strict=True), 1):
        seed, methods, learned = row["seed"], row["methods"], row["updated_20"]
        control = methods[CONTROL]
        if (seed != previous["seed"] or row["used_in_updated_fit"] is not (seed in overlap)
                or control != promotion._reference_control(source, previous["methods"][CONTROL], comparison)):
            raise ValueError(f"deal {seed}: archived frozen control or fit membership changed")
        _check_archived_update(previous, row)
        board = FreeCellGame(seed=seed)
        result, opening = splits._audit_trial(board, control, routing, FIRST_STAGE_NODES)
        prior._audit_winner(comparison, reproduction, seed, control, result, opening, new_traces, methods=RULES)
        for method, (keep, agree) in RULES.items():
            trial, measured = methods[method], {}
            leader, expected = _expected_promotion(control, learned, keep)
            decision = _decision(trial, learned, leader, agree)
            preferred = None if decision is None else decision["preferred_opening_index"]
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured),
                                                   promoted_opening_indices=expected, preferred_opening_index=preferred)
            if _opening_scores(trial, measured) != learned:
                raise ValueError(f"deal {seed}: the updated first-probe scores did not reproduce")
            prior._audit_winner(comparison, reproduction, seed, trial, result, opening, new_traces, methods=RULES)
            configs += 1
        if position % 10 == 0:
            print(f"independently audited {position}/{len(cases)} model branches", file=sys.stderr, flush=True)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != new_traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent winning-trace inventories differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "frozen_model_controls_reproduced": len(cases), "updated_rule_configurations_reproduced": configs,
            "archived_top_two_trials_matched": len(cases), "new_winning_traces_exact_replayed": len(new_traces),
            "byte_identical_files": len(new_traces) + 1, "observed_updated_fit_overlap_verified": len(overlap)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified observed comparison of frozen and updated heads")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification, output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"observed updated-rule comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
