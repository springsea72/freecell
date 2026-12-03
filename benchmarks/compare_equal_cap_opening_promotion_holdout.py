"""Test frozen 20-node scoring with three 35-node finalists on reserved deals."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_equal_cap_opening_promotions as historical
from benchmarks.analyze_opening_representative_successors import RESERVED as DEALS
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_finalist_holdout import _audit_cohort, _capture_candidate, _outcome, _probes, _summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, METHODS as CONTROLS, _case, _diagnose_branch, _references
from benchmarks.compare_opening_representatives_holdout import _audit_branch_queues
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_fusion import opening_probe_candidates
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes
from solver import solve


CANDIDATE = "frozen_20_three_at_35"
METHODS = (*CONTROLS, CANDIDATE)
NEXT_DEALS = list(range(7851, 7901))
RESERVED_DEALS = list(range(7901, 7951))
TARGET_NODES = historical.TARGET_NODES
ADVANCE_CANDIDATE, SECOND_CANDIDATE = historical.SCHEDULES["three_at_35"]
PROBE_OPTIONS = {CANDIDATE: {"advance": ADVANCE_CANDIDATE, "second_probe_nodes": SECOND_CANDIDATE}}
SUMMARY_KEY = "summary_independently_recounted"
SETTINGS = {"terminal_controls": list(CONTROLS), "candidate": CANDIDATE, "candidate_first_score": FROZEN,
            "candidate_schedule": PROBE_OPTIONS[CANDIDATE], "final_score": "frozen", "final_cap": TARGET_NODES,
            "control_schedule": {"advance": ADVANCE, "second_probe_nodes": SECOND_PROBE_NODES},
            "first_probe_nodes": FIRST_PROBE_NODES, "candidate_limit": OPENING_CANDIDATE_LIMIT,
            "readout_sha256": MATCHED_OPENING_READOUT_SHA256, "first_stage_nodes": FIRST_STAGE_NODES,
            "branch_nodes": FALLBACK_NODES, "tail_expansions": FUSION_TAIL_EXPANSIONS, "retry_options": []}


def _inputs(verification, target):
    source, evidence, history_ref = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    verifications = {name: read_file_reference(source, evidence["inputs"][name]["verification"])[0] for name in historical.SOURCES}
    historical_cases, contexts, refs = historical._inputs(verifications, source)
    historical_deals = [row["seed"] for _, row, _ in historical_cases]
    summary = evidence["summary"]
    selected = summary["paired_vs_two_at_50"][FROZEN]["three_at_35"]
    if (evidence["settings"] != historical.SETTINGS or evidence["inputs"] != refs or evidence["deals"] != historical_deals
            or [row["seed"] for row in evidence["cases"]] != historical_deals or evidence["reserved_validation_deals"] != DEALS
            or summary != historical._summary(evidence["cases"]) or selected["lost_wins"] or not selected["added_wins"]
            or receipt["schedule_arms_checked"] != len(historical_deals) * len(CONTROLS) * len(historical.SCHEDULES)
            or receipt["terminal_baselines_checked"] != len(historical_deals) * len(CONTROLS)
            or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("the holdout expects the verified historical schedule comparison and its locked candidate")
    scan_path, scan_raw = read_file_reference(source, refs["representative_scan"]["report"])
    scan = json.loads(scan_raw)
    latest_path, latest_raw = read_file_reference(scan_path, scan["inputs"]["replication"]["report"])
    latest = json.loads(latest_raw)
    model_refs = {key: _references(latest_path, latest["inputs"][key], target) for key in ("window", "fit", "frozen_manifest")}
    count, splits = _replication_plan(target, model_refs, latest["splits"], latest["historical_deals_isolated"], latest["deals"], DEALS)
    _replication_plan(target, model_refs, splits, count, DEALS, NEXT_DEALS)
    if count != 4050 or set(historical_deals).intersection(DEALS + NEXT_DEALS):
        raise ValueError("the test deals or reservation overlap the historical schedule comparisons")
    window, _ = read_file_reference(target, model_refs["window"])
    fit, _ = read_file_reference(target, model_refs["fit"])
    refs = {"historical_comparison": history_ref, "previous_holdout": _reference(latest_path, latest_raw, target), **model_refs}
    return window, fit, dict(zip(CONTROLS, contexts, strict=True)), count, splits, refs


def _winning_indices(choices):
    return [choice.index for choice in choices if solve(choice.board, TARGET_NODES, PROBE_DEPTH, collapse_symmetries=True).solved]


def _branch_details(captured, controls, first_expanded):
    choices, search = captured
    indices = [choice.index for choice in choices]
    first = _probes(choices, search.first)
    if (len(indices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(indices)
            or indices != controls["shortlist"] or first != controls["methods"][FROZEN]["first_attempts"]):
        raise ValueError("the candidate changed the production shortlist or the frozen 20-node probes")
    trial = {"first_attempts": first, "second_attempts": _probes(choices, search.second),
             "selected_index": None if search.chosen is None else indices[search.chosen]}
    return {**controls, "first_stage_expanded_nodes": first_expanded, "shortlist_winning_indices": _winning_indices(choices),
            "methods": {**controls["methods"], CANDIDATE: trial}}


def _coverage(rows):
    branches = [row for row in rows if row["route"] == "model_branch"]
    result = {"shortlist_covered_seeds": [row["seed"] for row in branches if row["model_diagnostics"]["shortlist_winning_indices"]],
              "promoted_covered_seeds": dict.fromkeys(METHODS), "changed_promotion_seeds_vs_frozen": []}
    for method in METHODS:
        covered = []
        for row in branches:
            details = row["model_diagnostics"]
            indices = [probe["opening_index"] for probe in details["methods"][method]["second_attempts"]]
            if set(indices).intersection(details["shortlist_winning_indices"]):
                covered.append(row["seed"])
            if method == CANDIDATE and indices != [probe["opening_index"] for probe in details["methods"][FROZEN]["second_attempts"]]:
                result["changed_promotion_seeds_vs_frozen"].append(row["seed"])
        result["promoted_covered_seeds"][method] = covered
    return result


def _cohort_matches(report, refs, count, splits, deals, reserved):
    return (report["inputs"] == refs and report["settings"] == SETTINGS and report["historical_deals_isolated"] == count
            and report["splits"] == splits and report["deals"] == deals and [row["seed"] for row in report["cases"]] == deals
            and report["reserved_validation_deals"] == reserved and report["terminal_trials_checked"] == len(deals) * len(CONTROLS)
            and report["candidate_trials_checked"] == len(deals))


def _plan(verification, target, previous_holdout):
    window, fit, routing, count, splits, refs = _inputs(verification, target)
    if previous_holdout is None:
        return window, fit, routing, count, splits, refs, DEALS, NEXT_DEALS, None
    source, earlier, evidence = _archive(previous_holdout, target, summary_key=SUMMARY_KEY)
    proof = json.loads(previous_holdout.read_bytes())
    relative_refs = _references(source, earlier["inputs"], target)
    if (not _cohort_matches({**earlier, "inputs": relative_refs}, refs, count, splits, DEALS, NEXT_DEALS)
            or earlier["summary"] != _summary(earlier["cases"], candidate=CANDIDATE)
            or earlier["coverage"] != _coverage(earlier["cases"]) or proof["reservation_disjointness_verified"] is not True
            or proof["terminal_trials_reproduced"] != earlier["terminal_trials_checked"]
            or proof["candidate_trials_reproduced"] != earlier["candidate_trials_checked"]):
        raise ValueError("expected the verified first promotion holdout with identical settings")
    count, splits = _replication_plan(target, refs, splits, count, DEALS, NEXT_DEALS)
    _replication_plan(target, refs, splits, count, NEXT_DEALS, RESERVED_DEALS)
    return (window, fit, routing, count, splits, {**refs, "first_promotion_holdout": evidence},
            NEXT_DEALS, RESERVED_DEALS, (source, earlier, proof))


def _pooled(earlier, recent):
    rows = earlier["cases"] + recent["cases"]
    deals = [row["seed"] for row in rows]
    if deals != DEALS + NEXT_DEALS:
        raise ValueError("expected the two independent cohorts in seed order")
    summary = _summary(rows, candidate=CANDIDATE)
    coverage = _coverage(rows)
    first, second = (batch["summary"] for batch in (earlier, recent))
    if (summary["routes"] != dict(Counter(first["routes"]) + Counter(second["routes"]))
            or summary["model_branch_seeds"] != first["model_branch_seeds"] + second["model_branch_seeds"]):
        raise ValueError("the pooled routes or model branch seeds do not match the individual cohorts")
    for group in ("methods", "pairs"):
        expected = {name: {key: value + second[group][name][key] for key, value in values.items()}
                    for name, values in first[group].items()}
        if summary[group] != expected:
            raise ValueError("the pooled outcomes or paired differences do not match the individual cohorts")
    a, b = earlier["coverage"], recent["coverage"]
    if (coverage["shortlist_covered_seeds"] != a["shortlist_covered_seeds"] + b["shortlist_covered_seeds"]
            or coverage["changed_promotion_seeds_vs_frozen"] != a["changed_promotion_seeds_vs_frozen"] + b["changed_promotion_seeds_vs_frozen"]
            or any(coverage["promoted_covered_seeds"][method] != a["promoted_covered_seeds"][method] + b["promoted_covered_seeds"][method]
                   for method in METHODS)):
        raise ValueError("the pooled shortlist or promotion coverage does not match the individual cohorts")
    return {"pooled_deals": deals, "pooled_summary": summary, "pooled_coverage": coverage}


def run(verification, output, *, previous_holdout=None):
    output = output.resolve()
    target = output / "comparison.json"
    window, fit, routing, count, splits, refs, deals, reserved, previous = _plan(verification, target, previous_holdout)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    run_probes = partial(search_opening_probes, **PROBE_OPTIONS[CANDIDATE])
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in deals:
            try:
                row = _case(seed, window, fit, output, scratch)
                live, captured = _capture_candidate(FreeCellGame(seed=seed), routing[FROZEN], run_probes)
                row["methods"][CANDIDATE] = _outcome(row, live, output, scratch, method=CANDIDATE)
                if captured is not None:
                    controls = _diagnose_branch(row, routing, target)
                    row["model_diagnostics"] = _branch_details(captured, controls, live.first.expanded_nodes)
                rows.append(row)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared the locked promotion schedule on {len(rows)}/{len(deals)} reserved deals", file=sys.stderr, flush=True)
    report = {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": splits, "deals": deals,
              "reserved_validation_deals": reserved, "cases": rows, "summary": _summary(rows, candidate=CANDIDATE),
              "coverage": _coverage(rows), "terminal_trials_checked": len(rows) * len(CONTROLS), "candidate_trials_checked": len(rows),
              "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}
    if previous is not None:
        report.update(_pooled(previous[1], report))
    return report


def _audit_trial(row, models):
    board = FreeCellGame(seed=row["seed"])
    choices = opening_probe_candidates(board, *models)
    shortlist = [choice.index for choice in choices]
    details = row["model_diagnostics"]
    trials = details["methods"]
    if (len(shortlist) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(shortlist)
            or details["shortlist"] != shortlist or trials.keys() != set(METHODS)
            or trials[FROZEN]["first_attempts"] != trials[CANDIDATE]["first_attempts"]
            or details["shortlist_winning_indices"] != _winning_indices(choices)):
        raise ValueError("the verified candidate coordinates, frozen first-stage probes or winning labels differ")
    for method, trial in trials.items():
        advance = ADVANCE_CANDIDATE if method == CANDIDATE else ADVANCE
        outcome = row["methods"][method]
        if (outcome["opening_probe_phase"] == "continuation" and len(trial["second_attempts"]) == advance
                and outcome["node_limit"] != TARGET_NODES):
            raise ValueError("a complete probe schedule did not leave the common final cap")
    checked = _audit_branch_queues(row, board, details["first_stage_expanded_nodes"], dict.fromkeys(METHODS, shortlist), trials,
                                    probe_options=PROBE_OPTIONS)
    original, candidate = ([probe["opening_index"] for probe in trials[method]["second_attempts"]]
                           for method in (FROZEN, CANDIDATE))
    return original != candidate, checked


def _audit_report(comparison, report, check_trial, reproduction=None):
    rows = report["cases"]
    changed, selected, traces = _audit_cohort(comparison, report, reproduction, candidate=CANDIDATE, check_trial=check_trial)
    coverage = _coverage(rows)
    if report["coverage"] != coverage or changed != coverage["changed_promotion_seeds_vs_frozen"]:
        raise ValueError("the independently checked promotion coverage differs")
    branches = len(report["summary"]["model_branch_seeds"])
    return {"fixed_shortlist_searches_reproduced": branches * OPENING_CANDIDATE_LIMIT, "selected_queues_reproduced": selected,
            "model_branch_arms_checked": branches * len(METHODS), "winning_traces_exact_replayed": traces,
            "changed_promotion_seeds_vs_frozen": changed, "failed_outputs_preserved": report["failed_outputs_preserved"]}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical holdout reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["historical_comparison"]["verification"])
    previous_holdout = None
    if "first_promotion_holdout" in report["inputs"]:
        previous_holdout, _ = read_file_reference(comparison, report["inputs"]["first_promotion_holdout"]["verification"])
    _, _, routing, count, splits, refs, deals, reserved, previous = _plan(verification, comparison, previous_holdout)
    if not _cohort_matches(report, refs, count, splits, deals, reserved):
        raise ValueError("holdout settings, evidence or reserved deals changed")
    check_trial = partial(_audit_trial, models=routing[FROZEN]._opening_models())
    audit = _audit_report(comparison, report, check_trial, reproduction)
    pooled = {}
    if previous is not None:
        old_path, earlier, proof = previous
        old_audit = _audit_report(old_path, earlier, check_trial)
        results = _pooled(earlier, report)
        if (any(proof[key] != value for key, value in old_audit.items()) or
                proof["byte_identical_files"] != 1 + old_audit["winning_traces_exact_replayed"] or
                any(report[key] != value for key, value in results.items())):
            raise ValueError("the independently verified cohorts do not match the pooled results")
        pooled = {f"pooled_{key}": value + old_audit[key] for key, value in audit.items() if isinstance(value, int)}
        pooled["pooled_policy_outcomes_recounted"] = len(results["pooled_deals"]) * len(METHODS)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            SUMMARY_KEY: True, "reservation_disjointness_verified": True, "byte_identical_files": 1 + audit["winning_traces_exact_replayed"],
            "terminal_trials_reproduced": report["terminal_trials_checked"], "candidate_trials_reproduced": report["candidate_trials_checked"],
            **audit, **pooled}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 36-deal equal-cap promotion comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--previous-holdout", type=Path, help="verified first holdout, to run the next cohort")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir, previous_holdout=args.previous_holdout)
        else:
            if args.previous_holdout is not None:
                raise ValueError("verification obtains the first cohort from the comparison")
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"equal-cap promotion holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
