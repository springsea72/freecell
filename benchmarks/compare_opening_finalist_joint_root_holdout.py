"""Test the fixed 3,680-node first stage and both controls on fresh deals 8651–8700."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_opening_finalist_joint_holdout as holdout
from benchmarks import compare_opening_finalist_joint_root_budgets as roots
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_opening_finalist_60
from game_model import FreeCellGame


BASELINE, JOINT, CANDIDATE = holdout.CONTROL, roots.CONTROL, "joint_3680"
BUDGETS = {BASELINE: holdout.BUDGETS[BASELINE], JOINT: roots.BUDGETS[JOINT], CANDIDATE: roots.BUDGETS[CANDIDATE]}
DEALS, RESERVED = holdout.RESERVED, list(range(8701, 8751))
SETTINGS = {**holdout.SETTINGS, "first_stage_nodes": BUDGETS,
            "finalist_caps": {BASELINE: holdout.joint.equal.CAP, JOINT: roots.CAPS[JOINT], CANDIDATE: roots.CAPS[CANDIDATE]}}


def _inputs(verification, target):
    source, observed, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    diagnosis, _ = read_file_reference(source, observed["inputs"]["opening_budget_diagnosis"]["verification"])
    prior, routing, model, readout, earlier, targets, refs = roots._inputs(diagnosis, source)
    rows = observed["cases"]
    if (observed["settings"] != roots.SETTINGS or observed["inputs"] != refs or observed["summary"] != roots._summary(rows)
            or observed["source_deals"] != holdout.DEALS or [row["seed"] for row in rows] != [row["seed"] for row in earlier]
            or observed["reserved_validation_deals"] != DEALS or observed["summary"]["selected_for_followup"] != CANDIDATE
            or observed["diagnosed_openings"] != {str(k): {key: val for key, val in item.items() if key != "moves"} for k, item in targets.items()}
            or proof["reservation_disjointness_verified"] is not True or proof["archived_controls_reproduced"] != len(rows)
            or proof["configurations_reproduced"] != len(rows) * len(roots.BUDGETS)
            or proof["model_branches_reprobed"] != sum(map(len, observed["summary"]["model_branch_seeds"].values()))):
        raise ValueError("expected the qualifying 3,680-node policy and its untouched reservation")

    previous = json.loads(prior.read_bytes())
    baseline_holdout, baseline, _ = _linked_archive(prior, previous["inputs"]["released_baseline_holdout"], target,
                                                   summary_key="pooled_summary_independently_recounted")
    cli_proof, cli_raw = read_file_reference(baseline_holdout, baseline["inputs"]["terminal_verification"])
    window, window_raw = read_file_reference(cli_proof, json.loads(cli_raw)["inputs"]["window"])
    release, release_raw = read_file_reference(prior, previous["inputs"]["baseline_cli_verification"])
    accepted = load_opening_finalist_60(routing, release)
    release_report, raw = read_file_reference(release, json.loads(release_raw)["report"])
    manifest = {"frozen_manifest": json.loads(raw)["inputs"]["frozen_manifest"]}
    history, fit_splits = _replication_plan(release_report, manifest, previous["splits"], previous["historical_deals_isolated"], holdout.DEALS, DEALS)
    _replication_plan(release_report, manifest, fit_splits, history, DEALS, RESERVED)
    promotion, _ = read_file_reference(prior, previous["inputs"]["promotion_readout"])
    fitted = set(fit_splits["updated_readout_training_deals"] + fit_splits["terminal_readout_training_deals"])
    if (not same_file_path(routing.input_paths[0], window) or not same_file_path(accepted.input_paths[-1], promotion)
            or fitted.intersection(DEALS + RESERVED) or set(observed["source_deals"]).intersection(DEALS + RESERVED)):
        raise ValueError("the terminal release or held-out deal partition differs from the frozen inputs")
    return routing, window, release, model, readout, history, fit_splits, {
        "observed_budget_comparison": evidence, "baseline_cli_verification": _reference(release, release_raw, target),
        "baseline_window_verification": _reference(window, window_raw, target),
        "promotion_readout": _reference(*read_file_reference(prior, previous["inputs"]["promotion_readout"]), target),
        "terminal_readout": _reference(*read_file_reference(prior, previous["inputs"]["terminal_readout"]), target),
    }


def _check_policy(method, trial, observed, updated):
    if method != BASELINE:
        roots._check_probes(method, trial, observed, updated)
        return
    if trial["route"] != "model_branch":
        if updated or observed:
            raise ValueError("an original-queue control recorded opening scores")
        return
    probes = trial["probes"]
    outcome = trial["outcome"]
    phase = outcome["opening_probe_phase"]
    expected = holdout.joint.equal._promoted(trial, updated, holdout.joint.equal.CONTROL)
    promoted = [row["opening_index"] for row in probes["second_attempts"]]
    if promoted != (expected[:len(promoted)] if phase == "second_probe_win" else expected):
        raise ValueError("the released control changed its promotion rule")
    if phase == "continuation" and len(promoted) == holdout.ADVANCE and outcome["node_limit"] != holdout.joint.equal.CAP:
        raise ValueError("the released control received an unexpected terminal cap")


def _case(seed, routing, window, release, model, readout, output, scratch):
    board = FreeCellGame(seed=seed)
    methods, shared, diagnostics = {}, defaultdict(list), {}
    for method, first in BUDGETS.items():
        measured = {}
        scorer = holdout._search(BASELINE if method == BASELINE else holdout.CANDIDATE, model, readout, measured)
        trial, result, opening = splits._trial(board, routing, first, run_probes=scorer)
        outcome = trial["outcome"]
        if result.solved:
            key = (outcome["node_limit"], outcome["search_start_step"])
            splits._record_path(output, seed, method, trial, result, opening, shared[key])
        updated = holdout.first._scores(trial, measured)
        observed = {} if method == BASELINE else holdout._observations(board, trial, model, readout, independent=False)
        _check_policy(method, trial, observed, updated)
        methods[method] = trial
        diagnostics[method] = {"updated_20": updated, "observations": observed}
    row = {"seed": seed, "methods": methods, "diagnostics": diagnostics}
    holdout._assert_cli(row, window, release, scratch, output / "comparison.json")
    return row


def _summary(rows):
    for row in rows:
        control, joint = (row["methods"][method] for method in (BASELINE, JOINT))
        if any(control[key] != joint[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
            raise ValueError("the two 3,750-node controls changed the root search")
        if control["route"] != "model_branch" and control != joint:
            raise ValueError("the two 3,750-node controls differed outside the model branch")
        if control["route"] == "model_branch" and (control["probes"]["first_attempts"] != joint["probes"]["first_attempts"]
                                                   or row["diagnostics"][BASELINE]["updated_20"] != row["diagnostics"][JOINT]["updated_20"]):
            raise ValueError("the two 3,750-node controls changed the first opening probes")
    summary = splits._summary(rows, splits=BUDGETS, control=BASELINE)
    adjusted = splits._summary(rows, splits={JOINT: BUDGETS[JOINT], CANDIDATE: BUDGETS[CANDIDATE]}, control=JOINT)
    pairs = {BASELINE: summary["pairs_vs_control"][CANDIDATE], JOINT: adjusted["pairs_vs_control"][CANDIDATE]}
    branches = {method: [row["seed"] for row in rows if row["methods"][method]["route"] == "model_branch"] for method in BUDGETS}
    return {**summary, "adjusted_vs_controls": pairs, "model_branch_seeds": branches,
            "qualifies_against": [method for method, pair in pairs.items() if pair["candidate_only"] and not pair["control_only"]]}


def _report(refs, history, fit, rows):
    if [row["seed"] for row in rows] != DEALS:
        raise ValueError("expected the entire reserved cohort in increasing seed order")
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "historical_deals_isolated": history, "splits": fit, "cases": rows, "summary": _summary(rows)}


def run(verification, output):
    routing, window, release, model, readout, history, fit, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    print(f"isolated the 50 new deals from {history} previous deals and both readout fits", file=sys.stderr, flush=True)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in DEALS:
            try:
                rows.append(_case(seed, routing, window, release, model, readout, output, scratch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared three fixed configurations on {len(rows)}/{len(DEALS)} independent deals", file=sys.stderr, flush=True)
    return _report(refs, history, fit, rows)


def _audit_options(method, row, model, readout):
    trial = row["methods"][method]
    diag = row["diagnostics"][method]
    observed = {} if method == BASELINE else holdout._observations(FreeCellGame(seed=row["seed"]), trial, model, readout, independent=True)
    if observed != diag["observations"]:
        raise ValueError("an independently rebuilt finalist pause differs")
    _check_policy(method, trial, observed, diag["updated_20"])
    if method == BASELINE:
        return holdout._audit_options(BASELINE, {"methods": {BASELINE: trial}, "updated_20": diag["updated_20"]}, model, readout)
    return roots._audit_options(diag, trial, model, readout)


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical three-policy holdout reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["observed_budget_comparison"]["verification"])
    routing, _, _, model, readout, history, fit, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if report != _report(refs, history, fit, rows):
        raise ValueError("the independent settings, reservation or paired results differ")
    details = paired._audit_cases(comparison, duplicate, rows, routing, budgets=BUDGETS,
                                  method_audit_options=lambda method, row: _audit_options(method, row, model, readout))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True, "cli_controls_recorded": len(rows),
            "terminal_configurations_reproduced": len(rows) * len(BUDGETS),
            "promotion_readout_fit_isolated": len(fit["updated_readout_training_deals"]),
            "terminal_readout_fit_isolated": len(fit["terminal_readout_training_deals"]),
            "finalist_pauses_reproduced": sum(len(stage) for row in rows for diag in row["diagnostics"].values()
                                             for stage in diag["observations"].values()), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified observed budget comparison selecting 3,680")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"joint-rank first-stage budget holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
