"""Compare the released two finalists and locked joint ranks on reserved deals 8601–8650."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_opening_finalist_60_cli_holdout as released
from benchmarks import compare_opening_finalist_joint_ranks as joint
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_holdout as first
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks import verify_opening_finalist_60_cli as cli
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE as TWO_STAGE, _measure
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import SENTINEL
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_opening_finalist_60
from game_model import FreeCellGame
from opening_probe_search import ADVANCE


CONTROL, CANDIDATE = joint.three.CONTROL, joint.JOINT
DEALS, RESERVED = released.RESERVED, list(range(8651, 8701))
BUDGETS = dict.fromkeys((CONTROL, CANDIDATE), joint.three.FIRST_STAGE_NODES)
SETTINGS = {"joint": joint.SETTINGS, "tail_expansions": FUSION_TAIL_EXPANSIONS, "depth": splits.INITIAL_DEPTH,
            "baseline_cli_option": cli.FLAG, "baseline_finalist_count": ADVANCE, "baseline_finalist_cap": joint.equal.CAP,
            "baseline_finalist_probe_nodes": first.FINAL_PROBE, "qualify": first.SETTINGS["qualify"]}


def _inputs(verification, baseline_proof, target):
    source, observed, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    previous, _ = read_file_reference(source, observed["inputs"]["three_finalist_comparison"]["verification"])
    _, routing, model, readout, cases, refs = joint._inputs(previous, source)
    rows = observed["cases"]
    if (observed["settings"] != joint.SETTINGS or observed["inputs"] != refs or observed["summary"] != joint._summary(rows)
            or observed["summary"]["qualifies_for_followup"] is not True or observed["reserved_validation_deals"] != DEALS
            or observed["source_deals"] != released.POOLED_DEALS
            or [row["seed"] for row in rows] != [prior["seed"] for _, prior in cases]
            or receipt["reservation_disjointness_verified"] is not True or receipt["terminal_trials_reproduced"] != len(rows)
            or receipt["winning_paths_matched_to_verified_coordinates"] != len(observed["summary"]["methods"][CANDIDATE]["winning_seeds"])):
        raise ValueError("expected the verified, qualifying joint rule and its reserved cohort")

    base_path, base, base_evidence = _archive(baseline_proof, target, summary_key="pooled_summary_independently_recounted")
    base_receipt = json.loads(baseline_proof.read_bytes())
    terminal, _ = read_file_reference(base_path, base["inputs"]["terminal_verification"])
    baseline_route, window, baseline_model, release, count, data_splits, earlier, base_refs = released._inputs(terminal, base_path)
    if (base != released._report(base_refs, count, data_splits, earlier, base["cases"])
            or base_receipt["reservation_disjointness_verified"] is not True or base["reserved_validation_deals"] != DEALS
            or base_receipt["pooled_deals_recounted"] != len(released.POOLED_DEALS)
            or base_receipt["cli_configurations_verified"] != len(released.DEALS) * len(first.BUDGETS)
            or any(not same_file_path(getattr(routing, key), getattr(baseline_route, key)) for key in ("value_checkpoint", "action_checkpoint"))
            or any(not model[1].equal(tensor, baseline_model[2]["20"][i]) for i, tensor in enumerate(model[2]["20"]))):
        raise ValueError("the released control, reservations or promotion checkpoint differ")

    pooled, pooled_raw = read_file_reference(base_path, base["inputs"]["two_holdouts"]["report"])
    manifest = {"frozen_manifest": _reference(*read_file_reference(pooled, json.loads(pooled_raw)["inputs"]["frozen_manifest"]), base_path)}
    historical, splits_used = _replication_plan(base_path, manifest, data_splits, count, released.DEALS, DEALS)
    _replication_plan(base_path, manifest, splits_used, historical, DEALS, RESERVED)
    release_route = load_opening_finalist_60(routing, release)
    promotion_weights = release_route.input_paths[-1]
    promotion_raw = promotion_weights.read_bytes()
    promoted = json.loads(promotion_raw)
    joint_weights, weights_raw = read_file_reference(source, observed["inputs"]["weights"])
    finalist_fit = json.loads(weights_raw)["training_seeds"]
    combined_fit = set(finalist_fit + promoted["training_seeds"])
    if (promoted["training_seeds"] != data_splits["updated_readout_training_deals"]
            or combined_fit.intersection(DEALS + RESERVED) or set(observed["source_deals"]).intersection(DEALS + RESERVED)):
        raise ValueError("an independent or reserved deal intersects training or prior observation")
    splits_used["terminal_readout_training_deals"] = finalist_fit
    return routing, window, release, model, readout, historical, splits_used, {
        "observed_joint_comparison": evidence, "released_baseline_holdout": base_evidence,
        "baseline_cli_verification": _reference(release, release.read_bytes(), target),
        "promotion_readout": _reference(promotion_weights, promotion_raw, target),
        "terminal_readout": _reference(joint_weights, weights_raw, target),
    }


def _search(method, model, readout, measured):
    if method == CONTROL:
        return pauses._search(model, CONTROL, measured)
    return joint._search(model, readout, measured)


def _observations(board, candidate, model, readout, *, independent):
    if candidate["route"] != "model_branch":
        return {}
    indices = [attempt["opening_index"] for attempt in candidate["probes"]["second_attempts"]]
    return pauses._pauses(pauses._children(board, indices), indices, model, independent=independent,
                          probe_limits=(joint.EARLIER, joint.three.PROBE), finalist_readout=readout)


def _assert_cli(row, window, release, scratch, target):
    control = row["methods"][CONTROL]
    scratch.write_bytes(SENTINEL)
    metadata = {key: str(value) if value is not None else None for key, value in cli._metadata(row, CONTROL).items()}
    route, stage, outcome = _measure(row["seed"], TWO_STAGE, window, scratch, existing_output=SENTINEL,
                                     options=(cli.FLAG, release), extra_fields=metadata, second_probe_nodes=first.FINAL_PROBE)
    if (route, stage, outcome) != (control["route"], control["first_stage"], control["outcome"]):
        raise ValueError("the released terminal result differed from the in-process control")
    if outcome["solved"] and scratch.read_bytes() != read_file_reference(target, control["winning_path"])[1]:
        raise ValueError("the released terminal result emitted different winning trace bytes")


def _case(seed, routing, window, release, model, readout, output, scratch):
    board = FreeCellGame(seed=seed)
    methods, shared_paths, scores = {}, [], {}
    for method in BUDGETS:
        measured = {}
        trial, result, opening = splits._trial(board, routing, BUDGETS[method], run_probes=_search(method, model, readout, measured))
        if result.solved:
            share = method == CONTROL or trial["outcome"]["node_limit"] == methods[CONTROL]["outcome"]["node_limit"]
            splits._record_path(output, seed, method, trial, result, opening, shared_paths if share else [])
        methods[method] = trial
        scores[method] = first._scores(trial, measured)
    if scores[CONTROL] != scores[CANDIDATE]:
        raise ValueError("the two policies changed the opening shortlist's promotion scores")
    row = {"seed": seed, "methods": methods, "updated_20": scores[CONTROL],
           "observations": _observations(board, methods[CANDIDATE], model, readout, independent=False)}
    _assert_cli(row, window, release, scratch, output / "comparison.json")
    return row


def _promoted(row, method):
    arm = joint.equal.CONTROL if method == CONTROL else joint.equal.LEARNED_THREE
    control = row["methods"][CONTROL]
    return joint.equal._promoted(control, row["updated_20"], arm)


def _summary(rows):
    branches, changed_opening, changed_outcome = [], [], []
    for row in rows:
        control, candidate = (row["methods"][method] for method in BUDGETS)
        if any(control[key] != candidate[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
            raise ValueError("the two policies changed routing or initial search effort")
        if control["route"] != "model_branch":
            if control != candidate or row["observations"] or row["updated_20"]:
                raise ValueError("the two policies differed outside the model branch")
            continue
        branches.append(row["seed"])
        if any(control["probes"][key] != candidate["probes"][key] for key in ("shortlist", "first_attempts")):
            raise ValueError("the two policies exposed different first probes")
        for method, trial in row["methods"].items():
            outcome, probes = trial["outcome"], trial["probes"]
            phase = outcome["opening_probe_phase"]
            promoted = [probe["opening_index"] for probe in probes["second_attempts"]]
            expected = _promoted(row, method)
            if promoted != (expected[:len(promoted)] if phase == "second_probe_win" else expected):
                raise ValueError("unexpected finalist promotion")
            if phase == "continuation":
                passes = ADVANCE if method == CONTROL else joint.three.COUNT
                cap = joint.equal.CAP if method == CONTROL else joint.three.CAP
                if len(promoted) == passes and outcome["node_limit"] != cap:
                    raise ValueError("the full finalist probe left an incorrect cumulative cap")
        stage = candidate["outcome"]["opening_probe_phase"]
        rankings = joint._rankings(row["observations"], candidate["probes"]["shortlist"])
        ranks = {index: rank for rank, index in enumerate(rankings["joint"], 1)} if stage == "continuation" else {}
        expected = [{**{key: item[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")},
                     "score": -ranks[item["opening_index"]] if item["opening_index"] in ranks else None}
                    for item in row["observations"][str(joint.three.PROBE)]]
        if (candidate["probes"]["second_attempts"] != expected
                or (stage == "continuation" and candidate["probes"]["selected_index"] != rankings["joint"][0])):
            raise ValueError("the independent paired ranks differ from the joint selection")
        if control["probes"]["selected_index"] != candidate["probes"]["selected_index"]:
            changed_opening.append(row["seed"])
        if control["outcome"]["solved"] != candidate["outcome"]["solved"]:
            changed_outcome.append(row["seed"])
    stats = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    delta = stats["pairs_vs_control"][CANDIDATE]
    return {**stats, "model_branch_seeds": branches, "changed_opening_seeds": changed_opening, "changed_outcome_seeds": changed_outcome,
            "qualifies_for_followup": bool(delta["candidate_only"]) and not delta["control_only"]}


def _report(refs, history, fit_splits, rows):
    if [row["seed"] for row in rows] != DEALS:
        raise ValueError("the complete independent cohort must appear in seed order")
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "historical_deals_isolated": history, "splits": fit_splits, "cases": rows, "summary": _summary(rows)}


def run(verification, baseline_proof, output):
    routing, window, release, model, readout, history, fit_splits, refs = _inputs(verification, baseline_proof, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    print(f"isolated the 50 reserved deals from {history} previous deals and both readouts", file=sys.stderr, flush=True)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in DEALS:
            try:
                rows.append(_case(seed, routing, window, release, model, readout, output, scratch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared {len(rows)}/{len(DEALS)} independent deals", file=sys.stderr, flush=True)
    return _report(refs, history, fit_splits, rows)


def _audit_options(method, row, model, readout):
    trial = row["methods"][method]
    if trial["route"] != "model_branch":
        return {}
    measured = {}
    search = _search(method, model, readout, measured)

    def verify_scores(boards, frozen, **options):
        result = search(boards, frozen, **options)
        if first._scores(trial, measured) != row["updated_20"]:
            raise ValueError("the independent 20-node promotion scores differ")
        return result

    return {"run_probes": verify_scores, "promoted_opening_indices": _promoted(row, method), "second_probe_nodes": joint.three.PROBE,
            "advance": ADVANCE if method == CONTROL else joint.three.COUNT}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical independent holdout reports")
    report = json.loads(raw)
    verification, baseline = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                              for key in ("observed_joint_comparison", "released_baseline_holdout"))
    routing, _, _, model, readout, history, fit_splits, refs = _inputs(verification, baseline, comparison)
    rows = report["cases"]
    if report != _report(refs, history, fit_splits, rows):
        raise ValueError("the independent settings, seed reservation or paired summary differs")
    for row in rows:
        if row["observations"] != _observations(FreeCellGame(seed=row["seed"]), row["methods"][CANDIDATE], model, readout, independent=True):
            raise ValueError("the fixed-limit pause scores did not reproduce")
    details = paired._audit_cases(comparison, duplicate, rows, routing, budgets=BUDGETS,
                                  control_audit_options=lambda row: _audit_options(CONTROL, row, model, readout),
                                  candidate_audit_options=lambda row: _audit_options(CANDIDATE, row, model, readout))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True, "cli_controls_recorded": len(rows),
            "terminal_configurations_reproduced": len(rows) * len(BUDGETS),
            "promotion_readout_fit_isolated": len(fit_splits["updated_readout_training_deals"]),
            "terminal_readout_fit_isolated": len(fit_splits["terminal_readout_training_deals"]),
            "finalist_pauses_reproduced": sum(len(stage) for row in rows for stage in row["observations"].values()), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified qualifying joint finalist comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--baseline-verification", type=Path, help="verified released baseline holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.baseline_verification is None):
        parser.error("use --verification and --baseline-verification together")
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, run(args.verification.resolve(), args.baseline_verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"joint finalist holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
