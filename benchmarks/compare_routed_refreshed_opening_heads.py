"""Run frozen, historical and refreshed two-stage scores on 350 observed deals."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_head_agreement_holdout_successors as observed
from benchmarks import build_eight_opening_pause_review as labels
from benchmarks import compare_routed_head_agreement as agreement
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import train_refreshed_opening_pause_heads as fit
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_routed_preserved_leader_heads import _reference_control
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_fusion import score_pending_openings_with_readout
from opening_probe_search import ADVANCE, search_opening_probes


CONTROL, HISTORICAL, UPDATED = fit.METHODS
LEARNED = HISTORICAL, UPDATED
BUDGETS = dict.fromkeys(fit.METHODS, FIRST_STAGE_NODES)
DEALS, REVIEW, RESERVED = agreement.DEALS + fit.REVIEW_DEALS, fit.REVIEW_DEALS, fit.RESERVED
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "finalist_cap": labels.CAP,
            "promotion_and_final_selection": dict(zip(BUDGETS, ("frozen", "historical_pairwise", "updated_pairwise"), strict=True)),
            "followup_condition": "at_least_one_added_win_and_no_lost_wins"}
SUMMARY_KEY = "summary_independently_recounted"


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    scan_path, scan, _ = _linked_archive(source, report["inputs"]["later_review"], target, summary_key=SUMMARY_KEY)
    holdout_proof, _ = read_file_reference(scan_path, scan["inputs"]["agreement_holdout"]["verification"])
    latest, routing, historic, review_branches, latest_ref = observed._inputs(holdout_proof, target)
    latest_report = json.loads(latest.read_bytes())
    earlier, earlier_report, earlier_ref = _linked_archive(latest, latest_report["inputs"]["agreement_comparison"],
                                                           target, summary_key=SUMMARY_KEY)
    preserved, preserved_report, _ = _linked_archive(earlier, earlier_report["inputs"]["preserved_leader_comparison"],
                                                     target, summary_key=SUMMARY_KEY)
    review_path, historic_review, _ = _linked_archive(preserved, preserved_report["inputs"]["historical_review"],
                                                       target, summary_key=SUMMARY_KEY)
    historic_weights, historic_raw = read_file_reference(review_path, historic_review["inputs"]["historical_weights"])
    linked_weights, linked_raw = read_file_reference(source, report["inputs"]["historical_weights"])
    historical_seeds = json.loads(historic_raw)["training_seeds"]
    updated_path, updated_raw = read_file_reference(source, report["readouts"])
    weights = json.loads(updated_raw)
    read_file_reference(source, report["review_dataset"])
    fit_seeds = weights["training_seeds"]
    partitions = weights["training_partitions"]
    overlap = sorted(set(DEALS).intersection(fit_seeds))
    review = {row["seed"]: row["decisions"] for row in report["cases"]}
    cases = [(path, row["seed"], row["methods"][control])
             for path, rows, control in ((earlier, earlier_report["cases"], agreement.CONTROL),
                                         (latest, latest_report["cases"], observed.holdout.CONTROL)) for row in rows]
    if (report["settings"] != fit.SETTINGS or report["summary"] != fit._summary(report["cases"])
            or report["review_deals"] != REVIEW or report["reserved_validation_deals"] != RESERVED
            or list(review) != [row["seed"] for row in review_branches] or [seed for _, seed, _ in cases] != DEALS
            or receipt["byte_identical_reproduction"] is not True or receipt["frozen_encoder_verified"] is not True
            or receipt["training_review_and_reservation_disjointness_verified"] is not True
            or receipt["readouts_reproduced_before_review"] != len(fit.training.STAGES)
            or receipt["review_model_branches_reproduced"] != len(review)
            or weights["version"] != 1 or weights["method"] != fit.PAIRWISE or weights["epochs"] != fit.training.EPOCHS
            or weights["encoder_sha256"] != historic_review["readout"]["encoder_sha256"]
            or set(weights["stages"]) != set(fit.training.STAGES) or linked_raw != historic_raw
            or not same_file_path(historic_weights, linked_weights)
            or fit_seeds != report["training_seeds"] or len(set(fit_seeds)) != len(fit_seeds)
            or fit_seeds != partitions["historical_training"] + partitions["historical_review_used_for_fit"] + partitions["recent_training"]
            or partitions["historical_training"] != historical_seeds or overlap != partitions["recent_training"]
            or set(overlap) - set(labels.DEALS)
            or set(historical_seeds).intersection(DEALS) or set(fit_seeds).intersection(REVIEW + RESERVED)
            or set(DEALS).intersection(RESERVED)):
        raise ValueError("the observed controls, frozen reader artifacts or deal partitions differ from the verified inputs")
    value, torch, _ = historic
    updated = {}
    for stage, params in weights["stages"].items():
        if len(params["weight"]) != value.model.state_value.in_features or not all(map(isfinite, [*params["weight"], params["bias"]])):
            raise ValueError("an updated readout has invalid coefficients")
        updated[stage] = (torch.tensor([params["weight"]], dtype=torch.float32), torch.tensor([params["bias"]], dtype=torch.float32))
    return (routing, cases, review, {HISTORICAL: historic, UPDATED: (value, torch, updated)}, overlap,
            {"updated_fit": evidence, "updated_weights": _reference(updated_path, updated_raw, target),
             "historical_weights": _reference(historic_weights, historic_raw, target), "earlier_controls": earlier_ref,
             "later_controls": latest_ref["agreement_holdout"]})


def _search(models):
    value, torch, heads = models

    def score(stage, pending):
        return score_pending_openings_with_readout(pending, value, torch, heads[str(stage)])

    def search(boards, _frozen, **options):
        return search_opening_probes(boards, score, **options)

    return search


def _case(source, seed, previous, routing, models, overlap, output):
    target = output / "comparison.json"
    baseline = _reference_control(source, previous, target)
    methods = dict.fromkeys(BUDGETS, baseline)
    if baseline["route"] == "model_branch":
        board, paths = FreeCellGame(seed=seed), []
        if baseline["outcome"]["solved"]:
            _, raw = read_file_reference(target, baseline["winning_path"])
            paths.append((json.loads(raw)["moves"], baseline["winning_path"]))
        frozen, _, _ = splits._trial(board, routing, FIRST_STAGE_NODES)
        if frozen != {key: value for key, value in baseline.items() if key != "winning_path"}:
            raise ValueError(f"deal {seed}: the live frozen model branch changed from the archived control")
        for method in LEARNED:
            trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(models[method]))
            if result.solved:
                splits._record_path(output, seed, method, trial, result, opening, paths)
            methods[method] = trial
    return {"seed": seed, "used_in_updated_fit": seed in overlap, "methods": methods}


def _search_details(trial):
    probes, outcome = trial["probes"], trial["outcome"]
    return {"advanced_indices": [probe["opening_index"] for probe in probes["second_attempts"]],
            "selected_index": probes["selected_index"], "solved": outcome["solved"],
            "expanded_nodes": outcome["total_expanded_nodes"] - trial["first_stage_expanded_nodes"]}


def _probe_outcomes(attempts):
    return [{key: value for key, value in probe.items() if key != "score"} for probe in attempts]


def _summary(rows, review):
    changed_promotions = {method: [] for method in LEARNED}
    changed_choices = {method: [] for method in LEARNED}
    review_matched = []
    for row in rows:
        seed, methods = row["seed"], row["methods"]
        baseline = methods[CONTROL]
        for method, trial in methods.items():
            if any(trial[key] != baseline[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
                raise ValueError(f"deal {seed}: search changed before the opening probes")
            if baseline["route"] != "model_branch":
                if trial != baseline:
                    raise ValueError(f"deal {seed}: an outcome outside the model branch changed")
                continue
            probes, outcome = trial["probes"], trial["outcome"]
            original = baseline["probes"]
            if (probes["shortlist"] != original["shortlist"]
                    or _probe_outcomes(probes["first_attempts"]) != _probe_outcomes(original["first_attempts"])
                    or (outcome["opening_probe_phase"] == "continuation" and len(probes["second_attempts"]) == ADVANCE
                        and outcome["node_limit"] != SETTINGS["finalist_cap"])):
                raise ValueError(f"deal {seed}: the shortlist, first-probe queues or continuation cap changed")
            details = _search_details(trial)
            if seed in review and details != {key: review[seed][method][key] for key in details}:
                raise ValueError(f"deal {seed}: {method} did not reproduce the previously reconstructed choice and search outcome")
            if method != CONTROL:
                if details["advanced_indices"] != _search_details(baseline)["advanced_indices"]:
                    changed_promotions[method].append(seed)
                if details["selected_index"] != original["selected_index"]:
                    changed_choices[method].append(seed)
        if seed in review and baseline["route"] == "model_branch":
            review_matched.append(seed)
    if review_matched != list(review):
        raise ValueError("some of the observed review model branches were not replayed")
    overall = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pairs = overall["pairs_vs_control"]
    return {**overall, "changed_promotion_seeds": changed_promotions, "changed_opening_seeds": changed_choices,
            "updated_fit_subset": splits._summary([row for row in rows if row["used_in_updated_fit"]], splits=BUDGETS, control=CONTROL),
            "observed_outside_updated_fit": splits._summary([row for row in rows if not row["used_in_updated_fit"]], splits=BUDGETS, control=CONTROL),
            "later_observed_review": splits._summary([row for row in rows if row["seed"] in REVIEW], splits=BUDGETS, control=CONTROL),
            "review_model_branches_matched": review_matched,
            "qualifies_for_followup": {method: bool(pair["candidate_only"]) and not pair["control_only"] for method, pair in pairs.items()}}


def run(verification, output):
    output = output.resolve()
    routing, cases, review, models, overlap, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, seed, control in cases:
        rows.append(_case(source, seed, control, routing, models, overlap, output))
        if len(rows) % 50 == 0:
            print(f"compared {len(rows)}/{len(cases)} observed deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "later_observed_deals": REVIEW,
            "reserved_validation_deals": RESERVED, "updated_fit_overlap": overlap, "cases": rows, "summary": _summary(rows, review)}


def _audit_winner(comparison, reproduction, seed, trial, result, opening, rechecked, *, methods=LEARNED):
    if not result.solved:
        if "winning_path" in trial:
            raise ValueError(f"deal {seed}: a failed trial has a winning path")
        return
    path, data = read_file_reference(comparison, trial["winning_path"])
    if json.loads(data)["moves"] != splits._path_moves(result, opening):
        raise ValueError(f"deal {seed}: the independently found path differs from the report")
    path = path.resolve()
    if not path.is_relative_to(comparison.parent.resolve()):
        return
    relative = path.relative_to(comparison.parent.resolve())
    copy = reproduction.parent / relative
    allowed = {Path("traces") / f"seed_{seed:06d}" / f"{method}.json" for method in methods}
    if relative not in allowed or same_file_path(path, copy) or copy.read_bytes() != data:
        raise ValueError(f"deal {seed}: the winning trace did not reproduce byte for byte")
    if relative not in rechecked:
        outcome = trial["outcome"]
        _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
        rechecked.add(relative)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical comparisons from different runs")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["updated_fit"]["verification"])
    routing, cases, review, models, overlap, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["later_observed_deals"] != REVIEW or report["reserved_validation_deals"] != RESERVED
            or report["updated_fit_overlap"] != overlap or report["summary"] != _summary(rows, review)):
        raise ValueError("the paired results, settings or frozen inputs differ")
    rechecked, learned = set(), 0
    for count, ((source, seed, previous), row) in enumerate(zip(cases, rows, strict=True), 1):
        methods = row["methods"]
        if (row["seed"] != seed or row["used_in_updated_fit"] is not (seed in overlap) or set(methods) != set(BUDGETS)
                or methods[CONTROL] != _reference_control(source, previous, comparison)):
            raise ValueError(f"deal {seed}: baseline or fitting membership differs from the verified inputs")
        board = FreeCellGame(seed=seed)
        for method in BUDGETS if previous["route"] == "model_branch" else (CONTROL,):
            trial = methods[method]
            search = search_opening_probes if method == CONTROL else _search(models[method])
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=search)
            _audit_winner(comparison, reproduction, seed, trial, result, opening, rechecked)
            learned += method != CONTROL
        if count % 50 == 0:
            print(f"independently audited {count}/{len(cases)} observed deals", file=sys.stderr, flush=True)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != rechecked
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent winning-trace inventories differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "observed_controls_reproduced": len(cases), "learned_model_trials_reproduced": learned,
            "observed_updated_fit_overlap_verified": len(overlap), "retrospective_model_branches_matched": len(review),
            "new_winning_traces_exact_replayed": len(rechecked), "byte_identical_files": len(rechecked) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified refreshed opening readouts")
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
        print(f"observed two-stage readout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
