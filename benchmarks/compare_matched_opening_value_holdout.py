"""Compare the frozen, 61-deal, and 74-deal first-probe scores on three holdouts."""

import argparse
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_matched_opening_labels import RESERVED as DEALS, TARGET_NODES
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_finalist_value_holdout import SETTINGS as FINALIST_SETTINGS, _selected_outcome
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure as _terminal
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_pause_value_holdout import _score_nodes
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.train_matched_opening_pause_values import SETTINGS as FIT_SETTINGS
from benchmarks.train_opening_pause_budget_extension import SETTINGS as PREVIOUS_FIT_SETTINGS
from benchmarks.train_opening_pause_budget_values import EPOCHS
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS, FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import solve_tail_progress_initial
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH
from solver import solve
from trace_io import moves_from_trace


FROZEN, PREVIOUS, MATCHED = METHODS = ("frozen_20", "balanced_61_20", "pairwise_74_20")
REPLICATION_DEALS = list(range(7251, 7301))
CONFIRMATION_DEALS = list(range(7301, 7351))
SETTINGS = {
    **{key: value for key, value in FINALIST_SETTINGS.items() if key not in
       ("first_probe_score", "final_scores", "rank_fusion_weights", "component_rank_tie")},
    "methods": list(METHODS), "first_probe_scores": {FROZEN: "frozen", PREVIOUS: "balanced_bce", MATCHED: "within_deal_pairwise"},
    "final_score": "frozen", "fixed_shortlist_diagnostic_nodes": TARGET_NODES,
}


def _head(path, report, proof_path, method, size, value, torch, target):
    proof = json.loads(proof_path.read_bytes())
    verified, verified_raw = read_file_reference(proof_path, proof["readouts"])
    readout, raw = read_file_reference(path, report["readouts"])
    exported = json.loads(raw)
    if (verified.resolve() != readout.resolve() or verified_raw != raw or exported["version"] != 1
            or exported["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"] or exported["epochs"] != EPOCHS
            or exported["training_seeds"] != report["training_seeds"] or len(set(exported["training_seeds"])) != size
            or exported["method"] != method or set(exported["stages"]) != {str(FIRST_PROBE_NODES)}):
        raise ValueError("expected the verified frozen first-probe readout")
    stage = exported["stages"][str(FIRST_PROBE_NODES)]
    if (len(stage["weight"]) != value.model.state_value.in_features
            or any(type(x) not in (int, float) or not isfinite(x) for x in (*stage["weight"], stage["bias"]))):
        raise ValueError("the frozen readout has invalid coefficients")
    return (torch.tensor([stage["weight"]], dtype=torch.float32), torch.tensor([stage["bias"]], dtype=torch.float32)), _reference(readout, raw, target)


def _inputs(verification, target):
    path, fit, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    old_proof, _ = read_file_reference(path, fit["inputs"]["historical_fit"]["verification"])
    old_path, old, old_refs = _archive(old_proof, target, summary_key=SUMMARY_KEY)
    old_receipt = json.loads(old_proof.read_bytes())
    if ({k: v for k, v in fit["settings"].items() if k != "torch_version"} != FIT_SETTINGS
            or {k: v for k, v in old["settings"].items() if k != "torch_version"} != PREVIOUS_FIT_SETTINGS
            or fit["selected_learned_method"] != proof["selected_learned_method"] or fit["selected_learned_method"] != "within_deal_pairwise"
            or old["selected_method"] != old_receipt["selected_method"] or old["selected_method"] != "balanced_bce"
            or proof["deal_partition_disjointness_verified"] is not True or proof["reserved_validation_deals_used"] is not False
            or proof["out_of_fold_live_searches_reproduced"] != 222 or proof["fit_seed_lists_independently_verified"] != 9
            or old_receipt["partition_seed_disjointness_verified"] is not True
            or old_refs["report"] != _reference(*read_file_reference(path, fit["inputs"]["historical_fit"]["report"]), target)):
        raise ValueError("the input reports do not describe the frozen 61- and 74-deal fits")
    legacy = {}
    for name in ("original", "extension"):
        _, payload = read_file_reference(path, fit["inputs"]["historical_training"][name])
        legacy[name] = json.loads(payload)["partitions"]
    original, extension = (legacy[name]["training"]["seeds"] for name in ("original", "extension"))
    review = sorted(legacy["original"]["review"]["seeds"] + legacy["extension"]["review"]["seeds"])
    label_proof, _ = read_file_reference(path, fit["inputs"]["matched_labels"]["verification"])
    label_path, label, label_refs = _archive(label_proof, target, summary_key=SUMMARY_KEY)
    if (label_refs["report"] != _reference(*read_file_reference(path, fit["inputs"]["matched_labels"]["report"]), target)
            or fit["training_cohorts"] != {"original": original, "extension": extension, "matched": label["deals"]}
            or old["training_seeds"] != original + extension or old["review_seeds"] != legacy["extension"]["review"]["seeds"]
            or fit["training_seeds"] != original + extension + label["deals"] or fit["historical_review_seeds"] != review
            or (len(old["training_seeds"]), len(fit["training_seeds"]), len(set(review))) != (61, 74, 91)
            or set(DEALS) & (set(fit["training_seeds"]) | set(review))
            or set(fit["training_seeds"]) & set(review)
            or fit["reserved_validation_deals"] != label["reserved_validation_deals"] or fit["reserved_validation_deals"] != DEALS):
        raise ValueError("the held-out deals overlap a training or review group or were not reserved")
    latest, payload = read_file_reference(label_path, label["inputs"]["replication"]["report"])
    history = json.loads(payload)
    isolated = history["historical_deals_isolated"] + len(history["deals"])
    if (history["pooled_deals"] != list(range(7101, 7201)) or isolated != 3450
            or DEALS != list(range(7201, 7251)) or set(DEALS) & set(range(3751, 3751 + isolated))):
        raise ValueError("the new batch does not follow the verified historical deals")

    window, window_raw = read_file_reference(label_path, label["inputs"]["window"])
    frozen, frozen_raw = read_file_reference(path, fit["inputs"]["frozen_manifest"])
    head_source = _reference(frozen, frozen_raw, target)
    for source, link in ((label_path, label["inputs"]["frozen_manifest"]),
                         (old_path, old["inputs"]["original_labels"]["frozen_manifest"])):
        if _reference(*read_file_reference(source, link), target) != head_source:
            raise ValueError("the frozen fits do not share weights with the routed solver")
    _check_model_splits(frozen, frozen_raw, set(DEALS) | set(fit["training_seeds"]) | set(review))
    routing = load_fusion_routing(window)
    if frozen.resolve() != routing.input_paths[4].resolve():
        raise ValueError("the live opening route uses different frozen weights")
    value, action, torch = routing._opening_models()
    previous, previous_ref = _head(old_path, old, old_proof, "balanced_bce", 61, value, torch, target)
    matched, matched_ref = _head(path, fit, verification, "within_deal_pairwise", 74, value, torch, target)
    splits = {"previous_training_deals": old["training_seeds"], "matched_training_deals": fit["training_seeds"],
              "historical_review_deals": review, "validation_deals": DEALS}
    return routing, window, (value, action, torch, {PREVIOUS: previous, MATCHED: matched}), splits, isolated, {
        "fit_74": refs, "fit_61": old_refs, "readout_74": matched_ref, "readout_61": previous_ref, "labels": label_refs,
        "previous_holdout": _reference(latest, payload, target), "frozen_manifest": head_source, "window": _reference(window, window_raw, target),
    }


def _scorer(method, value, torch, heads):
    def score(stage, nodes):
        if stage == FIRST_PROBE_NODES and method in heads:
            return _score_nodes("learned", stage, nodes, value, {stage: heads[method]}, torch)
        return _score_nodes("frozen", stage, nodes, value, {}, torch)

    return score


def _probe_without_score(attempt):
    if attempt["pending"] is None:
        return attempt
    return {**attempt, "pending": {key: value for key, value in attempt["pending"].items() if key != "value"}}


def _exhausted(trial, first_cost):
    attempts = {entry["index"]: entry["probe"] for entry in (*trial["first_attempts"], *trial["second_attempts"])}
    results = list(attempts.values())
    reason = "max_depth_exceeded" if any(row["reason"] == "max_depth_exceeded" for row in results) else "frontier_exhausted"
    return {"solved": False, "reason": reason, "explored_nodes": sum(row["explored_nodes"] for row in results),
            "generated_nodes": sum(row["generated_nodes"] for row in results), "max_frontier": max(row["max_frontier"] for row in results),
            "expanded_nodes": trial["branch_expanded_nodes"], "total_expanded_nodes": first_cost + trial["branch_expanded_nodes"],
            "path_length": 0, "opening": None, "search_start_step": 0, "node_limit": trial["total_node_limit"],
            "opening_probe_phase": trial["phase"], "opening_nodes_allocated": trial["total_node_limit"], "selected_opening_nodes": None}


def _branch(seed, board, live, baseline, models, output):
    value, action, torch, heads = models
    choices = _shortlist(board, value, action, torch)
    fixed = {item["index"]: solve(child, TARGET_NODES, PROBE_DEPTH, collapse_symmetries=True) for item, _, child in choices}
    winning = [index for index, result in fixed.items() if result.solved]
    trials, outcomes, selected = {}, {}, {}
    second_probes = {}
    for method in METHODS:
        trial, result, position = _search_two_stage(choices, value, torch, score_nodes=_scorer(method, value, torch, heads))
        first = live.first.expanded_nodes
        if method == FROZEN:
            branch = live.opening_branch
            move = None if position is None else choices[position][1]
            if ((trial["phase"], trial["total_node_limit"], trial["selected_limit"], trial["branch_expanded_nodes"], move)
                    != (branch.phase, branch.node_limit, branch.selected_limit, branch.expanded_nodes, branch.opening_move)
                    or (position is not None and result != branch.result)):
                raise ValueError("the frozen probes differ from the released terminal baseline")
            outcome = baseline
        else:
            if list(map(_probe_without_score, trial["first_attempts"])) != list(map(_probe_without_score, trials[FROZEN]["first_attempts"])):
                raise ValueError("changing promotion altered the underlying 20-node searches")
            choice = position, trial["selected_limit"]
            if position is None:
                outcome = _exhausted(trial, first)
            elif choice in selected:
                prior_result, prior = selected[choice]
                if prior_result != result:
                    raise ValueError("the same selected queue and limit returned a different path")
                outcome = {**prior, "total_expanded_nodes": first + trial["branch_expanded_nodes"],
                           "opening_nodes_allocated": trial["total_node_limit"]}
            else:
                outcome = _selected_outcome(seed, method, choices[position], trial, result, first, output)
        if position is not None and trial["selected_limit"] == TARGET_NODES and result != fixed[trial["selected_index"]]:
            raise ValueError("the selected continuation did not reproduce its fixed-budget search")
        for probe in trial["second_attempts"]:
            old = second_probes.setdefault(probe["index"], probe)
            if (_probe_without_score(old) != _probe_without_score(probe) or
                    ("value" in (old["pending"] or {}) and "value" in (probe["pending"] or {})
                     and not isclose(old["pending"]["value"], probe["pending"]["value"], abs_tol=1e-6))):
                raise ValueError("the same 50-node probe changed under the frozen final scorer")
        advanced = {probe["index"] for probe in trial["second_attempts"]}
        trials[method] = {**trial, "solved": outcome["solved"], "advanced_winning_indices": [index for index in winning if index in advanced]}
        outcomes[method] = outcome
        selected[position, trial["selected_limit"]] = result, outcome
    return [item for item, _, _ in choices], winning, trials, outcomes


def _case(seed, window, routing, models, output):
    path = output / "traces" / f"seed_{seed:06d}" / "frozen.json"
    route, progress, baseline = _terminal(seed, CANDIDATE, window, path)
    board = FreeCellGame(seed=seed)
    live = solve_tail_progress_initial(board, tail_expansions=FUSION_TAIL_EXPANSIONS, opening_search=routing.search_opening)
    _check_primary(live, route, progress, baseline)
    if baseline["solved"]:
        raw = path.read_bytes()
        prefix = [] if live.opening_move is None else [live.opening_move]
        if moves_from_trace(json.loads(raw)) != prefix + live.result.moves:
            raise ValueError("the terminal baseline followed a different winning path")
        baseline["trace"] = _reference(path, raw, output / "comparison.json")
    if route == "model_branch":
        shortlist, winning, trials, outcomes = _branch(seed, board, live, baseline, models, output)
    else:
        shortlist, winning, trials, outcomes = [], [], {}, dict.fromkeys(METHODS, baseline)
    return {"seed": seed, "route": route, "first_stage": progress, "first_stage_expanded_nodes": live.first.expanded_nodes,
            "shortlist": shortlist, "shortlist_winning_indices_at_1080": winning, "trials": trials, "methods": outcomes}


def _summary(rows):
    branch = [row for row in rows if row["trials"]]
    base_wins = {row["seed"] for row in rows if row["methods"][FROZEN]["solved"]}
    base_cost = sum(row["methods"][FROZEN]["total_expanded_nodes"] for row in rows)
    totals, wins = {}, {}
    for method in METHODS:
        wins[method] = {row["seed"] for row in rows if row["methods"][method]["solved"]}
        cost = sum(row["methods"][method]["total_expanded_nodes"] for row in rows)
        branch_extra = sum(row["methods"][method]["total_expanded_nodes"] - row["methods"][FROZEN]["total_expanded_nodes"] for row in branch)
        if cost - base_cost != branch_extra or not (wins[method] ^ base_wins) <= {row["seed"] for row in branch}:
            raise ValueError("a method changed the initial route or a non-branch outcome")
        totals[method] = {
            "solved": len(wins[method]), "winning_seeds": sorted(wins[method]), "paired_vs_frozen": _paired(wins[method], base_wins),
            "total_expanded_nodes": cost, "extra_expanded_nodes_vs_frozen": cost - base_cost,
            "branch_expanded_nodes": sum(row["trials"][method]["branch_expanded_nodes"] for row in branch),
            "changed_promotion_seeds": [row["seed"] for row in branch if [p["index"] for p in row["trials"][method]["second_attempts"]]
                                        != [p["index"] for p in row["trials"][FROZEN]["second_attempts"]]],
            "changed_selection_seeds": [row["seed"] for row in branch
                                        if row["trials"][method]["selected_index"] != row["trials"][FROZEN]["selected_index"]],
            "advanced_winning_seeds_at_1080": [row["seed"] for row in branch if row["trials"][method]["advanced_winning_indices"]],
        }
    return {"methods": totals, "matched_vs_previous": _paired(wins[MATCHED], wins[PREVIOUS]),
            "routes": dict(Counter(row["route"] for row in rows)), "model_branch_seeds": [row["seed"] for row in branch],
            "shortlist_winning_seeds_at_1080": [row["seed"] for row in branch if row["shortlist_winning_indices_at_1080"]]}


def _winning_traces(rows):
    traces = {}
    for row in rows:
        for outcome in row["methods"].values():
            if outcome["solved"]:
                ref = outcome["trace"]
                if traces.setdefault(ref["path"], ref) != ref:
                    raise ValueError("the same winning trace has conflicting fingerprints")
    return traces


def _check_holdout(verification, target, refs, splits, count, deals, *, first=None):
    path, report, archive = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    actual = {name: (_reference(*read_file_reference(path, ref), target) if "path" in ref else
                     {key: _reference(*read_file_reference(path, link), target) for key, link in ref.items()})
              for name, ref in report["inputs"].items()}
    rows = report["cases"]
    traces = _winning_traces(rows)
    if (report["settings"] != SETTINGS or report["splits"] != splits or actual != refs
            or report["historical_deals_isolated"] != count or report["deals"] != deals
            or [row["seed"] for row in rows] != deals or report["summary"] != _summary(rows)
            or proof["partition_seed_disjointness_verified"] is not True
            or proof["terminal_baselines_reproduced"] != len(rows) or proof["paired_policy_outcomes_reproduced"] != len(METHODS) * len(rows)
            or proof["actual_staged_searches_reproduced"] != len(METHODS) * len(report["summary"]["model_branch_seeds"])
            or proof["exact_replayed_winning_traces"] != len(traces)):
        raise ValueError("expected the verified comparison with the same frozen readouts")
    if first is None:
        if "pooled_summary" in report:
            raise ValueError("expected the single-cohort first comparison")
    else:
        joined = first["cases"] + rows
        if (report["first_summary"] != first["summary"] or report["pooled_deals"] != first["deals"] + deals
                or report["pooled_summary"] != _summary(joined)
                or proof["pooled_summary_independently_recounted"] is not True
                or proof["pooled_policy_outcomes_recounted"] != len(METHODS) * len(joined)
                or proof["pooled_terminal_baselines_verified"] != len(joined)
                or proof["pooled_exact_replayed_winning_traces"] != len(traces) + len(_winning_traces(first["cases"]))):
            raise ValueError("the first two cohorts do not reproduce the verified pooled results")
        _check_pooled(first["summary"], report["summary"], report["pooled_summary"])
    for row in rows:
        if set(row["methods"]) != set(METHODS):
            raise ValueError("the archived comparison does not cover all methods")
        if row["route"] == "model_branch":
            if set(row["trials"]) != set(METHODS):
                raise ValueError("an archived model branch lacks a live staged search")
        elif (row["trials"] or row["shortlist"] or row["shortlist_winning_indices_at_1080"]
              or any(outcome != row["methods"][FROZEN] for outcome in row["methods"].values())):
            raise ValueError("an archived outcome changed outside the model branch")
    for trace in traces.values():
        read_file_reference(path, trace)
    return report, archive


def _replication_plan(target, refs, splits, count, past_deals, new_deals):
    historical = set(range(3751, 3751 + count)) | set(past_deals)
    new = set(new_deals)
    fit_and_review = set(splits["previous_training_deals"] + splits["matched_training_deals"] + splits["historical_review_deals"])
    start = 3751 + count + len(past_deals)
    if (historical != set(range(3751, start)) or new_deals != list(range(start, start + 50))
            or new.intersection(historical | fit_and_review)):
        raise ValueError("the replication deals intersect historical, training, or review deals")
    manifest, raw = read_file_reference(target, refs["frozen_manifest"])
    _check_model_splits(manifest, raw, new)
    return len(historical), {**splits, "validation_deals": new_deals}


def _check_pooled(first, second, combined):
    if combined["routes"] != dict(Counter(first["routes"]) + Counter(second["routes"])):
        raise ValueError("pooled route counts differ from the two cohorts")
    for field in ("model_branch_seeds", "shortlist_winning_seeds_at_1080"):
        if combined[field] != first[field] + second[field]:
            raise ValueError(f"pooled seed list differs from the two cohorts: {field}")
    for method in METHODS:
        early, late, joined = (summary["methods"][method] for summary in (first, second, combined))
        for field, value in joined.items():
            expected = ({key: early[field][key] + late[field][key] for key in value}
                        if field == "paired_vs_frozen" else early[field] + late[field])
            if value != expected:
                raise ValueError(f"pooled {method} result differs from the two cohorts: {field}")
    if combined["matched_vs_previous"] != {key: first["matched_vs_previous"][key] + second["matched_vs_previous"][key]
                                          for key in combined["matched_vs_previous"]}:
        raise ValueError("pooled differences between the two learned readouts do not match")


def run(verification, output, *, first_holdout=None, second_holdout=None):
    if second_holdout is not None and first_holdout is None:
        raise ValueError("the third comparison requires both earlier holdouts")
    target = output / "comparison.json"
    routing, window, models, splits, count, refs = _inputs(verification, target)
    deals, first, second = DEALS, None, None
    if first_holdout is not None:
        first, refs["first_holdout"] = _check_holdout(first_holdout, target, refs, splits, count, DEALS)
        count, splits = _replication_plan(target, refs, splits, count, DEALS, REPLICATION_DEALS)
        deals = REPLICATION_DEALS
    if second_holdout is not None:
        second, refs["second_holdout"] = _check_holdout(second_holdout, target, refs, splits, count, REPLICATION_DEALS, first=first)
        count, splits = _replication_plan(target, refs, splits, count, REPLICATION_DEALS, CONFIRMATION_DEALS)
        deals = CONFIRMATION_DEALS
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_case(seed, window, routing, models, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"checked all three scores on {len(rows)}/{len(deals)} independent deals", file=sys.stderr, flush=True)
    summary = _summary(rows)
    report = {"inputs": refs, "settings": SETTINGS, "splits": splits, "historical_deals_isolated": count, "deals": deals,
              "cases": rows, "summary": summary}
    if first is not None:
        earlier_rows = first["cases"] if second is None else first["cases"] + second["cases"]
        earlier_summary = first["summary"] if second is None else second["pooled_summary"]
        joined = earlier_rows + rows
        pooled = _summary(joined)
        _check_pooled(earlier_summary, summary, pooled)
        report.update(first_summary=first["summary"], pooled_deals=[row["seed"] for row in joined], pooled_summary=pooled)
    if second is not None:
        report.update(second_summary=second["summary"], first_two_summary=second["pooled_summary"])
    return report


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 74-deal fit")
    parser.add_argument("--first-holdout", type=Path, help="verified 7201–7250 comparison for the 7251–7300 replication")
    parser.add_argument("--second-holdout", type=Path, help="verified 7251–7300 comparison for the 7301–7350 confirmation")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir, first_holdout=args.first_holdout, second_holdout=args.second_holdout))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched opening value holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
