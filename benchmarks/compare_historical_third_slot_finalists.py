"""Replay the 120-node model branch and labeled third-slot substitutions on historical pauses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_narrow_window_finalist_labels as finalist
from benchmarks import build_narrow_window_promotion_labels as labels
from benchmarks import compare_narrow_window_later_finalist_probes as late
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import extend_narrow_window_promotion_labels as expansion
from benchmarks import train_narrow_window_third_promotion as trained
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame


PROBE = 120
SETTINGS = {**late.SETTINGS, "scope": "historical_fit_pauses_at_120_nodes",
            "scoring_pause_nodes": [late.ranks.EARLIER, PROBE], "selected_queue_caps": {str(PROBE): late.CAPS[str(PROBE)]},
            "third_slot_policy": trained.CONTROL, "replacement_scope": "uncovered_910_node_winner_in_third_slot"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof, _ = read_file_reference(source, report["inputs"]["extended_labels"]["verification"])
    expanded_source, expanded, _, _, _, refs = trained._inputs(proof, source)
    weight_path, raw_weights = read_file_reference(source, report["readout"])
    weights = json.loads(raw_weights)
    receipt = json.loads(verification.read_bytes())
    fit = expanded["fit"]
    scored = report["fit_out_of_fold"]
    seeds = [row["seed"] for row in fit["cases"]]
    if (
        report["inputs"] != refs or report["settings"] != trained.SETTINGS or report["fold_plan"] != expanded["fold_plan"]
        or report["selected_configuration"] != trained.CONTROL or report["selected_configuration"] != weights["selected_configuration"]
        or report["selected_configuration"] != trained._select(scored["summary"]) or scored["summary"] != trained._summary(scored["cases"])
        or weights["training_seeds"] != seeds or [row["seed"] for row in scored["cases"]] != seeds
        or receipt["configuration_and_weights_reproduced_before_review"] is not True
        or receipt["fit_review_and_reservation_disjointness_verified"] is not True
        or receipt["fit_deals_reproduced"] != len(seeds)
    ):
        raise ValueError("expected the independently locked current third-slot policy and complete historical fitting inventory")

    raw_source, raw = read_file_reference(expanded_source, expanded["inputs"]["later_promotion_labels"]["report"])
    promotion = json.loads(raw)
    late_source, late_raw = read_file_reference(raw_source, promotion["inputs"]["later_finalist_probes"]["report"])
    prior_120 = json.loads(late_raw)
    earlier, _ = read_file_reference(late_source, prior_120["inputs"]["frozen_readout_comparison"]["verification"])
    routing, model, readout, _, late_refs = late._inputs(earlier, late_source)
    if prior_120["inputs"] != late_refs or prior_120["settings"] != late.SETTINGS:
        raise ValueError("the locked 40-node value readout or 120-node schedule differs")
    fit40, _ = read_file_reference(late_source, late_refs["frozen_readout_comparison"]["report"])
    fit40_report = json.loads(fit40.read_bytes())
    labels40, labels40_raw = read_file_reference(fit40, fit40_report["inputs"]["labels"]["report"])
    later_fit, _ = read_file_reference(labels40, json.loads(labels40_raw)["inputs"]["historical_routes"]["verification"])
    later_roots, _ = finalist._fit_inputs(later_fit, target)
    earlier_proof, _ = read_file_reference(expanded_source, expanded["inputs"]["early_observed_controls"]["verification"])
    early_roots, _ = expansion._older_inputs(earlier_proof, target)
    roots = {seed: trial for _, seed, trial, _ in early_roots}
    roots.update({row["seed"]: row["routes"][routes.MODEL] for row in later_roots})
    groups = trained._partition_labels(expanded_source, fit["label_sources"], fit)
    if list(roots) != seeds or set(seeds) & (set(expanded["review"]["source_deals"]) | set(finalist.RESERVED)):
        raise ValueError("historical runtime replays must match the verified paused fitting seeds")
    return routing, model, readout, [(row, groups[row["seed"]], roots[row["seed"]]) for row in fit["cases"]], {
        "third_promotion_fit": evidence, "locked_third_policy": _reference(weight_path, raw_weights, target),
        "locked_40_readout": _reference(*read_file_reference(late_source, late_refs["locked_readout"]), target),
    }


def _initial(seed, archived, rows):
    first = []
    for row in rows:
        stage, pause = row["probes"][labels.STAGE], row["snapshots"][labels.STAGE]
        first.append({"opening_index": row["index"], "score": pause["frozen_value"], "pause_source": pause["source"],
                      "expanded_nodes": stage["expanded_nodes"], "reason": stage["reason"]})
    return {"seed": seed, "route": routes.MODEL, "first_stage": archived["first_stage"],
            "first_stage_expanded_nodes": archived["first_stage_expanded_nodes"],
            "probes": {"shortlist": [row["index"] for row in rows], "first_attempts": first},
            "updated_20": {str(row["index"]): row["snapshots"][labels.STAGE]["learned_value"] for row in rows}}


def _case(target, routing, model, readout, coverage, rows, archived, *, saved=None, duplicate=None, traces=None):
    seed = coverage["seed"]
    board = FreeCellGame(seed=seed)
    initial = _initial(seed, archived, rows)
    fixed = {str(row["index"]): {key: value for key, value in row["outcome"].items() if key != "trace"} for row in rows}
    baseline = coverage["baseline_promoted"]
    panels = {"archived_finalists": baseline}
    if coverage["third_slot_can_add_deal_coverage"]:
        panels.update({f"forced_{index}_3": [*baseline[:2], index] for index in coverage["unpromoted_winning_indices"]})
    if saved is not None and (saved["seed"] != seed or saved["panels"].keys() != panels.keys()):
        raise ValueError("historical replay or winning substitution panel inventory differs")
    arms = {}
    for name, planned in panels.items():
        result = late._arm(board, target, routing, model, readout, initial, name, planned, None, fixed, PROBE,
                           saved=None if saved is None else saved["panels"][name],
                           duplicate=duplicate, traces=traces)
        arms[name] = {"finalists": planned, **result}
    return {"seed": seed, "recorded_route": archived["route"], "winning_indices": coverage["winning_indices"],
            "protected_winning_indices": coverage["protected_winning_indices"],
            "unpromoted_winning_indices": coverage["unpromoted_winning_indices"], "panels": arms}


def _summary(rows):
    baseline, missing, covered, third_only, extra_wins = [], [], [], [], []
    baseline_expanded = 0
    for row in rows:
        arm = row["panels"]["archived_finalists"]
        outcome, seed = arm["trial"]["outcome"], row["seed"]
        baseline_expanded += outcome["total_expanded_nodes"]
        if outcome["solved"]:
            baseline.append(seed)
        if arm["panel_can_win"]:
            covered.append(seed)
            if not outcome["solved"]:
                missing.append(seed)
            if not row["protected_winning_indices"]:
                third_only.append(seed)
        for name, result in row["panels"].items():
            if name != "archived_finalists" and result["trial"]["outcome"]["solved"]:
                extra_wins.append({"seed": seed, "opening_index": result["trial"]["probes"]["selected_index"]})
    return {"historical_pauses": len(rows), "baseline_covered_seeds": covered, "baseline_winning_seeds": baseline,
            "baseline_missed_at_terminal_seeds": missing, "baseline_third_slot_only_seeds": third_only,
            "baseline_total_expanded_nodes": baseline_expanded, "forced_substitution_count": sum(len(row["panels"]) - 1 for row in rows),
            "forced_substitution_wins": extra_wins}


def _build(verification, target, *, recorded=None, duplicate=None):
    routing, model, readout, cases, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    rows, traces = [], set()
    prior = [None] * len(cases) if recorded is None else recorded["cases"]
    for (coverage, labels_by_seed, archived), saved in zip(cases, prior, strict=True):
        rows.append(_case(target, routing, model, readout, coverage, labels_by_seed, archived,
                          saved=saved, duplicate=duplicate, traces=traces))
        if len(rows) % 20 == 0 or len(rows) == len(cases):
            print(f"replayed {len(rows)}/{len(cases)} historical finalist panels", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": expansion.historical.DEALS + finalist.PARTITIONS["fit"],
            "observation_deals": finalist.PARTITIONS["review"], "reserved_validation_deals": finalist.RESERVED,
            "cases": rows, "summary": _summary(rows)}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical historical replay reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["third_promotion_fit"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently repeated historical outcomes or trace inventory differ")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "byte_identical_reproduction": True,
            "archived_model_trials_reproduced": len(report["cases"]),
            "forced_model_trials_reproduced": report["summary"]["forced_substitution_count"],
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified third-slot fit with its locked configuration")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"historical finalist replay failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
