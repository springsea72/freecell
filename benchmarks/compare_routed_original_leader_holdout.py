"""Test the fixed original-leader substitution on reserved deals 8351–8400."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_original_leader as observed
from benchmarks import compare_two_finalist_score_gate_holdout as previous
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from initial_branch_search import FIRST_STAGE_NODES


CONTROL, CANDIDATE = observed.CONTROL, observed.PREFER
BUDGETS = dict.fromkeys((CONTROL, CANDIDATE), FIRST_STAGE_NODES)
DEALS, RESERVED = observed.RESERVED, list(range(8401, 8451))
SETTINGS = {**observed.SETTINGS, "first_stage_nodes": BUDGETS, "control": "--fusion-two-stage",
            "final_choice": {name: observed.SETTINGS["final_choice"][name] for name in BUDGETS}}


def _inputs(verification, target):
    summary_key = "summary_independently_recounted"
    source, report, evidence = _archive(verification, target, summary_key=summary_key)
    receipt = json.loads(verification.read_bytes())
    prior = read_file_reference(source, report["inputs"]["finalist_count_comparison"]["verification"])[0]
    count_source, routing, cases, refs = observed._inputs(prior, source)
    summary = observed._summary(report["cases"])
    branches = sum(row["methods"][CONTROL]["route"] == "model_branch" for row in cases)
    if (report["inputs"] != refs or report["settings"] != observed.SETTINGS or report["deals"] != observed.DEALS
            or report["reserved_validation_deals"] != DEALS or report["summary"] != summary or summary["followup_candidates"] != [CANDIDATE]
            or [row["seed"] for row in report["cases"]] != observed.DEALS or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["archived_controls_matched"] != len(cases)
            or receipt["model_controls_reproduced"] != branches or receipt["candidate_trials_reproduced"] != branches * len(observed.SEARCHES)):
        raise ValueError("expected the verified original-leader candidate and its untouched reserved deals")

    count_report = json.loads(count_source.read_bytes())
    earlier_path, earlier, earlier_evidence = _linked_archive(count_source, count_report["inputs"]["gate_holdout"], target,
                                                             summary_key=summary_key)
    if (earlier["deals"] != previous.DEALS or earlier["settings"] != previous.SETTINGS or earlier["reserved_validation_deals"] != DEALS):
        raise ValueError("the preceding independent batch differs from the frozen reservation")
    model_inputs = earlier["inputs"]["frozen_models"]
    count, data_splits = _replication_plan(earlier_path, model_inputs, earlier["splits"], earlier["historical_deals_isolated"],
                                          earlier["deals"], DEALS)
    _replication_plan(earlier_path, model_inputs, data_splits, count, DEALS, RESERVED)
    window = read_file_reference(earlier_path, model_inputs["window"])[0]
    terminal = load_fusion_routing(window)
    if (routing.first_probe_readout is not None or terminal.first_probe_readout is not None
            or any(not same_file_path(getattr(routing, key), getattr(terminal, key)) for key in ("value_checkpoint", "action_checkpoint"))):
        raise ValueError("the terminal and candidate use different frozen models or first probes")
    return routing, window, count, data_splits, {"original_leader_comparison": evidence, "previous_holdout": earlier_evidence}


def _summary(rows):
    substitutions, changes, trigger_control_wins = [], [], []
    for row in rows:
        control, candidate = (row["methods"][name] for name in BUDGETS)
        swap = observed._substitution(control)
        if row["swap"] != swap:
            raise ValueError("recorded replacement diagnostics do not match the frozen first probes")
        if swap is None:
            if control != candidate:
                raise ValueError("the candidate changed a deal without a replacement")
            continue
        observed._check_substitution(control, candidate, swap)
        substitutions.append(row["seed"])
        if control["outcome"]["solved"]:
            trigger_control_wins.append(row["seed"])
        if control["probes"]["selected_index"] != candidate["probes"]["selected_index"]:
            changes.append(row["seed"])
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pair = summary["pairs_vs_control"][CANDIDATE]
    return {**summary, "substitution_seeds": substitutions, "changed_opening_seeds": changes,
            "baseline_wins_on_triggered_deals": trigger_control_wins,
            "meets_followup_criterion": bool(pair["candidate_only"]) and not pair["control_only"]}


def _candidate_audit(row):
    swap = row["swap"]
    if swap is None:
        return {}
    return {"promoted_opening_indices": swap["promoted"], "preferred_opening_index": swap["inserted"]}


def run(verification, output):
    output = output.resolve()
    routing, window, count, data_splits, refs = _inputs(verification, output / "comparison.json")
    print(f"verified the fixed rule and the untouched {DEALS[0]}–{DEALS[-1]} cohort against {count} historical deals",
          file=sys.stderr, flush=True)
    rows = paired._measure_deals(DEALS, routing, window, output, budgets=BUDGETS, candidate_probes=observed.SEARCHES[CANDIDATE])
    for row in rows:
        row["swap"] = observed._substitution(row["methods"][CONTROL])
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": data_splits, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent original-leader holdouts")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["original_leader_comparison"]["verification"])[0]
    routing, _, count, data_splits, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != data_splits or [row["seed"] for row in rows] != DEALS or report["summary"] != _summary(rows)):
        raise ValueError("the verified inputs, frozen setting or paired summary changed")
    details = paired._audit_cases(comparison, reproduction, rows, routing, budgets=BUDGETS,
                                  candidate_probes=observed.SEARCHES[CANDIDATE], candidate_audit_options=_candidate_audit)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "cli_controls_recorded": len(DEALS), "terminal_configurations_reproduced": len(DEALS) * len(BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified original-leader comparison on 8101–8350")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original-leader reserved holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
