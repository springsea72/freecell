"""Compare the frozen two-finalist gate on the reserved deals 8301–8350."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import calibrate_two_finalist_score_gate as calibration
from benchmarks import compare_paused_route_window_holdout as previous
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.train_matched_finalist_readout import _search_with_final_head
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from initial_branch_search import FIRST_STAGE_NODES


CONTROL, CANDIDATE = calibration.SINGLE, "final_gap_0_02"
DEALS, RESERVED = calibration.RESERVED, list(range(8351, 8401))
GATE = "0.02"
THRESHOLD = calibration.GATES[GATE]
BUDGETS = dict.fromkeys((CONTROL, CANDIDATE), FIRST_STAGE_NODES)
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "control": "--fusion-two-stage", "max_frozen_gap": THRESHOLD,
            "advance_to_followup": "at_least_one_added_win_and_no_lost_wins"}


def _inputs(verification, previous_holdout, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    ungated, _ = read_file_reference(source, report["inputs"]["ungated_readout"]["verification"])
    _, _, routing, trained, weights, refs = calibration._inputs(ungated, source)
    fit, review = (report[name]["cases"] for name in ("fit_out_of_fold", "review"))
    fit_seeds, review_seeds = ([row["seed"] for row in rows] for rows in (fit, review))
    final_grid = calibration._grid(trained["fit_out_of_fold"]["cases"])
    if (report["inputs"] != refs or report["settings"] != calibration.SETTINGS or report["final_gate"] != GATE
            or report["final_fit_grid"] != final_grid or calibration._pick(final_grid) != GATE
            or report["reserved_validation_deals"] != DEALS or fit_seeds != weights["training_seeds"]
            or review_seeds != [row["seed"] for row in trained["review"]["cases"]]
            or set(fit_seeds) & set(review_seeds) or set(fit_seeds + review_seeds).intersection(DEALS + RESERVED)
            or proof["byte_identical_reproduction"] is not True or proof["reservation_disjointness_verified"] is not True
            or proof["outer_gate_trials_reproduced"] != 2 * len(fit) or proof["frozen_review_trials_reproduced"] != 2 * len(review)):
        raise ValueError("expected the verified fixed gate and its untouched reserved deals")

    earlier_path, earlier, earlier_evidence = _archive(previous_holdout, target, summary_key="summary_independently_recounted")
    earlier_proof = json.loads(previous_holdout.read_bytes())
    if (earlier["settings"] != previous.SETTINGS or earlier["deals"] != previous.DEALS
            or earlier["reserved_validation_deals"] != DEALS or [row["seed"] for row in earlier["cases"]] != previous.DEALS
            or earlier_proof["byte_identical_reproduction"] is not True or earlier_proof["reservation_disjointness_verified"] is not True
            or earlier_proof["cli_controls_recorded"] != len(previous.DEALS)):
        raise ValueError("expected the verified preceding terminal cohort and its reservation")
    model_inputs = earlier["inputs"]["holdout_inputs"]
    count, data_splits = _replication_plan(earlier_path, model_inputs, earlier["splits"], earlier["historical_deals_isolated"],
                                          earlier["deals"], DEALS)
    _replication_plan(earlier_path, model_inputs, data_splits, count, DEALS, RESERVED)
    window, _ = read_file_reference(earlier_path, model_inputs["window"])
    terminal = load_fusion_routing(window)
    if (routing.first_probe_readout is not None or terminal.first_probe_readout is not None
            or any(not same_file_path(getattr(routing, key), getattr(terminal, key)) for key in ("value_checkpoint", "action_checkpoint"))):
        raise ValueError("the terminal and fitted readout use different frozen models or promotion rules")
    value, _, torch = routing._opening_models()
    head = _load_head(value.model.state_value, weights["final"], torch)
    candidate = partial(_search_with_final_head, head=head, encoder=value.model.state_encoder, torch=torch,
                        max_frozen_gap=THRESHOLD)
    inputs = {"gate_calibration": evidence, "previous_holdout": earlier_evidence,
              "readout": _references(source, refs["weights"], target), "frozen_models": _references(earlier_path, model_inputs, target)}
    return routing, window, candidate, inputs, count, data_splits


def _winner(probes):
    order = {index: position for position, index in enumerate(probes["shortlist"])}
    return max((p for p in probes["second_attempts"] if p["score"] is not None),
               key=lambda p: (p["score"], -order[p["opening_index"]]))["opening_index"]


def _terminal_gate(row):
    frozen, guarded = (row["methods"][method] for method in BUDGETS)
    if any(frozen[field] != guarded[field] for field in ("route", "first_stage", "first_stage_expanded_nodes")):
        raise ValueError("final scoring changed the first stage or the route")
    gap = None
    if frozen["route"] == "model_branch":
        baseline, candidate = (trial["probes"] for trial in (frozen, guarded))
        if (baseline["shortlist"] != candidate["shortlist"] or baseline["first_attempts"] != candidate["first_attempts"]
                or [{**entry, "score": control["score"]} for entry, control in zip(candidate["second_attempts"], baseline["second_attempts"], strict=True)]
                != baseline["second_attempts"]):
            raise ValueError("final scoring changed the shortlist, promotions or probe outcomes")
        if any((control["score"] is None) != (entry["score"] is None)
               for entry, control in zip(candidate["second_attempts"], baseline["second_attempts"], strict=True)):
            raise ValueError("final scoring changed which queues paused")
        scores = [entry["score"] for entry in baseline["second_attempts"] if entry["score"] is not None]
        if len(scores) == 2:
            gap = abs(scores[0] - scores[1])
    permitted = gap is not None and gap <= THRESHOLD
    changed = permitted and baseline["selected_index"] != candidate["selected_index"]
    if permitted:
        if any(probes["selected_index"] != _winner(probes) for probes in (baseline, candidate)):
            raise ValueError("a continuation did not follow the recorded final ranking")
        for field in ("node_limit", "opening_probe_phase", "opening_nodes_allocated", "selected_opening_nodes"):
            if frozen["outcome"][field] != guarded["outcome"][field]:
                raise ValueError("final scoring changed the allocated budgets")
        if not changed and (frozen["outcome"] != guarded["outcome"] or frozen.get("winning_path") != guarded.get("winning_path")):
            raise ValueError("the same selected queue produced different outcomes")
    elif frozen != guarded:
        raise ValueError("a guarded trial changed the outcome or scores outside the permitted margin")
    return {"frozen_gap": gap, "learning_permitted": permitted, "changed_opening": changed}


def _summary(rows):
    for row in rows:
        if row["gate"] != _terminal_gate(row):
            raise ValueError("recorded gate diagnostics do not match the paired trials")
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pair = summary["pairs_vs_control"][CANDIDATE]
    return {**summary, "learning_permitted_seeds": [row["seed"] for row in rows if row["gate"]["learning_permitted"]],
            "changed_opening_seeds": [row["seed"] for row in rows if row["gate"]["changed_opening"]],
            "meets_followup_criterion": bool(pair["candidate_only"]) and not pair["control_only"]}


def run(verification, previous_holdout, output):
    routing, window, candidate, inputs, count, data_splits = _inputs(verification, previous_holdout, output / "comparison.json")
    print(f"verified the frozen 0.02 gate and isolated {DEALS[0]}–{DEALS[-1]} from {count} historical deals", file=sys.stderr, flush=True)
    rows = paired._measure_deals(DEALS, routing, window, output, budgets=BUDGETS, candidate_probes=candidate)
    for row in rows:
        row["gate"] = _terminal_gate(row)
    return {"inputs": inputs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": data_splits,
            "deals": DEALS, "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical independent gate holdouts")
    report = json.loads(raw)
    gate_proof, earlier_proof = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                                 for key in ("gate_calibration", "previous_holdout"))
    routing, _, candidate, refs, count, data_splits = _inputs(gate_proof, earlier_proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != data_splits or [row["seed"] for row in rows] != DEALS or report["summary"] != _summary(rows)):
        raise ValueError("the reserved seeds, frozen settings or paired summary changed")
    details = paired._audit_cases(comparison, reproduction, rows, routing, budgets=BUDGETS, candidate_probes=candidate)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "cli_controls_recorded": len(DEALS), "terminal_configurations_reproduced": len(DEALS) * len(BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 0.02 score gate")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--previous-holdout", type=Path, help="verified terminal holdout for 8251–8300")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.previous_holdout is None):
        parser.error("supply --verification and --previous-holdout together")
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.previous_holdout, args.output_dir.resolve())
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"two-finalist score gate holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
