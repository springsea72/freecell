"""Evaluate the locked 60-node frozen final score on the reserved deals 8451–8500."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_head_agreement_holdout as previous
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_pauses as observed
from benchmarks import compare_routed_refreshed_opening_heads as prior
from benchmarks import compare_routed_updated_head_rules as promotion
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, SECOND_PROBE_NODES


CONTROL, CANDIDATE = observed.CONTROL, "frozen_60"
FINAL_PROBE = 60
BUDGETS = {method: observed.BUDGETS[method] for method in (CONTROL, CANDIDATE)}
DEALS, RESERVED = previous.RESERVED, list(range(8501, 8551))
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "control": "--fusion-two-stage",
            "candidate_promotion": observed.SETTINGS["promotion"], "candidate_final_scoring": "frozen",
            "probe_nodes": {CONTROL: [FIRST_PROBE_NODES, SECOND_PROBE_NODES], CANDIDATE: [FIRST_PROBE_NODES, FINAL_PROBE]},
            "finalist_caps": {CONTROL: prior.SETTINGS["finalist_cap"], CANDIDATE: observed.CAPS[FINAL_PROBE]},
            "qualify": "preserve_all_control_wins_and_add_at_least_one"}


def _linked(source, report, name, target):
    return _linked_archive(source, report["inputs"][name], target, summary_key=prior.SUMMARY_KEY)


def _reservation(cross_path, target):
    cross = json.loads(cross_path.read_bytes())
    refreshed_path, refreshed, _ = _linked(cross_path, cross, "observed_comparison", target)
    recent_path, recent, evidence = _linked(refreshed_path, refreshed, "later_controls", target)
    earlier_path, earlier, _ = _linked(recent_path, recent, "previous_holdout", target)
    gate_path, gate, _ = _linked(earlier_path, earlier, "previous_holdout", target)
    model_refs = gate["inputs"]["frozen_models"]
    count, data_splits = _replication_plan(gate_path, model_refs, recent["splits"], recent["historical_deals_isolated"], recent["deals"], DEALS)
    _replication_plan(gate_path, model_refs, data_splits, count, DEALS, RESERVED)
    window, window_raw = read_file_reference(gate_path, model_refs["window"])
    weights, raw = read_file_reference(refreshed_path, refreshed["inputs"]["updated_weights"])
    updated_fit = json.loads(raw)["training_seeds"]
    if (recent["settings"] != previous.SETTINGS or recent["deals"] != previous.DEALS or recent["reserved_validation_deals"] != DEALS
            or set(updated_fit).intersection(DEALS + RESERVED) or set(prior.DEALS).intersection(DEALS + RESERVED)):
        raise ValueError("a reserved deal intersects prior observation or updated fitting")
    return window, count, {**data_splits, "updated_readout_training_deals": updated_fit}, {
        "preceding_holdout": evidence, "terminal_window": _reference(window, window_raw, target),
        "updated_readouts": _reference(weights, raw, target),
    }


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key=prior.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    proof, _ = read_file_reference(source, report["inputs"]["promotion_comparison"]["verification"])
    cross_path, routing, model, cases, unchanged, overlap, refs = observed._inputs(proof, source)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != observed.SETTINGS or report["source_deals"] != prior.DEALS
            or report["deals"] != [row["seed"] for row in cases] or report["deals"] != [row["seed"] for row in rows]
            or report["reserved_validation_deals"] != DEALS or report["updated_fit_overlap"] != overlap
            or report["summary"] != observed._summarize(rows, unchanged) or report["summary"]["qualifies_for_followup"] != [CANDIDATE]
            or observed.METHODS[CANDIDATE] != ("frozen", FINAL_PROBE)
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["live_configurations_reproduced"] != len(rows) * len(observed.METHODS)
            or receipt["archived_model_controls_matched"] != len(rows)):
        raise ValueError("expected the verified fixed 60-node candidate and its untouched reservation")
    window, count, data_splits, reservation_refs = _reservation(cross_path, target)
    terminal = load_fusion_routing(window)
    if (routing.first_probe_readout is not None or terminal.first_probe_readout is not None
            or any(not same_file_path(getattr(routing, key), getattr(terminal, key)) for key in ("value_checkpoint", "action_checkpoint"))):
        raise ValueError("the terminal baseline and candidate must share both frozen checkpoints")
    return routing, window, model, count, data_splits, {"observed_selection": evidence, **reservation_refs}


def _scores(trial, measured):
    return promotion._opening_scores(trial, measured) if trial["route"] == "model_branch" else {}


def _summary(rows):
    branches, changed_promotion, changed_opening, changed_outcome = [], [], [], []
    for row in rows:
        seed = row["seed"]
        control, candidate = (row["methods"][method] for method in BUDGETS)
        if any(control[key] != candidate[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
            raise ValueError("the candidate changed the initial route or search effort")
        if candidate["route"] != "model_branch":
            if control != candidate or row["updated_20"]:
                raise ValueError("a deal outside the model branch changed")
            continue
        branches.append(seed)
        base, trial = (arm["probes"] for arm in (control, candidate))
        _, expected = promotion._expected_promotion(control, row["updated_20"], True)
        promoted = [probe["opening_index"] for probe in trial["second_attempts"]]
        outcome = candidate["outcome"]
        phase = outcome["opening_probe_phase"]
        if (trial["shortlist"] != base["shortlist"] or trial["first_attempts"] != base["first_attempts"]
                or promoted != (expected[:len(promoted)] if phase == "second_probe_win" else expected)
                or (phase == "continuation" and len(promoted) == ADVANCE and outcome["node_limit"] != SETTINGS["finalist_caps"][CANDIDATE])):
            raise ValueError("the protected promotion, shortlist or finalist budget changed")
        if phase == "continuation":
            order = {index: position for position, index in enumerate(trial["shortlist"])}
            pending = [entry for entry in trial["second_attempts"] if entry["score"] is not None]
            best = min(pending, key=lambda entry: (-entry["score"], order[entry["opening_index"]]))["opening_index"]
            if best != trial["selected_index"]:
                raise ValueError("the terminal choice does not match the recorded frozen 60-node scores")
        if promoted != [probe["opening_index"] for probe in base["second_attempts"]]:
            changed_promotion.append(seed)
        if trial["selected_index"] != base["selected_index"]:
            changed_opening.append(seed)
        if outcome["solved"] != control["outcome"]["solved"]:
            changed_outcome.append(seed)
    stats = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    delta = stats["pairs_vs_control"][CANDIDATE]
    return {**stats, "model_branch_seeds": branches, "changed_promotion_seeds": changed_promotion,
            "changed_opening_seeds": changed_opening, "changed_outcome_seeds": changed_outcome,
            "qualifies_for_followup": bool(delta["candidate_only"]) and not delta["control_only"]}


def _measure_deals(deals, routing, window, model, output, *, confirm_candidate=None):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in deals:
            measured = {}
            search = observed._search(model, CANDIDATE, measured)
            row = paired._case(seed, routing, window, output, scratch, BUDGETS, None, candidate_probes=search)
            row["updated_20"] = _scores(row["methods"][CANDIDATE], measured)
            if confirm_candidate is not None:
                confirm_candidate(row, scratch)
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"compared {len(rows)}/{len(deals)} independent deals", file=sys.stderr, flush=True)
    return rows


def run(verification, output):
    routing, window, model, count, data_splits, refs = _inputs(verification, output / "comparison.json")
    print(f"verified the fixed rule and isolated {count} previously observed deals from {DEALS[0]}–{DEALS[-1]}", file=sys.stderr, flush=True)
    rows = _measure_deals(DEALS, routing, window, model, output)
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": data_splits, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def _audit_options(row, model):
    control = row["methods"][CONTROL]
    if control["route"] != "model_branch":
        return {}
    measured = {}
    search = observed._search(model, CANDIDATE, measured)

    def check_scores(boards, frozen, **options):
        result = search(boards, frozen, **options)
        if _scores(row["methods"][CANDIDATE], measured) != row["updated_20"]:
            raise ValueError("the independent updated promotion scores differ")
        return result

    _, promoted = promotion._expected_promotion(control, row["updated_20"], True)
    return {"run_probes": check_scores, "promoted_opening_indices": promoted, "second_probe_nodes": FINAL_PROBE}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent 60-node holdouts")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["observed_selection"]["verification"])
    routing, _, model, count, data_splits, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != data_splits or [row["seed"] for row in rows] != DEALS or report["summary"] != _summary(rows)):
        raise ValueError("the fixed settings, updated fit split or paired holdout summary changed")
    details = paired._audit_cases(comparison, reproduction, rows, routing, budgets=BUDGETS,
                                  candidate_audit_options=lambda row: _audit_options(row, model))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "updated_readout_fit_isolated": len(data_splits["updated_readout_training_deals"]),
            "cli_controls_recorded": len(DEALS), "terminal_configurations_reproduced": len(DEALS) * len(BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified observed comparison with the selected 60-node rule")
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
        print(f"60-node finalist holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
