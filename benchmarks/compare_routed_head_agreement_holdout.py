"""Evaluate the fixed learned-agreement rule on the reserved deals 8401–8450."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_budget_split_holdout as paired
from benchmarks import compare_routed_head_agreement as agreement
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_original_leader_holdout as previous
from benchmarks import compare_routed_preserved_leader_heads as promotion
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from opening_probe_search import ADVANCE


CONTROL, CANDIDATE = agreement.CONTROL, agreement.CANDIDATE
BUDGETS = agreement.BUDGETS
DEALS, RESERVED = agreement.RESERVED, list(range(8451, 8501))
SETTINGS = {**agreement.SETTINGS, "control": "--fusion-two-stage"}


def _inputs(verification, target):
    summary_key = "summary_independently_recounted"
    source, report, evidence = _archive(verification, target, summary_key=summary_key)
    receipt = json.loads(verification.read_bytes())
    prior = read_file_reference(source, report["inputs"]["preserved_leader_comparison"]["verification"])[0]
    prior_path, routing, priors, models, refs = agreement._inputs(prior, source)
    summary = agreement._summary(report["cases"], priors)
    branches = summary["methods"][CONTROL]["routes"].get("model_branch", 0)
    if (report["inputs"] != refs or report["settings"] != agreement.SETTINGS or report["deals"] != agreement.DEALS
            or report["reserved_validation_deals"] != DEALS or report["summary"] != summary or summary["qualifies_for_followup"] is not True
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["archived_controls_matched"] != len(priors)
            or receipt["candidate_trials_reproduced"] != branches):
        raise ValueError("expected the verified agreement rule and its untouched reserved deals")

    previous_report = json.loads(prior_path.read_bytes())
    earlier_path, earlier, earlier_evidence = _linked_archive(prior_path, previous_report["inputs"]["latest_holdout"], target,
                                                             summary_key=summary_key)
    if (earlier["settings"] != previous.SETTINGS or earlier["deals"] != previous.DEALS or earlier["reserved_validation_deals"] != DEALS):
        raise ValueError("the preceding independent comparison differs from the agreed reservation")
    gate_path, gate, _ = _linked_archive(earlier_path, earlier["inputs"]["previous_holdout"], target, summary_key=summary_key)
    count, data_splits = _replication_plan(gate_path, gate["inputs"]["frozen_models"], earlier["splits"],
                                          earlier["historical_deals_isolated"], earlier["deals"], DEALS)
    _replication_plan(gate_path, gate["inputs"]["frozen_models"], data_splits, count, DEALS, RESERVED)
    window = read_file_reference(gate_path, gate["inputs"]["frozen_models"]["window"])[0]
    terminal = load_fusion_routing(window)
    if (routing.first_probe_readout is not None or terminal.first_probe_readout is not None
            or any(not same_file_path(getattr(routing, key), getattr(terminal, key)) for key in ("value_checkpoint", "action_checkpoint"))):
        raise ValueError("the terminal and candidate do not use the same frozen opening model")
    return routing, window, models, count, data_splits, {"agreement_comparison": evidence, "previous_holdout": earlier_evidence}


def _scores(trial, measured):
    shortlist = trial.get("probes", {}).get("shortlist", ())
    return {str(shortlist[position]): score for position, score in measured.items()}


def _summary(rows):
    decision_seeds, disagreement, fallback, promotion_changes, opening_changes = [], [], [], [], []
    for row in rows:
        seed = row["seed"]
        control, candidate = (row["methods"][name] for name in BUDGETS)
        if any(control[key] != candidate[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
            raise ValueError("the agreement changed the first-stage route or effort")
        if control["route"] != "model_branch":
            if control != candidate or row["learned_20"] or row["decision"] is not None:
                raise ValueError("a deal outside the model branch changed")
            continue
        base, trial = (arm["probes"] for arm in (control, candidate))
        promoted = promotion._promotion(row)
        actual = [probe["opening_index"] for probe in trial["second_attempts"]]
        phase = candidate["outcome"]["opening_probe_phase"]
        if (trial["shortlist"] != base["shortlist"] or trial["first_attempts"] != base["first_attempts"]
                or actual != (promoted[:len(actual)] if phase == "second_probe_win" else promoted)
                or (phase == "continuation" and len(promoted) == ADVANCE and candidate["outcome"]["node_limit"] != SETTINGS["finalist_cap"])):
            raise ValueError("the live candidate changed the shortlist, promotion order or budget")
        if actual != [probe["opening_index"] for probe in base["second_attempts"]]:
            promotion_changes.append(seed)
        if trial["selected_index"] != base["selected_index"]:
            opening_changes.append(seed)
        decision = agreement._decision(row, method=CANDIDATE)
        if row["decision"] != decision:
            raise ValueError("the terminal agreement outcome does not match the recorded scores")
        if decision is not None:
            if trial["selected_index"] != decision["selected_index"]:
                raise ValueError("the terminal choice does not follow the frozen agreement rule")
            decision_seeds.append(seed)
            if decision["learned_20_leader"] != decision["learned_50_leader"]:
                disagreement.append(seed)
            if decision["preferred_opening_index"] is not None:
                fallback.append(seed)
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pair = summary["pairs_vs_control"][CANDIDATE]
    return {**summary, "terminal_decision_seeds": decision_seeds, "learned_disagreement_seeds": disagreement,
            "fallback_to_frozen_leader_seeds": fallback, "changed_promotion_seeds": promotion_changes,
            "changed_opening_seeds": opening_changes, "qualifies_for_followup": bool(pair["candidate_only"]) and not pair["control_only"]}


def run(verification, output):
    output = output.resolve()
    routing, window, models, count, data_splits, refs = _inputs(verification, output / "comparison.json")
    print(f"verified the fixed rule and the untouched {DEALS[0]}–{DEALS[-1]} cohort against {count} historical deals",
          file=sys.stderr, flush=True)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in DEALS:
            measured = {}
            row = paired._case(seed, routing, window, output, scratch, BUDGETS, None, candidate_probes=agreement._search(models, measured))
            row["learned_20"] = _scores(row["methods"][CANDIDATE], measured)
            row["decision"] = agreement._decision(row, method=CANDIDATE)
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"compared {len(rows)}/{len(DEALS)} reserved deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": data_splits, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def _audit_options(row, models):
    if row["methods"][CONTROL]["route"] != "model_branch":
        return {}
    measured = {}
    run_probes = agreement._search(models, measured)

    def check_scores(boards, frozen, **options):
        result = run_probes(boards, frozen, **options)
        if _scores(row["methods"][CANDIDATE], measured) != row["learned_20"]:
            raise ValueError("independent first-probe readout scores differ")
        return result

    decision = row["decision"]
    return {"run_probes": check_scores, "promoted_opening_indices": promotion._promotion(row),
            "preferred_opening_index": None if decision is None else decision["preferred_opening_index"]}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent learned-agreement holdouts")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["agreement_comparison"]["verification"])[0]
    routing, _, models, count, data_splits, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != data_splits or [row["seed"] for row in rows] != DEALS or report["summary"] != _summary(rows)):
        raise ValueError("the fixed rule, paired summary or reserved deals changed")
    details = paired._audit_cases(comparison, reproduction, rows, routing, budgets=BUDGETS,
                                  candidate_audit_options=lambda row: _audit_options(row, models))
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "cli_controls_recorded": len(DEALS), "terminal_configurations_reproduced": len(DEALS) * len(BUDGETS), **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified learned-agreement comparison for 8101–8400")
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
        print(f"learned-agreement reserved holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
