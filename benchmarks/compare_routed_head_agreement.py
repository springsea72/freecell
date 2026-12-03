"""Require the two learned readouts to agree before replacing the frozen leader."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_preserved_leader_heads as observed
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES


CONTROL, CANDIDATE = observed.CONTROL, "learned_agreement_else_frozen_leader"
BUDGETS = dict.fromkeys((CONTROL, CANDIDATE), FIRST_STAGE_NODES)
DEALS, RESERVED = observed.DEALS, observed.RESERVED
SETTINGS = {**observed.SETTINGS, "first_stage_nodes": BUDGETS,
            "final_selection": {CONTROL: "frozen", CANDIDATE: "agree_at_20_and_50_else_pending_frozen_leader"}}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    prior = read_file_reference(source, report["inputs"]["historical_review"]["verification"])[0]
    routing, archived, review_by_seed, models, refs = observed._inputs(prior, source)
    cases = report["cases"]
    summary = observed._summary(cases, review_by_seed)
    if (report["inputs"] != refs or report["settings"] != observed.SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != summary
            or [row["seed"] for row in cases] != DEALS or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["observed_controls_reproduced"] != len(archived)
            or receipt["model_candidate_trials_reproduced"] != len(summary["model_branch_seeds"]) * 2):
        raise ValueError("expected verified preserved-leader controls and both terminal scoring arms")
    return source, routing, cases, models, {"preserved_leader_comparison": evidence}


def _decision(archived, *, method=observed.LEARNED_FINAL):
    arm = archived["methods"][method]
    if arm["route"] != "model_branch" or arm["outcome"]["opening_probe_phase"] != "continuation":
        return None
    probes = arm["probes"]
    pending = {p["opening_index"]: p["score"] for p in probes["second_attempts"] if p["score"] is not None}
    order = {index: position for position, index in enumerate(probes["shortlist"])}
    first = min(pending, key=lambda index: (-archived["learned_20"][str(index)], order[index]))
    second = min(pending, key=lambda index: (-pending[index], order[index]))
    leader = observed._promotion(archived)[0]
    preferred = leader if first != second and leader in pending else None
    return {"learned_20_leader": first, "learned_50_leader": second, "frozen_20_leader": leader,
            "preferred_opening_index": preferred, "selected_index": second if preferred is None else preferred}


def _search(models, measured):
    return observed._search(models, observed.LEARNED_FINAL, measured, require_agreement=True)


def _winning_references(source, prior, target):
    references = []
    for arm in prior["methods"].values():
        if arm["outcome"]["solved"]:
            path, raw = read_file_reference(source, arm["winning_path"])
            references.append((json.loads(raw)["moves"], _reference(path, raw, target)))
    return references


def _case(source, prior, routing, models, output):
    target = output / "comparison.json"
    seed = prior["seed"]
    control = observed._reference_control(source, prior["methods"][CONTROL], target)
    candidate = control
    if control["route"] == "model_branch":
        measured = {}
        candidate, result, opening = splits._trial(FreeCellGame(seed=seed), routing, FIRST_STAGE_NODES, run_probes=_search(models, measured))
        shortlist = candidate["probes"]["shortlist"]
        if {str(shortlist[position]): score for position, score in measured.items()} != prior["learned_20"]:
            raise ValueError("the agreement rule changed the historical first-probe scores")
        if result.solved:
            splits._record_path(output, seed, CANDIDATE, candidate, result, opening, _winning_references(source, prior, target))
    return {"seed": seed, "methods": {CONTROL: control, CANDIDATE: candidate}, "decision": _decision(prior)}


def _summary(rows, priors):
    decisions, disagreement, fallback, changed, previously_unselected = [], [], [], [], []
    for prior, row in zip(priors, rows, strict=True):
        seed = prior["seed"]
        control, candidate = (row["methods"][name] for name in BUDGETS)
        learned = prior["methods"][observed.LEARNED_FINAL]
        expected = _decision(prior)
        if row["seed"] != seed or row["decision"] != expected or any(
                learned[key] != candidate[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
            raise ValueError("the agreement trial changed its recorded decisions or route")
        if control["route"] != "model_branch":
            if control != candidate:
                raise ValueError("the agreement trial changed a deal outside the model branch")
            continue
        previous, actual = (trial["probes"] for trial in (learned, candidate))
        if any(previous[key] != actual[key] for key in ("shortlist", "first_attempts", "second_attempts")):
            raise ValueError("the terminal agreement changed the actual probe boards, scores or promotion order")
        if expected is None:
            if candidate["outcome"] != learned["outcome"]:
                raise ValueError("the agreement trial changed an outcome before terminal selection")
            continue
        decisions.append(seed)
        if (actual["selected_index"] != expected["selected_index"]
                or candidate["outcome"]["node_limit"] != learned["outcome"]["node_limit"]
                or candidate["outcome"]["opening_probe_phase"] != "continuation"):
            raise ValueError("the final queue or allocated budget does not match the terminal agreement rule")
        if expected["learned_20_leader"] != expected["learned_50_leader"]:
            disagreement.append(seed)
        if expected["preferred_opening_index"] is not None:
            fallback.append(seed)
        if actual["selected_index"] != previous["selected_index"]:
            changed.append(seed)
        if actual["selected_index"] not in {arm["probes"]["selected_index"] for arm in prior["methods"].values()}:
            previously_unselected.append(seed)
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pair = summary["pairs_vs_control"][CANDIDATE]
    return {**summary, "terminal_decision_seeds": decisions, "learned_disagreement_seeds": disagreement,
            "fallback_to_frozen_leader_seeds": fallback, "changed_opening_vs_learned_final_seeds": changed,
            "previously_unselected_queue_seeds": previously_unselected,
            "qualifies_for_followup": bool(pair["candidate_only"]) and not pair["control_only"]}


def run(verification, output):
    output = output.resolve()
    source, routing, priors, models, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for prior in priors:
        rows.append(_case(source, prior, routing, models, output))
        if len(rows) % 50 == 0:
            print(f"checked agreement on {len(rows)}/{len(priors)} observed deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows, priors)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical learned-agreement comparisons")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["preserved_leader_comparison"]["verification"])[0]
    source, routing, priors, models, refs = _inputs(proof, comparison)
    rows = report["cases"]
    summary = _summary(rows, priors)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != summary):
        raise ValueError("the historical inputs, settings, reservation or summary changed")
    traces, trials = set(), 0
    for prior, row in zip(priors, rows, strict=True):
        seed, control = row["seed"], row["methods"][CONTROL]
        if set(row["methods"]) != set(BUDGETS) or control != observed._reference_control(source, prior["methods"][CONTROL], comparison):
            raise ValueError("an archived baseline did not reproduce in the paired report")
        if control["route"] != "model_branch":
            continue
        candidate, measured = row["methods"][CANDIDATE], {}
        preference = None if row["decision"] is None else row["decision"]["preferred_opening_index"]
        result, opening = splits._audit_trial(FreeCellGame(seed=seed), candidate, routing, FIRST_STAGE_NODES,
                                              run_probes=_search(models, measured), promoted_opening_indices=observed._promotion(prior),
                                              preferred_opening_index=preference)
        shortlist = candidate["probes"]["shortlist"]
        if {str(shortlist[position]): score for position, score in measured.items()} != prior["learned_20"]:
            raise ValueError("the independently scored 20-node queues differ from the original comparison")
        trials += 1
        if not result.solved:
            if "winning_path" in candidate:
                raise ValueError("an unsuccessful candidate published a winning path")
            continue
        path, data = read_file_reference(comparison, candidate["winning_path"])
        if json.loads(data)["moves"] != splits._path_moves(result, opening):
            raise ValueError("the selected path differs from the independent search")
        known = {reference["path"]: (moves, reference) for moves, reference in _winning_references(source, prior, comparison)}
        if candidate["winning_path"]["path"] in known:
            if known[candidate["winning_path"]["path"]] != (json.loads(data)["moves"], candidate["winning_path"]):
                raise ValueError("the reused path differs from the verified prior winning trace")
            continue
        relative = Path("traces") / f"seed_{seed:06d}" / f"{CANDIDATE}.json"
        copy = reproduction.parent / relative
        if path.resolve() != (comparison.parent / relative).resolve() or same_file_path(path, copy) or copy.read_bytes() != data:
            raise ValueError("an independently produced winning trace differs")
        outcome = candidate["outcome"]
        _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
        traces.add(relative)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the winning trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "archived_controls_matched": len(DEALS), "candidate_trials_reproduced": trials,
            "previously_unselected_queues_reproduced": len(summary["previously_unselected_queue_seeds"]),
            "new_winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified preserved-leader comparison")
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
        print(f"learned agreement comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
