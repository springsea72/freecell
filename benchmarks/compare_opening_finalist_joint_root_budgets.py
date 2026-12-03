"""Replay the observed joint-rank cohort with 70 or 100 additional opening nodes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_opening_finalist_joint_holdout_successors as scan
from benchmarks import compare_opening_finalist_joint_holdout as holdout
from benchmarks import compare_opening_finalist_joint_ranks as joint
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT


CONTROL = "joint_3750"
BUDGETS = {CONTROL: holdout.joint.three.FIRST_STAGE_NODES, "joint_3680": 3680, "joint_3650": 3650}
CAPS = {method: splits.TOTAL_NODES - first - (OPENING_CANDIDATE_LIMIT - joint.three.COUNT) * FIRST_PROBE_NODES
        - (joint.three.COUNT - 1) * joint.three.PROBE for method, first in BUDGETS.items()}
SETTINGS = {**joint.SETTINGS, "first_stage_nodes": BUDGETS, "selected_queue_cap": CAPS,
            "tail_expansions": holdout.FUSION_TAIL_EXPANSIONS,
            "selection_order": ["preserve_all_control_wins", "added_wins_descending", "first_stage_nodes_descending"]}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    holdout_proof, _ = read_file_reference(source, report["inputs"]["joint_holdout"]["verification"])
    prior, routing, model, readout, branches, refs = scan._inputs(holdout_proof, source)
    previous = json.loads(prior.read_bytes())
    rows = report["cases"]
    if (report != scan._report(refs, rows) or [row["seed"] for row in rows] != [row["seed"] for row in branches]
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["fixed_budget_outcomes_reproduced"] != report["summary"]["legal_coordinates"] * len(scan.BUDGETS)
            or receipt["original_queue_trials_reproduced"] != len(rows) or receipt["model_branch_trials_reproduced"] != len(rows) * len(scan.METHODS)
            or receipt["opening_minima_reproduced"] != sum(len(row["opening_minima"]) for row in rows)):
        raise ValueError("expected the independently verified three-budget and original-queue scan")
    targets = {}
    for row in rows:
        selected = row["methods"][holdout.CANDIDATE]["selected_index"]
        entry = row["opening_minima"].get(str(selected))
        if entry is None:
            continue
        minimum = entry["minimum_nodes"]
        _, raw = read_file_reference(source, row["successors"][selected - 1]["outcomes"][str(entry["first_tested_winning_cap"])]["trace"])
        targets[row["seed"]] = {"opening_index": selected, "minimum_nodes": minimum, "moves": json.loads(raw)["moves"]}
    if len(targets) != 1 or min(CAPS[method] for method in BUDGETS if method != CONTROL) != next(iter(targets.values()))["minimum_nodes"]:
        raise ValueError("the smaller transfer must reach exactly the verified target minimum")
    return prior, routing, model, readout, previous["cases"], targets, {"opening_budget_diagnosis": evidence}


def _audit_options(row, trial, model, readout):
    archived = {"methods": dict.fromkeys((holdout.CONTROL, holdout.CANDIDATE), trial), "updated_20": row["updated_20"]}
    return holdout._audit_options(holdout.CANDIDATE, archived, model, readout)


def _check_probes(method, trial, observations, updated):
    if trial["route"] != "model_branch":
        if observations or updated:
            raise ValueError("an original-queue search recorded model probes")
        return
    probes = trial["probes"]
    phase = trial["outcome"]["opening_probe_phase"]
    promoted = joint.equal._promoted(trial, updated, joint.equal.LEARNED_THREE)
    actual = [item["opening_index"] for item in probes["second_attempts"]]
    if actual != (promoted[:len(actual)] if phase == "second_probe_win" else promoted):
        raise ValueError("the joint promotion rule changed with the first-stage budget")
    ranks = joint._rankings(observations, probes["shortlist"])["joint"] if phase == "continuation" else []
    rank_values = {index: -rank for rank, index in enumerate(ranks, 1)}
    expected = [{**{key: item[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")},
                 "score": rank_values.get(item["opening_index"])} for item in observations[str(joint.three.PROBE)]]
    if probes["second_attempts"] != expected or (ranks and probes["selected_index"] != ranks[0]):
        raise ValueError("the joint scores or selected opening differ from the observed pauses")
    if phase == "continuation" and len(actual) == joint.three.COUNT and trial["outcome"]["node_limit"] != CAPS[method]:
        raise ValueError("the terminal queue received a different budget split")


def _path(prior, target, method, seed, trial, result, opening, previous, recorded, duplicate, shared, traces):
    if not result.solved:
        if "winning_path" in trial:
            raise ValueError("an unsuccessful search published a winning trace")
        return
    if method == CONTROL:
        path, raw = read_file_reference(prior, previous["winning_path"])
        if json.loads(raw)["moves"] != splits._path_moves(result, opening):
            raise ValueError("the current control changed its archived winning moves")
        reference = _reference(path, raw, target)
        if recorded is not None and trial.get("winning_path") != reference:
            raise ValueError("the control winning trace reference differs from the verified holdout")
        trial["winning_path"] = reference
        return
    outcome = trial["outcome"]
    if recorded is None:
        key = (outcome["node_limit"], outcome["search_start_step"])
        splits._record_path(target.parent, seed, method, trial, result, opening, shared[key])
        return
    path, raw = read_file_reference(target, trial["winning_path"])
    relative = path.resolve().relative_to(target.parent.resolve())
    allowed = Path("traces") / f"seed_{seed:06d}" / f"{method}.json"
    if json.loads(raw)["moves"] != splits._path_moves(result, opening):
        raise ValueError("a shortened-first-stage trace differs from the independently searched moves")
    if relative not in traces:
        copy = duplicate.parent / relative
        if relative != allowed or same_file_path(path, copy) or copy.read_bytes() != raw:
            raise ValueError("the independently reproduced trace path or bytes differ")
        traces.add(relative)
    _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)


def _case(prior, target, routing, model, readout, archived, focus, *, recorded, duplicate, traces):
    seed = archived["seed"]
    board = FreeCellGame(seed=seed)
    previous = archived["methods"][holdout.CANDIDATE]
    methods, diagnostics, focused = {}, {}, {}
    shared_paths = defaultdict(list)
    for method, first in BUDGETS.items():
        measured = {}
        if recorded is None:
            trial, result, opening = splits._trial(board, routing, first, run_probes=joint._search(model, readout, measured))
            updated = _scores(trial, measured)
        else:
            trial, updated = recorded["methods"][method], recorded["diagnostics"][method]["updated_20"]
            result, opening = splits._audit_trial(board, trial, routing, first, **_audit_options(recorded["diagnostics"][method], trial, model, readout))
        observations = holdout._observations(board, trial, model, readout, independent=recorded is not None)
        _check_probes(method, trial, observations, updated)
        _path(prior, target, method, seed, trial, result, opening, previous, recorded, duplicate, shared_paths, traces)
        if method == CONTROL:
            expected = {key: value for key, value in previous.items() if key != "winning_path"}
            if ({key: value for key, value in trial.items() if key != "winning_path"} != expected
                    or updated != archived["updated_20"] or observations != archived["observations"]):
                raise ValueError("the current joint-rank control did not reproduce exactly")
        methods[method] = trial
        diagnostics[method] = {"updated_20": updated, "observations": observations}
        if focus is not None:
            selected = trial.get("probes", {}).get("selected_index")
            matches = result.solved and focus["moves"] == splits._path_moves(result, opening)
            same_opening = selected == focus["opening_index"]
            if same_opening and (trial["outcome"]["node_limit"] >= focus["minimum_nodes"]) != matches:
                raise ValueError("the diagnosed opening did not follow its verified minimum and winning path")
            focused[method] = {"opening_index": selected, "node_limit": trial["outcome"]["node_limit"], "matches_verified_win": matches}
    return {"seed": seed, "methods": methods, "diagnostics": diagnostics, "diagnosed_opening": focused}


def _summary(rows):
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    deltas = summary["pairs_vs_control"]
    qualified = [method for method, entry in deltas.items() if entry["candidate_only"] and not entry["control_only"]]
    qualified.sort(key=lambda method: (-len(deltas[method]["candidate_only"]), -BUDGETS[method]))
    branch_seeds = {method: [row["seed"] for row in rows if row["methods"][method]["route"] == "model_branch"] for method in BUDGETS}
    return {**summary, "model_branch_seeds": branch_seeds, "qualifies_for_followup": qualified,
            "selected_for_followup": qualified[0] if qualified else None}


def _build(verification, target, *, recorded=None, duplicate=None):
    prior, routing, model, readout, archived, targets, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    rows, traces = [], set()
    existing = [None] * len(archived) if recorded is None else recorded["cases"]
    for old, row in zip(archived, existing, strict=True):
        rows.append(_case(prior, target, routing, model, readout, old, targets.get(old["seed"]),
                          recorded=row, duplicate=duplicate, traces=traces))
        if recorded is None and len(rows) % 10 == 0:
            print(f"compared all first-stage budgets on {len(rows)}/{len(archived)} observed deals", file=sys.stderr, flush=True)
    report = {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.DEALS, "reserved_validation_deals": holdout.RESERVED,
              "diagnosed_openings": {str(seed): {key: val for key, val in entry.items() if key != "moves"} for seed, entry in targets.items()},
              "cases": rows, "summary": _summary(rows)}
    return report, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical three-budget comparison reports")
    report = json.loads(raw)
    previous, _ = read_file_reference(comparison, report["inputs"]["opening_budget_diagnosis"]["verification"])
    reproduced, traces = _build(previous, comparison, recorded=report, duplicate=duplicate)
    if reproduced != report or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                    for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independent three-budget report or winning trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "configurations_reproduced": len(report["cases"]) * len(BUDGETS), "archived_controls_reproduced": len(report["cases"]),
            "model_branches_reprobed": sum(map(len, report["summary"]["model_branch_seeds"].values())),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified all-opening budget scan on 8601–8650")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"joint finalist three-budget comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
