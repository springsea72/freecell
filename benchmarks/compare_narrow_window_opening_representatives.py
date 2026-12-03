"""Compare rightmost free-cell representatives on all 8701–8800 first-stage pauses."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_narrow_window_failed_openings as failed
from benchmarks import compare_joint_rank_narrow_window_pauses as pauses
from benchmarks import compare_joint_rank_paused_routes as archived_routes
from benchmarks import compare_opening_finalist_joint_holdout as joint
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks import compare_opening_finalist_joint_root_budgets as roots
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame, MoveType, symmetric_state_key
from initial_branch_search import FIRST_STAGE_NODES
from opening_fusion import opening_probe_candidates


CONTROL, CANDIDATE = "current", "rightmost_free_cell"
METHODS = dict.fromkeys((CONTROL, CANDIDATE), FIRST_STAGE_NODES)
DECISION = routes.DECISIONS[routes.MODEL]
SETTINGS = {**pauses.SETTINGS, "scope": "forced_model_on_all_first_stage_pauses",
            "representatives": list(METHODS), "candidate_rule": "same_class_same_card_rightmost_free_cell"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof, _ = read_file_reference(source, report["inputs"]["dual_route_comparison"]["verification"])
    origin, routing, model, readout, paused, missed, audited = failed._verified_pauses(proof, source)
    rows, receipt = report["cases"], json.loads(verification.read_bytes())
    if (
        [row["seed"] for row in rows] != missed
        or report != failed._report({"dual_route_comparison": audited}, rows)
        or receipt["fixed_budget_outcomes_reproduced"] != report["summary"]["legal_coordinates"]
        or receipt["model_branch_trials_reproduced"] != len(missed)
        or receipt["reservation_disjointness_verified"] is not True
    ):
        raise ValueError("expected the verified all-opening scan and its matching dual-route cohort")
    return origin, routing, model, readout, paused, {"failed_opening_scan": evidence}


def _rightmost_choices(board, *models):
    return _free_cell_choices(board, *models, choose=max)


def _leftmost_choices(board, *models):
    return _free_cell_choices(board, *models, choose=min)


def _free_cell_choices(board, *models, choose):
    choices = opening_probe_candidates(board, *models)
    replacements = {}
    for index, move in enumerate(board.generate_legal_moves(), 1):
        if move.move_type == MoveType.COL_TO_FREE:
            prior = replacements.get(move.from_idx)
            if prior is None or choose(move.to_idx, prior[1].to_idx) == move.to_idx:
                replacements[move.from_idx] = (index, move)
    replaced = []
    for choice in choices:
        move = choice.move
        if move.move_type != MoveType.COL_TO_FREE:
            replaced.append(choice)
            continue
        index, alternative = replacements[move.from_idx]
        child = board.clone()
        if not child.apply_move(alternative) or symmetric_state_key(child.state_key()) != symmetric_state_key(choice.board.state_key()):
            raise ValueError("a free-cell representative changed its opening class")
        replaced.append(replace(choice, index=index, move=alternative, board=child))
    return replaced


def _trial(target, routing, model, readout, source, archived, method, board, baseline, *, saved=None, duplicate=None, traces=None):
    seed = archived["seed"]
    old = archived["routes"][routes.MODEL]
    get_choices = _rightmost_choices if method == CANDIDATE else None
    if saved is None:
        measured = {}
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, should_continue=DECISION,
                                               run_probes=ranks._search(model, readout, measured), get_choices=get_choices)
        updated = _scores(trial, measured)
    else:
        trial, updated = saved["methods"][method], saved["diagnostics"][method]["updated_20"]
        result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=DECISION,
                                              get_choices=get_choices,
                                              **roots._audit_options(saved["diagnostics"][method], trial, model, readout))
    observations = joint._observations(board, trial, model, readout, independent=saved is not None)
    roots._check_probes(roots.CONTROL, trial, observations, updated)
    diagnostics = {"updated_20": updated, "observations": observations}
    if any(trial[key] != old[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
        raise ValueError("forcing the model route changed the archived first-stage pause")
    if method == CONTROL and ({key: value for key, value in trial.items() if key != "winning_path"} !=
                              {key: value for key, value in old.items() if key != "winning_path"} or
                              diagnostics != archived["model_diagnostics"]):
        raise ValueError("the control differs from the archived model branch")

    reference = old.get("winning_path")
    if method == CANDIDATE and reference is not None:
        _, payload = read_file_reference(source, reference)
        if (trial["outcome"]["node_limit"] != baseline["outcome"]["node_limit"] or
                json.loads(payload)["moves"] != splits._path_moves(result, opening)):
            reference = None
    if saved is not None:
        archived_routes._check_trace(source, target, duplicate, seed, method, trial, result, opening, reference, traces)
    elif result.solved:
        if reference is None:
            splits._record_path(target.parent, seed, method, trial, result, opening, [])
        else:
            path, raw = read_file_reference(source, reference)
            if json.loads(raw)["moves"] != splits._path_moves(result, opening):
                raise ValueError("the control winning path differs from the archived trace")
            trial["winning_path"] = _reference(path, raw, target)
    return trial, diagnostics


def _case(target, source, routing, model, readout, archived, *, saved=None, duplicate=None, traces=None):
    seed = archived["seed"]
    board = FreeCellGame(seed=seed)
    methods, diagnostics = {}, {}
    for method in METHODS:
        methods[method], diagnostics[method] = _trial(target, routing, model, readout, source, archived, method, board,
                                                     methods.get(CONTROL), saved=saved, duplicate=duplicate, traces=traces)
    shortlists = [methods[method]["probes"]["shortlist"] for method in METHODS]
    coordinates = {info["index"]: info for _, _, info in failed.scan._coordinates(seed)}
    groups = [[coordinates[index]["symmetry_class"] for index in shortlist] for shortlist in shortlists]
    if groups[0] != groups[1]:
        raise ValueError("the substitution changed which classes received probes")
    return {"seed": seed, "selected_route": archived["selected_route"],
            "continued_root_solved": archived["routes"][routes.CONTINUE]["outcome"]["solved"],
            "peak_age": archived["expanded_since_first_peak"], "shortlist_classes": groups[0],
            "methods": methods, "diagnostics": diagnostics}


def _report(refs, rows):
    summary = splits._summary(rows, splits=METHODS, control=CONTROL)
    summary["changed_shortlist_seeds"] = [
        row["seed"] for row in rows if row["methods"][CONTROL]["probes"]["shortlist"] != row["methods"][CANDIDATE]["probes"]["shortlist"]
    ]
    summary["changed_selection_seeds"] = [
        row["seed"] for row in rows
        if row["methods"][CONTROL]["probes"]["selected_index"] != row["methods"][CANDIDATE]["probes"]["selected_index"]
    ]
    summary["wins_with_current_routing"] = {
        method: [row["seed"] for row in rows if (
            row["methods"][method]["outcome"]["solved"] if row["selected_route"] == routes.MODEL else row["continued_root_solved"])]
        for method in METHODS
    }
    return {"inputs": refs, "settings": SETTINGS, "source_deals": pauses.DEALS,
            "reserved_validation_deals": pauses.RESERVED, "cases": rows, "summary": summary}


def _build(verification, target, *, recorded=None, duplicate=None):
    source, routing, model, readout, paused, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    rows, traces = [], set()
    previous = [None] * len(paused) if recorded is None else recorded["cases"]
    for archived, saved in zip(paused, previous, strict=True):
        rows.append(_case(target, source, routing, model, readout, archived, saved=saved, duplicate=duplicate, traces=traces))
        if len(rows) % 10 == 0 or len(rows) == len(paused):
            print(f"compared both model shortlists on {len(rows)}/{len(paused)} first-stage pauses", file=sys.stderr, flush=True)
    return _report(refs, rows), traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical representative comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["failed_opening_scan"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently reproduced trials, summary or winning traces differ")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "byte_identical_files": len(traces) + 1,
            "reservation_disjointness_verified": True, "model_trials_reproduced": len(report["cases"]) * len(METHODS),
            "archived_control_trials_matched": len(report["cases"]), "new_winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified all-opening scan of the two-route failures")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening representative comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
