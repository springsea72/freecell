"""Test fixed-budget shortlist coverage and single-slot promotion replacements."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_narrow_window_opening_representatives as reps
from benchmarks import compare_opening_finalist_joint_holdout as joint
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES


CAP = str(reps.SETTINGS["selected_queue_cap"])
BUDGETS = (CAP,)
SETTINGS = {**reps.SETTINGS, "scope": "rightmost_free_cell_shortlist_coverage",
            "replacement": "each_unpromoted_fixed_budget_winner_in_each_promotion_slot",
            "terminal_selection": "unchanged_joint_ranks", "oracle_diagnostic": True}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof, _ = read_file_reference(source, report["inputs"]["failed_opening_scan"]["verification"])
    _, routing, model, readout, paused, refs = reps._inputs(proof, source)
    rows = report["cases"]
    receipt = json.loads(verification.read_bytes())
    if (
        [row["seed"] for row in rows] != [row["seed"] for row in paused]
        or report != reps._report(refs, rows)
        or receipt["model_trials_reproduced"] != len(rows) * len(reps.METHODS)
        or receipt["archived_control_trials_matched"] != len(rows)
        or receipt["reservation_disjointness_verified"] is not True
    ):
        raise ValueError("expected the independently verified representative comparison on every pause")
    for row, old in zip(rows, paused, strict=True):
        for trial in row["methods"].values():
            if trial["outcome"]["solved"]:
                read_file_reference(source, trial["winning_path"])
        if row["selected_route"] != old["selected_route"]:
            raise ValueError("the representative comparison changed the recorded live route")
    return source, routing, model, readout, rows, {"representative_comparison": evidence}


def _fixed_outcomes(seed, shortlist, target, *, saved=None, duplicate=None, traces=None):
    indices = set(shortlist)
    if saved is None:
        return [
            {**info, "outcomes": scan._measure(seed, info["index"], move, child, target.parent, budgets=BUDGETS)}
            for move, child, info in scan._coordinates(seed) if info["index"] in indices
        ]
    scan._audit_coordinates(target, duplicate, saved, traces, budgets=BUDGETS, indices=indices)
    return saved["successors"]


def _replacements(promoted, winners):
    for incoming in sorted(winners - set(promoted)):
        for slot in range(len(promoted)):
            yield incoming, slot + 1, promoted[:slot] + [incoming] + promoted[slot + 1:]


def _force_trial(target, routing, model, readout, board, archived, positions, fixed, planned, *, saved=None):
    measured = {}
    search = ranks._search(model, readout, measured, promoted_positions=positions)
    if saved is None:
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, should_continue=reps.DECISION,
                                               run_probes=search, get_choices=reps._rightmost_choices)
    else:
        trial = saved["trial"]
        result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=reps.DECISION,
                                             run_probes=search, get_choices=reps._rightmost_choices, advance=ranks.three.COUNT,
                                             second_probe_nodes=ranks.three.PROBE, promoted_opening_indices=planned)

    baseline = archived["methods"][reps.CANDIDATE]
    probes, outcome = trial["probes"], trial["outcome"]
    if (
        any(trial[key] != baseline[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))
        or any(probes[key] != baseline["probes"][key] for key in ("shortlist", "first_attempts"))
        or _scores(trial, measured) != archived["diagnostics"][reps.CANDIDATE]["updated_20"]
    ):
        raise ValueError("changing a promotion slot altered the common first-stage probes")
    promoted = [attempt["opening_index"] for attempt in probes["second_attempts"]]
    early = outcome["opening_probe_phase"] == "second_probe_win"
    if promoted != (planned[:len(promoted)] if early else planned) or (
        not early and (outcome["node_limit"], outcome["opening_nodes_allocated"]) != (int(CAP), FALLBACK_NODES)
    ):
        raise ValueError("the forced promotion did not preserve the planned order and search budget")
    observations = joint._observations(board, trial, model, readout, independent=saved is not None)
    order = ranks._rankings(observations, probes["shortlist"])["joint"] if not early else []
    if not early and (not order or order[0] != probes["selected_index"]):
        raise ValueError("the terminal trial changed the original joint ranking")
    selected = fixed[probes["selected_index"]]
    if splits._result_fields(result) != {key: value for key, value in selected.items() if key != "trace"}:
        raise ValueError("the selected queue disagrees with its fixed-budget search")
    if result.solved:
        _, raw = read_file_reference(target, selected["trace"])
        if json.loads(raw)["moves"] != splits._path_moves(result, opening):
            raise ValueError("a forced win differs from the independently replayed fixed-budget trace")
        reference = selected["trace"]
        if saved is not None and trial.get("winning_path") != reference:
            raise ValueError("the forced winning trace reference changed")
        trial["winning_path"] = reference
    return {"trial": trial, "observations": observations, "terminal_rank": order}


def _case(source, target, routing, model, readout, archived, *, saved=None, duplicate=None, traces=None):
    seed = archived["seed"]
    baseline = archived["methods"][reps.CANDIDATE]
    probes, outcome = baseline["probes"], baseline["outcome"]
    shortlist = probes["shortlist"]
    successors = _fixed_outcomes(seed, shortlist, target, saved=saved, duplicate=duplicate, traces=traces)
    if sorted(shortlist) != [row["index"] for row in successors]:
        raise ValueError("the fixed searches must cover all and only the original shortlist")
    fixed = {row["index"]: row["outcomes"][CAP] for row in successors}
    all_wins = sorted(index for index, result in fixed.items() if result["solved"])
    selected = next(row for row in successors if row["index"] == probes["selected_index"])
    cost = scan._branch_expansions(probes, fixed[probes["selected_index"]]["expanded_nodes"])
    expected = {**outcome, **({"trace": baseline["winning_path"]} if outcome["solved"] else {})}
    scan._check_cli_outcome(source, target.parent, expected, {**selected, "outcome": fixed[probes["selected_index"]]},
                            baseline["first_stage_expanded_nodes"], total_expanded=cost)
    promoted = [attempt["opening_index"] for attempt in probes["second_attempts"]]
    if len(promoted) != ranks.three.COUNT or outcome["node_limit"] != int(CAP):
        raise ValueError("expected three archived finalists and the common selected queue cap")
    replacements = list(_replacements(promoted, set(all_wins)))
    original = [None] * len(replacements) if saved is None else saved["replacements"]
    trials = []
    for (incoming, slot, planned), existing in zip(replacements, original, strict=True):
        positions = tuple(shortlist.index(index) for index in planned)
        arm = _force_trial(target, routing, model, readout, FreeCellGame(seed=seed), archived, positions, fixed, planned, saved=existing)
        trials.append({"inserted_index": incoming, "replaced_index": promoted[slot - 1], "slot": slot,
                       "planned_finalists": planned, **arm})
    return {"seed": seed, "selected_route": archived["selected_route"], "peak_age": archived["peak_age"],
            "shortlist": shortlist, "successors": successors, "winning_indices": all_wins,
            "baseline_promoted": promoted, "baseline_selected": probes["selected_index"],
            "promoted_winning_indices": [index for index in promoted if index in all_wins], "replacements": trials}


def _report(refs, rows):
    covered = [row["seed"] for row in rows if row["winning_indices"]]
    promoted = [row["seed"] for row in rows if row["promoted_winning_indices"]]
    selected = [row["seed"] for row in rows if row["baseline_selected"] in row["winning_indices"]]
    rescues = [row["seed"] for row in rows if row["seed"] not in selected
               and any(arm["trial"]["outcome"]["solved"] for arm in row["replacements"])]
    return {"inputs": refs, "settings": SETTINGS, "source_deals": reps.pauses.DEALS,
            "reserved_validation_deals": reps.pauses.RESERVED, "cases": rows, "summary": {
                "fixed_budget_searches": sum(len(row["successors"]) for row in rows),
                "shortlist_covered_seeds": covered, "promoted_covered_seeds": promoted, "selected_winning_seeds": selected,
                "missed_at_promotion_seeds": sorted(set(covered) - set(promoted)),
                "missed_at_terminal_seeds": sorted(set(promoted) - set(selected)),
                "forced_replacement_count": sum(len(row["replacements"]) for row in rows), "forced_recovery_seeds": rescues}}


def _build(verification, target, *, recorded=None, duplicate=None):
    source, routing, model, readout, cases, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    rows, traces = [], set()
    previous = [None] * len(cases) if recorded is None else recorded["cases"]
    for archived, saved in zip(cases, previous, strict=True):
        if saved is not None and saved["seed"] != archived["seed"]:
            raise ValueError("the archived pause inventory differs")
        rows.append(_case(source, target, routing, model, readout, archived, saved=saved, duplicate=duplicate, traces=traces))
        if len(rows) % 10 == 0 or len(rows) == len(cases):
            print(f"checked shortlist coverage and replacement slots on {len(rows)}/{len(cases)} deals", file=sys.stderr, flush=True)
    return _report(refs, rows), traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical shortlist reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["representative_comparison"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently repeated shortlist, promotion or winning traces differ")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "reservation_disjointness_verified": True,
            "shortlist_searches_reproduced": report["summary"]["fixed_budget_searches"],
            "forced_model_trials_reproduced": report["summary"]["forced_replacement_count"],
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified rightmost representative comparison")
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
        print(f"promotion-slot coverage failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
