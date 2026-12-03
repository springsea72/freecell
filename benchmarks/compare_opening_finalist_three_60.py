"""Compare two selectors after extending three finalist queues under the same total budget."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_opening_finalist_40_readout as prior
from benchmarks import compare_opening_finalist_equal_cap as equal
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks import compare_routed_preserved_leader_heads as heads
from benchmarks import compare_trained_opening_finalist_40 as trained
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import solve


CONTROL, PREVIOUS = trained.CONTROL, trained.TRAINED
FROZEN, LEARNED = "three_frozen_60", "three_learned_40_at_60"
PROBE, COUNT = equal.SCHEDULES[CONTROL][2], prior.COUNT
CAP = FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - COUNT) * FIRST_PROBE_NODES - (COUNT - 1) * PROBE
ARMS = {FROZEN: (PROBE, "frozen"), LEARNED: (prior.PROBE, "learned")}
SETTINGS = {"total_nodes": equal.SETTINGS["total_nodes"], "first_stage_nodes": FIRST_STAGE_NODES,
            "first_probe_nodes": FIRST_PROBE_NODES, "promotion": prior.SETTINGS["promotion"], "finalist_count": COUNT,
            "finalist_probe_nodes": PROBE, "selected_queue_cap": CAP,
            "scoring_pause_nodes": {arm: stage for arm, (stage, _) in ARMS.items()},
            "followup_gate": trained.SETTINGS["followup_gate"]}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    old, fit = (read_file_reference(source, report["inputs"][key]["verification"])[0]
                for key in ("prior_finalist_comparison", "fitted_readout"))
    scan_source, _, routing, model, readout, cases, refs = trained._inputs(old, fit, source)
    previous, reserved = trained.labels.LATER_OBSERVED, trained.labels.RESERVED
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != trained.SETTINGS or report["summary"] != trained._summary(rows)
            or report["source_deals"] != previous or report["reserved_validation_deals"] != reserved
            or receipt["readout_provenance_verified"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["model_branches_reproduced"] != len(rows) or receipt["terminal_trials_reproduced"] != len(rows)
            or receipt["fixed_limit_finalist_observations_reproduced"] != sum(len(row["finalist_observations"]) for row in rows)
            or receipt["fixed_limit_coordinates_reproduced"] != sum(len(row["fixed_limit_coordinates"]) for row in rows)):
        raise ValueError("expected the verified 40-node live comparison and unchanged reservation")
    inputs = []
    for (archived, scanned, equal_row, old_row), row in zip(cases, rows, strict=True):
        if (archived["seed"] != row["seed"] or row["methods"][CONTROL] != equal_row["methods"][CONTROL]
                or row["methods"][prior.FROZEN] != old_row["methods"][prior.FROZEN]):
            raise ValueError("an archived deal or control has changed")
        inputs.append((archived, scanned, row))
    weights = _reference(*read_file_reference(source, report["inputs"]["weights"]), target)
    return scan_source, routing, model, readout, inputs, {"trained_40_comparison": evidence, "weights": weights}


def _preflight(source, target, duplicate, board, scanned, indices, recorded):
    outcomes, results = {}, {}
    for index, (child, move) in pauses._children(board, indices).items():
        result = solve(child, CAP, PROBE_DEPTH, collapse_symmetries=True)
        long = scanned["successors"][index - 1]["outcomes"][str(equal.CAP)]
        same_path = None
        if long["solved"]:
            _, raw = read_file_reference(source, long["trace"])
            same_path = result.solved and json.loads(raw)["moves"] == splits._path_moves(result, move)
        fields = {key: value for key, value in splits._result_fields(result).items() if key != "moves"}
        if result.solved:
            name = Path("traces") / f"seed_{scanned['seed']:06d}" / f"move_{index:03d}_nodes_{CAP}.json"
            if recorded is None:
                trace = _result(result, target.parent / name, target.parent, scanned["seed"], CAP, PROBE_DEPTH, prefix=(move,))["trace"]
            else:
                trace = recorded[str(index)]["outcome"]["trace"]
                _, raw = _reproduction_file(target, duplicate, trace, name)
                if json.loads(raw)["moves"] != splits._path_moves(result, move):
                    raise ValueError("a short-cap winning trace did not reproduce")
            fields["trace"] = trace
        outcomes[str(index)] = {"outcome": fields, "solved_at_1070": long["solved"], "path_matches_1070": same_path}
        results[index] = result
    return outcomes, results


def _trial(arm, routing, model, readout, board, historical, control, observations, fixed, existing):
    probe, scorer = ARMS[arm]
    learned = arm == LEARNED
    measured = {}
    search = partial(heads._search(model, heads.LEARNED_FINAL if learned else heads.FROZEN_FINAL, measured,
                                   finalist_readout=readout if learned else None),
                     advance=COUNT, second_probe_nodes=PROBE, finalist_score_at=probe if learned else None)
    promoted = equal._promoted(control, historical["updated_20"], equal.LEARNED_THREE)
    if existing is None:
        trial, terminal, _ = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=search)
    else:
        trial = existing["methods"][arm]
        terminal, _ = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=search,
                                          advance=COUNT, second_probe_nodes=PROBE, promoted_opening_indices=promoted)
    if (any(trial[key] != control[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))
            or any(trial["probes"][key] != control["probes"][key] for key in ("first_attempts", "shortlist"))
            or equal.first._scores(trial, measured) != historical["updated_20"]):
        raise ValueError("extending the finalist probe changed routing or promotion inputs")
    phase = trial["outcome"]["opening_probe_phase"]
    scores = {row["opening_index"]: row.get(scorer) for row in observations[str(probe)]}
    attempts = trial["probes"]["second_attempts"]
    expected = [{"score": scores[row["opening_index"]] if phase == "continuation" and row["pause_source"] is not None else None,
                 **{key: row[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")}}
                for row in observations[str(PROBE)][:len(attempts)]]
    if attempts != expected or [row["opening_index"] for row in attempts] != promoted[:len(attempts)]:
        raise ValueError("the 60-node pauses did not use the verified promotion or expected scores")
    if phase == "continuation" and (trial["outcome"]["node_limit"] != CAP or terminal != fixed[trial["probes"]["selected_index"]]):
        raise ValueError("the continued finalist does not match the short-cap fixed search")
    return trial


def _summary(rows):
    methods = {}
    for arm in (CONTROL, PREVIOUS, *ARMS):
        trials = [(row["seed"], row["methods"][arm]) for row in rows]
        methods[arm] = {"winning_seeds": [seed for seed, trial in trials if trial["outcome"]["solved"]],
                        "opening_expanded_nodes": sum(trial["outcome"]["total_expanded_nodes"] - trial["first_stage_expanded_nodes"]
                                                      for _, trial in trials)}
    pairs = {}
    for arm in ARMS:
        after = set(methods[arm]["winning_seeds"])
        pairs[arm] = {}
        for control in (CONTROL, PREVIOUS):
            before = set(methods[control]["winning_seeds"])
            pairs[arm][control] = {"added_wins": sorted(after - before), "lost_wins": sorted(before - after),
                                   "opening_expanded_nodes_delta": methods[arm]["opening_expanded_nodes"] - methods[control]["opening_expanded_nodes"]}
    winning_coordinates = [{"seed": row["seed"], "index": int(index), "solved_at_1030": coordinate["outcome"]["solved"],
                            "path_matches_1070": coordinate["path_matches_1070"]}
                           for row in rows for index, coordinate in row["fixed_limit_coordinates"].items() if coordinate["solved_at_1070"]]
    return {"methods": methods, "pairs": pairs, "prior_winning_coordinates": winning_coordinates,
            "qualifies_for_followup": [arm for arm in ARMS if pairs[arm][CONTROL]["added_wins"] and not pairs[arm][CONTROL]["lost_wins"]]}


def _build(verification, target, *, duplicate=None, recorded=None):
    source, routing, model, readout, cases, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    prepared = []
    archived_rows = [None] * len(cases) if recorded is None else recorded["cases"]
    for (historical, scanned, previous), existing in zip(cases, archived_rows, strict=True):
        board = FreeCellGame(seed=historical["seed"])
        previous_trial = previous["methods"][PREVIOUS]
        indices = [entry["opening_index"] for entry in previous_trial["probes"]["second_attempts"]]
        fixed_fields, fixed_results = _preflight(source, target, duplicate, board, scanned, indices,
                                                None if existing is None else existing["fixed_limit_coordinates"])
        prepared.append((board, historical, previous, fixed_fields, fixed_results, existing))
    coordinates = sum(len(fixed) for _, _, _, fixed, _, _ in prepared)
    print(f"checked {coordinates} finalist coordinates at {CAP} nodes", file=sys.stderr, flush=True)
    rows = []
    for board, historical, previous, fixed_fields, fixed_results, existing in prepared:
        seed = historical["seed"]
        indices = list(fixed_results)
        control, previous_trial = (previous["methods"][arm] for arm in (CONTROL, PREVIOUS))
        observations = pauses._pauses(pauses._children(board, indices), indices, model, independent=existing is not None,
                                     probe_limits=(prior.PROBE, PROBE), finalist_readout=readout)
        if observations[str(prior.PROBE)] != previous["finalist_observations"]:
            raise ValueError("the original 40-node finalist scores no longer reproduce")
        methods = {CONTROL: control, PREVIOUS: {key: value for key, value in previous_trial.items() if key != "winning_path"}}
        methods.update({arm: _trial(arm, routing, model, readout, board, historical, control, observations, fixed_results, existing)
                        for arm in ARMS})
        rows.append({"seed": seed, "methods": methods, "observations": observations, "fixed_limit_coordinates": fixed_fields})
        if recorded is None:
            print(f"compared both three-finalist selectors on deal {seed}", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": trained.labels.LATER_OBSERVED,
            "reserved_validation_deals": trained.labels.RESERVED, "cases": rows, "summary": _summary(rows)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two byte-identical 60-node comparison reports")
    report = json.loads(raw)
    previous, _ = read_file_reference(comparison, report["inputs"]["trained_40_comparison"]["verification"])
    if _build(previous, comparison, duplicate=duplicate, recorded=report) != report:
        raise ValueError("the independently rescored result does not match the report")
    coordinates = [coordinate for row in report["cases"] for coordinate in row["fixed_limit_coordinates"].values()]
    traces = {Path(item["outcome"]["trace"]["path"]) for item in coordinates if item["outcome"]["solved"]}
    for root in (comparison.parent, duplicate.parent):
        if {path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces:
            raise ValueError("the short-cap trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "model_branches_reproduced": len(report["cases"]), "terminal_trials_reproduced": len(report["cases"]) * len(ARMS),
            "fixed_limit_coordinates_reproduced": len(coordinates), "exact_winning_traces_reproduced": len(traces),
            "finalist_pauses_reproduced": sum(len(stage) for row in report["cases"] for stage in row["observations"].values())}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified live comparison for the trained 40-node readout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, _build(args.verification.resolve(), comparison)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"three-finalist 60-node comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
