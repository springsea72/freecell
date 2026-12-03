"""Run joint 40- and 60-node finalist ranks on previously observed model branches."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_opening_finalist_equal_cap as equal
from benchmarks import compare_opening_finalist_three_60 as three
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks import compare_routed_preserved_leader_heads as heads
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_probe_search import score_joint_opening_finalists


JOINT = "three_joint_ranks"
CONTROLS = (three.CONTROL, three.PREVIOUS, *three.ARMS)
EARLIER = three.prior.PROBE
SETTINGS = {**three.SETTINGS, "scoring_pause_nodes": [EARLIER, three.PROBE],
            "score_sources": ["trained_readout", "frozen_value"],
            "rank_order": ["worst_rank", "trained_rank", "original_shortlist_order"],
            "score": "negative_joint_rank"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    earlier, _ = read_file_reference(source, report["inputs"]["trained_40_comparison"]["verification"])
    _, routing, model, readout, historical, refs = three._inputs(earlier, source)
    rows = report["cases"]
    coordinates = [entry for row in rows for entry in row["fixed_limit_coordinates"].values()]
    if (report["inputs"] != refs or report["settings"] != three.SETTINGS or report["summary"] != three._summary(rows)
            or report["source_deals"] != three.trained.labels.LATER_OBSERVED
            or report["reserved_validation_deals"] != three.trained.labels.RESERVED
            or receipt["reservation_disjointness_verified"] is not True or receipt["model_branches_reproduced"] != len(rows)
            or receipt["terminal_trials_reproduced"] != len(rows) * len(three.ARMS)
            or receipt["fixed_limit_coordinates_reproduced"] != len(coordinates)
            or receipt["exact_winning_traces_reproduced"] != sum(item["outcome"]["solved"] for item in coordinates)
            or receipt["finalist_pauses_reproduced"] != sum(len(stage) for row in rows for stage in row["observations"].values())):
        raise ValueError("expected the verified 60-node comparison and untouched seed reservation")
    cases = []
    for (archived, _, trained), row in zip(historical, rows, strict=True):
        if (row["seed"] != archived["seed"] or row["methods"][three.CONTROL] != trained["methods"][three.CONTROL]
                or row["observations"][str(EARLIER)] != trained["finalist_observations"]):
            raise ValueError("the earlier baseline, seed or shortlist observations changed")
        cases.append((archived, row))
    return source, routing, model, readout, cases, {"three_finalist_comparison": evidence,
                                                   "weights": _reference(*read_file_reference(source, report["inputs"]["weights"]), target)}


def _search(model, readout, measured, *, promoted_positions=None, second_probe_nodes=three.PROBE,
            combine_finalist_scores=score_joint_opening_finalists):
    return partial(heads._search(model, heads.LEARNED_FINAL, measured, finalist_readout=readout,
                                 promoted_positions=promoted_positions),
                   advance=three.COUNT, second_probe_nodes=second_probe_nodes, finalist_score_at=EARLIER,
                   combine_finalist_scores=combine_finalist_scores)


def _rankings(observations, shortlist, *, second_probe_nodes=three.PROBE):
    positions = {index: pos for pos, index in enumerate(shortlist)}
    pending = [row["opening_index"] for row in observations[str(second_probe_nodes)] if row["pause_source"] is not None]
    stages = {}
    for stage, field in ((EARLIER, "learned"), (second_probe_nodes, "frozen")):
        scores = {row["opening_index"]: row[field] for row in observations[str(stage)] if row["opening_index"] in pending}
        stages[stage] = sorted(pending, key=lambda index: (-scores[index], positions[index]))
    early, late = ({index: rank for rank, index in enumerate(stages[stage], 1)} for stage in (EARLIER, second_probe_nodes))
    joint = sorted(pending, key=lambda index: (max(early[index], late[index]), early[index], positions[index]))
    return {str(EARLIER): stages[EARLIER], str(second_probe_nodes): stages[second_probe_nodes], "joint": joint}


def _case(source, target, routing, model, readout, historical, baseline, existing):
    seed = historical["seed"]
    board = FreeCellGame(seed=seed)
    control = baseline["methods"][three.CONTROL]
    promoted = equal._promoted(control, historical["updated_20"], equal.LEARNED_THREE)
    observations = pauses._pauses(pauses._children(board, promoted), promoted, model, independent=existing is not None,
                                 probe_limits=(EARLIER, three.PROBE), finalist_readout=readout)
    if observations != baseline["observations"]:
        raise ValueError("the live 40- or 60-node pause scores changed")
    rankings = _rankings(observations, control["probes"]["shortlist"])
    if not rankings["joint"]:
        raise ValueError("an observed branch lost all pending finalists")
    measured = {}
    search = _search(model, readout, measured)
    if existing is None:
        trial, terminal, opening = splits._trial(board, routing, three.FIRST_STAGE_NODES, run_probes=search)
    else:
        trial = existing["methods"][JOINT]
        terminal, opening = splits._audit_trial(board, trial, routing, three.FIRST_STAGE_NODES, run_probes=search,
                                                advance=three.COUNT, second_probe_nodes=three.PROBE, promoted_opening_indices=promoted)
    probes = trial["probes"]
    ranks = {index: rank for rank, index in enumerate(rankings["joint"], 1)}
    expected = [{**{key: item[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")},
                 "score": -ranks[item["opening_index"]] if item["opening_index"] in ranks else None}
                for item in observations[str(three.PROBE)]]
    if (any(trial[key] != control[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))
            or any(probes[key] != control["probes"][key] for key in ("shortlist", "first_attempts"))
            or equal.first._scores(trial, measured) != historical["updated_20"] or probes["second_attempts"] != expected
            or probes["selected_index"] != rankings["joint"][0] or trial["outcome"]["opening_probe_phase"] != "continuation"
            or trial["outcome"]["node_limit"] != three.CAP):
        raise ValueError("the live selection differs from the combined ranks or budget")
    fixed = baseline["fixed_limit_coordinates"][str(probes["selected_index"])]["outcome"]
    if ({key: value for key, value in fixed.items() if key != "trace"}
            != {key: value for key, value in splits._result_fields(terminal).items() if key != "moves"}):
        raise ValueError("the selected search differs from the verified fixed-limit coordinate")
    row = {"seed": seed, "methods": {**baseline["methods"], JOINT: trial}, "rankings": rankings}
    if terminal.solved:
        path, raw = read_file_reference(source, fixed["trace"])
        if json.loads(raw)["moves"] != splits._path_moves(terminal, opening):
            raise ValueError("the joint finalist changed the verified winning move list")
        row["winning_path"] = _reference(path, raw, target)
    return row


def _summary(rows):
    methods = {}
    for arm in (*CONTROLS, JOINT):
        trials = [(row["seed"], row["methods"][arm]) for row in rows]
        methods[arm] = {"winning_seeds": [seed for seed, trial in trials if trial["outcome"]["solved"]],
                        "opening_expanded_nodes": sum(trial["outcome"]["total_expanded_nodes"] - trial["first_stage_expanded_nodes"]
                                                      for _, trial in trials)}
    candidate = methods[JOINT]
    candidate_wins = set(candidate["winning_seeds"])
    pairs = {}
    for arm in CONTROLS:
        before = set(methods[arm]["winning_seeds"])
        pairs[arm] = {"added_wins": sorted(candidate_wins - before), "lost_wins": sorted(before - candidate_wins),
                      "opening_expanded_nodes_delta": candidate["opening_expanded_nodes"] - methods[arm]["opening_expanded_nodes"],
                      "changed_opening_seeds": [row["seed"] for row in rows if row["methods"][arm]["probes"]["selected_index"]
                                                != row["methods"][JOINT]["probes"]["selected_index"]]}
    released = pairs[three.CONTROL]
    return {"model_branches": len(rows), "methods": methods, "joint_vs_controls": pairs,
            "qualifies_for_followup": bool(released["added_wins"]) and not released["lost_wins"]}


def _build(verification, target, *, recorded=None):
    source, routing, model, readout, cases, refs = _inputs(verification, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    earlier = [None] * len(cases) if recorded is None else recorded["cases"]
    rows = []
    for (historical, baseline), existing in zip(cases, earlier, strict=True):
        rows.append(_case(source, target, routing, model, readout, historical, baseline, existing))
        if recorded is None:
            print(f"ran joint finalist ranks on deal {baseline['seed']}", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": three.trained.labels.LATER_OBSERVED,
            "reserved_validation_deals": three.trained.labels.RESERVED, "cases": rows, "summary": _summary(rows)}


def _verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical joint finalist reports")
    report = json.loads(raw)
    previous, _ = read_file_reference(comparison, report["inputs"]["three_finalist_comparison"]["verification"])
    if _build(previous, comparison, recorded=report) != report:
        raise ValueError("the independent ranking, fixed outcomes or report summary differ")
    rows = report["cases"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "terminal_trials_reproduced": len(rows), "fixed_limit_coordinates_reproduced": len(rows),
            "finalist_pauses_reproduced": sum(len(row["methods"][JOINT]["probes"]["second_attempts"]) * 2 for row in rows),
            "winning_paths_matched_to_verified_coordinates": len(report["summary"]["methods"][JOINT]["winning_seeds"])}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified three-finalist 60-node comparison")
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
        print(f"joint finalist rank comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
