"""Compare three terminal probe limits on the verified finalist panels."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_narrow_window_promotion_slots as slots
from benchmarks import compare_joint_rank_paused_routes as archived_routes
from benchmarks import compare_narrow_window_opening_representatives as reps
from benchmarks import compare_opening_finalist_joint_ranks as ranks
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks import train_narrow_window_finalist_readouts as trained
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_later_finalist_holdout import _scores
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import solve


PROBES = (60, 100, 120)
LOCKED = "fit_40"
CAPS = {str(probe): FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - ranks.three.COUNT) * FIRST_PROBE_NODES
        - (ranks.three.COUNT - 1) * probe for probe in PROBES}
SETTINGS = {
    **reps.SETTINGS, "scope": "archived_and_forced_review_finalist_panels",
    "scoring_pause_nodes": [ranks.EARLIER, *PROBES], "selected_queue_caps": CAPS,
    "later_score": "frozen_state_value", "earlier_score": LOCKED, "nominal_panel_size": ranks.three.COUNT,
}
del SETTINGS["selected_queue_cap"]
del SETTINGS["finalist_probe_nodes"]


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof, _ = read_file_reference(source, report["inputs"]["labels"]["verification"])
    label_source, label_report, _, _, _, refs = trained._inputs(proof, source)
    weight_path, weights_raw = read_file_reference(source, report["readouts"])
    weights = json.loads(weights_raw)
    receipt = json.loads(verification.read_bytes())
    fit_seeds = [row["seed"] for row in label_report["partitions"]["fit"]["cases"]]
    review_seeds = [row["seed"] for row in label_report["partitions"]["review"]["cases"]]
    if (
        report["inputs"] != refs or report["settings"] != trained.SETTINGS
        or report["selected_configuration"] != weights["selected_configuration"] or report["selected_configuration"] != LOCKED
        or report["selected_configuration"] != trained._select(report["fit_out_of_fold"]["summary"])
        or weights["training_seeds"] != fit_seeds or set(fit_seeds) & (set(review_seeds) | set(reps.pauses.RESERVED))
        or weights["encoder_sha256"] != refs["encoder_checkpoint"]["sha256"]
        or receipt["configuration_and_weights_reproduced_before_review"] is not True
        or receipt["training_review_and_reservation_disjointness_verified"] is not True
        or receipt["fit_deals_reproduced"] != len(fit_seeds) or receipt["review_deals_reproduced"] != len(review_seeds)
    ):
        raise ValueError("expected the verified readout selected before review, with disjoint seed groups")
    slot_proof, _ = read_file_reference(label_source, label_report["inputs"]["review_promotion_slots"]["verification"])
    slot_source, slot_report, slot_ref = _archive(slot_proof, target, summary_key="summary_independently_recounted")
    rep_proof, _ = read_file_reference(slot_source, slot_report["inputs"]["representative_comparison"]["verification"])
    _, routing, model, _, representative_rows, slot_refs = slots._inputs(rep_proof, slot_source)
    if slot_report != slots._report(slot_refs, slot_report["cases"]):
        raise ValueError("the verified promotion-slot panel archive changed")
    if not same_file_path(routing.value_checkpoint, read_file_reference(source, refs["encoder_checkpoint"])[0]):
        raise ValueError("the live routes and fitted readout use different encoders")
    value, torch, _ = model
    earlier = _load_head(value.model.state_value, weights["stages"][str(ranks.EARLIER)], torch)
    reviewed = report["review"]["cases"]
    if any([row["seed"] for row in rows] != review_seeds for rows in (reviewed, representative_rows, slot_report["cases"])):
        raise ValueError("the three archived review panels have different deal coverage")
    if receipt["review_finalist_panels_reproduced"] != sum(len(row["finalist_panels"]) for row in reviewed):
        raise ValueError("an independently checked review panel is missing")
    return routing, model, (earlier.weight, earlier.bias), zip(representative_rows, slot_report["cases"], reviewed, strict=True), {
        "frozen_readout_comparison": evidence, "locked_readout": _reference(weight_path, weights_raw, target),
        "promotion_slot_comparison": slot_ref,
    }


def _check_fixed_winners(board, indices):
    children = pauses._children(board, indices)
    return {probe: {str(index): splits._result_fields(solve(child, cap, PROBE_DEPTH, collapse_symmetries=True))
                    for index, (child, _) in children.items()}
            for probe, cap in CAPS.items()}


def _arm(board, target, routing, model, readout, initial, name, planned, expected, fixed, probe, *, saved=None,
         duplicate=None, traces=None, score_stage=None):
    measured = {}
    shortlist = initial["probes"]["shortlist"]
    positions = None if name == "archived_finalists" else tuple(shortlist.index(index) for index in planned)
    method = f"{name}_probe_{probe}"
    options = {}
    if score_stage is not None:
        if score_stage not in (ranks.EARLIER, probe):
            raise ValueError("single-stage selection requires a measured finalist pause")
        def single_score(_positions, earlier, later):
            return earlier if score_stage == ranks.EARLIER else later
        options["combine_finalist_scores"] = single_score
        method += f"_score_{score_stage}"
    search = ranks._search(model, readout, measured, promoted_positions=positions, second_probe_nodes=probe, **options)
    if saved is None:
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, should_continue=reps.DECISION,
                                               run_probes=search, get_choices=reps._rightmost_choices)
    else:
        trial = saved["trial"]
        result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, should_continue=reps.DECISION,
                                             run_probes=search, get_choices=reps._rightmost_choices, advance=ranks.three.COUNT,
                                             second_probe_nodes=probe, promoted_opening_indices=planned)
    probes, outcome = trial["probes"], trial["outcome"]
    actual = [attempt["opening_index"] for attempt in probes["second_attempts"]]
    if (
        any(trial[key] != initial[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))
        or any(probes[key] != initial["probes"][key] for key in ("shortlist", "first_attempts"))
        or _scores(trial, measured) != initial["updated_20"]
        or actual != planned or outcome["opening_probe_phase"] != "continuation"
        or (outcome["node_limit"], outcome["opening_nodes_allocated"]) != (CAPS[str(probe)], FALLBACK_NODES)
    ):
        raise ValueError("a trial changed the fixed root pause, promotion panel, or full node budget")
    observations = pauses._pauses(pauses._children(board, planned), planned, model, independent=saved is not None,
                                 probe_limits=(ranks.EARLIER, probe), finalist_readout=readout)
    ranking = ranks._rankings(observations, shortlist, second_probe_nodes=probe)
    order = ranking["joint" if score_stage is None else str(score_stage)]
    if score_stage is None:
        scores = {index: -place for place, index in enumerate(order, 1)}
    else:
        field = "learned" if score_stage == ranks.EARLIER else "frozen"
        scores = {row["opening_index"]: row[field] for row in observations[str(score_stage)]}
    expected_probes = [
        {**{key: row[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")},
         "score": scores.get(row["opening_index"]) if row["pause_source"] is not None else None}
        for row in observations[str(probe)]
    ]
    chosen = probes["selected_index"]
    def same_probe(actual, expected):
        score, reference = actual["score"], expected["score"]
        same_score = score == reference if score is None or reference is None else isclose(score, reference, rel_tol=0, abs_tol=1e-6)
        return same_score and all(actual[key] == expected[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes"))
    if not all(same_probe(actual, expected) for actual, expected in zip(probes["second_attempts"], expected_probes, strict=True)) or (
        not order or order[0] != chosen or (score_stage is None and probe == PROBES[0] and order != expected)
    ):
        raise ValueError("the later scores or 60-node bridge changed the verified ranking")
    winning = [int(index) for index, row in fixed.items() if row["solved"]]
    if result.solved != (chosen in winning) or (
        str(chosen) in fixed and splits._result_fields(result) != fixed[str(chosen)]
    ):
        raise ValueError("the selected candidate differs from the fixed-cap outcome of the known winning queues")
    if saved is not None:
        archived_routes._check_trace(target, target, duplicate, initial["seed"], method, trial, result, opening, None, traces)
    elif result.solved:
        splits._record_path(target.parent, initial["seed"], method, trial, result, opening, [])
    return {"trial": trial, "rankings": ranking, "observations": observations, "panel_can_win": any(index in winning for index in planned)}


def _case(target, routing, model, readout, representative, archived, reviewed, *, saved=None, duplicate=None, traces=None):
    seed = archived["seed"]
    board = FreeCellGame(seed=seed)
    initial = {**representative["methods"][reps.CANDIDATE], "seed": seed,
               "updated_20": representative["diagnostics"][reps.CANDIDATE]["updated_20"]}
    fixed = _check_fixed_winners(board, archived["winning_indices"])
    known = {str(row["index"]): row["outcomes"][slots.CAP] for row in archived["successors"] if row["index"] in archived["winning_indices"]}
    if fixed[str(PROBES[0])] != {key: {field: val for field, val in row.items() if field != "trace"} for key, row in known.items()}:
        raise ValueError("the previously verified winning coordinates changed at the original cap")
    panels = {"archived_finalists": archived["baseline_promoted"]}
    panels.update({f"forced_{arm['inserted_index']}_{arm['slot']}": arm["planned_finalists"] for arm in archived["replacements"]})
    arms = {}
    for name, planned in panels.items():
        expected = reviewed["finalist_panels"][name][LOCKED]["ranking"]
        arms[name] = {str(probe): _arm(board, target, routing, model, readout, initial, name, planned, expected,
                                      fixed[str(probe)], probe,
                                      saved=None if saved is None else saved["panels"][name]["probes"][str(probe)],
                                      duplicate=duplicate, traces=traces) for probe in PROBES}
    return {"seed": seed, "recorded_route": representative["selected_route"],
            "recorded_continuation_solved": representative["continued_root_solved"], "fixed_cap_winners": fixed,
            "panels": {name: {"finalists": planned, "probes": arms[name]} for name, planned in panels.items()}}


def _summary(rows):
    modes = {}
    for probe in CAPS:
        arms = [(row["seed"], name, panel["probes"][probe]) for row in rows for name, panel in row["panels"].items()]
        baseline = [(seed, arm["trial"]["outcome"]) for seed, name, arm in arms if name == "archived_finalists"]
        routed = [row["seed"] for row in rows if (row["panels"]["archived_finalists"]["probes"][probe]["trial"]["outcome"]["solved"]
                                                 if row["recorded_route"] == routes.MODEL else row["recorded_continuation_solved"])]
        modes[probe] = {"archived_panel_wins": [seed for seed, outcome in baseline if outcome["solved"]],
                        "archived_panel_expanded_nodes": sum(outcome["total_expanded_nodes"] for _, outcome in baseline),
                        "wins_with_recorded_routing": routed,
                        "forced_panel_wins": [[seed, name] for seed, name, arm in arms if name != "archived_finalists"
                                              and arm["trial"]["outcome"]["solved"]],
                        "forced_panels_with_budgeted_win": [[seed, name] for seed, name, arm in arms
                                                            if name != "archived_finalists" and arm["panel_can_win"]]}
    return modes


def _build(verification, target, *, recorded=None, duplicate=None):
    routing, model, readout, cases, refs = _inputs(verification, target)
    cases = list(cases)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    rows, traces = [], set()
    previous = [None] * len(cases) if recorded is None else recorded["cases"]
    for (representative, archived, reviewed), saved in zip(cases, previous, strict=True):
        rows.append(_case(target, routing, model, readout, representative, archived, reviewed,
                          saved=saved, duplicate=duplicate, traces=traces))
        if len(rows) % 10 == 0 or len(rows) == len(cases):
            print(f"compared finalist probe depths on {len(rows)}/{len(cases)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": reps.pauses.DEALS,
            "reserved_validation_deals": reps.pauses.RESERVED, "cases": rows, "summary": _summary(rows)}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical probe comparison reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["frozen_readout_comparison"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independent probes, rankings or winning trace inventory differ")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "reservation_disjointness_verified": True,
            "model_trials_reproduced": sum(len(row["panels"]) for row in report["cases"]) * len(PROBES),
            "fixed_winner_cap_trials_reproduced": sum(len(trials) for row in report["cases"] for trials in row["fixed_cap_winners"].values()),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verification", type=Path, help="verified fold-selected finalist readout")
    action.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"later finalist probes failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
