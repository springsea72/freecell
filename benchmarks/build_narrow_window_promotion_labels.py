"""Label the 20-node promotion shortlist at the 120-node schedule's terminal cap."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import build_eight_opening_pause_review as snapshots
from benchmarks import build_narrow_window_finalist_labels as previous
from benchmarks import build_opening_finalist_40_labels as label_files
from benchmarks import compare_narrow_window_later_finalist_probes as late
from benchmarks import compare_narrow_window_opening_representatives as reps
from benchmarks import compare_opening_finalist_equal_cap as promotion
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from opening_fusion import score_pending_openings_with_readout
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from trace_io import move_to_dict


LATE = "120"
CAP = late.CAPS[LATE]
STAGE = str(FIRST_PROBE_NODES)
SETTINGS = {
    "scope": "eight_rightmost_free_cell_representatives_on_every_archived_pause",
    "probe_nodes": FIRST_PROBE_NODES, "finalist_probe_nodes": int(LATE), "target_nodes": CAP,
    "depth": PROBE_DEPTH, "collapse_symmetries": True, "partition_unit": "deal_seed",
    "pair_scope": "same_deal_pending_winner_and_pending_loser", "protected_promotion_slots": [1, 2],
}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof, _ = read_file_reference(source, report["inputs"]["frozen_readout_comparison"]["verification"])
    routing, model, _, cases, refs = late._inputs(proof, source)
    receipt = json.loads(verification.read_bytes())
    contexts = list(cases)
    later_rows = report["cases"]
    if (
        report["inputs"] != refs or report["settings"] != late.SETTINGS or report["source_deals"] != previous.PARTITIONS["review"]
        or report["reserved_validation_deals"] != previous.RESERVED or report["summary"] != late._summary(later_rows)
        or [row["seed"] for row in later_rows] != [case[0]["seed"] for case in contexts]
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["model_trials_reproduced"] != len(late.PROBES) * sum(len(row["panels"]) for row in later_rows)
        or receipt["fixed_winner_cap_trials_reproduced"] != sum(
            len(values) for row in later_rows for values in row["fixed_cap_winners"].values())
    ):
        raise ValueError("expected the verified 120-node finalist comparison and its review inventory")

    training_report, _ = read_file_reference(source, refs["frozen_readout_comparison"]["report"])
    earlier_report = json.loads(training_report.read_bytes())
    previous_proof, _ = read_file_reference(training_report, earlier_report["inputs"]["labels"]["verification"])
    label_source, labels, label_ref = _archive(previous_proof, target, summary_key="summary_independently_recounted")
    fit_proof, _ = read_file_reference(label_source, labels["inputs"]["historical_routes"]["verification"])
    fit, _ = previous._fit_inputs(fit_proof, target)
    fit_known, review_known = ({case["seed"]: case for case in labels["partitions"][name]["cases"]} for name in previous.PARTITIONS)
    if [row["seed"] for row in fit] != list(fit_known) or [row["seed"] for row in later_rows] != list(review_known):
        raise ValueError("the 20-node labels must preserve both archived seed inventories")
    if (
        set(fit_known) & set(review_known) or (set(fit_known) | set(review_known)) & set(previous.RESERVED)
        or labels["settings"] != previous.SETTINGS or labels["reserved_validation_deals"] != previous.RESERVED
    ):
        raise ValueError("fitting and review deals must remain disjoint from each other and the reservation")
    historical = [(row["seed"], fit_known[row["seed"]]["winning_indices"], None, None) for row in fit]
    review = [(row["seed"], review_known[row["seed"]]["winning_indices"], context[0], row)
              for row, context in zip(later_rows, contexts, strict=True)]
    checkpoint = routing.value_checkpoint
    return routing._opening_models(), model[2][STAGE], {"fit": historical, "review": review}, {
        "later_finalist_probes": evidence, "previous_finalist_labels": label_ref,
        "encoder_checkpoint": _reference(checkpoint, checkpoint.read_bytes(), target),
    }


def _check_review(labels, promoted, representative, later):
    trial = representative["methods"][reps.CANDIDATE]
    probes = trial["probes"]
    if [row["index"] for row in labels] != probes["shortlist"] or promoted != later["panels"]["archived_finalists"]["finalists"]:
        raise ValueError("the 20-node shortlist or promotions differ from the verified review panel")
    archived = representative["diagnostics"][reps.CANDIDATE]["updated_20"]
    known = later["fixed_cap_winners"][LATE]
    for row, first in zip(labels, probes["first_attempts"], strict=True):
        pause, probe = row["snapshots"][STAGE], row["probes"][STAGE]
        if (
            row["index"] != first["opening_index"] or any(probe[key] != first[key] for key in ("reason", "expanded_nodes"))
            or pause is None or pause["source"] != first["pause_source"]
            or not isclose(pause["frozen_value"], first["score"], abs_tol=1e-6)
            or not isclose(pause["learned_value"], archived[str(row["index"])], abs_tol=1e-6)
        ):
            raise ValueError("a 20-node review pause or its scores changed")
        key = str(row["index"])
        if key in known:
            plain = {field: val for field, val in row["outcome"].items() if field != "trace"}
            if plain != known[key]:
                raise ValueError("the measured terminal label differs from the verified 910-node result")


def _promoted(labels):
    probes = {"shortlist": [row["index"] for row in labels],
              "first_attempts": [{"opening_index": row["index"], "score": row["snapshots"][STAGE]["frozen_value"]} for row in labels]}
    measured = {str(row["index"]): row["snapshots"][STAGE]["learned_value"] for row in labels}
    return promotion._promoted({"probes": probes}, measured, promotion.LEARNED_THREE)


def _case(case, models, readout, output, *, fixed):
    seed, previous_winners, representative, later = case
    value, _, torch = models
    choices = reps._rightmost_choices(FreeCellGame(seed=seed), *models)
    if len(choices) != OPENING_CANDIDATE_LIMIT:
        raise ValueError("a historical pause has an incomplete shortlist")
    labels, pending = [], []
    for position, choice in enumerate(choices):
        observations, final = snapshots._measure_pauses(choice.board, fixed=fixed, stages=(FIRST_PROBE_NODES,), cap=CAP)
        (node, source, probe), = observations
        if node is None:
            raise ValueError("a candidate has no verified 20-node promotion pause")
        pending.append((position, node))
        trace = output / scan._move_trace(seed, choice.index, str(CAP))
        outcome = _result(final, trace, output, seed, CAP, PROBE_DEPTH, prefix=(choice.move,))
        labels.append({"seed": seed, "index": choice.index, "probe_order": position + 1, "move": move_to_dict(choice.move),
                       "symmetry_class": choice.symmetry_class, "probes": {STAGE: snapshots._result_fields(probe)},
                       "snapshots": {STAGE: snapshots._snapshot(snapshots._pending_record(node, source), node, probe)},
                       "outcome": outcome})
    if previous_winners is not None and any(row["outcome"]["solved"] and row["index"] not in previous_winners for row in labels):
        raise ValueError("a winning coordinate was absent from the verified 1,030-node labels")
    snapshots._assign_values(labels, pending, STAGE, value, torch)
    learned = score_pending_openings_with_readout([node for _, node in pending], value, torch, readout)
    for row, score in zip(labels, learned, strict=True):
        row["snapshots"][STAGE]["learned_value"] = score
    promoted = _promoted(labels)
    if representative is not None:
        _check_review(labels, promoted, representative, later)
    return labels, promoted


def _deal_summary(labels, promoted):
    winners = {row["index"] for row in labels if row["outcome"]["solved"]}
    protected = set(promoted[:2])
    protected_wins = sorted(winners & protected)
    choices = sorted(winners - protected)
    outside = sorted(winners - set(promoted))
    third_rows = [row for row in labels if row["index"] not in protected]
    return {"seed": labels[0]["seed"], "winning_indices": sorted(winners), "baseline_promoted": promoted,
            "protected_winning_indices": protected_wins, "third_slot_winning_indices": choices,
            "unpromoted_winning_indices": outside, "third_slot_can_add_deal_coverage": bool(outside and not winners.intersection(promoted)),
            "all_shortlist": previous._stage_summary(labels, STAGE, score_field="learned_value"),
            "third_slot": previous._stage_summary(third_rows, STAGE, score_field="learned_value")}


def _summary(grouped):
    rows = [_deal_summary(labels, promoted) for labels, promoted in grouped]
    slices = {}
    for name in ("all_shortlist", "third_slot"):
        slices[name] = {key: sum(row[name][key] for row in rows) for key in ("positive", "negative", "correct_pairs", "tied_pairs")}
        slices[name]["usable_pairs"] = sum(len(row[name]["pairs"]) for row in rows)
        slices[name]["seeds_with_usable_pairs"] = [row["seed"] for row in rows if row[name]["pairs"]]
    return {"pause_deals": len(rows), "candidates": sum(len(labels) for labels, _ in grouped),
            "winning_candidates": sum(len(row["winning_indices"]) for row in rows),
            "baseline_covered_seeds": [row["seed"] for row in rows if set(row["baseline_promoted"]).intersection(row["winning_indices"])],
            "third_slot_gain_seeds": [row["seed"] for row in rows if row["third_slot_can_add_deal_coverage"]],
            "cases": rows, **slices}


def _collect(verification, output, target, *, fixed):
    models, readout, groups, refs = _inputs(verification, target)
    parts = {}
    for name, cases in groups.items():
        grouped = []
        for case in cases:
            grouped.append(_case(case, models, readout, output, fixed=fixed))
            if len(grouped) % 10 == 0 or len(grouped) == len(cases):
                print(f"labeled {len(grouped)}/{len(cases)} {name} promotion shortlists", file=sys.stderr, flush=True)
        path = output / f"{name}_promotion_pauses.jsonl"
        write_jsonl(path, (row for labels, _ in grouped for row in labels))
        parts[name] = {"source_deals": previous.PARTITIONS[name], **_summary(grouped),
                       "labels": _reference(path, path.read_bytes(), output / "comparison.json")}
    return {"inputs": refs, "settings": SETTINGS, "partitions": parts, "reserved_validation_deals": previous.RESERVED}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected byte-identical reproduction reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["later_finalist_probes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent) as folder:
        rebuilt = Path(folder)
        if _collect(proof, rebuilt, comparison, fixed=True) != report:
            raise ValueError("independent pauses, labels, slot coverage or pair counts differ")
        paths = label_files._artifacts(rebuilt)
        if any(label_files._artifacts(root) != paths for root in (comparison.parent, duplicate.parent)):
            raise ValueError("the label or winning trace inventory differs")
        for relative in paths:
            primary, copy = comparison.parent / relative, duplicate.parent / relative
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (rebuilt / relative).read_bytes():
                raise ValueError(f"independent fixed-limit reproduction differs for {relative}")
    parts = report["partitions"]
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "reservation_disjointness_verified": True,
            "terminal_labels_reproduced": sum(part["candidates"] for part in parts.values()),
            "first_probe_snapshots_reproduced": sum(part["all_shortlist"]["positive"] + part["all_shortlist"]["negative"]
                                                   for part in parts.values()),
            "winning_traces_reproduced": sum(part["winning_candidates"] for part in parts.values()),
            "review_promotions_matched": parts["review"]["pause_deals"], "byte_identical_files": len(paths) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 60/100/120-node finalist probe comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            output.mkdir(parents=True, exist_ok=False)
            target, report = comparison, _collect(args.verification.resolve(), output, comparison, fixed=False)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"promotion label build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
