"""Build 40/60-node finalist labels with a common 1,030-node terminal budget."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_narrow_window_promotion_slots as slots
from benchmarks import build_eight_opening_pause_review as snapshots
from benchmarks import build_opening_finalist_40_labels as labels40
from benchmarks import compare_joint_rank_route_window as historical
from benchmarks import compare_narrow_window_opening_representatives as reps
from benchmarks import compare_paused_initial_routes as routes
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from opening_fusion import score_pending_openings_with_readout
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from trace_io import move_to_dict


STAGES = (reps.ranks.EARLIER, reps.ranks.three.PROBE)
CAP = int(slots.CAP)
PARTITIONS = {"fit": historical.DEALS, "review": reps.pauses.DEALS}
RESERVED = reps.pauses.RESERVED
SETTINGS = {
    "partition_unit": "deal_seed", "scope": "eight_rightmost_free_cell_representatives_on_every_archived_pause",
    "stages": list(STAGES), "target_nodes": CAP, "depth": PROBE_DEPTH, "collapse_symmetries": True,
    "pair_scope": "same_deal_same_stage_pending_winner_and_pending_loser",
    "frozen_score_tie_break": "original_shortlist_order",
}


def _fit_inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    older, recent = report["earlier_cases"], report["recent_cases"]
    rows = older + recent
    if (
        report["source_deals"] != PARTITIONS["fit"] or report["reserved_validation_deals"] != historical.RESERVED
        or report["settings"] != historical.SETTINGS
        or report["summary"] != historical._summary(rows, report["first_stage_winning_seeds"], report["first_stage_only_expanded_nodes"])
        or receipt["older_first_stages_reproduced"] != len(historical.released.POOLED_DEALS)
        or receipt["older_route_trials_reproduced"] != len(older) * len(routes.ROUTES)
        or receipt["recent_route_trials_from_verified_source"] != len(recent) * len(routes.ROUTES)
        or receipt["reservation_disjointness_verified"] is not True
    ):
        raise ValueError("expected the verified fitness cohort's complete first-stage pause inventory")
    seeds = [row["seed"] for row in rows]
    if seeds != sorted(set(seeds)) or not set(seeds) <= set(PARTITIONS["fit"]):
        raise ValueError("the fitting pause inventory differs from its authorized seed range")
    return rows, evidence


def _review_inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    previous, _ = read_file_reference(source, report["inputs"]["representative_comparison"]["verification"])
    _, routing, _, readout, paused, refs = slots._inputs(previous, source)
    rows = report["cases"]
    receipt = json.loads(verification.read_bytes())
    if (
        [row["seed"] for row in rows] != [row["seed"] for row in paused]
        or report != slots._report(refs, rows)
        or receipt["shortlist_searches_reproduced"] != len(rows) * OPENING_CANDIDATE_LIMIT
        or receipt["forced_model_trials_reproduced"] != report["summary"]["forced_replacement_count"]
        or receipt["reservation_disjointness_verified"] is not True
    ):
        raise ValueError("expected the verified candidate labels and replacement checks for the review cohort")
    reviewed = []
    for row, earlier in zip(rows, paused, strict=True):
        observations = [earlier["diagnostics"][reps.CANDIDATE]["observations"]]
        observations.extend(arm["observations"] for arm in row["replacements"])
        reviewed.append({**row, "archived_observations": observations})
    return source, routing, readout, reviewed, evidence


def _inputs(fit_proof, review_proof, target):
    fit, fit_ref = _fit_inputs(fit_proof, target)
    source, routing, readout, review, review_ref = _review_inputs(review_proof, target)
    fit_range, review_range, reserved = (set(seeds) for seeds in (*PARTITIONS.values(), RESERVED))
    if fit_range & review_range or (fit_range | review_range) & reserved or not {row["seed"] for row in review} <= review_range:
        raise ValueError("fitting, observation review and reserved seeds must be disjoint")
    checkpoint = routing.value_checkpoint
    refs = {"historical_routes": fit_ref, "review_promotion_slots": review_ref,
            "encoder_checkpoint": _reference(checkpoint, checkpoint.read_bytes(), target)}
    return source, routing._opening_models(), readout, {"fit": fit, "review": review}, refs


def _check_review_observations(labels, archived):
    by_index = {row["index"]: row for row in labels}
    earlier, later = map(str, STAGES)
    for branch in archived["archived_observations"]:
        for stage, field, old_field in ((earlier, "learned_value", "learned"), (later, "frozen_value", "frozen")):
            for observation in branch[stage]:
                row = by_index[observation["opening_index"]]
                probe, state = row["probes"][stage], row["snapshots"][stage]
                if any(probe[key] != observation[key] for key in ("reason", "expanded_nodes", "generated_nodes")):
                    raise ValueError("the reconstructed review pause changed the verified probe result")
                if state is None:
                    if observation["pause_source"] is not None:
                        raise ValueError("an archived review pause disappeared")
                    continue
                if state["source"] != observation["pause_source"] or not isclose(state[field], observation[old_field], abs_tol=1e-6):
                    raise ValueError("the reconstructed review pause or current readout differs")


def _case(archived, models, readout, output, target, review_source=None, *, fixed):
    seed = archived["seed"]
    choices = reps._rightmost_choices(FreeCellGame(seed=seed), *models)
    if len(choices) != OPENING_CANDIDATE_LIMIT:
        raise ValueError("a first-stage pause must have the complete eight-candidate shortlist")
    prior = {}
    if review_source is not None:
        if [choice.index for choice in choices] != archived["shortlist"]:
            raise ValueError("the replayed review shortlist differs from the verified search")
        prior = {row["index"]: row for row in archived["successors"]}

    labels, pending = [], {str(stage): [] for stage in STAGES}
    for position, choice in enumerate(choices):
        observations, result = snapshots._measure_pauses(choice.board, fixed=fixed, stages=STAGES, cap=CAP)
        identity = {"index": choice.index, "symmetry_class": choice.symmetry_class, "move": move_to_dict(choice.move)}
        if review_source is None:
            trace = output / slots.scan._move_trace(seed, choice.index, str(CAP))
            outcome = _result(result, trace, output, seed, CAP, PROBE_DEPTH, prefix=(choice.move,))
        else:
            previous = prior[choice.index]
            known = previous["outcomes"][str(CAP)]
            outcome = snapshots._result_fields(result)
            if identity != {key: previous[key] for key in identity} or outcome != {k: v for k, v in known.items() if k != "trace"}:
                raise ValueError("the reviewed coordinate or fixed-budget result differs from the archived label")
            if result.solved:
                path, raw = read_file_reference(review_source, known["trace"])
                if json.loads(raw)["moves"] != [identity["move"], *outcome["moves"]]:
                    raise ValueError("the reviewed winning trace changed")
                outcome["trace"] = _reference(path, raw, target)

        row = {"seed": seed, "probe_order": position + 1, **identity, "probes": {}, "snapshots": {}, "outcome": outcome}
        for stage, (node, source, probe) in zip(STAGES, observations, strict=True):
            key = str(stage)
            row["snapshots"][key] = snapshots._snapshot(snapshots._pending_record(node, source), node, probe)
            row["probes"][key] = snapshots._result_fields(probe)
            if node is not None:
                pending[key].append((position, node))
        labels.append(row)
    value, _, torch = models
    for key, candidates in pending.items():
        snapshots._assign_values(labels, candidates, key, value, torch)
    earlier = str(STAGES[0])
    candidates = pending[earlier]
    learned = score_pending_openings_with_readout([node for _, node in candidates], value, torch, readout)
    for (position, _), score in zip(candidates, learned, strict=True):
        labels[position]["snapshots"][earlier]["learned_value"] = score
    if review_source is not None:
        _check_review_observations(labels, archived)
    return labels


def _stage_summary(labels, stage, *, score_field=None):
    eligible = [row for row in labels if row["snapshots"][stage] is not None]
    wins = [row for row in eligible if row["outcome"]["solved"]]
    losses = [row for row in eligible if not row["outcome"]["solved"]]
    pairs = [(win, loss) for win in wins for loss in losses]
    field = score_field or ("learned_value" if stage == str(STAGES[0]) else "frozen_value")
    margins = [win["snapshots"][stage][field] - loss["snapshots"][stage][field] for win, loss in pairs]
    return {"positive": len(wins), "negative": len(losses),
            "pairs": [[win["index"], loss["index"]] for win, loss in pairs], "current_readout": field,
            "correct_pairs": sum(margin > 0 for margin in margins), "tied_pairs": sum(margin == 0 for margin in margins)}


def _summaries(grouped):
    cases = [{"seed": labels[0]["seed"], "winning_indices": [row["index"] for row in labels if row["outcome"]["solved"]],
              "stages": {str(stage): _stage_summary(labels, str(stage)) for stage in STAGES}} for labels in grouped]
    stages = {}
    for stage in map(str, STAGES):
        stage_rows = [row["stages"][stage] for row in cases]
        stages[stage] = {key: sum(row[key] for row in stage_rows)
                         for key in ("positive", "negative", "correct_pairs", "tied_pairs")}
        stages[stage]["usable_pairs"] = sum(len(row["pairs"]) for row in stage_rows)
        stages[stage]["seeds_with_usable_pairs"] = [row["seed"] for row in cases if row["stages"][stage]["pairs"]]
    return {"pause_deals": len(cases), "candidates": sum(map(len, grouped)),
            "winning_candidates": sum(len(row["winning_indices"]) for row in cases),
            "seeds_with_winning_candidates": [row["seed"] for row in cases if row["winning_indices"]],
            "cases": cases, "stages": stages}


def _collect(fit_proof, review_proof, output, target, *, fixed):
    source, models, readout, groups, refs = _inputs(fit_proof, review_proof, target)
    partitions = {}
    for partition, cases in groups.items():
        grouped = []
        for case in cases:
            grouped.append(_case(case, models, readout, output, target,
                                 review_source=source if partition == "review" else None, fixed=fixed))
            if len(grouped) % 10 == 0 or len(grouped) == len(cases):
                print(f"labeled {len(grouped)}/{len(cases)} {partition} deals", file=sys.stderr, flush=True)
        path = output / f"{partition}_finalist_pauses.jsonl"
        write_jsonl(path, (label for group in grouped for label in group))
        partitions[partition] = {"source_deals": PARTITIONS[partition], **_summaries(grouped),
                                 "labels": _reference(path, path.read_bytes(), output / "comparison.json")}
    return {"inputs": refs, "settings": SETTINGS, "partitions": partitions, "reserved_validation_deals": RESERVED}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical label reports")
    report = json.loads(raw)
    fit, review = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                   for key in ("historical_routes", "review_promotion_slots"))
    with TemporaryDirectory(dir=comparison.parent) as folder:
        rebuilt = Path(folder)
        if _collect(fit, review, rebuilt, comparison, fixed=True) != report:
            raise ValueError("independent fixed-budget labels, snapshots or pair counts differ")
        paths = labels40._artifacts(rebuilt)
        if any(labels40._artifacts(root) != paths for root in (comparison.parent, duplicate.parent)):
            raise ValueError("the datasets or fitting trace inventory differs")
        for relative in paths:
            primary, copy = comparison.parent / relative, duplicate.parent / relative
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (rebuilt / relative).read_bytes():
                raise ValueError(f"independent fixed-limit reproduction differs for {relative}")
    parts = report["partitions"]
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "reservation_disjointness_verified": True,
            "terminal_labels_reproduced": sum(part["candidates"] for part in parts.values()),
            "snapshots_reproduced": sum(stats["positive"] + stats["negative"] for part in parts.values() for stats in part["stages"].values()),
            "review_winning_labels_matched": parts["review"]["winning_candidates"], "byte_identical_files": len(paths) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--fit-verification", type=Path, help="verified 8451–8700 route comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--review-verification", type=Path, help="verified 8701–8800 candidate search and replacement comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.fit_verification is None) != (args.review_verification is None):
        parser.error("--fit-verification and --review-verification must be supplied together")
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.fit_verification is not None:
            output.mkdir(parents=True, exist_ok=False)
            target = comparison
            report = _collect(args.fit_verification.resolve(), args.review_verification.resolve(), output, target, fixed=False)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"rightmost finalist label build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
