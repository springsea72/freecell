"""Build disjoint deal sets of 40-node finalist states and fixed-cap outcome labels."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_eight_opening_pause_review as pauses
from benchmarks import build_two_finalist_pause_labels as previous
from benchmarks import compare_opening_finalist_60_cli_holdout as terminal
from benchmarks import compare_opening_finalist_equal_cap as equal
from benchmarks import compare_routed_refreshed_opening_heads as observed
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from trace_io import move_to_dict


_, _, PROBE = equal.SCHEDULES[equal.LEARNED_THREE]
CAP = equal.CAP
PARTITIONS = {"fit": observed.agreement.DEALS, "review": observed.REVIEW}
LATER_OBSERVED, RESERVED = terminal.POOLED_DEALS, terminal.RESERVED
SETTINGS = {"probe_nodes": PROBE, "target_nodes": CAP, "depth": PROBE_DEPTH, "collapse_symmetries": True,
            "candidate_limit": OPENING_CANDIDATE_LIMIT, "scope": "all_original_shortlist_openings",
            "partition_unit": "deal_seed", "pair_scope": "pending_win_and_pending_loss_on_the_same_deal",
            "frozen_score_tie_break": "original_shortlist_order"}


def _inputs(verification, boundary_verification, target):
    source, report, evidence = _archive(verification, target, summary_key=observed.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    proof, _ = read_file_reference(source, report["inputs"]["updated_fit"]["verification"])
    routing, cases, review, _, overlap, refs = observed._inputs(proof, source)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != observed.SETTINGS or report["deals"] != observed.DEALS
            or [row["seed"] for row in rows] != observed.DEALS or report["later_observed_deals"] != observed.REVIEW
            or report["reserved_validation_deals"] != observed.RESERVED or report["updated_fit_overlap"] != overlap
            or report["summary"] != observed._summary(rows, review) or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["observed_controls_reproduced"] != len(cases)):
        raise ValueError("expected the verified controls for all 350 observed deals")

    _, boundary, boundary_evidence = _archive(boundary_verification, target, summary_key=observed.SUMMARY_KEY)
    boundary_receipt = json.loads(boundary_verification.read_bytes())
    fit, validation = map(set, PARTITIONS.values())
    later, reserved = set(LATER_OBSERVED), set(RESERVED)
    if (boundary["source_deals"] != LATER_OBSERVED or boundary["reserved_validation_deals"] != RESERVED
            or boundary_receipt["byte_identical_reproduction"] is not True or boundary_receipt["reservation_disjointness_verified"] is not True
            or list(PARTITIONS["fit"] + PARTITIONS["review"]) != observed.DEALS
            or sum(map(len, (fit, validation, later, reserved))) != len(fit | validation | later | reserved)):
        raise ValueError("the fitting, review, later-observed or reserved deal sets overlap or differ")
    groups = {name: [] for name in PARTITIONS}
    for (control_source, seed, control), row in zip(cases, rows, strict=True):
        baseline = row["methods"][observed.CONTROL]
        if seed != row["seed"] or baseline["route"] != control["route"]:
            raise ValueError("an observed deal or routing assignment differs from its archived control")
        if control["route"] == "model_branch":
            if baseline != observed._reference_control(control_source, control, source):
                raise ValueError("a model branch differs from its verified frozen control")
            groups["fit" if seed in fit else "review"].append((seed, control))
    if any(not group for group in groups.values()):
        raise ValueError("both observed partitions must contain model branches")
    checkpoint = routing.value_checkpoint
    return routing, groups, {"observed_control_comparison": evidence, "later_reserved_boundaries": boundary_evidence,
                             "encoder_checkpoint": _reference(checkpoint, checkpoint.read_bytes(), target)}


def _case(seed, control, routing, value, torch, output, *, fixed):
    choices, search, _ = previous._plan(seed, routing, control)
    labels, first_pending, final_pending = [], [], []
    for position, (choice, archived) in enumerate(zip(choices, search.first, strict=True), 1):
        measurements, result = pauses._measure_pauses(choice.board, fixed=fixed, stages=(FIRST_PROBE_NODES, PROBE), cap=CAP)
        (node20, source20, probe20), (node40, source40, probe40) = measurements
        if (probe20 != archived.result or source20 != archived.source
                or pauses._pending_record(node20, source20) != pauses._pending_record(archived.pending, archived.source)):
            raise ValueError(f"deal {seed} coordinate {choice.index}: first probe differs from the verified shortlist")
        if node20 is not None:
            first_pending.append((archived.value, node20))
        if node40 is not None:
            final_pending.append((position - 1, node40))
        move = choice.move
        trace = output / "traces" / f"seed_{seed:06d}" / f"move_{choice.index:03d}_nodes_{CAP}.json"
        labels.append({"seed": seed, "index": choice.index, "probe_order": position, "move": move_to_dict(move),
                       "symmetry_class": choice.symmetry_class,
                       "snapshots": {str(PROBE): pauses._snapshot(pauses._pending_record(node40, source40), node40, probe40)},
                       "probes": {str(PROBE): pauses._result_fields(probe40)},
                       "outcome": _result(result, trace, output, seed, CAP, PROBE_DEPTH, prefix=(move,))})
    frozen = score_pending_openings([node for _, node in first_pending], value, torch)
    if any(not isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)
           for actual, (expected, _) in zip(frozen, first_pending, strict=True)):
        raise ValueError(f"deal {seed}: first-stage frozen scores did not reproduce")
    pauses._assign_values(labels, final_pending, str(PROBE), value, torch)
    return labels


def _deal_summary(labels):
    key = str(PROBE)
    pending = [row for row in labels if row["snapshots"][key] is not None]
    ranked = sorted(pending, key=lambda row: (-row["snapshots"][key]["frozen_value"], row["probe_order"]))
    won = [row for row in ranked if row["outcome"]["solved"]]
    lost = [row for row in ranked if not row["outcome"]["solved"]]
    margins = [winner["snapshots"][key]["frozen_value"] - loser["snapshots"][key]["frozen_value"] for winner in won for loser in lost]
    return {"seed": labels[0]["seed"], "pause_count": len(pending),
            "winning_indices": [row["index"] for row in labels if row["outcome"]["solved"]],
            "frozen_ranking": [row["index"] for row in ranked],
            "frozen_winner_ranks": {str(row["index"]): rank for rank, row in enumerate(ranked, 1) if row["outcome"]["solved"]},
            "usable_pairs": len(margins), "frozen_correct_pairs": sum(margin > 0 for margin in margins),
            "frozen_tied_pairs": sum(margin == 0 for margin in margins)}


def _collect(routing, groups, output, *, fixed):
    value, _, torch = routing._opening_models()
    summaries = {}
    for partition, cases in groups.items():
        grouped = []
        for seed, control in cases:
            labels = _case(seed, control, routing, value, torch, output, fixed=fixed)
            if len(labels) != OPENING_CANDIDATE_LIMIT:
                raise ValueError("a model branch has an incomplete shortlist")
            grouped.append(labels)
            if len(grouped) % 10 == 0 or len(grouped) == len(cases):
                print(f"labeled {len(grouped)}/{len(cases)} {partition} model branches", file=sys.stderr, flush=True)
        path = output / f"{partition}_finalist_pauses.jsonl"
        write_jsonl(path, (label for group in grouped for label in group))
        summaries[partition] = {"source_deals": PARTITIONS[partition], "labels": _reference(path, path.read_bytes(), output / "comparison.json"),
                                "model_branches": len(grouped), "candidates": sum(map(len, grouped)),
                                "cases": [_deal_summary(labels) for labels in grouped]}
        summary = summaries[partition]
        for key in ("pause_count", "usable_pairs", "frozen_correct_pairs", "frozen_tied_pairs"):
            summary[key] = sum(row[key] for row in summary["cases"])
        summary["winning_candidates"] = sum(len(row["winning_indices"]) for row in summary["cases"])
        summary["seeds_with_usable_pairs"] = [row["seed"] for row in summary["cases"] if row["usable_pairs"]]
    return summaries


def _report(refs, partitions):
    return {"inputs": refs, "settings": SETTINGS, "partitions": partitions, "later_observed_deals": LATER_OBSERVED,
            "reserved_validation_deals": RESERVED}


def run(verification, boundary, output):
    routing, groups, refs = _inputs(verification, boundary, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    return _report(refs, _collect(routing, groups, output, fixed=False))


def _artifacts(folder):
    return {path.relative_to(folder) for path in (*folder.glob("*.jsonl"), *folder.joinpath("traces").rglob("*.json"))}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical label comparisons")
    report = json.loads(raw)
    proof, boundary = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                       for key in ("observed_control_comparison", "later_reserved_boundaries"))
    routing, groups, refs = _inputs(proof, boundary, comparison)
    with TemporaryDirectory(dir=comparison.parent) as folder:
        rebuilt = Path(folder)
        if _report(refs, _collect(routing, groups, rebuilt, fixed=True)) != report:
            raise ValueError("fixed-limit labels, frozen rankings or partition summaries differ")
        paths = _artifacts(rebuilt)
        if any(_artifacts(root) != paths for root in (comparison.parent, reproduction.parent)):
            raise ValueError("the dataset or winning trace inventory differs")
        for relative in paths:
            primary, duplicate = comparison.parent / relative, reproduction.parent / relative
            if same_file_path(primary, duplicate) or primary.read_bytes() != duplicate.read_bytes() or primary.read_bytes() != (rebuilt / relative).read_bytes():
                raise ValueError(f"fixed-limit reproduction differs for {relative}")
    partitions = report["partitions"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "terminal_labels_reproduced": sum(part["candidates"] for part in partitions.values()),
            "snapshots_reproduced": sum(part["pause_count"] for part in partitions.values()),
            "usable_pairs_recounted": {name: part["usable_pairs"] for name, part in partitions.items()},
            "byte_identical_files": len(paths) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified observed control comparison over 8101–8450")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--boundary-verification", type=Path, help="verified later-observed and reserved deal sets")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.boundary_verification is None):
        parser.error("--boundary-verification is required with --verification")
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification.resolve(), args.boundary_verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"40-node finalist label build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
