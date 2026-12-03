"""Compare finalist scores on the two queues promoted by the paired rule."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_finalist_frontier_successors as baseline
from benchmarks import compare_finalist_frontier_scores as frontier
from benchmarks import compare_first_probe_frontier as promotion
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_finalist_holdout import _capture_candidate
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_fusion import score_pending_openings
from opening_probe_search import SECOND_PROBE_NODES


SINGLE, MEAN = METHODS = promotion.METHODS
SETTINGS = {
    **promotion.PAIRED_SETTINGS, "first_score_rules": [promotion.PAIRED], "second_score_rule": list(METHODS),
    "freeze_promotion_order": True,
}


def _source(verification, target):
    previous, prior, refs = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    scan_proof, _ = read_file_reference(previous, prior["source"]["verification"])
    source, scans, archived, routing, scan_refs = baseline.load_verified_scan(scan_proof, target)
    rows = prior["cases"]
    methods = (*promotion.METHODS, promotion.PAIRED)
    if (prior["settings"] != promotion.PAIRED_SETTINGS or prior["summary"] != promotion._summary(rows, methods=methods)
            or prior["source_deals"] != baseline.SOURCE_DEALS or prior["reserved_validation_deals"] != baseline.RESERVED
            or [row["seed"] for row in rows] != [row["seed"] for row in scans]
            or any(row["methods"].keys() != set(methods) for row in rows)
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["staged_trials_reproduced"] != len(rows) * len(methods)
            or _references(previous, prior["source"], target) != scan_refs):
        raise ValueError("expected the verified paired promotion comparison and its full successor scan")
    return previous, source, zip(rows, scans, archived, strict=True), routing, {"promotion": refs, **scan_refs}


def _finalist_samples(pauses, model, torch, records):
    sampled = frontier._samples(pauses, model, torch)
    records.extend(sampled)
    return [frontier._sample_score(MEAN, group) for group in sampled]


def _measure(previous, source, old, scan, archived, routing, model, torch, target):
    board = FreeCellGame(seed=old["seed"])
    first_samples = []
    probes = partial(promotion._sampled_search, model=model, torch=torch, samples=first_samples,
                     promotion_scores=promotion._paired_scores)
    live, captured = _capture_candidate(board, routing, probes)
    if captured is None or live.first.expanded_nodes != old["first_stage_expanded_nodes"]:
        raise ValueError("the frozen root search did not reproduce the paired promotion branch")
    choices, control = captured
    shortlist = [choice.index for choice in choices]
    expected = old["methods"][promotion.PAIRED]
    if shortlist != old["shortlist"] or shortlist != scan["shortlist"]:
        raise ValueError("the two finalist scores did not start with the same original coordinates")
    single = promotion._trial(choices, control, archived, scan, source, target)
    pending = (probe["opening_index"] for probe in single["first_attempts"] if probe["score"] is not None)
    if {str(index): group for index, group in zip(pending, first_samples, strict=True)} != old["first_probe_samples"]:
        raise ValueError("the 20-node samples differ from the paired promotion archive")
    single["scored_boards"] = {
        "promotion": sum(map(len, first_samples)),
        "selection": sum(probe["score"] is not None for probe in single["second_attempts"]),
    }
    if expected["outcome"]["solved"]:
        expected = {**expected, "outcome": {**expected["outcome"], "trace": _reference(
            *read_file_reference(previous, expected["outcome"]["trace"]), target)}}
    if single != expected:
        raise ValueError("the live single-board finalist rule differs from the paired promotion archive")

    candidate_first, finalist_samples = [], []

    def frozen_score(_budget, nodes):
        return score_pending_openings(nodes, model, torch)

    mean_score = partial(_finalist_samples, model=model, torch=torch, records=finalist_samples)
    candidate = promotion._sampled_search((choice.board for choice in choices), frozen_score, model=model, torch=torch,
                                          samples=candidate_first, promotion_scores=promotion._paired_scores,
                                          pause_scorers={SECOND_PROBE_NODES: mean_score})
    mean = promotion._trial(choices, candidate, archived, scan, source, target)
    pending = (entry["opening_index"] for entry in mean["second_attempts"] if entry["score"] is not None)
    samples = dict(zip(pending, finalist_samples, strict=True))
    restored = [entry if entry["score"] is None else {**entry, "score": samples[entry["opening_index"]][0]["value"]}
                for entry in mean["second_attempts"]]
    if (mean["first_attempts"] != single["first_attempts"] or candidate_first != first_samples
            or restored != single["second_attempts"] or mean["promoted_winning_indices"] != single["promoted_winning_indices"]):
        raise ValueError("the 50-node mean changed the promotion order, queue state or leading-board scores")
    mean["scored_boards"] = {"promotion": sum(map(len, candidate_first)), "selection": sum(map(len, samples.values()))}
    return {"seed": old["seed"], "shortlist": shortlist, "shortlist_winning_indices": old["shortlist_winning_indices"],
            "first_stage_expanded_nodes": live.first.expanded_nodes, "finalist_samples": {str(k): v for k, v in samples.items()},
            "methods": {SINGLE: single, MEAN: mean}}


def run(verification, target):
    previous, source, cases, routing, refs = _source(verification, target)
    model, _, torch = routing._opening_models()
    rows = [_measure(previous, source, old, scan, archived, routing, model, torch, target)
            for old, scan, (_, archived) in cases]
    return {"source": refs, "settings": SETTINGS, "source_deals": baseline.SOURCE_DEALS,
            "reserved_validation_deals": baseline.RESERVED, "cases": rows, "summary": promotion._summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical finalist comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["source"]["promotion"]["verification"])
    if report != run(verification, comparison):
        raise ValueError("the live fixed-finalist scores, selections or expenses did not reproduce")
    cases = report["cases"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True,
            "staged_trials_reproduced": len(cases) * len(METHODS),
            "fixed_finalists_checked": sum(len(row["methods"][SINGLE]["second_attempts"]) for row in cases),
            **promotion._audit_selected_queues(comparison, cases)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified paired promotion comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            if args.output_dir.exists():
                raise FileExistsError(args.output_dir)
            result = run(args.verification, target)
            args.output_dir.mkdir(parents=True, exist_ok=False)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"paired finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
