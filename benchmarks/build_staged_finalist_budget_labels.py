"""Build per-deal terminal supervision at the real 990, 1030 and 1070 node caps."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import build_eight_opening_pause_review as snapshots
from benchmarks import build_narrow_window_finalist_labels as finalist
from benchmarks import compare_staged_finalist_scores as staged
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from opening_fusion import score_pending_openings_with_readout
from opening_probe_search import PROBE_DEPTH, score_joint_opening_finalists
from solver import solve
from trace_io import move_to_dict


STAGES = (40, 80, 120)
CAPS = (990, 1030, 1070)
FOLDS = 4
SETTINGS = {
    "stages": list(STAGES), "caps": list(CAPS), "scope": "three_archived_finalists_before_second_promotion",
    "collapse_symmetries": True, "depth": PROBE_DEPTH, "partition_unit": "deal_seed",
    "pair_scope": "same_deal_pending_winner_and_pending_loser_at_each_stage_and_cap",
    "scores": ["frozen_value", "learned_value"], "fold_count": FOLDS,
    "fold_balance": "prioritize_seeds_with_pairs_at_more_caps_then_more_pairs_then_seed",
}


def _cases(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    receipt = json.loads(proof.read_bytes())
    prior_proof, _ = read_file_reference(source, report["inputs"]["verified_fresh_shortlist_audit"]["verification"])
    hist_proof, review_proof, observed_proof, _, newest_model, newest, _, _ = staged._inputs(prior_proof, target)
    same = staged.same.short
    historical_model, historical, refs = same.partners._historical(hist_proof, target)
    review, _ = same.partners._review(review_proof, target, hist_proof, refs["locked_40_readout"])
    observed_model, observed, _, _, _ = same._observed(observed_proof, target)
    newest_seeds = [row["seed"] for row in newest]
    seeds = ([row[0] for row in historical], [row[0] for row in review], [row[0] for row in observed], newest_seeds)
    reserved = staged.fresh_audit.holdout.RESERVED
    if (report["settings"] != staged.SETTINGS or report["reserved_validation_deals"] != reserved
            or receipt["reservation_disjointness_verified"] is not True or not receipt["selection_reproduced_before_observation"]
            or receipt["staged_trials_reproduced"] != len(staged.METHODS) * sum(map(len, seeds))):
        raise ValueError("expected the independently verified staged comparison and its fixed deal partitions")
    groups = {}
    used = set()
    for name, model, expected in zip(staged.GROUPS, (historical_model, historical_model, observed_model, newest_model), seeds, strict=True):
        cases = report[name]["cases"]
        if [row["seed"] for row in cases] != expected or set(expected).intersection(used | set(reserved)):
            raise ValueError("the terminal pause sources overlap or changed their deal inventories")
        used.update(expected)
        groups[name] = (model, cases)
    return groups, reserved, {"staged_comparison": evidence, "locked_40_readout": refs["locked_40_readout"]}


def _measure(child, *, fixed):
    if fixed:
        observations, first = snapshots._measure_pauses(child, fixed=True, stages=STAGES, cap=CAPS[0])
        _, *later = CAPS
        return observations, [first, *(solve(child, cap, PROBE_DEPTH, collapse_symmetries=True) for cap in later)]
    entries, final = snapshots._measure_pauses(child, fixed=False, stages=(*STAGES, *CAPS[:-1]), cap=CAPS[-1])
    return entries[:len(STAGES)], [*(result for _, _, result in entries[len(STAGES):]), final]


def _outcomes(seed, opening, index, results, output):
    outcomes = {}
    winning = None
    for cap, result in zip(CAPS, results, strict=True):
        raw = snapshots._result_fields(result)
        if winning is not None:
            if raw != {key: value for key, value in winning.items() if key != "trace"}:
                raise ValueError("a terminal win changed after raising the node cap")
            raw = winning
        elif result.solved:
            path = output / scan._move_trace(seed, index, str(cap))
            winning = raw = _result(result, path, output, seed, cap, PROBE_DEPTH, prefix=(opening,))
        outcomes[str(cap)] = raw
    return outcomes


def _check_probe(rows, attempts, stage, field):
    for attempt in attempts:
        row = rows[attempt["opening_index"]]
        probe, pause = row["probes"][stage], row["snapshots"][stage]
        if any(probe[key] != attempt[key] for key in ("expanded_nodes", "reason")) or (
            (None if pause is None else pause["source"]) != attempt["pause_source"]
        ):
            raise ValueError("the archived finalist pause changed")
        if field and pause is not None and not isclose(pause[field], attempt["score"], rel_tol=0, abs_tol=1e-6):
            raise ValueError("the fixed pause differs from its archived terminal readout")


def _check_staged(archived, labels):
    by_index = {row["index"]: row for row in labels}
    arms = archived["methods"]
    baseline = arms[staged.BASELINE]["probes"]
    shortlist = baseline["shortlist"]
    positions = [shortlist.index(row["index"]) for row in labels]
    if all(row["snapshots"]["40"] is not None for row in labels):
        joint = score_joint_opening_finalists(positions, [row["snapshots"]["40"]["learned_value"] for row in labels],
                                              [row["snapshots"]["40"]["frozen_value"] for row in labels])
        ranked = dict(zip((row["index"] for row in labels), joint, strict=True))
    else:
        ranked = {}
    _check_probe(by_index, baseline["second_attempts"], "120", None)
    for method, probe in staged.METHODS.items():
        arm = arms[method]
        _check_probe(by_index, arm["intermediate_attempts"], "40", None)
        _check_probe(by_index, arm["probes"]["second_attempts"], str(probe), "frozen_value")
        for attempt in arm["intermediate_attempts"]:
            if attempt["score"] is not None and ranked[attempt["opening_index"]] != attempt["score"]:
                raise ValueError("the common 40-node ranking differs from the staged trial")
        outcome = arm["outcome"]
        if outcome["opening_probe_phase"] == "continuation":
            fixed = by_index[arm["probes"]["selected_index"]]["outcomes"][str(staged.CAPS[method])]
            if any(fixed[key] != outcome[key] for key in ("solved", "expanded_nodes", "generated_nodes", "reason")):
                raise ValueError("a fixed-cap label changed an archived staged result")


def _label(archived, runtime, output, *, fixed):
    routing, (value, torch, _), readout = runtime
    seed = archived["seed"]
    choices = staged.same.short.reps._rightmost_choices(FreeCellGame(seed=seed), *routing._opening_models())
    baseline = archived["methods"][staged.BASELINE]["probes"]
    shortlist = [choice.index for choice in choices]
    if shortlist != baseline["shortlist"]:
        raise ValueError("the eight rightmost candidate representatives changed")
    promoted = [entry["opening_index"] for entry in baseline["second_attempts"]]
    if len(set(promoted)) != 3:
        raise ValueError("a label group must contain exactly three distinct original finalists")
    by_index = {choice.index: choice for choice in choices}
    labels, pending = [], {str(stage): [] for stage in STAGES}
    for rank, index in enumerate(promoted, 1):
        choice = by_index[index]
        observations, results = _measure(choice.board, fixed=fixed)
        row = {"seed": seed, "index": index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class,
               "probe_order": shortlist.index(index) + 1, "promotion_order": rank, "probes": {}, "snapshots": {},
               "outcomes": _outcomes(seed, choice.move, index, results, output)}
        for stage, (node, source, probe) in zip(map(str, STAGES), observations, strict=True):
            row["probes"][stage] = snapshots._result_fields(probe)
            row["snapshots"][stage] = snapshots._snapshot(snapshots._pending_record(node, source), node, probe)
            if node is not None:
                pending[stage].append((rank - 1, node))
        labels.append(row)
    for stage, positions in pending.items():
        snapshots._assign_values(labels, positions, stage, value, torch)
        learned = score_pending_openings_with_readout([node for _, node in positions], value, torch, readout)
        for (index, _), score in zip(positions, learned, strict=True):
            labels[index]["snapshots"][stage]["learned_value"] = score
    _check_staged(archived, labels)
    return labels


def _case_scores(labels):
    results = {}
    for cap in map(str, CAPS):
        outcome_rows = [{**row, "outcome": row["outcomes"][cap]} for row in labels]
        stages = {}
        for stage in map(str, STAGES):
            rankings = {}
            for field in SETTINGS["scores"]:
                stats = finalist._stage_summary(outcome_rows, stage, score_field=field)
                order = sorted((row for row in labels if row["snapshots"][stage] is not None),
                               key=lambda row: (-row["snapshots"][stage][field], row["probe_order"]))
                rankings[field] = {"correct_pairs": stats["correct_pairs"], "tied_pairs": stats["tied_pairs"],
                                   "ranking": [row["index"] for row in order]}
            stages[stage] = {"pairs": stats["pairs"], "rankings": rankings}
        results[cap] = {"winning_indices": [row["index"] for row in outcome_rows if row["outcome"]["solved"]], "stages": stages}
    return {"seed": labels[0]["seed"], "caps": results}


def _summary(grouped):
    cases = [_case_scores(labels) for labels in grouped]
    summary = {}
    for cap in map(str, CAPS):
        scores = [row["caps"][cap] for row in cases]
        stages = {}
        for stage in map(str, STAGES):
            stats = [row["stages"][stage] for row in scores]
            entries = {"usable_pairs": sum(len(row["pairs"]) for row in stats),
                       "pair_seeds": [row["seed"] for row, detail in zip(cases, stats, strict=True) if detail["pairs"]]}
            for field in SETTINGS["scores"]:
                entries[field] = {key: sum(row["rankings"][field][key] for row in stats) for key in ("correct_pairs", "tied_pairs")}
            stages[stage] = entries
        summary[cap] = {"winning_deals": [row["seed"] for row in cases if row["caps"][cap]["winning_indices"]],
                        "winning_candidates": sum(len(row["winning_indices"]) for row in scores), "stages": stages}
    return {"pause_deals": len(cases), "candidates": sum(map(len, grouped)), "caps": summary, "cases": cases}


def _fold_plan(rows, excluded):
    seeds = {row["seed"] for row in rows}
    if len(seeds) != len(rows) or seeds.intersection(excluded):
        raise ValueError("the historical fold inventory repeats or overlaps an excluded deal")
    pairs = {row["seed"]: {cap: len(group["stages"]["40"]["pairs"]) for cap, group in row["caps"].items()} for row in rows}
    ordered = sorted(seeds, key=lambda seed: (-sum(n > 0 for n in pairs[seed].values()), -sum(pairs[seed].values()), seed))
    folds, covered = [], set()
    for index in range(FOLDS):
        validation = set(ordered[index::FOLDS])
        training = seeds - validation
        if covered.intersection(validation) or training.intersection(validation | excluded):
            raise ValueError("folds leaked a historical validation or observed seed")
        covered.update(validation)
        folds.append({"fold": index + 1, "training_seeds": sorted(training), "validation_seeds": sorted(validation),
                      "validation_pairs": {str(cap): sum(pairs[seed][str(cap)] for seed in validation) for cap in CAPS}})
    if covered != seeds:
        raise ValueError("the historical folds did not validate every seed exactly once")
    return {"ready": all(all(fold["validation_pairs"].values()) for fold in folds), "folds": folds}


def _build(proof, output, target, *, fixed=False):
    groups, reserved, refs = _cases(proof, target)
    output.mkdir(parents=True, exist_ok=fixed)
    partitions = {}
    for name, (runtime, rows) in groups.items():
        grouped = []
        for row in rows:
            grouped.append(_label(row, runtime, output, fixed=fixed))
            if len(grouped) % 25 == 0 or len(grouped) == len(rows):
                print(f"measured all three budgets for {len(grouped)}/{len(rows)} {name} pauses", file=sys.stderr, flush=True)
        path = output / f"{name}_finalist_labels.jsonl"
        write_jsonl(path, (label for group in grouped for label in group))
        partitions[name] = {**_summary(grouped), "labels": _reference(path, path.read_bytes(), output / "comparison.json")}
    historical = partitions["historical"]["cases"]
    excluded = set(reserved) | {row["seed"] for name in staged.GROUPS[1:] for row in partitions[name]["cases"]}
    return {"inputs": refs, "settings": SETTINGS, "partitions": partitions,
            "fold_plan": _fold_plan(historical, excluded), "reserved_validation_deals": reserved}


def _artifacts(folder):
    return {path.relative_to(folder) for path in (*folder.glob("*_finalist_labels.jsonl"), *(folder / "traces").rglob("*.json"))}


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or duplicate.read_bytes() != raw:
        raise ValueError("expected separate byte-identical finalist datasets")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["staged_comparison"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as location:
        rebuilt = Path(location)
        if _build(proof, rebuilt, comparison, fixed=True) != report:
            raise ValueError("independent fixed searches disagree with the labels, snapshots or split plan")
        paths = _artifacts(rebuilt)
        if any(_artifacts(root) != paths for root in (comparison.parent, duplicate.parent)):
            raise ValueError("the independently generated label or trace inventory differs")
        for relative in paths:
            primary, copy = comparison.parent / relative, duplicate.parent / relative
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (rebuilt / relative).read_bytes():
                raise ValueError(f"the independent file contents differ for {relative}")
    candidates = sum(part["candidates"] for part in report["partitions"].values())
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "byte_identical_reproduction": True, "reservation_disjointness_verified": True,
            "terminal_labels_reproduced": candidates * len(CAPS), "snapshots_reproduced": candidates * len(STAGES),
            "seed_folds_verified": len(report["fold_plan"]["folds"]),
            "winning_traces_exact_replayed": sum(path.parts[0] == "traces" for path in paths),
            "byte_identical_files": len(paths) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            report = _build(args.verification.resolve(), comparison.parent, target)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"staged finalist label build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
