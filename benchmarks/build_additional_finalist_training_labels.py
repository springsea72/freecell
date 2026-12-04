"""Label every incumbent shortlisted opening on the additional training pauses."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_additional_route_training as collection
from benchmarks import build_new_finalist_training_labels as prior
from benchmarks import measure_augmented_route_limits as limits
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame, MoveType, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from opening_fusion import opening_children
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


peak, CAP = collection.peak, prior.CAP
STAGES = (FIRST_PROBE_NODES, *prior.STAGES)
DATASET = prior.DATASET
SETTINGS = {**prior.SETTINGS, "stages": list(STAGES), "compatibility_stages": list(prior.STAGES),
            "additional_scan": "one_representative_per_non_shortlisted_class_when_shortlist_cannot_win",
            "other_class_representatives": "rightmost_free_cell_then_first_legal_coordinate",
            "source": "verified_additional_route_training", "observation_usage": "none"}
SELECTED, FINALIST, PROMOTION, SHORTLIST, NONE = "selected", "missed_at_final_selection", "missed_at_promotion", "missed_at_shortlist", "no_winning_representative"


def _inputs(proof, target):
    source, labels, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    queue_proof, _ = read_file_reference(source, labels["inputs"]["verified_queue_study"]["verification"])
    runtime, reserved, _ = collection._inputs(queue_proof, target)
    older_path, older_routes, _ = _linked_archive(source, labels["inputs"]["prior_route_labels"], target,
                                                  summary_key="lock_reproduced_before_observation")
    prior_path, raw = read_file_reference(older_path, older_routes["inputs"]["new_deal_labels"])
    old_proof = prior_path.with_name("verification.json")
    bound, previous, prior_ref = _archive(old_proof, target, summary_key="training_reservation_disjointness_verified")
    prior_receipt = json.loads(old_proof.read_bytes())
    rows = labels["cases"]
    pauses = [row for row in rows if "root" in row]
    if (labels["settings"] != collection.SETTINGS or labels["training_deals"] != collection.DEALS
            or [row["seed"] for row in rows] != collection.DEALS or labels["summary"] != collection._inventory(rows)
            or len(pauses) != 89 or receipt["first_stages_reproduced"] != len(rows) or receipt["paired_route_trials_reproduced"] != 2 * len(pauses)
            or bound.resolve() != prior_path.resolve() or json.loads(raw) != previous or previous["settings"] != prior.SETTINGS
            or previous["training_only_deals"] != prior.DEALS or prior_receipt["terminal_labels_reproduced"] != 496
            or reserved != labels["reserved_validation_deals"] or reserved != previous["reserved_validation_deals"]
            or set(labels["training_deals"]) & (set(prior.DEALS) | set(reserved))):
        raise ValueError("expected verified, disjoint 9001–9200 and 9201–9500 training ranges and the same unused reservation")
    for name in ("frozen_manifest", "prior_fitting_splits"):
        current = labels["inputs"]["opening_fit_splits" if name == "prior_fitting_splits" else name]
        original, _ = read_file_reference(prior_path, previous["inputs"][name])
        newer, _ = read_file_reference(source, current)
        if not same_file_path(original, newer):
            raise ValueError(f"the two cohorts use different frozen scoring sources: {name}")
    references = {"verified_training_routes": reference, "verified_9001_9200_labels": prior_ref}
    return pauses, runtime, reserved, previous["summary"], references


def _first(board, archived, *, fixed):
    stats = FoundationStats()
    if fixed:
        result = solve(board, collection.FIRST, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    else:
        result, _ = solve_with_continuation(board, collection.FIRST, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    outcome = {key: item for key, item in _result_fields(result).items() if key != "moves"}
    if (result.reason != "max_nodes_exceeded" or outcome != archived["first"]
            or stats.peak_cards != archived["peak_cards"] or result.expanded_nodes - stats.first_peak_expansion != archived["peak_age"]):
        raise ValueError(f"the original pause did not reproduce on {archived['seed']}")
    return result


def _outside_shortlist(seed, board, choices, output, *, fixed):
    legal = board.generate_legal_moves()
    children = opening_children(board, legal)
    shortlist = {symmetric_state_key(choice.board.state_key()) for choice in choices}
    classes, representatives = {}, {}
    for index, (move, child) in enumerate(zip(legal, children, strict=True), 1):
        key = symmetric_state_key(child.state_key())
        class_id = classes.setdefault(key, len(classes) + 1)
        if key in shortlist:
            continue
        previous = representatives.get(class_id)
        if previous is None or (move.move_type == previous[1].move_type == MoveType.COL_TO_FREE and move.to_idx > previous[1].to_idx):
            representatives[class_id] = (index, move, child)
    if any(classes[symmetric_state_key(choice.board.state_key())] != choice.symmetry_class for choice in choices):
        raise ValueError(f"the independent opening groups disagree with the verified shortlist on {seed}")
    results = []
    for class_id, (index, move, child) in representatives.items():
        if fixed:
            result = solve(child, CAP, PROBE_DEPTH, collapse_symmetries=True)
        else:
            result, _ = solve_with_continuation(child, CAP, PROBE_DEPTH, collapse_symmetries=True)
        outcome = collection._arm(seed, result, output, f"outside_{index}_{CAP}.json", CAP, PROBE_DEPTH, opening=move)
        results.append({"index": index, "move": move_to_dict(move), "symmetry_class": class_id, "outcomes": {str(CAP): outcome}})
    return results


def _case(archived, runtime, output, *, fixed):
    seed = archived["seed"]
    board = FreeCellGame(seed=seed)
    first = _first(board, archived, fixed=fixed)
    choices = peak.promotion._choices(seed, runtime)
    if len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(choices):
        raise ValueError(f"the verified opening roster does not contain eight distinct classes on {seed}")
    search = limits._model_trial(runtime, choices, FALLBACK_NODES)
    probes = prior.splits._describe_probes(choices, search)
    selected = probes["selected_index"]
    finalists = [item["opening_index"] for item in probes["second_attempts"]]
    model = archived["model"][peak.CURRENT]
    if ((search.phase, search.limit, search.spent, search.expanded, selected, finalists) != (
            "continuation", CAP, FALLBACK_NODES, model["expanded"], model["selected"], model["finalists"])
            or (model["phase"], model["limit"], model["allocated"]) != (search.phase, search.limit, search.spent)):
        raise ValueError(f"the fixed model route changed its probes, finalist, or budget on {seed}")
    _check_result(search.result, model["outcome"])
    labels = prior._candidates(seed, choices, runtime[1], runtime[2], search, output, fixed=fixed, stages=STAGES)
    for attempt in search.first:
        _check_result(attempt.result, labels[attempt.position]["probes"][str(FIRST_PROBE_NODES)])
    winners = [row["index"] for row in labels if row["outcomes"][str(CAP)]["solved"]]
    finalist_winners = [index for index in finalists if index in winners]
    outside = None if winners else _outside_shortlist(seed, board, choices, output, fixed=fixed)
    others = [] if outside is None else [row["index"] for row in outside if row["outcomes"][str(CAP)]["solved"]]
    if selected in winners:
        status = SELECTED
    elif finalist_winners:
        status = FINALIST
    elif winners:
        status = PROMOTION
    else:
        status = SHORTLIST if others else NONE
    row = {"seed": seed, "root_outcome": archived["root"]["solved"], "first_stage_expanded": first.expanded_nodes,
           "incumbent_route": peak._decision(archived, peak.BASELINE)[0], "probes": probes, "model_won": search.result.solved,
           "shortlist_winning_indices": winners, "finalist_winning_indices": finalist_winners, "outside_winning_indices": others,
           "outside_shortlist": outside, "visibility": status}
    return row, labels


def _inventory(groups, rows):
    summary = {"pause_seeds": list(groups), "visibility": {tag: [row["seed"] for row in rows if row["visibility"] == tag]
                   for tag in (SELECTED, FINALIST, PROMOTION, SHORTLIST, NONE)},
               "outside_scans": sum(len(row["outside_shortlist"] or ()) for row in rows),
               "outside_winning_candidates": sum(len(row["outside_winning_indices"]) for row in rows),
               "new_model_opportunities_beyond_fixed_routes": [row["seed"] for row in rows if not row["root_outcome"] and not row["model_won"]
                                                               and (row["shortlist_winning_indices"] or row["outside_winning_indices"])]}
    finalists = {}
    for row in rows:
        seed = row["seed"]
        indices = {item["opening_index"] for item in row["probes"]["second_attempts"]}
        finalists[seed] = [label for label in groups[seed] if label["index"] in indices]
    for name, labels in (("shortlist", groups), ("finalists", finalists)):
        wins = {seed: sum(row["outcomes"][str(CAP)]["solved"] for row in subset) for seed, subset in labels.items()}
        usable = {seed: [row for row in subset if all(row["snapshots"][str(stage)] is not None for stage in prior.STAGES)]
                  for seed, subset in labels.items()}
        pairs = {seed: sum(row["outcomes"][str(CAP)]["solved"] for row in subset) for seed, subset in usable.items()}
        summary[name] = {"candidates": sum(map(len, labels.values())), "winning_candidates": sum(wins.values()),
                         "winnable_seeds": [seed for seed, count in wins.items() if count],
                         "compatible_pause_pairs": sum(count * (len(usable[seed]) - count) for seed, count in pairs.items()),
                         "pair_seeds": [seed for seed, count in pairs.items() if 0 < count < len(usable[seed])]}
    return summary


def _run(proof, output, *, fixed=False):
    target = output / "comparison.json"
    pauses, runtime, reserved, prior_summary, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=fixed)
    rows, groups = [], {}
    for count, archived in enumerate(pauses, 1):
        row, group = _case(archived, runtime, output, fixed=fixed)
        rows.append(row)
        groups[row["seed"]] = group
        if count % 15 == 0 or count == len(pauses):
            print(f"labeled eight openings and checked shortlist coverage for {count}/{len(pauses)} pauses", file=sys.stderr, flush=True)
    labels = output / DATASET
    write_jsonl(labels, (row for group in groups.values() for row in group))
    return {"settings": SETTINGS, "inputs": refs, "training_only_deals": collection.DEALS, "reserved_validation_deals": reserved,
            "summary": _inventory(groups, rows), "prior_training_summary": {name: prior_summary[name] for name in ("shortlist", "finalists")},
            "cases": rows, "labels": _reference(labels, labels.read_bytes(), target)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical candidate comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_training_routes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        rebuilt = _run(proof, output, fixed=True)
        write_json(output / comparison.name, rebuilt)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (comparison.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the independent winning trace inventory changed")
        for name in {Path(comparison.name), Path(DATASET), *traces}:
            path = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(path, copy) or path.read_bytes() != copy.read_bytes() or path.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent fixed-cap query changed {name}")
    summary = report["summary"]
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "training_reservation_disjointness_verified": True, "first_stage_pauses_reproduced": len(summary["pause_seeds"]),
            "live_model_routes_reproduced": len(summary["pause_seeds"]), "shortlist_outcomes_reproduced": summary["shortlist"]["candidates"],
            "pause_limits_reproduced": len(STAGES) * summary["shortlist"]["candidates"], "outside_outcomes_reproduced": summary["outside_scans"],
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"additional finalist label collection failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
