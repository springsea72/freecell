"""Replay tied terminal rank sums with the shortlist and both component tie rules."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_four_finalist_rank_fusion as fusion
from benchmarks import compare_four_finalist_rank_holdout as holdout
from benchmarks import train_four_finalist_readout as readout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_holdout import _probes
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import opening_probe_candidates, score_pending_openings
from opening_probe_search import PROBE_DEPTH, search_opening_probes
from trace_io import move_to_dict


ORIGINAL, SINGLE, LEARNED = POLICIES = ("original_shortlist_order", "single_rank_first", "readout_rank_first")
SECTIONS = ("fit_out_of_fold", "review", "holdout_model_branches")
SETTINGS = {"probe_caps": readout.SETTINGS["probe_caps"], "finalists": readout.dataset.ADVANCE, "label_cap": readout.dataset.CAP,
            "components": [fusion.FUSIONS[holdout.FUSED], readout.PAIRED], "policies": list(POLICIES),
            "individual_score_tie_break": ORIGINAL, "change_only_tied_first_place": True}


def _inputs(verification, target):
    hold_path, recent, hold_ref = _archive(verification, target, summary_key="summary_independently_recounted")
    hold_receipt = json.loads(verification.read_bytes())
    rank_proof, _ = read_file_reference(hold_path, recent["inputs"]["rank_fusion"]["verification"])
    rank_path, ranks, rank_ref = _archive(rank_proof, target, summary_key="summary_independently_recounted")
    rank_receipt = json.loads(rank_proof.read_bytes())
    fitting_proof, _ = read_file_reference(rank_path, ranks["inputs"]["training_comparison"]["verification"])
    _, source, trained, partitions, routing, weights, refs = fusion._inputs(fitting_proof, target)
    _, _, final, count, splits, expected_hold = holdout._inputs(rank_proof, hold_path)
    if (recent["inputs"] != expected_hold or recent["settings"] != holdout.SETTINGS or recent["deals"] != holdout.DEALS
            or recent["reserved_validation_deals"] != holdout.RESERVED or recent["historical_deals_isolated"] != count
            or [row["seed"] for row in recent["cases"]] != holdout.DEALS
            or recent["splits"] != splits or recent["coverage"] != holdout._coverage(recent["cases"])
            or recent["summary"] != holdout._summary(recent["cases"], candidate=holdout.FUSED, second_method=holdout.FOUR)
            or hold_receipt["reservation_disjointness_verified"] is not True or hold_receipt["cli_controls_recorded"] != len(holdout.DEALS)
            or final != weights["final"] or _references(rank_path, ranks["inputs"], target) != refs
            or ranks["settings"] != fusion.SETTINGS or ranks["folds"] != trained["folds"]
            or ranks["reserved_validation_deals"] != holdout.DEALS or rank_receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the verified rank-fusion and independent holdout archives with the same frozen weights")
    for section, partition in zip(SECTIONS, ("fit", "review")):
        rows = ranks[section]["cases"]
        if ([row["seed"] for row in rows] != partitions[partition]["deals"] or ranks[section]["summary"] != fusion._summary(rows)
                or (section == "fit_out_of_fold" and [row["fold"] for row in rows] != [row["fold"] for row in trained[section]["cases"]])):
            raise ValueError("the archived historical ranks or fold inventory differs")
    return source, partitions, routing, weights, rank_path, ranks, hold_path, recent, {
        "rank_fusion": rank_ref, "independent_holdout": hold_ref, "readout": refs["readout"],
    }


def _tied_preference(positions, scores, policy):
    summed = scores["rank_sums"]
    lowest = min(summed.values())
    tied = [pos for pos in positions if summed[str(pos)] == lowest]
    if policy == ORIGINAL or len(tied) < 2:
        return None
    component = scores["single" if policy == SINGLE else "readout"]
    return min(tied, key=lambda pos: (-component[str(pos)], pos))


def _trial(choices, models, head, policy):
    model, _, torch = models
    captured = {}

    def frozen(_stage, nodes):
        return score_pending_openings(nodes, model, torch)

    def prefer(_first):
        return _tied_preference(list(map(int, captured["rank_sums"])), captured, policy)

    result = search_opening_probes((choice.board for choice in choices), frozen, advance=readout.dataset.ADVANCE,
                                   second_probe_nodes=readout.dataset.SECOND_NODES,
                                   finalist_scorer=partial(holdout._fused_scores, models=models, head=head, captured=captured),
                                   preferred_finalist=prefer)
    if (result.phase, result.spent, result.limit, len(result.second)) != (
            "continuation", FALLBACK_NODES, readout.dataset.CAP, readout.dataset.ADVANCE):
        raise ValueError("tie replay did not use the archived four-finalist continuation budget")
    first, second = _probes(choices, result.first), _probes(choices, result.second)
    selected = choices[result.chosen].index
    scores = {kind: {str(choices[int(pos)].index): value for pos, value in values.items()} for kind, values in captured.items()}
    return result, {"first_attempts": first, "second_attempts": second, "selected_index": selected}, scores


def _outcome(seed, choice, result, target, label_source, labels, checking):
    if labels is not None:
        expected = labels[choice.index]["outcome"]
        _check_result(result, expected)
        return fusion._rebased(label_source, expected, target)
    if not result.solved:
        return _result_fields(result)
    path = target.parent / "traces" / f"seed_{seed:06d}" / f"move_{choice.index:03d}.json"
    if checking:
        raw = path.read_bytes()
        if json.loads(raw)["moves"] != [move_to_dict(choice.move), *_result_fields(result)["moves"]]:
            raise ValueError("the new winning path differs from the live continuation")
        return {**_result_fields(result), "trace": _reference(path, raw, target)}
    return _result(result, path, target.parent, seed, readout.dataset.CAP, PROBE_DEPTH, prefix=(choice.move,))


def _case(seed, expected, expected_scores, model_choices, head, target, *, dataset_source=None, labels=None, checking=False):
    models, choices = model_choices
    shortlist = [choice.index for choice in choices]
    if shortlist != expected["shortlist"]:
        raise ValueError("original shortlist inventory changed")
    result, first, scores = _trial(choices, models, head, ORIGINAL)
    original = {"first_attempts": expected["first_attempts"],
                "second_attempts": [{**p, "score": -expected_scores["rank_sums"][str(p["opening_index"])]}
                                    for p in expected["second_attempts"]],
                "selected_index": expected["selected_index"]}
    if (first != original or scores != expected_scores or result.expanded != expected["branch_expanded_nodes"]):
        raise ValueError("the live original tie rule differs from its verified terminal choice")
    indices = list(map(int, scores["rank_sums"]))
    tie = sorted((index for index in indices if scores["rank_sums"][str(index)] == min(scores["rank_sums"].values())), key=shortlist.index)
    methods, cached = {}, {}
    for policy in POLICIES:
        if policy == ORIGINAL or len(tie) == 1:
            search, trial = result, first
        else:
            search, trial, reranked = _trial(choices, models, head, policy)
            expected_choice = _tied_preference(indices, scores, policy)
            if (reranked != scores or trial["first_attempts"] != first["first_attempts"] or trial["second_attempts"] != first["second_attempts"]
                    or trial["selected_index"] != expected_choice):
                raise ValueError("a tie rule changed the scores, promoted queues or winning rank sum")
        index = trial["selected_index"]
        if index not in cached:
            cached[index] = _outcome(seed, choices[search.chosen], search.result, target, dataset_source, labels, checking)
        else:
            _check_result(search.result, cached[index])
        methods[policy] = {"selected_index": index, "branch_expanded_nodes": search.expanded, "outcome": cached[index]}
    return {"seed": seed, "shortlist": shortlist, "promoted_indices": [p["opening_index"] for p in first["second_attempts"]],
            "rank_sums": scores["rank_sums"], "tied_first_indices": tie, "methods": methods}


def _summary(rows):
    methods = {policy: {"winning_seeds": [row["seed"] for row in rows if row["methods"][policy]["outcome"]["solved"]],
                        "branch_expanded_nodes": sum(row["methods"][policy]["branch_expanded_nodes"] for row in rows)}
               for policy in POLICIES}
    baseline = methods[ORIGINAL]
    return {"tied_deals": [row["seed"] for row in rows if len(row["tied_first_indices"]) > 1], "methods": methods,
            "paired_vs_original": {policy: {
                "added_wins": sorted(set(methods[policy]["winning_seeds"]) - set(baseline["winning_seeds"])),
                "lost_wins": sorted(set(baseline["winning_seeds"]) - set(methods[policy]["winning_seeds"])),
                "changed_opening_seeds": [row["seed"] for row in rows if row["methods"][policy]["selected_index"] != row["methods"][ORIGINAL]["selected_index"]],
                "expanded_nodes_delta": methods[policy]["branch_expanded_nodes"] - baseline["branch_expanded_nodes"],
            } for policy in POLICIES[1:]}}


def run(verification, target, *, checking=False):
    source, partitions, routing, weights, rank_path, ranks, hold_path, recent, refs = _inputs(verification, target)
    models = routing._opening_models()
    value, action, torch = models
    fold_heads = {row["fold"]: readout._load_head(value.model.state_value, row, torch) for row in weights["fold_heads"]}
    full = readout._load_head(value.model.state_value, weights["final"], torch)
    sections = {}
    for name, part in zip(SECTIONS, ("fit", "review")):
        deals = readout._partition(source, partitions[part], value, torch, name=part)
        rows = []
        for row in ranks[name]["cases"]:
            seed = row["seed"]
            deal = deals[seed]
            choices = opening_probe_candidates(FreeCellGame(seed=seed), value, action, torch)
            original = row["methods"][holdout.FUSED]
            expected = {**deal["schedule"], **{k: original[k] for k in ("selected_index", "branch_expanded_nodes")}}
            scores = {"single": row["methods"][readout.SINGLE]["scores"], "readout": row["methods"][readout.PAIRED]["scores"],
                      "rank_sums": original["rank_sums"]}
            labels = {label["index"]: label for label in deal["rows"]}
            result = _case(seed, expected, scores, (models, choices), fold_heads[row["fold"]] if part == "fit" else full,
                           target, dataset_source=source, labels=labels, checking=checking)
            if result["methods"][ORIGINAL]["outcome"] != fusion._rebased(rank_path, original["outcome"], target):
                raise ValueError("the archived historical selected outcome changed")
            rows.append(result)
        sections[name] = {"cases": rows, "summary": _summary(rows)}
    rows = []
    for row in recent["cases"]:
        if row["route"] != "model_branch":
            continue
        seed = row["seed"]
        diagnostics, old = row["model_diagnostics"], row["methods"][holdout.FUSED]
        choices = opening_probe_candidates(FreeCellGame(seed=seed), value, action, torch)
        expected = {**diagnostics["methods"][holdout.FOUR], "shortlist": diagnostics["shortlist"],
                    "selected_index": diagnostics["methods"][holdout.FUSED]["selected_index"],
                    "branch_expanded_nodes": old["total_expanded_nodes"] - diagnostics["first_stage_expanded_nodes"]}
        result = _case(seed, expected, diagnostics["fusion_scores"], (models, choices), full, target, checking=checking)
        actual = result["methods"][ORIGINAL]["outcome"]
        if (any(old[key] != actual[key] for key in actual if key not in ("moves", "trace"))
                or (actual["solved"] and read_file_reference(target, actual["trace"])[1] != read_file_reference(hold_path, old["trace"])[1])):
            raise ValueError("the archived independent selected outcome changed")
        rows.append(result)
    sections[SECTIONS[2]] = {"cases": rows, "summary": _summary(rows)}
    return {"inputs": refs, "settings": SETTINGS, "reserved_validation_deals": holdout.RESERVED, **sections}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical tie-rule reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["independent_holdout"]["verification"])
    if report != run(verification, comparison, checking=True):
        raise ValueError("live tie replays did not reproduce the recorded reports")
    queues, traced = readout._audit_queues(report, comparison, sections=SECTIONS)
    local = {path.relative_to(comparison.parent) for path in (comparison.parent / "traces").rglob("*.json")}
    copies = {path.relative_to(reproduction.parent) for path in (reproduction.parent / "traces").rglob("*.json")}
    if local != copies or any((comparison.parent / path).read_bytes() != (reproduction.parent / path).read_bytes() for path in local):
        raise ValueError("the new winning paths differ from their independent reproduction")
    ties = sum(len(report[name]["summary"]["tied_deals"]) for name in SECTIONS)
    cases = sum(len(report[name]["cases"]) for name in SECTIONS)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "baseline_cases_replayed": cases, "tied_cases": ties, "alternative_tie_trials_replayed": 2 * ties,
            "selected_queues_reproduced": queues, "winning_traces_exact_replayed": traced, "new_trace_files": len(local)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8051–8100 rank-fusion holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            args.output_dir.mkdir(parents=True, exist_ok=False)
            result = run(args.verification, target.resolve())
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"four-finalist tie-rule comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
