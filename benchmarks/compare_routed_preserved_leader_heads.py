"""Keep the frozen promotion leader and select its partner with a historical readout."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.build_eight_opening_pause_review import CAP
from benchmarks import compare_eight_opening_pause_heads as review
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_original_leader_holdout as latest
from benchmarks import compare_routed_three_finalists as earlier
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_fusion import score_pending_openings_with_readout
from opening_probe_search import ADVANCE, search_opening_probes


CONTROL, FROZEN_FINAL, LEARNED_FINAL = earlier.CONTROL, "preserved_leader_frozen_final", "preserved_leader_learned_final"
METHODS = (CONTROL, FROZEN_FINAL, LEARNED_FINAL)
BUDGETS = dict.fromkeys(METHODS, FIRST_STAGE_NODES)
DEALS, RESERVED = earlier.DEALS + latest.DEALS, latest.RESERVED
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "finalist_cap": CAP,
            "promotion": "frozen_leader_then_highest_learned_remaining", "first_readout": "verified_historical_20",
            "final_selection": {CONTROL: "frozen", FROZEN_FINAL: "frozen", LEARNED_FINAL: "verified_historical_50"},
            "qualify": "at_least_one_added_win_and_no_lost_wins"}


def _inputs(verification, target):
    summary_key = "summary_independently_recounted"
    source, report, evidence = _archive(verification, target, summary_key=summary_key)
    proof = json.loads(verification.read_bytes())
    review_proof, historic_proof = (read_file_reference(source, report["inputs"][name]["verification"])[0]
                                    for name in ("shortlist_review", "historical_fit"))
    groups, routing, encoder, review_refs = review._review_input(review_proof, source)
    review_by_seed = {row["seed"]: row for row in report["cases"]}
    readouts, metadata, refs = review._historical_input(historic_proof, source, encoder, set(DEALS))
    if (report["inputs"] != {"shortlist_review": review_refs, **refs} or report["readout"] != metadata
            or report["settings"] != review.SETTINGS or report["source_deals"] != review.review.DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != review._summary(report["cases"])
            or list(review_by_seed) != [group[0]["seed"] for group in groups] or proof["byte_identical_reproduction"] is not True
            or proof["reservation_disjointness_verified"] is not True or proof["encoder_digest_matched"] is not True
            or proof["archived_schedule_outcomes_recounted"] != len(groups) * len(review.SCHEDULES)):
        raise ValueError("expected the verified historical readout comparison with disjoint observed and reserved deals")

    pause_path, pause_report, _ = _archive(review_proof, source, summary_key=summary_key)
    earlier_scan = read_file_reference(pause_path, pause_report["inputs"]["first_scan"]["verification"])[0]
    later_scan = read_file_reference(pause_path, pause_report["inputs"]["second_scan"]["verification"])[0]
    earlier_path, earlier_report, _ = _archive(earlier_scan, source, summary_key=summary_key)
    later_path, later_report, _ = _archive(later_scan, source, summary_key=summary_key)
    old_proof = read_file_reference(earlier_path, earlier_report["inputs"]["score_gate_holdout"]["verification"])[0]
    new_proof = read_file_reference(later_path, later_report["inputs"]["original_leader_holdout"]["verification"])[0]
    other_context, cases, _ = earlier._inputs(old_proof, target)
    new_source, new, new_refs = _archive(new_proof, target, summary_key=summary_key)
    newer_context, _, count, data_splits, expected_refs = latest._inputs(
        read_file_reference(new_source, new["inputs"]["original_leader_comparison"]["verification"])[0], new_source)
    new_receipt = json.loads(new_proof.read_bytes())
    if (new["inputs"] != expected_refs or new["settings"] != latest.SETTINGS or new["deals"] != latest.DEALS
            or new["summary"] != latest._summary(new["cases"]) or new["reserved_validation_deals"] != RESERVED
            or new["historical_deals_isolated"] != count or new["splits"] != data_splits
            or new_receipt["byte_identical_reproduction"] is not True or new_receipt["reservation_disjointness_verified"] is not True
            or new_receipt["cli_controls_recorded"] != len(latest.DEALS)):
        raise ValueError("the last observed batch does not match its verified terminal control")
    cases.extend((new_source, row["seed"], row["methods"][latest.CONTROL]) for row in new["cases"])
    if ([seed for _, seed, _ in cases] != DEALS or set(DEALS).intersection(RESERVED)
            or any(context.first_probe_readout is not None or any(not same_file_path(getattr(context, key), getattr(routing, key))
                   for key in ("value_checkpoint", "action_checkpoint")) for context in (other_context, newer_context))):
        raise ValueError("the observed cohorts are incomplete or use different frozen models")
    value, _, torch = routing._opening_models()
    tensors = {stage: (torch.tensor([weights["weight"]], dtype=torch.float32), torch.tensor([weights["bias"]], dtype=torch.float32))
               for stage, weights in readouts.items()}
    return routing, cases, review_by_seed, (value, torch, tensors), {"historical_review": evidence, "latest_holdout": new_refs}


def _search(models, method, measured, *, require_agreement=False, preserve_frozen_leader=True):
    value, torch, heads = models
    frozen_leader = preferred = None

    def promote(ranked, advance):
        nonlocal frozen_leader
        if advance != ADVANCE:
            raise ValueError("the preserved-leader rule requires two promotion slots")
        frozen_leader = ranked[0].position if ranked else None
        by_position = sorted(ranked, key=lambda probe: probe.position)
        scores = score_pending_openings_with_readout([probe.pending for probe in by_position], value, torch, heads["20"])
        measured.update((probe.position, score) for probe, score in zip(by_position, scores, strict=True))
        if not preserve_frozen_leader:
            return sorted(ranked, key=lambda probe: (-measured[probe.position], probe.position))[:advance]
        if len(ranked) < ADVANCE:
            return ranked
        partner = min(ranked[1:], key=lambda probe: (-measured[probe.position], probe.position))
        return ranked[0], partner

    def final_scores(pending):
        nonlocal preferred
        scores = score_pending_openings_with_readout([probe.pending for probe in pending], value, torch, heads["50"])
        if require_agreement and len(pending) > 1:
            first = min(pending, key=lambda probe: (-measured[probe.position], probe.position)).position
            second, _ = min(zip(pending, scores, strict=True), key=lambda pair: (-pair[1], pair[0].position))
            if first != second.position:
                preferred = frozen_leader
        return scores

    def prefer(_first):
        return preferred

    def search(boards, frozen, **options):
        return search_opening_probes(boards, frozen, promote_finalists=promote,
                                     finalist_scorer=final_scores if method == LEARNED_FINAL else None,
                                     preferred_finalist=prefer if require_agreement else None, **options)

    return search


def _reference_control(source, control, target):
    expected = dict(control)
    if control["outcome"]["solved"]:
        expected["winning_path"] = _reference(*read_file_reference(source, control["winning_path"]), target)
    return expected


def _case(source, seed, control, routing, models, output):
    baseline = _reference_control(source, control, output / "comparison.json")
    methods, scores = dict.fromkeys(METHODS, baseline), {}
    if baseline["route"] == "model_branch":
        board, paths = FreeCellGame(seed=seed), []
        if baseline["outcome"]["solved"]:
            _, raw = read_file_reference(output / "comparison.json", baseline["winning_path"])
            paths.append((json.loads(raw)["moves"], baseline["winning_path"]))
        for method in (FROZEN_FINAL, LEARNED_FINAL):
            measured = {}
            trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(models, method, measured))
            if result.solved:
                splits._record_path(output, seed, method, trial, result, opening, paths)
            indices = trial["probes"]["shortlist"]
            current_scores = {str(indices[position]): score for position, score in measured.items()}
            if method == LEARNED_FINAL and current_scores != scores:
                raise ValueError("changing the terminal scorer changed the first probe values")
            scores, methods[method] = current_scores, trial
    return {"seed": seed, "methods": methods, "learned_20": scores}


def _promotion(row):
    base = row["methods"][CONTROL]["probes"]
    order = {index: position for position, index in enumerate(base["shortlist"])}
    frozen = {entry["opening_index"]: entry["score"] for entry in base["first_attempts"] if entry["score"] is not None}
    learned = {int(index): score for index, score in row["learned_20"].items()}
    if base["second_attempts"] == [] and not learned:
        return []
    if learned.keys() != frozen.keys():
        raise ValueError("learned promotion did not score the frozen pending queues")
    if len(frozen) <= 1:
        return list(frozen)
    leader = min(frozen, key=lambda index: (-frozen[index], order[index]))
    partner = min(learned.keys() - {leader}, key=lambda index: (-learned[index], order[index]))
    return [leader, partner]


def _summary(rows, review_by_seed):
    model, changed, moved = [], [], []
    for row in rows:
        seed = row["seed"]
        control, frozen, learned = (row["methods"][name] for name in METHODS)
        if any(control[key] != trial[key] for key in ("route", "first_stage", "first_stage_expanded_nodes") for trial in (frozen, learned)):
            raise ValueError("learned promotion changed the first stage or route")
        if control["route"] != "model_branch":
            if control != frozen or control != learned or row["learned_20"]:
                raise ValueError("a candidate changed a deal outside the model branch")
            continue
        model.append(seed)
        promoted = _promotion(row)
        base = control["probes"]
        if [probe["opening_index"] for probe in base["second_attempts"]] != promoted:
            changed.append(seed)
        if seed in review_by_seed:
            prior = review_by_seed[seed]["stages"]["20"]["learned"]["scores"]
            if row["learned_20"].keys() != prior.keys() or any(not isclose(score, prior[key], abs_tol=1e-6)
                                                                for key, score in row["learned_20"].items()):
                raise ValueError("live first-stage scores differ from the verified observed queue review")
        for method, trial in ((FROZEN_FINAL, frozen), (LEARNED_FINAL, learned)):
            probes, outcome = trial["probes"], trial["outcome"]
            actual = [probe["opening_index"] for probe in probes["second_attempts"]]
            if (probes["shortlist"] != base["shortlist"] or probes["first_attempts"] != base["first_attempts"]
                    or actual != (promoted[:len(actual)] if outcome["opening_probe_phase"] == "second_probe_win" else promoted)
                    or (outcome["opening_probe_phase"] == "continuation" and len(promoted) == ADVANCE
                        and outcome["node_limit"] != SETTINGS["finalist_cap"])):
                raise ValueError("a live candidate changed the shortlist, promotion order or budget")
            if method == LEARNED_FINAL and probes["selected_index"] != frozen["probes"]["selected_index"]:
                moved.append(seed)
        if [{k: v for k, v in p.items() if k != "score"} for p in frozen["probes"]["second_attempts"]] != [
                {k: v for k, v in p.items() if k != "score"} for p in learned["probes"]["second_attempts"]]:
            raise ValueError("changing the terminal score changed the promoted probes")
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    return {**summary, "model_branch_seeds": model, "changed_promotion_seeds": changed,
            "learned_final_changed_opening_seeds": moved,
            "followup_candidates": [name for name, pair in summary["pairs_vs_control"].items() if pair["candidate_only"] and not pair["control_only"]]}


def run(verification, output):
    output = output.resolve()
    routing, cases, review_by_seed, models, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, seed, control in cases:
        rows.append(_case(source, seed, control, routing, models, output))
        if len(rows) % 50 == 0:
            print(f"compared {len(rows)}/{len(cases)} observed deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows, review_by_seed)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical preserved-leader comparisons")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["historical_review"]["verification"])[0]
    routing, archived, review_by_seed, models, refs = _inputs(proof, comparison)
    cases = report["cases"]
    summary = _summary(cases, review_by_seed)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != summary):
        raise ValueError("the frozen inputs, reservation or paired summary changed")
    traces, configurations = set(), 0
    for (source, seed, previous), row in zip(archived, cases, strict=True):
        control = row["methods"][CONTROL]
        if row["seed"] != seed or set(row["methods"]) != set(METHODS) or control != _reference_control(source, previous, comparison):
            raise ValueError("a baseline differs from its verified observed result")
        board = FreeCellGame(seed=seed)
        splits._audit_trial(board, control, routing, FIRST_STAGE_NODES)
        if control["route"] != "model_branch":
            continue
        for method in (FROZEN_FINAL, LEARNED_FINAL):
            trial, measured = row["methods"][method], {}
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=_search(models, method, measured),
                                                   promoted_opening_indices=_promotion(row))
            indices = trial["probes"]["shortlist"]
            if {str(indices[position]): score for position, score in measured.items()} != row["learned_20"]:
                raise ValueError("the live 20-node readout scores did not reproduce")
            configurations += 1
            if not result.solved:
                if "winning_path" in trial:
                    raise ValueError("an unsuccessful configuration published a winning path")
                continue
            path, data = read_file_reference(comparison, trial["winning_path"])
            if json.loads(data)["moves"] != splits._path_moves(result, opening):
                raise ValueError("the selected path differs from the independent fixed-budget search")
            if trial["winning_path"] == control.get("winning_path"):
                continue
            relative = path.resolve().relative_to(comparison.parent.resolve())
            allowed = {Path("traces") / f"seed_{seed:06d}" / f"{name}.json" for name in (FROZEN_FINAL, LEARNED_FINAL)}
            copy = reproduction.parent / relative
            if relative not in allowed or same_file_path(path, copy) or copy.read_bytes() != data:
                raise ValueError("a reproduced candidate trace differs from the original bytes")
            if relative not in traces:
                outcome = trial["outcome"]
                _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
                traces.add(relative)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the candidate trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "observed_controls_reproduced": len(DEALS), "model_candidate_trials_reproduced": configurations,
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified historical-readout review on 8301–8400")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"preserved frozen-leader comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
