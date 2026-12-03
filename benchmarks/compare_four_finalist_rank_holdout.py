"""Compare frozen four-finalist ranking with the shipping baseline on 8051–8100."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_four_finalist_rank_fusion as fusion
from benchmarks import compare_paired_promotion_holdout as previous
from benchmarks import train_four_finalist_readout as readout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_equal_cap_opening_promotion_holdout import _winning_indices
from benchmarks.compare_fusion_two_stage_cli_holdout import TOTAL_NODES
from benchmarks.compare_matched_opening_finalist_holdout import _audit_cohort, _capture_candidate, _outcome, _probes, _summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, _references
from benchmarks.compare_opening_representatives_holdout import _audit_branch_queues
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_fusion import score_pending_openings
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, SECOND_PROBE_NODES, search_opening_probes


FOUR = "four_at_30_single"
FUSED = "single_plus_readout"
METHODS = (FROZEN, FOUR, FUSED)
DEALS = list(range(8051, 8101))
RESERVED = list(range(8101, 8151))
CAP = readout.dataset.CAP
SETTINGS = {
    "methods": list(METHODS), "shipping_control": "--fusion-two-stage", "first_score": FROZEN, "first_probe_nodes": FIRST_PROBE_NODES,
    "candidate_limit": OPENING_CANDIDATE_LIMIT, "global_nodes": TOTAL_NODES, "continuation_cap": CAP, "retry_options": [],
    "schedules": {FROZEN: [ADVANCE, SECOND_PROBE_NODES],
                  **{arm: [readout.dataset.ADVANCE, readout.dataset.SECOND_NODES] for arm in (FOUR, FUSED)}},
    "fusion": fusion.SETTINGS["fusion_components"][FUSED], "ties": fusion.SETTINGS["tie_break"],
}


def _inputs(verification, target):
    path, rank, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    trained_proof, _ = read_file_reference(path, rank["inputs"]["training_comparison"]["verification"])
    _, source, trained, partitions, routing, weights, refs = fusion._inputs(trained_proof, target)
    fit, review = (partitions[name]["deals"] for name in ("fit", "review"))
    if (_references(path, rank["inputs"], target) != refs or rank["settings"] != fusion.SETTINGS
            or rank["reserved_validation_deals"] != DEALS or rank["folds"] != trained["folds"]
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["out_of_fold_rank_trials_reproduced"] != len(fit) * len(fusion.FUSIONS)
            or receipt["frozen_review_rank_trials_reproduced"] != len(review) * len(fusion.FUSIONS)
            or set(fit + review).intersection(DEALS + RESERVED)):
        raise ValueError("expected the verified rank fusion with frozen weights and its unused cohort")
    labels = json.loads(source.read_bytes())
    wide_path, wide_raw = read_file_reference(source, labels["inputs"]["review_schedule_reference"])
    wide = json.loads(wide_raw)
    scan_proof, _ = read_file_reference(wide_path, wide["inputs"]["paired_promotion_scan"]["verification"])
    scan_path, scan, _ = _archive(scan_proof, target, summary_key="summary_independently_recounted")
    terminal_proof, _ = read_file_reference(scan_path, scan["inputs"]["holdout"]["verification"])
    terminal_path, terminal, terminal_refs = _archive(terminal_proof, target, summary_key="summary_independently_recounted")
    old_routing, window, old_count, old_splits, old_refs = previous._inputs(
        read_file_reference(terminal_path, terminal["inputs"]["historical_comparison"]["verification"])[0], terminal_path)
    proof = json.loads(terminal_proof.read_bytes())
    if (terminal["settings"] != previous.SETTINGS or terminal["deals"] != previous.DEALS or terminal["reserved_validation_deals"] != DEALS
            or terminal["inputs"] != old_refs or terminal["splits"] != old_splits or terminal["historical_deals_isolated"] != old_count
            or proof["reservation_disjointness_verified"] is not True or proof["cli_controls_recorded"] != len(previous.DEALS)
            or any(not same_file_path(getattr(old_routing, name), getattr(routing, name))
                   for name in ("action_checkpoint", "value_checkpoint"))):
        raise ValueError("the recent terminal cohort or frozen routing changed")
    linked = {key: _references(terminal_path, terminal["inputs"][key], target) for key in ("window", "frozen_manifest")}
    count, splits = _replication_plan(target, linked, old_splits, old_count, previous.DEALS, DEALS)
    _replication_plan(target, linked, splits, count, DEALS, RESERVED)
    return routing, window, weights["final"], count, splits, {"rank_fusion": evidence, "readout": refs["readout"],
             "latest_terminal_cohort": terminal_refs, **linked}


def _fused_scores(attempts, models, head, captured):
    value, _, torch = models
    positions = [attempt.position for attempt in attempts]
    nodes = [attempt.pending for attempt in attempts]
    single = dict(zip(map(str, positions), score_pending_openings(nodes, value, torch), strict=True))
    learned = dict(zip(map(str, positions), readout._score_head(nodes, value.model.state_encoder, head, torch), strict=True))
    summed = fusion._rank_sum(positions, single, learned, sorted(positions))
    captured.update(single=single, readout=learned, rank_sums=summed)
    return [-summed[str(position)] for position in positions]


def _live_trials(board, routing, models, head, *, include_control):
    outcomes = {}
    if include_control:
        outcomes[FROZEN] = (*_capture_candidate(board, routing, search_opening_probes), {})
    for method in (FOUR, FUSED):
        scores = {}
        scorer = partial(_fused_scores, models=models, head=head, captured=scores) if method == FUSED else None
        probes = partial(search_opening_probes, second_probe_nodes=readout.dataset.SECOND_NODES, advance=readout.dataset.ADVANCE,
                         finalist_scorer=scorer)
        outcomes[method] = (*_capture_candidate(board, routing, probes), scores)
    return outcomes


def _diagnostics(captured):
    live, (choices, _), _ = captured[FROZEN]
    shortlist = [choice.index for choice in choices]
    if len(shortlist) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(shortlist):
        raise ValueError("expected eight distinct original-coordinate candidates")
    trials, counts = {}, {}
    component_scores = {}
    for method, (branch, (current, search), components) in captured.items():
        if branch.route != "model_branch" or [choice.index for choice in current] != shortlist or branch.first != live.first:
            raise ValueError("a candidate changed the first-stage search or original shortlist")
        first, second = _probes(choices, search.first), _probes(choices, search.second)
        chosen = None if search.chosen is None else shortlist[search.chosen]
        trials[method] = {"first_attempts": first, "second_attempts": second, "selected_index": chosen}
        if first != trials[FROZEN]["first_attempts"]:
            raise ValueError("the frozen first probes or their scores changed")
        counts[method] = {"promotion": sum(p["score"] is not None for p in first),
                          "selection": sum(p["score"] is not None for p in second) * (2 if method == FUSED else 1)}
        if method == FUSED:
            control = trials[FOUR]["second_attempts"]
            if [{**p, "score": old["score"]} for p, old in zip(second, control, strict=True)] != control:
                raise ValueError("the two four-finalist modes changed the finalist queues or pause counts")
            component_scores = {kind: {str(shortlist[int(pos)]): score for pos, score in values.items()}
                                for kind, values in components.items()}
            if component_scores:
                baseline = {str(p["opening_index"]): p["score"] for p in control if p["score"] is not None}
                summed = fusion._rank_sum(list(map(int, baseline)), baseline, component_scores["readout"], shortlist)
                if (component_scores["single"] != baseline or component_scores["rank_sums"] != summed
                        or chosen != min(map(int, summed), key=lambda i: (summed[str(i)], shortlist.index(i)))):
                    raise ValueError("the real rank fusion differs from the component scores and original tie order")
    return {"shortlist": shortlist, "first_stage_expanded_nodes": live.first.expanded_nodes, "methods": trials,
            "shortlist_winning_indices": _winning_indices(choices), "scored_boards": counts, "fusion_scores": component_scores}


def _case(seed, routing, window, models, head, output, scratch):
    row = previous._terminal_case(seed, window, output, scratch)
    baseline = row["methods"][FROZEN]
    captured = _live_trials(FreeCellGame(seed=seed), routing, models, head, include_control=row["route"] == "model_branch")
    for method, (live, _, _) in captured.items():
        outcome = _outcome(row, live, output, scratch, method=method, outside_model_control=FROZEN)
        if method == FROZEN and outcome != baseline:
            raise ValueError("the live two-finalist reference differs from the shipping CLI")
        row["methods"][method] = outcome
    if row["route"] == "model_branch":
        row["model_diagnostics"] = _diagnostics(captured)
    return row


def _coverage(rows, *, methods=METHODS):
    covered = {method: {"promoted_covered_seeds": [], "scored_boards": {"promotion": 0, "selection": 0}} for method in methods}
    shortlist_seeds = []
    for row in rows:
        if row["route"] != "model_branch":
            continue
        details = row["model_diagnostics"]
        winners = set(details["shortlist_winning_indices"])
        if winners:
            shortlist_seeds.append(row["seed"])
        for method, trial in details["methods"].items():
            result = covered[method]
            if winners.intersection(probe["opening_index"] for probe in trial["second_attempts"]):
                result["promoted_covered_seeds"].append(row["seed"])
            for stage, count in details["scored_boards"][method].items():
                result["scored_boards"][stage] += count
    return {"shortlist_covered_seeds": shortlist_seeds, "methods": covered}


def run(verification, output):
    output = output.resolve()
    routing, window, weights, count, splits, refs = _inputs(verification, output / "comparison.json")
    print(f"verified {count} historical deals and the untouched 50-deal cohort", file=sys.stderr, flush=True)
    models = routing._opening_models()
    model, _, torch = models
    head = readout._load_head(model.model.state_value, weights, torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in DEALS:
            try:
                rows.append(_case(seed, routing, window, models, head, output, scratch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared {len(rows)}/{len(DEALS)} reserved deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": splits, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows, candidate=FUSED, second_method=FOUR),
            "coverage": _coverage(rows),
            "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}


def _audit_trial(row, routing, models, head):
    board = FreeCellGame(seed=row["seed"])
    current = _diagnostics(_live_trials(board, routing, models, head, include_control=True))
    if current != row["model_diagnostics"]:
        raise ValueError("independent live probes did not reproduce the fixed rank sum or selected coordinate")
    options = {}
    for method, trial in current["methods"].items():
        slots, cap = SETTINGS["schedules"][method]
        options[method] = {"advance": slots, "second_probe_nodes": cap,
                           "continuation_cap": CAP if len(trial["second_attempts"]) == slots else None}
    queues = _audit_branch_queues(row, board, current["first_stage_expanded_nodes"], dict.fromkeys(METHODS, current["shortlist"]),
                                  current["methods"], probe_options=options)
    before, after = ([p["opening_index"] for p in current["methods"][method]["second_attempts"]] for method in (FROZEN, FOUR))
    return before != after, queues


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical holdout comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["rank_fusion"]["verification"])
    routing, _, weights, count, splits, refs = _inputs(verification, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS or report["splits"] != splits
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or [row["seed"] for row in report["cases"]] != DEALS):
        raise ValueError("the independent seeds or locked rank-fusion specification changed")
    models = routing._opening_models()
    model, _, torch = models
    head = readout._load_head(model.model.state_value, weights, torch)
    audit = partial(_audit_trial, routing=routing, models=models, head=head)
    changed, queues, traces = _audit_cohort(comparison, report, reproduction, candidate=FUSED, check_trial=audit, second_method=FOUR)
    if report["coverage"] != _coverage(report["cases"]):
        raise ValueError("promotion coverage or scoring work differs from the recorded probes")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "cli_controls_recorded": len(DEALS), "candidate_trials_recorded": 2 * len(DEALS),
            "fixed_shortlist_searches_reproduced": len(report["summary"]["model_branch_seeds"]) * OPENING_CANDIDATE_LIMIT,
            "selected_queues_reproduced": queues, "changed_promotion_seeds": changed,
            "byte_identical_files": traces + 1, "winning_traces_exact_replayed": traces}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified four-finalist rank fusion comparison")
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
        print(f"four-finalist rank holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
