"""Compare frozen rank-sum tie rules in two independent 50-deal cohorts."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_four_finalist_rank_holdout as prior
from benchmarks import compare_four_finalist_rank_fusion as fusion
from benchmarks import compare_four_finalist_rank_ties as ties
from benchmarks import train_four_finalist_readout as readout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_equal_cap_opening_promotion_holdout import _winning_indices
from benchmarks.compare_matched_opening_finalist_holdout import _audit_cohort, _capture_candidate, _outcome, _probes, _summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, _references
from benchmarks.compare_opening_representatives_holdout import _audit_branch_queues
from benchmarks.compare_paired_promotion_holdout import _terminal_case
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_probe_search import OPENING_CANDIDATE_LIMIT, search_opening_probes


ORIGINAL, LEARNED = ties.ORIGINAL, ties.LEARNED
METHODS = (FROZEN, ORIGINAL, LEARNED)
DEALS = list(range(8101, 8151))
RESERVED = list(range(8151, 8201))
NEXT_RESERVED = list(range(8201, 8251))
CAP = prior.CAP
SETTINGS = {
    **prior.SETTINGS,
    "methods": list(METHODS),
    "schedules": {FROZEN: prior.SETTINGS["schedules"][FROZEN],
                  **dict.fromkeys((ORIGINAL, LEARNED), prior.SETTINGS["schedules"][prior.FUSED])},
    "ties": {"component_ranks": ORIGINAL, "final_selection": [ORIGINAL, LEARNED], "change_only_tied_first_place": True},
}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof = json.loads(verification.read_bytes())
    previous_proof, _ = read_file_reference(source, report["inputs"]["independent_holdout"]["verification"])
    _, partitions, routing, weights, _, _, prior_path, previous, refs = ties._inputs(previous_proof, target)
    all_cases = [case for section in ties.SECTIONS for case in report[section]["cases"]]
    if (report["settings"] != ties.SETTINGS or report["reserved_validation_deals"] != DEALS
            or previous["reserved_validation_deals"] != DEALS or _references(source, report["inputs"], target) != refs
            or proof["reservation_disjointness_verified"] is not True or proof["byte_identical_reproduction"] is not True
            or proof["baseline_cases_replayed"] != len(all_cases)
            or proof["alternative_tie_trials_replayed"] != 2 * proof["tied_cases"]
            or set(DEALS + RESERVED).intersection(case["seed"] for case in all_cases)
            or any(set(DEALS + RESERVED).intersection(part["deals"]) for part in partitions.values())):
        raise ValueError("expected the verified historical tie replays and unused independent cohorts")
    locked = {name: _references(prior_path, previous["inputs"][name], target) for name in ("window", "frozen_manifest")}
    count, splits = _replication_plan(target, locked, previous["splits"], previous["historical_deals_isolated"], prior.DEALS, DEALS)
    _replication_plan(target, locked, splits, count, DEALS, RESERVED)
    window, _ = read_file_reference(target, locked["window"])
    return routing, window, weights["final"], count, splits, {"tie_replay": evidence, **refs, **locked}


def _live_trials(board, routing, models, head, *, include_control):
    trials = {}
    if include_control:
        trials[FROZEN] = (*_capture_candidate(board, routing, search_opening_probes), {})
    for policy in (ORIGINAL, LEARNED):
        components = {}

        def prefer(_first):
            return ties._tied_preference(list(map(int, components["rank_sums"])), components, LEARNED)

        run_probes = partial(search_opening_probes, advance=readout.dataset.ADVANCE, second_probe_nodes=readout.dataset.SECOND_NODES,
                             finalist_scorer=partial(prior._fused_scores, models=models, head=head, captured=components),
                             preferred_finalist=prefer if policy == LEARNED else None)
        trials[policy] = (*_capture_candidate(board, routing, run_probes), components)
    return trials


def _diagnostics(captured):
    live, (choices, control), _ = captured[FROZEN]
    shortlist = [choice.index for choice in choices]
    if len(shortlist) != OPENING_CANDIDATE_LIMIT or len(set(shortlist)) != len(shortlist) or (
            len({choice.symmetry_class for choice in choices}) != len(shortlist)):
        raise ValueError("expected eight distinct original-coordinate candidates")
    first = _probes(choices, control.first)
    trials, counts = {}, {}
    for method, (branch, (current, search), _) in captured.items():
        if (branch.route != "model_branch" or branch.first != live.first or [choice.index for choice in current] != shortlist
                or _probes(current, search.first) != first):
            raise ValueError("a configuration changed the root search, shortlist or first probes")
        second = _probes(choices, search.second)
        chosen = None if search.chosen is None else shortlist[search.chosen]
        trials[method] = {"first_attempts": first, "second_attempts": second, "selected_index": chosen}
        counts[method] = {"promotion": sum(probe["score"] is not None for probe in first),
                          "selection": sum(probe["score"] is not None for probe in second) * (1 if method == FROZEN else 2)}

    components = captured[ORIGINAL][2]
    if trials[ORIGINAL]["second_attempts"] != trials[LEARNED]["second_attempts"] or components != captured[LEARNED][2]:
        raise ValueError("the tie rule changed the finalists or their scores")
    tied_indices, preferred = [], None
    scores = {kind: {str(shortlist[int(pos)]): score for pos, score in values.items()} for kind, values in components.items()}
    expected_original = trials[ORIGINAL]["selected_index"]
    if scores:
        expected = fusion._rank_sum(list(map(int, scores["single"])), scores["single"], scores["readout"], shortlist)
        measured = {str(p["opening_index"]): -p["score"] for p in trials[ORIGINAL]["second_attempts"] if p["score"] is not None}
        if scores["rank_sums"] != expected or measured != expected:
            raise ValueError("live finalist scores differ from the independently counted ranks")
        lowest = min(expected.values())
        leaders = [index for index in shortlist if expected.get(str(index)) == lowest]
        expected_original = leaders[0]
        if len(leaders) > 1:
            tied_indices = leaders
            preferred = max(leaders, key=lambda index: scores["readout"][str(index)])
    expected_learned = expected_original if preferred is None else preferred
    if (trials[ORIGINAL]["selected_index"], trials[LEARNED]["selected_index"]) != (expected_original, expected_learned):
        raise ValueError("a selection disagrees with its frozen tie rule")
    return {"shortlist": shortlist, "first_stage_expanded_nodes": live.first.expanded_nodes, "methods": trials,
            "shortlist_winning_indices": _winning_indices(choices), "scored_boards": counts, "fusion_scores": scores,
            "tied_first_indices": tied_indices, "readout_preferred_index": preferred}


def _case(seed, routing, window, models, head, output, scratch):
    row = _terminal_case(seed, window, output, scratch)
    baseline = row["methods"][FROZEN]
    captured = _live_trials(FreeCellGame(seed=seed), routing, models, head, include_control=row["route"] == "model_branch")
    for method, (live, _, _) in captured.items():
        outcome = _outcome(row, live, output, scratch, method=method, outside_model_control=FROZEN)
        if method == FROZEN and outcome != baseline:
            raise ValueError("the in-process reference differs from the shipping CLI")
        row["methods"][method] = outcome
    if row["route"] == "model_branch":
        row["model_diagnostics"] = _diagnostics(captured)
    return row


def _coverage(rows):
    coverage = prior._coverage(rows, methods=METHODS)
    model = [row for row in rows if row["route"] == "model_branch"]
    return {**coverage, "tied_first_seeds": [row["seed"] for row in model if row["model_diagnostics"]["tied_first_indices"]],
            "tie_changed_selection_seeds": [row["seed"] for row in model if
                row["model_diagnostics"]["methods"][ORIGINAL]["selected_index"] != row["model_diagnostics"]["methods"][LEARNED]["selected_index"]]}


def _report_matches(report, refs, count, splits, deals, reserved):
    return (report["inputs"] == refs and report["settings"] == SETTINGS and report["historical_deals_isolated"] == count
            and report["splits"] == splits and report["deals"] == deals and [row["seed"] for row in report["cases"]] == deals
            and report["reserved_validation_deals"] == reserved)


def _plan(verification, target, previous_holdout):
    if previous_holdout is None:
        return (*_inputs(verification, target), DEALS, RESERVED, None)
    source, previous, evidence = _archive(previous_holdout, target, summary_key="summary_independently_recounted")
    receipt = json.loads(previous_holdout.read_bytes())
    verification, _ = read_file_reference(source, previous["inputs"]["tie_replay"]["verification"])
    routing, window, weights, count, splits, refs = _inputs(verification, target)
    rebased = _references(source, previous["inputs"], target)
    if (not _report_matches({**previous, "inputs": rebased}, refs, count, splits, DEALS, RESERVED)
            or previous["summary"] != _summary(previous["cases"], candidate=LEARNED, second_method=ORIGINAL)
            or previous["coverage"] != _coverage(previous["cases"])
            or receipt["cli_controls_recorded"] != len(DEALS) or receipt["candidate_trials_recorded"] != 2 * len(DEALS)
            or receipt["reservation_disjointness_verified"] is not True or receipt["byte_identical_reproduction"] is not True):
        raise ValueError("expected the verified first tie holdout with the same frozen schedules and models")
    count, splits = _replication_plan(target, refs, splits, count, DEALS, RESERVED)
    _replication_plan(target, refs, splits, count, RESERVED, NEXT_RESERVED)
    return (routing, window, weights, count, splits, {**refs, "first_tie_holdout": evidence},
            RESERVED, NEXT_RESERVED, (source, previous, receipt))


def _pooled(previous, recent):
    rows = previous["cases"] + recent["cases"]
    deals = [row["seed"] for row in rows]
    if deals != DEALS + RESERVED:
        raise ValueError("expected both independent cohorts in seed order")
    summary = _summary(rows, candidate=LEARNED, second_method=ORIGINAL)
    first, second = previous["summary"], recent["summary"]
    if (summary["routes"] != dict(Counter(first["routes"]) + Counter(second["routes"]))
            or summary["model_branch_seeds"] != first["model_branch_seeds"] + second["model_branch_seeds"]):
        raise ValueError("the pooled route counts or model branch seeds disagree with the two cohorts")
    for group in ("methods", "pairs"):
        expected = {name: {key: value + second[group][name][key] for key, value in fields.items()}
                    for name, fields in first[group].items()}
        if summary[group] != expected:
            raise ValueError("the pooled wins, expansions or paired differences disagree with the two cohorts")
    coverage = _coverage(rows)
    first, second = previous["coverage"], recent["coverage"]
    for key in ("shortlist_covered_seeds", "tied_first_seeds", "tie_changed_selection_seeds"):
        if coverage[key] != first[key] + second[key]:
            raise ValueError("the pooled shortlist coverage or tie decisions disagree with the two cohorts")
    for method, combined in coverage["methods"].items():
        a, b = (batch["methods"][method] for batch in (first, second))
        scored = {stage: count + b["scored_boards"][stage] for stage, count in a["scored_boards"].items()}
        if (combined["promoted_covered_seeds"] != a["promoted_covered_seeds"] + b["promoted_covered_seeds"]
                or combined["scored_boards"] != scored):
            raise ValueError("the pooled promotion coverage or estimate counts disagree with the two cohorts")
    return {"pooled_deals": deals, "pooled_summary": summary, "pooled_coverage": coverage}


def run(verification, output, *, previous_holdout=None):
    output = output.resolve()
    routing, window, weights, count, splits, refs, deals, reserved, previous = _plan(verification, output / "comparison.json", previous_holdout)
    print(f"verified {count} historical deals and the untouched {deals[0]}–{deals[-1]} cohort", file=sys.stderr, flush=True)
    models = routing._opening_models()
    value, _, torch = models
    head = readout._load_head(value.model.state_value, weights, torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in deals:
            try:
                rows.append(_case(seed, routing, window, models, head, output, scratch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared {len(rows)}/{len(deals)} reserved deals", file=sys.stderr, flush=True)
    report = {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": splits, "deals": deals,
              "reserved_validation_deals": reserved, "cases": rows, "summary": _summary(rows, candidate=LEARNED, second_method=ORIGINAL),
              "coverage": _coverage(rows),
              "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}
    if previous is not None:
        report.update(_pooled(previous[1], report))
    return report


def _audit_trial(row, routing, models, head):
    board = FreeCellGame(seed=row["seed"])
    current = _diagnostics(_live_trials(board, routing, models, head, include_control=True))
    if current != row["model_diagnostics"]:
        raise ValueError("live probes did not reproduce the finalist scores and tie choice")
    options = {}
    for method, trial in current["methods"].items():
        slots, cap = SETTINGS["schedules"][method]
        options[method] = {"advance": slots, "second_probe_nodes": cap,
                           "continuation_cap": CAP if len(trial["second_attempts"]) == slots else None}
    options[LEARNED]["preferred_opening_index"] = current["readout_preferred_index"]
    queues = _audit_branch_queues(row, board, current["first_stage_expanded_nodes"], dict.fromkeys(METHODS, current["shortlist"]),
                                  current["methods"], probe_options=options)
    before, after = ([probe["opening_index"] for probe in current["methods"][method]["second_attempts"]] for method in (FROZEN, ORIGINAL))
    return before != after, queues


def _audit_report(comparison, report, audit, reproduction=None):
    changed, queues, traces = _audit_cohort(comparison, report, reproduction, candidate=LEARNED, check_trial=audit, second_method=ORIGINAL)
    coverage = _coverage(report["cases"])
    if report["coverage"] != coverage:
        raise ValueError("promotion coverage, tie decisions or scoring work differ from the recorded probes")
    return {"fixed_shortlist_searches_reproduced": len(report["summary"]["model_branch_seeds"]) * OPENING_CANDIDATE_LIMIT,
            "selected_queues_reproduced": queues, "changed_promotion_seeds": changed,
            "tied_first_seeds": coverage["tied_first_seeds"], "tie_changed_selection_seeds": coverage["tie_changed_selection_seeds"],
            "winning_traces_exact_replayed": traces}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical holdout comparisons")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["tie_replay"]["verification"])
    previous_holdout = None
    if "first_tie_holdout" in report["inputs"]:
        previous_holdout, _ = read_file_reference(comparison, report["inputs"]["first_tie_holdout"]["verification"])
    routing, _, weights, count, splits, refs, deals, reserved, previous = _plan(verification, comparison, previous_holdout)
    if not _report_matches(report, refs, count, splits, deals, reserved):
        raise ValueError("the independent seeds or frozen tie specification changed")
    models = routing._opening_models()
    value, _, torch = models
    head = readout._load_head(value.model.state_value, weights, torch)
    audit = partial(_audit_trial, routing=routing, models=models, head=head)
    current = _audit_report(comparison, report, audit, reproduction)
    result = {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
              "summary_independently_recounted": True, "reservation_disjointness_verified": True,
              "cli_controls_recorded": len(deals), "candidate_trials_recorded": 2 * len(deals),
              "byte_identical_files": current["winning_traces_exact_replayed"] + 1, **current}
    if previous is not None:
        source, earlier, proof = previous
        earlier_audit = _audit_report(source, earlier, audit)
        if any(proof[key] != value for key, value in earlier_audit.items()):
            raise ValueError("the first cohort no longer matches its independent verification")
        combined = _pooled(earlier, report)
        if any(report[key] != value for key, value in combined.items()):
            raise ValueError("the combined results differ from the two independently checked cohorts")
        result.update(pooled_summary_independently_recounted=True, pooled_deals_checked=len(combined["pooled_deals"]),
                      first_cohort_rechecked=earlier_audit)
    return result


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified historical four-finalist tie replay")
    task.add_argument("--replicate", type=Path, help="verified 8101–8150 tie-rule holdout to replicate on 8151–8200")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None or args.replicate is not None:
            target = comparison
            result = run(args.verification, args.output_dir, previous_holdout=args.replicate)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"four-finalist tie holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
