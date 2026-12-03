"""Compare two released terminal modes and the frozen three-finalist trial on reserved deals."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import partial
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_counts import (
    BASELINE, CANDIDATE, CAPS, RESERVED, SETTINGS as HISTORICAL_SETTINGS, SUMMARY_KEY,
    _inputs as _historical_inputs, _summary as _historical_summary,
)
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, MATCHED, _case, _diagnose_branch, _references
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_first_probe_cli_replication import _check_promotion
from benchmarks.verify_opening_retry_split_cli import SENTINEL
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, _solve_routed_initial, solve_tail_progress_initial
import opening_fusion
import opening_probe_search
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES
from replay import SEARCH_COUNT_FIELDS
from solver import solve
from trace_io import move_to_dict


THREE = "pairwise_74_20_top_three"
METHODS = (FROZEN, MATCHED, THREE)
REPLICATION = list(range(7501, 7551))
SETTINGS = {**HISTORICAL_SETTINGS, "terminal_methods": [FROZEN, MATCHED], "candidate": THREE,
            "first_stage_nodes": FIRST_STAGE_NODES, "tail_expansions": FUSION_TAIL_EXPANSIONS, "retry_options": []}


def _inputs(verification, target):
    source, history, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    scan, _ = read_file_reference(source, history["inputs"]["opening_scan"]["verification"])
    cases, _, routing, refs = _historical_inputs(scan, target)
    if (history["settings"] != HISTORICAL_SETTINGS or history["reserved_validation_deals"] != RESERVED
            or _references(source, history["inputs"], target) != refs or history["summary"] != _historical_summary(history["cases"])
            or history["deals"] != [row["seed"] for _, row in cases] or history["deals"] != [row["seed"] for row in history["cases"]]
            or proof["byte_identical_reproduction"] is not True or proof["reservation_disjointness_verified"] is not True
            or proof["selected_arms_checked"] != 96 or proof["fixed_cap_searches_reproduced"] != 384
            or proof["baseline_terminal_arms_checked"] != 48):
        raise ValueError("expected the verified historical finalist-count comparison")
    terminal, raw = read_file_reference(target, refs["terminal_replication"]["report"])
    earlier = json.loads(raw)
    window, window_raw = read_file_reference(terminal, earlier["inputs"]["window"])
    fit, fit_raw = read_file_reference(terminal, earlier["inputs"]["fit_74"]["verification"])
    manifest, manifest_raw = read_file_reference(terminal, earlier["inputs"]["frozen_manifest"])
    frozen = _reference(manifest, manifest_raw, target)
    count, splits = _replication_plan(target, {"frozen_manifest": frozen}, earlier["splits"],
                                      earlier["historical_deals_isolated"], earlier["deals"], RESERVED)
    return window, fit, routing, count, splits, {"historical_comparison": evidence, "terminal_replication": refs["terminal_replication"],
        "window": _reference(window, window_raw, target), "fit": _reference(fit, fit_raw, target),
        "readout": refs["readout"], "frozen_manifest": frozen}


@contextmanager
def _capture_opening_calls(run_probes, *, get_choices=None):
    if get_choices is None:
        get_choices = opening_fusion.opening_probe_candidates
    captured_choices, captured_searches = [], []

    def shortlist(*args):
        choices = get_choices(*args)
        captured_choices.append(choices)
        return choices

    def probes(*args, **options):
        result = run_probes(*args, **options)
        captured_searches.append(result)
        return result

    with (patch.object(opening_fusion, "opening_probe_candidates", new=shortlist),
          patch.object(opening_probe_search, "search_opening_probes", new=probes)):
        yield captured_choices, captured_searches


def _capture_candidate(board, routing, run_probes, *, get_choices=None, first_stage_nodes=FIRST_STAGE_NODES,
                       fallback_nodes=FALLBACK_NODES, should_continue=None):
    solve_initial = (partial(solve_tail_progress_initial, tail_expansions=FUSION_TAIL_EXPANSIONS) if should_continue is None
                     else partial(_solve_routed_initial, should_continue=should_continue))
    with _capture_opening_calls(run_probes, get_choices=get_choices) as (captured_choices, captured_searches):
        live = solve_initial(board, opening_search=routing.search_opening, first_stage_nodes=first_stage_nodes,
                             fallback_nodes=fallback_nodes)
    if live.route != "model_branch":
        return live, None
    choices, = captured_choices
    search, = captured_searches
    return live, (choices, search)


def _candidate(board, routing):
    return _capture_candidate(board, routing, partial(opening_probe_search.search_opening_probes, advance=ADVANCE + 1))


def _probes(choices, attempts):
    return [{"opening_index": choices[probe.position].index, "score": probe.value, "pause_source": probe.source,
             "expanded_nodes": probe.result.expanded_nodes, "reason": probe.result.reason} for probe in attempts]


def _branch_details(captured, controls):
    choices, search = captured
    indices = [choice.index for choice in choices]
    first, second = _probes(choices, search.first), _probes(choices, search.second)
    if indices != controls["shortlist"] or first != controls["methods"][MATCHED]["first_attempts"]:
        raise ValueError("changing the finalist count changed the shortlist or first probes")
    promoted = [entry["opening_index"] for entry in second]
    order = sorted((entry for entry in first if entry["score"] is not None), key=lambda entry: -entry["score"])
    if promoted != [entry["opening_index"] for entry in order[:len(promoted)]]:
        raise ValueError("the candidate promoted a queue out of first-score order")
    if search.phase == "continuation":
        cap = FALLBACK_NODES - FIRST_PROBE_NODES * len(first) - (SECOND_PROBE_NODES - FIRST_PROBE_NODES) * len(second) + SECOND_PROBE_NODES
        if search.limit != cap or search.spent != FALLBACK_NODES or len(second) != min(ADVANCE + 1, len(order)):
            raise ValueError("the trial exceeded or misallocated the original branch budget")
    if search.chosen is not None and search.result != solve(choices[search.chosen].board, search.limit, PROBE_DEPTH,
                                                            collapse_symmetries=True):
        raise ValueError("the chosen continuation differs from its fresh fixed-budget search")
    fixed = {str(cap): {str(choice.index): _result_fields(solve(choice.board, cap, PROBE_DEPTH, collapse_symmetries=True))
                       for choice in choices} for cap in CAPS.values()}
    winners = {cap: [index for index in indices if results[str(index)]["solved"]] for cap, results in fixed.items()}
    if any(fixed[str(CAPS[BASELINE])][str(index)] != fixed[str(CAPS[CANDIDATE])][str(index)] for index in winners[str(CAPS[CANDIDATE])]):
        raise ValueError("a winning coordinate changed paths across budgets")
    return {"first_attempts": first, "second_attempts": second,
            "selected_index": None if search.chosen is None else choices[search.chosen].index,
            "fixed_cap_searches": fixed, "shortlist_winning_indices": winners}


def _outcome(row, live, output, scratch, *, method=THREE, outside_model_control=MATCHED):
    result, move, branch = live.result, live.opening_move, live.opening_branch
    stage = {"first_stage_reason": live.first.reason, "peak_foundation_cards": str(live.peak_foundation_cards),
             "first_peak_expansion": str(live.first_peak_expansion)}
    if row["route"] != live.route or row["first_stage"] != stage:
        raise ValueError("the candidate changed the common initial route")
    prefix = (move,) if move is not None else ()
    limit = FIRST_STAGE_NODES + FALLBACK_NODES if live.route == "continuation" else FIRST_STAGE_NODES
    outcome = {key: getattr(result, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved")}
    outcome.update(opening=move_to_dict(move) if move is not None else None, search_start_step=len(prefix),
                   path_length=len(prefix) + len(result.moves) if result.solved else 0, total_expanded_nodes=result.expanded_nodes)
    if branch is not None:
        limit = branch.selected_limit or branch.node_limit
        outcome.update(opening_probe_phase=branch.phase, opening_nodes_allocated=branch.node_limit,
                       selected_opening_nodes=branch.selected_limit, total_expanded_nodes=live.first.expanded_nodes + branch.expanded_nodes)
    outcome["node_limit"] = limit
    scratch.write_bytes(SENTINEL)
    _result(result, scratch, output, row["seed"], limit, INITIAL_DEPTH - len(prefix), prefix=prefix)
    if result.solved:
        raw = scratch.read_bytes()
        target = output / "comparison.json"
        for previous in row["methods"].values():
            if previous["solved"] and raw == read_file_reference(target, previous["trace"])[1]:
                outcome["trace"] = previous["trace"]
                break
        else:
            path = output / "traces" / f"seed_{row['seed']:06d}" / f"{method}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            outcome["trace"] = _reference(path, raw, target)
    elif scratch.read_bytes() != SENTINEL:
        raise ValueError("the candidate changed output after an unsuccessful search")
    if live.route != "model_branch" and outcome != row["methods"][outside_model_control]:
        raise ValueError("the candidate changed a result outside the model branch")
    return outcome


def _summary(rows, *, candidate=THREE, second_method=MATCHED):
    methods = {}
    for method in (FROZEN, second_method, candidate):
        won = [row["seed"] for row in rows if row["methods"][method]["solved"]]
        methods[method] = {"solved": len(won), "winning_seeds": won,
                           "total_expanded_nodes": sum(row["methods"][method]["total_expanded_nodes"] for row in rows)}
    pairs = {}
    for trial, control in ((second_method, FROZEN), (candidate, FROZEN), (candidate, second_method)):
        a, b = (methods[method] for method in (trial, control))
        pairs[f"{trial}_vs_{control}"] = {**_paired(set(a["winning_seeds"]), set(b["winning_seeds"])),
            "expanded_nodes_delta": a["total_expanded_nodes"] - b["total_expanded_nodes"],
            "changed_opening_seeds": [row["seed"] for row in rows
                                      if row["methods"][trial]["opening"] != row["methods"][control]["opening"]]}
    return {"methods": methods, "pairs": pairs, "routes": dict(Counter(row["route"] for row in rows)),
            "model_branch_seeds": [row["seed"] for row in rows if row["route"] == "model_branch"]}


def _plan(verification, target, previous_holdout):
    window, fit, routing, count, splits, refs = _inputs(verification, target)
    if previous_holdout is None:
        return window, fit, routing, count, splits, refs, RESERVED, None
    source, earlier, evidence = _archive(previous_holdout, target, summary_key=SUMMARY_KEY)
    proof = json.loads(previous_holdout.read_bytes())
    rows = earlier["cases"]
    unique_traces = {result["trace"]["path"] for row in rows for result in row["methods"].values() if result["solved"]}
    if (earlier["settings"] != SETTINGS or _references(source, earlier["inputs"], target) != refs
            or earlier["deals"] != RESERVED or [row["seed"] for row in rows] != RESERVED
            or earlier["splits"] != splits or earlier["historical_deals_isolated"] != count
            or earlier["summary"] != _summary(rows) or proof["reservation_disjointness_verified"] is not True
            or proof["byte_identical_reproduction"] is not True or proof["byte_identical_files"] != len(unique_traces) + 1
            or proof["winning_traces_exact_replayed"] != len(unique_traces)
            or earlier["terminal_trials_checked"] != 100 or proof["terminal_trials_reproduced"] != 100
            or earlier["candidate_trials_checked"] != 50 or proof["candidate_trials_reproduced"] != 50
            or proof["failed_outputs_preserved"] != earlier["failed_outputs_preserved"]):
        raise ValueError("expected the verified first 50-deal terminal comparison with the same weights and budgets")
    count, splits = _replication_plan(target, refs, splits, count, RESERVED, REPLICATION)
    return window, fit, routing, count, splits, {**refs, "first_holdout": evidence}, REPLICATION, (source, earlier)


def _cap_losses(rows):
    losses = {}
    for row in rows:
        if row["route"] == "model_branch":
            winners = row["model_diagnostics"]["methods"][THREE]["shortlist_winning_indices"]
            lost = sorted(set(winners[str(CAPS[BASELINE])]) - set(winners[str(CAPS[CANDIDATE])]))
            if lost:
                losses[str(row["seed"])] = lost
    return losses


def run(verification, output, *, previous_holdout=None):
    output = output.resolve()
    target = output / "comparison.json"
    window, fit, routing, count, splits, refs, deals, previous = _plan(verification, target, previous_holdout)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in deals:
            try:
                row = _case(seed, window, fit, output, scratch)
                live, captured = _candidate(FreeCellGame(seed=seed), routing[MATCHED])
                row["methods"][THREE] = _outcome(row, live, output, scratch)
                if captured is not None:
                    controls = _diagnose_branch(row, routing, target)
                    row["model_diagnostics"] = {**controls, "methods": {**controls["methods"], THREE: _branch_details(captured, controls)}}
                rows.append(row)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared three configurations on {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    result = {"inputs": refs, "settings": SETTINGS, "deals": deals, "splits": splits, "historical_deals_isolated": count,
              "cases": rows, "summary": _summary(rows), "terminal_trials_checked": 2 * len(rows), "candidate_trials_checked": len(rows),
              "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}
    if previous is not None:
        joined = previous[1]["cases"] + rows
        result.update(pooled_deals=[row["seed"] for row in joined], pooled_summary=_summary(joined),
                      lost_shortlist_coordinates_at_1050=_cap_losses(joined))
    return result


def _check_trial(row):
    diagnostics = row["model_diagnostics"]
    promotions = _check_promotion(row)
    trial = diagnostics["methods"][THREE]
    outcome = row["methods"][THREE]
    shortlist = diagnostics["shortlist"]
    if trial["first_attempts"] != diagnostics["methods"][MATCHED]["first_attempts"]:
        raise ValueError("the three-finalist first probes differ from the two-finalist controls")
    ordered = sorted((entry for entry in trial["first_attempts"] if entry["score"] is not None), key=lambda entry: -entry["score"])
    second = trial["second_attempts"]
    actual = [entry["opening_index"] for entry in second]
    phase = outcome["opening_probe_phase"]
    count = len(actual) if phase == "second_probe_win" else ADVANCE + 1
    if actual != [entry["opening_index"] for entry in ordered[:count]]:
        raise ValueError("candidate promotions differ from the recorded first-score order")
    shared = {entry["opening_index"]: entry for entry in diagnostics["methods"][MATCHED]["second_attempts"]}
    for entry in second:
        earlier = shared.get(entry["opening_index"])
        if earlier is None:
            continue
        if (any(earlier[key] != entry[key] for key in ("pause_source", "expanded_nodes", "reason"))
                or (earlier["score"] is not None and entry["score"] is not None
                    and not isclose(earlier["score"], entry["score"], abs_tol=1e-6))):
            raise ValueError("a shared second-stage probe differs under the frozen score")
    chosen = trial["selected_index"]
    if phase == "continuation":
        pending = [entry for entry in second if entry["score"] is not None]
        best = min(pending, key=lambda entry: (-entry["score"], shortlist.index(entry["opening_index"])))
        spent = FIRST_PROBE_NODES * len(trial["first_attempts"]) + (SECOND_PROBE_NODES - FIRST_PROBE_NODES) * len(second)
        if best["opening_index"] != chosen or outcome["node_limit"] != SECOND_PROBE_NODES + FALLBACK_NODES - spent:
            raise ValueError("candidate selection or final budget differs from its frozen second scores")
    legal = list(map(move_to_dict, FreeCellGame(seed=row["seed"]).generate_legal_moves()))
    if ((chosen is not None and chosen not in shortlist)
            or (None if chosen is None else legal[chosen - 1]) != outcome["opening"]):
        raise ValueError("the selected candidate coordinate disagrees with its reported move")
    fixed = trial["fixed_cap_searches"]
    if set(fixed) != set(map(str, CAPS.values())) or set(fixed) != set(trial["shortlist_winning_indices"]):
        raise ValueError("a nominal comparison cap is missing")
    for cap, results in fixed.items():
        winners = [index for index in shortlist if results[str(index)]["solved"]]
        if (set(results) != set(map(str, shortlist)) or winners != trial["shortlist_winning_indices"][cap]
                or any(not 0 <= result["generated_nodes"] < int(cap) for result in results.values())):
            raise ValueError("the fixed-cap search inventory or results differ")
    initial_costs = set()
    for method, branch in diagnostics["methods"].items():
        result = row["methods"][method]
        index, limit = branch["selected_index"], str(result["node_limit"])
        if index is not None and limit in fixed:
            checked = fixed[limit][str(index)]
            if any(result[key] != checked[key] for key in (*SEARCH_COUNT_FIELDS, "reason", "solved", "expanded_nodes")):
                raise ValueError("the chosen queue disagrees with its same-cap search")
        expanded = {entry["opening_index"]: entry["expanded_nodes"] for entry in (*branch["first_attempts"], *branch["second_attempts"])}
        if index is not None:
            expanded[index] = result["expanded_nodes"]
        initial_costs.add(result["total_expanded_nodes"] - sum(expanded.values()))
    if len(initial_costs) != 1:
        raise ValueError("the configurations disagree on shared initial expansion cost")
    return promotions[MATCHED] != actual, sum(map(len, fixed.values()))


def _audit_cohort(comparison, report, reproduction=None, *, candidate=THREE, check_trial=_check_trial, second_method=MATCHED):
    rows = report["cases"]
    methods = (FROZEN, second_method, candidate)
    traces, expanded, wins, routes = {}, Counter(), {method: set() for method in methods}, Counter()
    changed_promotions, fixed_count = [], 0
    for row in rows:
        seed = row["seed"]
        routes[row["route"]] += 1
        if set(row["methods"]) != set(methods):
            raise ValueError("a reserved deal omitted a configuration")
        if row["route"] == "model_branch":
            changed, searches = check_trial(row)
            fixed_count += searches
            if changed:
                changed_promotions.append(seed)
        elif "model_diagnostics" in row or any(result != row["methods"][FROZEN] for result in row["methods"].values()):
            raise ValueError("a configuration changed an outcome outside its model route")
        for method, result in row["methods"].items():
            expanded[method] += result["total_expanded_nodes"]
            if not result["solved"]:
                if "trace" in result or result["path_length"] != 0:
                    raise ValueError("an unsuccessful trial published a winning path")
                continue
            wins[method].add(seed)
            path, payload = read_file_reference(comparison, result["trace"])
            relative = path.resolve().relative_to(comparison.parent.resolve())
            counts = {key: result[key] for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "path_length", "opening")}
            parameters = seed, result["node_limit"], result["search_start_step"], counts
            if relative not in traces:
                if reproduction is not None:
                    copy = reproduction.parent / relative
                    if same_file_path(path, copy) or copy.read_bytes() != payload:
                        raise ValueError("a reproduced victory trace differs")
                _replay_winner(path, *parameters)
                traces[relative] = parameters
            elif traces[relative] != parameters:
                raise ValueError("a shared trace recorded conflicting limits or search counters")
    failures = {method: len(rows) - len(seeds) for method, seeds in wins.items()}
    for method, seeds in wins.items():
        expected = {"solved": len(seeds), "winning_seeds": sorted(seeds), "total_expanded_nodes": expanded[method]}
        if report["summary"]["methods"][method] != expected:
            raise ValueError("an independent win or expansion count disagrees")
    roots = (comparison.parent,) if reproduction is None else (comparison.parent, reproduction.parent)
    if (report["summary"] != _summary(rows, candidate=candidate, second_method=second_method) or report["summary"]["routes"] != dict(routes)
            or report["failed_outputs_preserved"] != failures
            or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != set(traces)
                   for root in roots)):
        raise ValueError("paired summary, protected outputs or trace inventory differs")
    return changed_promotions, fixed_count, len(traces)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical holdout reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["historical_comparison"]["verification"])
    first_holdout = None
    if "first_holdout" in report["inputs"]:
        first_holdout, _ = read_file_reference(comparison, report["inputs"]["first_holdout"]["verification"])
    _, _, _, count, splits, refs, deals, previous = _plan(verification, comparison, first_holdout)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != deals
            or [row["seed"] for row in rows] != deals or count != report["historical_deals_isolated"]
            or splits != report["splits"] or report["terminal_trials_checked"] != 100 or report["candidate_trials_checked"] != 50):
        raise ValueError("the independent holdout evidence or reserved seeds differ")
    changed_promotions, fixed_count, traces = _audit_cohort(comparison, report, reproduction)
    pooled = {}
    if previous is not None:
        source, earlier = previous
        earlier_changes, earlier_fixed, earlier_traces = _audit_cohort(source, earlier)
        previous_proof = json.loads(first_holdout.read_bytes())
        joined = earlier["cases"] + rows
        calculated = _summary(joined)
        for method in METHODS:
            prior, batch = (cohort["summary"]["methods"][method] for cohort in (earlier, report))
            if calculated["methods"][method] != {key: value + batch[key] for key, value in prior.items()}:
                raise ValueError("the independently recounted cohort outcomes do not add up")
        if (report["pooled_deals"] != [row["seed"] for row in joined] or report["pooled_summary"] != calculated
                or report["lost_shortlist_coordinates_at_1050"] != _cap_losses(joined)
                or previous_proof["fixed_cap_searches_reproduced"] != earlier_fixed
                or previous_proof["winning_traces_exact_replayed"] != earlier_traces
                or previous_proof["changed_promotions_vs_pairwise_two"] != earlier_changes):
            raise ValueError("the previous verification or pooled outcomes disagree with their recount")
        pooled = {"pooled_policy_outcomes_recounted": len(joined) * len(METHODS),
                  "pooled_winning_traces_exact_replayed": earlier_traces + traces,
                  "pooled_fixed_cap_searches_recounted": earlier_fixed + fixed_count}
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True, "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "byte_identical_files": 1 + traces, "terminal_trials_reproduced": 100,
            "candidate_trials_reproduced": 50, "fixed_cap_searches_reproduced": fixed_count, "winning_traces_exact_replayed": traces,
            "failed_outputs_preserved": report["failed_outputs_preserved"], "changed_promotions_vs_pairwise_two": changed_promotions, **pooled}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified historical finalist-count comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--previous-holdout", type=Path, help="verified 7451–7500 comparison for the 7501–7550 replication")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir, previous_holdout=args.previous_holdout)
        else:
            if args.previous_holdout is not None:
                raise ValueError("the comparison report already declares its previous holdout")
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, source) for source in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched three-finalist holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
