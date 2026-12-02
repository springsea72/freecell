"""Cross two first-probe scores with two or three finalists on 24 archived branches."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_opening_first_probe_cli_successors import RESERVED, _inputs as _scan_inputs
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_value_holdout import _probe_without_score, _scorer
from benchmarks.compare_opening_first_probe_readout_cli import _references
from benchmarks.compare_opening_finalist_counts import ADVANCES, BASELINE, CANDIDATE, CAPS, _diagnosis
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_first_probe_cli_replication import COHORTS, METHODS, _tally
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES
from solver import DEFAULT_SEARCH_PRIORITY, FoundationStats, solve
from trace_io import move_to_dict


SUMMARY_KEY = "summary_independently_recounted"
SETTINGS = {"first_scores": list(METHODS), "readout_sha256": MATCHED_OPENING_READOUT_SHA256,
            "final_score": "frozen", "candidate_limit": OPENING_CANDIDATE_LIMIT, "first_probe_nodes": FIRST_PROBE_NODES,
            "second_probe_nodes": SECOND_PROBE_NODES, "finalists": ADVANCES, "final_caps": CAPS,
            "branch_nodes": FALLBACK_NODES, "branch_depth": PROBE_DEPTH, "collapse_symmetries": True,
            "search_priority": DEFAULT_SEARCH_PRIORITY}


def _inputs(verification, target):
    scan_path, scan, scan_ref = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    latest, terminal, latest_ref = _linked_archive(scan_path, scan["inputs"]["terminal_replication"], target, summary_key=SUMMARY_KEY)
    terminal_proof, _ = read_file_reference(target, latest_ref["verification"])
    recent, routing, _, source_refs = _scan_inputs(terminal_proof, target)
    recent_scans = {row["seed"]: row for row in scan["cases"]}
    if (source_refs != _references(scan_path, scan["inputs"], target)
            or list(recent_scans) != scan["deals"] or list(recent_scans) != [row["seed"] for _, row in recent]
            or scan["reserved_validation_deals"] != RESERVED or receipt["reservation_disjointness_verified"] is not True
            or receipt["byte_identical_reproduction"] is not True
            or receipt["fixed_budget_outcomes_reproduced"] != scan["summary"]["legal_coordinates"]
            or receipt["selected_terminal_outcomes_checked"] != len(recent_scans) * len(METHODS)):
        raise ValueError("expected the verified all-coordinate scan of both terminal cohorts")
    prior = {name: _linked_archive(latest, terminal["inputs"][name], target, summary_key=SUMMARY_KEY) for name in COHORTS}
    records = [(source, row) for source, report, _ in (*prior.values(), (latest, terminal, latest_ref)) for row in report["cases"]]
    if ([row["seed"] for _, row in records] != list(range(7201, 7451)) or _tally(records) != terminal["pooled_summary"]
            or set(terminal["pooled_deals"]) & set(RESERVED)):
        raise ValueError("the five accepted cohorts do not reproduce the 250 historical deals")
    branches = [(source, row) for source, row in records if row["route"] == "model_branch"]
    if len(branches) != 24 or [row["seed"] for _, row in branches] != terminal["pooled_summary"]["model_branch_seeds"]:
        raise ValueError("expected all 24 triggered historical deals")
    return branches, recent_scans, routing, {"opening_scan": scan_ref, "terminal_replication": latest_ref,
        **{name: value[2] for name, value in prior.items()}, "readout": source_refs["readout"]}


def _compact_probe(attempt):
    pending = attempt["pending"] or {}
    return {"opening_index": attempt["index"], "score": pending.get("value"), "pause_source": pending.get("source"),
            "expanded_nodes": attempt["probe"]["expanded_nodes"], "reason": attempt["probe"]["reason"]}


def _check_archived_trial(archived, scan, method, trial):
    if scan is None:
        older = archived["trials"][method]
        if any(older[key] != value for key, value in trial.items()):
            raise ValueError("the two-finalist probe differs from the verified earlier comparison")
        return
    live = {key: list(map(_compact_probe, trial[key])) for key in ("first_attempts", "second_attempts")}
    live["selected_index"] = trial["selected_index"]
    if live != scan["live_diagnostics"]["methods"][method]:
        raise ValueError("the two-finalist probe differs from the verified production diagnostics")


def _allocation(trial, nominal_cap):
    if trial["phase"] == "continuation":
        return FALLBACK_NODES, nominal_cap
    if trial["phase"] == "second_probe_win" and trial["solved"]:
        spent = FIRST_PROBE_NODES * len(trial["first_attempts"])
        spent += (SECOND_PROBE_NODES - FIRST_PROBE_NODES) * len(trial["second_attempts"])
        return spent, SECOND_PROBE_NODES
    raise ValueError("an archived branch did not reach its second probes and final search")


def _measure(source, archived, scan, models, heads, output):
    seed = archived["seed"]
    value, scorer, torch = models
    board = FreeCellGame(seed=seed)
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if {"first_stage_reason": first.reason, "peak_foundation_cards": str(stats.peak_cards),
        "first_peak_expansion": str(stats.first_peak_expansion)} != archived["first_stage"]:
        raise ValueError("the first-stage progress differs from the original route")
    choices = _shortlist(board, value, scorer, torch)
    shortlist = [identity for identity, _, _ in choices]
    indices = [identity["index"] for identity in shortlist]
    if len(shortlist) != OPENING_CANDIDATE_LIMIT or (scan is None and shortlist != archived["shortlist"]) or (
            scan is not None and indices != scan["live_diagnostics"]["shortlist"]):
        raise ValueError("the original eight opening candidates changed")
    fixed = {name: {i: solve(child, CAPS[name], PROBE_DEPTH, collapse_symmetries=True)
                    for i, (_, _, child) in zip(indices, choices, strict=True)} for name in ADVANCES}
    winners = {name: [index for index, result in results.items() if result.solved] for name, results in fixed.items()}
    if any(fixed[CANDIDATE][i] != fixed[BASELINE][i] for i in winners[CANDIDATE]):
        raise ValueError("an opening winning at both caps followed a different search")
    if scan is None:
        if winners[BASELINE] != archived["shortlist_winning_indices_at_1080"]:
            raise ValueError("the 1,080-node shortlist labels changed")
    else:
        for index, result in fixed[BASELINE].items():
            outcome = scan["scan"]["successors"][index - 1]["outcome"]
            if _result_fields(result) != {key: item for key, item in outcome.items() if key != "trace"}:
                raise ValueError("the 1,080-node shortlist search differs from the all-coordinate scan")

    arms, first_probes, shared_probes, paths = {}, None, {}, {}
    for method in METHODS:
        arms[method] = {}
        original_first = None
        for name, count in ADVANCES.items():
            trial, result, position = _search_two_stage(choices, value, torch, score_nodes=_scorer(method, value, torch, heads),
                                                       advance=count)
            attempts = trial["first_attempts"]
            identity = list(map(_probe_without_score, attempts))
            if first_probes is None:
                first_probes = identity
            if original_first is None:
                original_first = attempts
            order = sorted(attempts, key=lambda item: -item["pending"]["value"])
            promoted = [item["index"] for item in trial["second_attempts"]]
            spent, limit = _allocation(trial, CAPS[name])
            promotion_count = count if trial["phase"] == "continuation" else len(promoted)
            if (identity != first_probes or attempts != original_first or not 1 <= promotion_count <= count
                    or promoted != [item["index"] for item in order[:promotion_count]]
                    or (trial["total_node_limit"], trial["selected_limit"]) != (spent, limit)
                    or trial["selected_index"] != indices[position]):
                raise ValueError("promotion or the allocated continuation budget changed")
            for probe in trial["second_attempts"]:
                old = shared_probes.setdefault(probe["index"], probe)
                a, b = ((entry["pending"] or {}).get("value") for entry in (old, probe))
                if (_probe_without_score(old) != _probe_without_score(probe)
                        or (a is not None and b is not None and not isclose(a, b, abs_tol=1e-6))):
                    raise ValueError("a shared second-stage queue changed under the frozen score")
            chosen = trial["selected_index"]
            if result != fixed[name][chosen]:
                raise ValueError("selected continuation differs from a fresh search at its actual cap")
            key = limit, chosen
            if key not in paths:
                path = output / "traces" / f"seed_{seed:06d}" / f"move_{chosen:03d}_nodes_{limit}.json"
                paths[key] = _result(result, path, output, seed, limit, PROBE_DEPTH, prefix=(choices[position][1],))
            entry = {"move": choices[position][0]["move"], "outcome": paths[key]}
            if name == BASELINE:
                _check_archived_trial(archived, scan, method, trial)
                _check_cli_outcome(source, output, archived["methods"][method], entry, first.expanded_nodes,
                                   total_expanded=trial["branch_expanded_nodes"])
            advanced_before = [index for index in promoted if index in winners[BASELINE]]
            advanced_now = [index for index in promoted if index in winners[name]]
            arms[method][name] = {**trial, **entry, "promoted_indices": promoted, "advanced_winning_indices_at_1080": advanced_before,
                                  "advanced_winning_indices": advanced_now, "total_expanded_nodes": first.expanded_nodes + trial["branch_expanded_nodes"],
                                  "diagnosis": _diagnosis(result.solved, winners[BASELINE], advanced_before, advanced_now)}
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "shortlist": shortlist,
            "fixed_cap_searches": {name: {str(i): _result_fields(result) for i, result in results.items()}
                                   for name, results in fixed.items()}, "shortlist_winning_indices": winners, "methods": arms}


def _summary(rows):
    methods, paired = {}, {}
    for method in METHODS:
        counts = {}
        for name in ADVANCES:
            outcomes = [(row["seed"], row["methods"][method][name]) for row in rows]
            counts[name] = {"winning_seeds": [seed for seed, trial in outcomes if trial["solved"]],
                            "advanced_covered_seeds": [seed for seed, trial in outcomes if trial["advanced_winning_indices"]],
                            "branch_expanded_nodes": sum(trial["branch_expanded_nodes"] for _, trial in outcomes),
                            "total_expanded_nodes": sum(trial["total_expanded_nodes"] for _, trial in outcomes)}
        methods[method] = counts
        old, new = counts[BASELINE], counts[CANDIDATE]
        old_wins, new_wins = set(old["winning_seeds"]), set(new["winning_seeds"])
        paired[method] = {"added_wins": sorted(new_wins - old_wins), "lost_wins": sorted(old_wins - new_wins),
                          "expanded_nodes_delta": new["branch_expanded_nodes"] - old["branch_expanded_nodes"]}
    return {"model_branches": len(rows), "methods": methods, "three_vs_two": paired}


def run(verification, output):
    cases, scans, routing, refs = _inputs(verification, output / "comparison.json")
    base, matched = (routing[method] for method in METHODS)
    models = base._opening_models()
    value, _, torch = models
    weight, bias = matched.first_probe_readout
    heads = {METHODS[1]: (torch.tensor([weight], dtype=torch.float32, device=value.device),
                          torch.tensor([bias], dtype=torch.float32, device=value.device))}
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in cases:
        try:
            rows.append(_measure(source, row, scans.get(row["seed"]), models, heads, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        if len(rows) % 6 == 0:
            print(f"compared four configurations on {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def _verify_arm(trial, name, ranked, winners, fixed, first_cost):
    spent, limit = _allocation(trial, CAPS[name])
    first, second = trial["first_attempts"], trial["second_attempts"]
    promoted = [entry["index"] for entry in second]
    match trial["phase"]:
        case "continuation":
            final = [entry for entry in second if entry["pending"] is not None]
            chosen = min(final, key=lambda entry: (-entry["pending"]["value"], ranked[entry["index"]]))["index"]
            count = ADVANCES[name]
        case "second_probe_win":
            chosen, count = promoted[-1], len(promoted)
    sorted_first = sorted(first, key=lambda entry: (-entry["pending"]["value"], ranked[entry["index"]]))
    expected = [entry["index"] for entry in sorted_first[:count]]
    expansions = {entry["index"]: entry["probe"]["expanded_nodes"] for entry in (*first, *second)}
    outcome = trial["outcome"]
    expansions[chosen] = outcome["expanded_nodes"]
    branch_cost = sum(expansions.values())
    old_covered = [index for index in promoted if index in winners[BASELINE]]
    covered = [index for index in promoted if index in winners[name]]
    if ([entry["index"] for entry in first] != list(ranked) or promoted != expected or not 1 <= count <= ADVANCES[name]
            or (trial["selected_index"], trial["selected_limit"], trial["total_node_limit"]) != (chosen, limit, spent)
            or (trial["branch_expanded_nodes"], trial["total_expanded_nodes"]) != (branch_cost, first_cost + branch_cost)
            or trial["promoted_indices"] != promoted or trial["advanced_winning_indices_at_1080"] != old_covered
            or trial["advanced_winning_indices"] != covered or trial["solved"] != outcome["solved"]
            or trial["diagnosis"] != _diagnosis(trial["solved"], winners[BASELINE], old_covered, covered)
            or {key: value for key, value in outcome.items() if key != "trace"} != fixed[name][str(chosen)]):
        raise ValueError("recorded promotion, final score, search count, or cap coverage differs")
    return chosen, limit, branch_cost, bool(covered)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical finalist reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["opening_scan"]["verification"])
    archived, scans, _, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["reserved_validation_deals"] != RESERVED
            or report["deals"] != [row["seed"] for _, row in archived]):
        raise ValueError("the compared cohorts, budget assumptions or verified sources differ")
    counts = {method: {name: {"winning_seeds": [], "advanced_covered_seeds": [], "branch_expanded_nodes": 0,
                             "total_expanded_nodes": 0} for name in ADVANCES} for method in METHODS}
    fixed_checks, arm_checks, traces = 0, 0, set()
    for (source, case), row in zip(archived, report["cases"], strict=True):
        seed = case["seed"]
        legal = list(map(move_to_dict, FreeCellGame(seed=seed).generate_legal_moves()))
        indices = [entry["index"] for entry in row["shortlist"]]
        ranked = {index: rank for rank, index in enumerate(indices)}
        fixed = row["fixed_cap_searches"]
        if (seed != row["seed"] or len(ranked) != OPENING_CANDIDATE_LIMIT
                or any(not 1 <= entry["index"] <= len(legal) or legal[entry["index"] - 1] != entry["move"]
                       for entry in row["shortlist"])):
            raise ValueError("the fixed-cap scan changed a deal or legal opening")
        winners = {}
        for name, cap in CAPS.items():
            if set(fixed[name]) != set(map(str, indices)) or any(not 0 <= outcome["generated_nodes"] < cap
                                                               for outcome in fixed[name].values()):
                raise ValueError("a fixed-cap search was omitted or exceeded its budget")
            winners[name] = [index for index in indices if fixed[name][str(index)]["solved"]]
            fixed_checks += len(fixed[name])
        if winners != row["shortlist_winning_indices"] or any(
                fixed[BASELINE][str(i)] != fixed[CANDIDATE][str(i)] for i in winners[CANDIDATE]):
            raise ValueError("the reported shortlist coverages do not match the two caps")
        for method in METHODS:
            for name in ADVANCES:
                trial = row["methods"][method][name]
                first_cost = row["first_stage_expanded_nodes"]
                chosen, limit, branch_cost, covered = _verify_arm(trial, name, ranked, winners, fixed, first_cost)
                if trial["move"] != legal[chosen - 1]:
                    raise ValueError("the selected move does not match its legal coordinate")
                if name == BASELINE:
                    original_trial = {key: trial[key] for key in ("first_attempts", "second_attempts", "phase", "selected_index",
                                                                  "selected_limit", "total_node_limit", "branch_expanded_nodes", "solved")}
                    _check_archived_trial(case, scans.get(seed), method, original_trial)
                    _check_cli_outcome(source, comparison.parent, case["methods"][method], trial, first_cost,
                                       total_expanded=branch_cost)
                tally = counts[method][name]
                tally["branch_expanded_nodes"] += branch_cost
                tally["total_expanded_nodes"] += first_cost + branch_cost
                if covered:
                    tally["advanced_covered_seeds"].append(seed)
                arm_checks += 1
                outcome = trial["outcome"]
                if not trial["solved"]:
                    if "trace" in outcome or outcome["moves"]:
                        raise ValueError("a failed arm recorded a winning trace")
                    continue
                tally["winning_seeds"].append(seed)
                path, payload = read_file_reference(comparison, outcome["trace"])
                relative = path.resolve().relative_to(comparison.parent.resolve())
                copy = reproduction.parent / relative
                if (same_file_path(path, copy) or copy.read_bytes() != payload
                        or json.loads(payload)["moves"] != [trial["move"], *outcome["moves"]]):
                    raise ValueError("a winning trace differs from its reproduction or recorded moves")
                if relative not in traces:
                    _replay_winner(path, seed, limit, 1,
                                   {**outcome, "opening": trial["move"], "path_length": len(outcome["moves"]) + 1})
                    traces.add(relative)
    differences = {}
    for method, configs in counts.items():
        old, new = (configs[key] for key in (BASELINE, CANDIDATE))
        differences[method] = {"added_wins": [seed for seed in new["winning_seeds"] if seed not in old["winning_seeds"]],
                               "lost_wins": [seed for seed in old["winning_seeds"] if seed not in new["winning_seeds"]],
                               "expanded_nodes_delta": new["branch_expanded_nodes"] - old["branch_expanded_nodes"]}
    if ({"model_branches": len(archived), "methods": counts, "three_vs_two": differences} != report["summary"]
            or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independent summary or winning trace inventories differ")
    return {"report": _reference(comparison, raw, target), "reservation_disjointness_verified": True,
            "byte_identical_files": 1 + len(traces), "byte_identical_reproduction": True, SUMMARY_KEY: True,
            "selected_arms_checked": arm_checks, "baseline_terminal_arms_checked": len(archived) * len(METHODS),
            "fixed_cap_searches_reproduced": fixed_checks, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 7351–7450 all-opening scan")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, source) for source in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched opening finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
