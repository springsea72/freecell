"""Compare three coordinate choices for the same eight opening classes."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_matched_finalist_readout_successors as recent
from benchmarks import analyze_opening_first_probe_cli_successors as earlier
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_first_probe_readout_cli import METHODS, _references
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import (
    opening_class_ranks, opening_probe_candidates, score_pending_openings, score_pending_openings_with_readout,
)
from opening_probe_search import (
    ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes,
)
from trace_io import move_to_dict


POLICIES = ("current", "frozen_action", "legal_order")
SOURCES = {"opening_scan": (earlier, "terminal_replication", 13),
           "finalist_scan": (recent, "readout_replication", 14)}
SETTINGS = {"representatives": list(POLICIES), "action_rank_includes_heuristic": True, "first_scores": list(METHODS),
            "readout_sha256": MATCHED_OPENING_READOUT_SHA256, "final_score": "frozen", "branch_nodes": FALLBACK_NODES,
            "candidate_limit": OPENING_CANDIDATE_LIMIT, "first_probe_nodes": FIRST_PROBE_NODES,
            "second_probe_nodes": SECOND_PROBE_NODES, "finalists": ADVANCE, "final_cap": earlier.TARGET_NODES,
            "branch_depth": PROBE_DEPTH, "collapse_symmetries": True}


def _inputs(verifications, target):
    cases, contexts, refs = [], [], {}
    for name, (module, link, count) in SOURCES.items():
        verification = verifications[name]
        source, scan, refs[name] = _archive(verification, target, summary_key=recent.SUMMARY_KEY)
        receipt = json.loads(verification.read_bytes())
        terminal, _ = read_file_reference(source, scan["inputs"][link]["verification"])
        archived, routing, _, upstream = module._inputs(terminal, target)
        seeds = [row["seed"] for _, row in archived]
        rows = scan["cases"]
        if (scan["deals"] != seeds or [row["seed"] for row in rows] != seeds or len(seeds) != count
                or scan["source_deals"] != module.SOURCE_DEALS or scan["reserved_validation_deals"] != module.RESERVED
                or scan["settings"] != earlier.SETTINGS or scan["summary"] != earlier._summary(rows)
                or _references(source, scan["inputs"], target) != upstream
                or receipt["selected_terminal_outcomes_checked"] != count * len(METHODS)
                or receipt["fixed_budget_outcomes_reproduced"] != scan["summary"]["legal_coordinates"]
                or receipt["reservation_disjointness_verified"] is not True):
            raise ValueError(f"{name} differs from the verified historical model branches")
        cases.extend((source, row) for row in rows)
        contexts.append(tuple(routing[m] for m in METHODS))
    seeds = [row["seed"] for _, row in cases]
    if (seeds != sorted(set(seeds)) or set(seeds).intersection(recent.RESERVED) or
            [(r.action_checkpoint.resolve(), r.value_checkpoint.resolve(), r.first_probe_readout) for r in contexts[0]] !=
            [(r.action_checkpoint.resolve(), r.value_checkpoint.resolve(), r.first_probe_readout) for r in contexts[1]]):
        raise ValueError("the cohorts overlap a reservation or used different action and probe scores")
    return cases, contexts[0], refs


def _representatives(case, models):
    board = FreeCellGame(seed=case["seed"])
    legal = board.generate_legal_moves()
    children, groups, _, action, _ = opening_class_ranks(board, legal, *models)
    coordinates = [(entry["move"], entry["symmetry_class"]) for entry in case["scan"]["successors"]]
    if coordinates != list(zip(map(move_to_dict, legal), groups, strict=True)):
        raise ValueError("the archive has different legal coordinates or symmetry groups")
    live = opening_probe_candidates(board, *models)
    baseline = case["live_diagnostics"]["shortlist"]
    if len(live) != OPENING_CANDIDATE_LIMIT or [choice.index for choice in live] != baseline:
        raise ValueError("the production shortlist changed")
    classes = [choice.symmetry_class for choice in live]
    if len(set(classes)) != OPENING_CANDIDATE_LIMIT:
        raise ValueError("the shortlist must contain eight distinct classes")
    return children, classes, {"current": baseline, "frozen_action": [action[group][1] for group in classes],
                               "legal_order": [groups.index(group) + 1 for group in classes]}


def _scores(models, context):
    value, _, torch = models
    weight, bias = context.first_probe_readout
    readout = (torch.tensor([weight], dtype=torch.float32, device=value.device),
               torch.tensor([bias], dtype=torch.float32, device=value.device))

    def frozen(_, nodes):
        return score_pending_openings(nodes, value, torch)

    def matched(stage, nodes):
        if stage == FIRST_PROBE_NODES:
            return score_pending_openings_with_readout(nodes, value, torch, readout)
        return frozen(stage, nodes)

    return dict(zip(METHODS, (frozen, matched), strict=True))


def _arm(children, indices, score, scan, *, second_probe_nodes=SECOND_PROBE_NODES, advance=ADVANCE, pause_scorers=None):
    search = search_opening_probes((children[index - 1] for index in indices), score,
                                  second_probe_nodes=second_probe_nodes, advance=advance, pause_scorers=pause_scorers)

    def probes(attempts):
        return [{"opening_index": indices[attempt.position], "score": attempt.value, "pause_source": attempt.source,
                 "expanded_nodes": attempt.result.expanded_nodes, "reason": attempt.result.reason} for attempt in attempts]

    chosen = None if search.chosen is None else indices[search.chosen]
    outcome = None
    if chosen is not None:
        _check_result(search.result, scan["successors"][chosen - 1]["outcome"])
        outcome = _result_fields(search.result)
        del outcome["moves"]
    return {"first_attempts": probes(search.first), "second_attempts": probes(search.second), "selected_index": chosen,
            "phase": search.phase, "selected_limit": search.limit, "allocated_nodes": search.spent,
            "branch_expanded_nodes": search.expanded, "outcome": outcome}


def _summarize(rows, cases):
    policies = {}
    for policy in POLICIES:
        changed, covered = [], []
        methods = {method: {"promoted_covered_seeds": [], "solved_seeds": [], "branch_expanded_nodes": 0,
                            "total_expanded_nodes": 0} for method in METHODS}
        for row, (_, case) in zip(rows, cases, strict=True):
            seed = row["seed"]
            winners = set(case["scan"]["solving_indices"])
            if row["shortlists"][policy] != row["shortlists"][POLICIES[0]]:
                changed.append(seed)
            if winners.intersection(row["shortlists"][policy]):
                covered.append(seed)
            for method, trial in row["arms"][policy].items():
                entry = methods[method]
                if winners.intersection(probe["opening_index"] for probe in trial["second_attempts"]):
                    entry["promoted_covered_seeds"].append(seed)
                if (trial["outcome"] or {}).get("solved"):
                    entry["solved_seeds"].append(seed)
                entry["branch_expanded_nodes"] += trial["branch_expanded_nodes"]
                entry["total_expanded_nodes"] += row["first_stage_expanded_nodes"] + trial["branch_expanded_nodes"]
        policies[policy] = {"changed_shortlist_seeds": changed, "shortlist_covered_seeds": covered, "methods": methods}
    baseline = policies[POLICIES[0]]
    for policy in POLICIES[1:]:
        for method, tally in policies[policy]["methods"].items():
            control = baseline["methods"][method]
            tally["added_wins"] = sorted(set(tally["solved_seeds"]) - set(control["solved_seeds"]))
            tally["lost_wins"] = sorted(set(control["solved_seeds"]) - set(tally["solved_seeds"]))
            tally["expanded_nodes_delta"] = tally["branch_expanded_nodes"] - control["branch_expanded_nodes"]
    return policies


def run(verifications, output):
    cases, contexts, refs = _inputs(verifications, output / "comparison.json")
    models = contexts[0]._opening_models()
    scoring = _scores(models, contexts[1])
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for _, case in cases:
        children, classes, indices = _representatives(case, models)
        arms = {policy: {method: _arm(children, shortlist, score, case["scan"]) for method, score in scoring.items()}
                for policy, shortlist in indices.items()}
        rows.append({"seed": case["seed"], "first_stage_expanded_nodes": case["first_stage_expanded_nodes"],
                     "classes": classes, "shortlists": indices, "arms": arms})
        print(f"compared opening representatives on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "reserved_validation_deals": recent.RESERVED,
            "deals": [row["seed"] for row in rows], "cases": rows, "summary": _summarize(rows, cases)}


def _rank_pending(probes, order):
    pending = [probe for probe in probes if probe["reason"] == "max_nodes_exceeded"]
    if any(probe["score"] is None or not isfinite(probe["score"]) for probe in pending):
        raise ValueError("a paused queue is missing its ranking score")
    return sorted(pending, key=lambda probe: (-probe["score"], order[probe["opening_index"]]))


def _verify_arm(trial, shortlist, fixed, *, continuation_cap=None, second_probe_nodes=SECOND_PROBE_NODES, advance=ADVANCE,
                preferred_opening_index=None, fallback_nodes=FALLBACK_NODES, promoted_opening_indices=None):
    first, second = (trial[key] for key in ("first_attempts", "second_attempts"))
    order = {index: rank for rank, index in enumerate(shortlist)}
    phase = trial["phase"]
    first_win, second_win = (phase == f"{stage}_probe_win" for stage in ("first", "second"))
    if ([probe["opening_index"] for probe in first] != (shortlist[:len(first)] if first_win else shortlist)
            or not first or (first_win and second)):
        raise ValueError("first probes did not follow the fixed class order")
    if not first_win:
        pending = [probe["opening_index"] for probe in _rank_pending(first, order)]
        promoted = pending[:advance] if promoted_opening_indices is None else promoted_opening_indices
        if len(promoted) != min(len(pending), advance) or len(set(promoted)) != len(promoted) or set(promoted) - set(pending):
            raise ValueError("the expected promotions must preserve the number of pending queues")
        if second_win:
            promoted = promoted[:len(second)]
        if [probe["opening_index"] for probe in second] != promoted:
            raise ValueError("the promoted queues do not match the first scores")
    if second_win and not second:
        raise ValueError("a second-stage win requires a promoted queue")
    spent = len(first) * FIRST_PROBE_NODES + len(second) * (second_probe_nodes - FIRST_PROBE_NODES)
    expansions = {}
    for probes, limit, win in ((first, FIRST_PROBE_NODES, first_win), (second, second_probe_nodes, second_win)):
        if [probe["opening_index"] for probe in probes if probe["reason"] == "won"] != (
                [probes[-1]["opening_index"]] if win else []):
            raise ValueError("probe-stage stopping differs from the first solved queue")
        for probe in probes:
            index = probe["opening_index"]
            expanded = probe["expanded_nodes"]
            if (not expansions.get(index, 0) <= expanded <= limit or
                    (probe["reason"] == "max_nodes_exceeded") != (probe["pause_source"] is not None)):
                raise ValueError("probe expansion counts or pause identity are inconsistent")
            expansions[index] = expanded

    if first_win or second_win:
        limit, chosen = (FIRST_PROBE_NODES, first[-1]["opening_index"]) if first_win else (
            second_probe_nodes, second[-1]["opening_index"])
    else:
        finalists = _rank_pending(second, order)
        if finalists:
            ranked_indices = [probe["opening_index"] for probe in finalists]
            chosen = preferred_opening_index if preferred_opening_index in ranked_indices else ranked_indices[0]
            limit = second_probe_nodes + fallback_nodes - spent
            if phase != "continuation" or (continuation_cap is not None and limit != continuation_cap):
                raise ValueError("a continuation did not keep the common budget")
            spent = fallback_nodes
        else:
            limit, chosen = None, None
            if phase != "exhausted":
                raise ValueError("no surviving queue can continue")
    if (trial["selected_index"], trial["selected_limit"], trial["allocated_nodes"]) != (chosen, limit, spent):
        raise ValueError("the final selection or allocation differs from the probe decisions")
    outcome = trial["outcome"]
    if chosen is None:
        if outcome is not None:
            raise ValueError("there is an outcome without a selected queue")
    else:
        if (outcome != {key: value for key, value in fixed.items() if key not in {"trace", "moves"}} or
                not expansions[chosen] <= outcome["expanded_nodes"] <= limit or outcome["generated_nodes"] >= limit):
            raise ValueError("the final search differs from the accepted coordinate outcome")
        expansions[chosen] = outcome["expanded_nodes"]
    if sum(expansions.values()) != trial["branch_expanded_nodes"]:
        raise ValueError("the branch effort differs from the combined queue expansions")


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical representative comparisons")
    report = json.loads(raw)
    verifications = {name: read_file_reference(comparison, report["inputs"][name]["verification"])[0] for name in SOURCES}
    cases, contexts, refs = _inputs(verifications, comparison)
    if (report["settings"] != SETTINGS or report["inputs"] != refs or report["reserved_validation_deals"] != recent.RESERVED
            or report["deals"] != [case["seed"] for _, case in cases]):
        raise ValueError("settings, seeds or evidence differ from the accepted comparisons")
    models = contexts[0]._opening_models()
    paths, phases = set(), Counter()
    for row, (source, case) in zip(report["cases"], cases, strict=True):
        _, classes, indices = _representatives(case, models)
        if ((row["seed"], row["first_stage_expanded_nodes"], row["classes"], row["shortlists"]) !=
                (case["seed"], case["first_stage_expanded_nodes"], classes, indices) or row["arms"].keys() != indices.keys()):
            raise ValueError("a comparison changed the class order or the archived first stage")
        for policy, methods in row["arms"].items():
            if methods.keys() != set(METHODS):
                raise ValueError("each representative rule needs both first scores")
            for method, trial in methods.items():
                chosen = trial["selected_index"]
                fixed = None if chosen is None else case["scan"]["successors"][chosen - 1]["outcome"]
                _verify_arm(trial, indices[policy], fixed, continuation_cap=earlier.TARGET_NODES)
                phases[trial["phase"]] += 1
                if policy == POLICIES[0]:
                    archive = case["live_diagnostics"]["methods"][method]
                    if ({key: trial[key] for key in archive} != archive or trial["branch_expanded_nodes"] !=
                            case["methods"][method]["branch_expanded_nodes"]):
                        raise ValueError("the current representative failed to reproduce its terminal baseline")
                if (trial["outcome"] or {}).get("solved"):
                    branch = case["scan"]["successors"][trial["selected_index"] - 1]
                    outcome = branch["outcome"]
                    trace, payload = read_file_reference(source, outcome["trace"])
                    if trace.resolve() not in paths:
                        if json.loads(payload)["moves"] != [branch["move"], *outcome["moves"]]:
                            raise ValueError("the referenced winning moves differ from the archived coordinate")
                        _replay_winner(trace, row["seed"], earlier.TARGET_NODES, 1,
                                       {**outcome, "opening": branch["move"], "path_length": len(outcome["moves"]) + 1})
                        paths.add(trace.resolve())
    if _summarize(report["cases"], cases) != report["summary"]:
        raise ValueError("the verified arms do not yield the reported comparison")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "case_count": len(cases), "setting_arms_checked": phases.total(), "phase_counts": dict(phases),
            "terminal_baselines_checked": len(cases) * len(METHODS), "winning_paths_exact_replayed": len(paths)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, nargs=2, metavar=("OPENING_SCAN", "FINALIST_SCAN"))
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(dict(zip(SOURCES, args.verification, strict=True)), args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening class representative comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
