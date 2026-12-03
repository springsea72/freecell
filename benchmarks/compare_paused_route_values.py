"""Compare frozen pending-state and opening values against paired route outcomes."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_paused_queue_home_signal as signal
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_matched_opening_finalist_holdout import _capture_opening_calls
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_builder import state_to_dict
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, TOP_PENDING, pending_head
import opening_fusion
from opening_probe_search import OPENING_CANDIDATE_LIMIT, search_opening_probes
from solver import FoundationStats, solve, solve_with_continuation


ROOT, MODEL = routes.ROUTES
SETTINGS = {**routes.SETTINGS, "selection": "larger_maximum_state_value_with_current_route_on_tie",
            "pending_head_limit": TOP_PENDING, "opening_candidate_limit": OPENING_CANDIDATE_LIMIT,
            "state_value": "frozen", "opening_values": "reuse_legal_successor_scores"}
DEALS, RESERVED = signal.DEALS, signal.RESERVED


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    holdout_proof, _ = read_file_reference(source, report["inputs"]["independent_window_holdout"]["verification"])
    routing, archived, refs = signal._inputs(holdout_proof, source)
    cases = report["cases"]
    if (report["inputs"] != refs or report["settings"] != signal.SETTINGS or report["deals"] != DEALS
            or [row["seed"] for row in cases] != DEALS or report["reserved_validation_deals"] != RESERVED
            or report["summary"] != signal._summaries(cases) or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["first_stages_reproduced"] != len(cases)
            or receipt["pending_snapshots_reproduced"] != sum(row["pending_head"] is not None for row in cases)
            or receipt["new_route_searches_reproduced"] != sum(len(row["measured_routes"]) for row in cases)):
        raise ValueError("expected the verified pending-queue analysis and unused reservation")
    paused, finished = [], []
    for (owner, seed, originals, control, short), row in zip(archived, cases, strict=True):
        if (row["seed"], row["decisions"][signal.CONTROL], row["decisions"][signal.SHORT]) != (seed, control, short):
            raise ValueError("the published routing inputs differ from their actual predecessors")
        if control == "first_stage":
            finished.append({"seed": seed, "outcome": originals[control]["outcome"]})
            continue
        known = {}
        for route, trial in originals.items():
            normalized = dict(trial)
            if "winning_path" in normalized:
                normalized["winning_path"] = _reference(*read_file_reference(owner, normalized["winning_path"]), source)
            if route in row["route_trials"] and normalized != row["route_trials"][route]:
                raise ValueError("a recorded route differs from its independently verified source")
            known[route] = (owner, trial)
        for route in row["measured_routes"]:
            if route != ROOT or route in known:
                raise ValueError("a supplemental route is already covered by the original comparison")
            known[route] = (source, row["route_trials"][route])
        paused.append((seed, control, known))
    return routing, paused, finished, {"queue_signal_review": evidence}


def _opening_values(board, models, *, checking):
    captured = []
    score_successors = opening_fusion.successor_values

    def record(children, value, torch):
        scores = score_successors(children, value, torch)
        captured.append((children, scores))
        return scores

    with patch.object(opening_fusion, "successor_values", new=record):
        candidates = opening_fusion.opening_probe_candidates(board, *models)
    (children, scores), = captured
    if len(candidates) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in candidates}) != len(candidates):
        raise ValueError("expected the actual shortlist of eight distinct opening classes")
    recorded = []
    for choice in candidates:
        child = children[choice.index - 1]
        if child.state_key() != choice.board.state_key():
            raise ValueError("the recorded value did not score the actual shortlisted successor")
        if checking and state_to_dict(child) != opening_fusion.state_dict_from_key(child.state_key()):
            raise ValueError("opening and pending views do not use the same card features")
        recorded.append({"opening_index": choice.index, "score": scores[choice.index - 1]})
    return recorded, len(scores)


def _measure_route(board, route, routing, queue, first, stage, *, checking):
    trial = {"route": route, "first_stage": stage, "first_stage_expanded_nodes": first.expanded_nodes}
    if route == ROOT:
        result = queue.resume(splits.TOTAL_NODES)
        if checking and result != solve(board, splits.TOTAL_NODES, INITIAL_DEPTH, collapse_symmetries=True):
            raise ValueError("the supplemental root continuation differs from a direct search")
        trial["outcome"] = splits._outcome(result, splits.TOTAL_NODES, result.expanded_nodes, None)
        return trial, result, None
    with _capture_opening_calls(search_opening_probes) as (choices, searches):
        branch = routing.search_opening(board)
    (shortlist,), (search,) = choices, searches
    trial["probes"] = splits._describe_probes(shortlist, search)
    trial["outcome"] = splits._opening_outcome(branch, first.expanded_nodes)
    if checking:
        splits._audit_opening_branch(board, trial, branch.result, branch.opening_move, first.expanded_nodes, FALLBACK_NODES)
    return trial, branch.result, branch.opening_move


def _record_new_path(output, reproduction, recorded, seed, route, trial, result, opening):
    if not result.solved:
        return
    if recorded is None:
        splits._record_path(output, seed, route, trial, result, opening, [])
        return
    reference = recorded["routes"][route]["winning_path"]
    path, payload = read_file_reference(output / "comparison.json", reference)
    relative = Path("traces") / f"seed_{seed:06d}" / f"{route}.json"
    copy = reproduction.parent / relative
    if (path.resolve() != (output / relative).resolve() or same_file_path(path, copy) or copy.read_bytes() != payload
            or json.loads(payload)["moves"] != splits._path_moves(result, opening)):
        raise ValueError("a newly measured winning path differs from its independent reproduction")
    outcome = trial["outcome"]
    _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
    trial["winning_path"] = reference


def _case(item, routing, models, output, *, recorded=None, reproduction=None):
    seed, control, known = item
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    checking = recorded is not None
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                          foundation_stats=stats, on_pause=pauses.append,
                                          pause_frontier_limit=None if checking else TOP_PENDING)
    if first.solved or queue is None or len(pauses) != 1 or pauses[0].expanded_nodes != first.expanded_nodes:
        raise ValueError("the archived first stage did not produce the expected reusable pause")
    stage = splits._first_stage(first, stats.peak_cards, stats.first_peak_expansion)
    value, _, torch = models
    pending = opening_fusion.score_pending_openings(pending_head(pauses[0]), value, torch)
    openings, scored = _opening_values(board, models, checking=checking)
    if not pending or len(pending) > TOP_PENDING:
        raise ValueError("invalid number of paused states scored")
    trials, measured = {}, []
    for route in routes.ROUTES:
        if route in known:
            source, original = known[route]
            trial = dict(original)
            if "winning_path" in trial:
                trial["winning_path"] = _reference(*read_file_reference(source, trial["winning_path"]), output / "comparison.json")
        else:
            trial, result, opening = _measure_route(board, route, routing, queue, first, stage, checking=checking)
            _record_new_path(output, reproduction, recorded, seed, route, trial, result, opening)
            measured.append(route)
        if trial["route"] != route or trial["first_stage"] != stage or trial["first_stage_expanded_nodes"] != first.expanded_nodes:
            raise ValueError("a route does not match the shared first-stage pause")
        trials[route] = trial
    if trials[MODEL]["probes"]["shortlist"] != [row["opening_index"] for row in openings] or routes._window_route(trials[control]) != control:
        raise ValueError("the actual shortlist or working window route differs from the observed result")
    pending_max, opening_max = max(pending), max(row["score"] for row in openings)
    gap = opening_max - pending_max
    predicted = MODEL if gap > 0 else ROOT if gap < 0 else control
    return {"seed": seed, "actual_window_route": control, "score_selected_route": predicted,
            "pending_scores": pending, "opening_scores": openings, "legal_openings_scored": scored,
            "pending_max": pending_max, "opening_max": opening_max, "opening_minus_pending": gap,
            "routes": trials, "measured_routes": measured}


def _summary(rows, finished):
    root = {row["seed"] for row in rows if row["routes"][ROOT]["outcome"]["solved"]}
    model = {row["seed"] for row in rows if row["routes"][MODEL]["outcome"]["solved"]}
    by_seed = {row["seed"]: row for row in rows}
    paired = _paired(model, root)
    exclusive = {ROOT: paired["control_only"], MODEL: paired["candidate_only"]}
    gaps = {route: [by_seed[seed]["opening_minus_pending"] for seed in seeds] for route, seeds in exclusive.items()}
    comparisons = [(m, r) for m in gaps[MODEL] for r in gaps[ROOT]]
    concordant = sum(m > r for m, r in comparisons)
    tied = sum(m == r for m, r in comparisons)
    first_wins = {row["seed"] for row in finished if row["outcome"]["solved"]}
    first_nodes = sum(row["outcome"]["total_expanded_nodes"] for row in finished)
    decisions = {}
    for name in ("actual_window_route", "score_selected_route"):
        wins = first_wins | {row["seed"] for row in rows if row["routes"][row[name]]["outcome"]["solved"]}
        decisions[name] = {"winning_seeds": sorted(wins), "total_expanded_nodes": first_nodes + sum(
            row["routes"][row[name]]["outcome"]["total_expanded_nodes"] for row in rows),
            "exclusive_wins_matched": {route: sum(by_seed[seed][name] == route for seed in seeds) for route, seeds in exclusive.items()}}
    baseline, alternative = (decisions[key] for key in ("actual_window_route", "score_selected_route"))
    return {"paused_deals": len(rows), "exclusive_route_wins": exclusive, "both_won": paired["both"],
            "neither_won": sorted(set(by_seed) - root - model), "decisions": decisions,
            "score_vs_window": {**_paired(set(alternative["winning_seeds"]), set(baseline["winning_seeds"])),
                                "expanded_nodes_delta": alternative["total_expanded_nodes"] - baseline["total_expanded_nodes"],
                                "changed_route_seeds": [row["seed"] for row in rows if row["score_selected_route"] != row["actual_window_route"]]},
            "median_gap_by_exclusive_route": {route: median(values) if values else None for route, values in gaps.items()},
            "exclusive_gap_pairs": {"pairs": len(comparisons), "concordant": concordant, "tied": tied,
                                    "auc": (concordant + tied / 2) / len(comparisons) if comparisons else None},
            "valuations": {"pending": sum(len(row["pending_scores"]) for row in rows),
                           "legal_openings": sum(row["legal_openings_scored"] for row in rows),
                           "shortlisted_scores_used": sum(len(row["opening_scores"]) for row in rows)},
            "measured_routes": [{"seed": row["seed"], "routes": row["measured_routes"]} for row in rows if row["measured_routes"]]}


def _summaries(rows, finished):
    return {"pooled": _summary(rows, finished), "cohorts": [{"deals": deals, **_summary(
        [row for row in rows if row["seed"] in deals], [row for row in finished if row["seed"] in deals])} for deals in signal.COHORTS]}


def run(verification, output):
    output = output.resolve()
    routing, paused, finished, refs = _inputs(verification, output / "comparison.json")
    models = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in paused:
        try:
            rows.append(_case(item, routing, models, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {item[0]}: {exc}") from exc
        if len(rows) % 10 == 0 or len(rows) == len(paused):
            print(f"scored {len(rows)}/{len(paused)} paused deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "completed_first_stages": finished, "cases": rows, "summary": _summaries(rows, finished)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical independent state-value comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["queue_signal_review"]["verification"])
    routing, paused, finished, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["completed_first_stages"] != finished):
        raise ValueError("the comparison inputs, settings or reserved deals differ")
    models = routing._opening_models()
    rebuilt, traces = [], set()
    for item, row in zip(paused, report["cases"], strict=True):
        expected = _case(item, routing, models, comparison.parent, recorded=row, reproduction=reproduction)
        if row != expected:
            raise ValueError(f"deal {item[0]}: the full-frontier scoring or outcomes differ")
        rebuilt.append(expected)
        for route in row["measured_routes"]:
            if row["routes"][route]["outcome"]["solved"]:
                traces.add(Path(row["routes"][route]["winning_path"]["path"]))
    summary = _summaries(rebuilt, finished)
    if (report["summary"] != summary or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                           for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independent outcome summary or new trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "paired_pauses_reproduced": len(rebuilt), "valuations_recomputed": summary["pooled"]["valuations"],
            "new_routes_reproduced": sum(len(row["measured_routes"]) for row in rebuilt),
            "new_winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8101–8300 pending-queue review")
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
        print(f"paused route value comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
