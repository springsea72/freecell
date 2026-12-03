"""Compare three routed allocations of 5,000 nodes on the observed 8101–8200 deals."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_four_finalist_tie_successors as source_scan
from benchmarks.compare_fusion_two_stage_cli_holdout import SEARCH_COUNT_FIELDS, TOTAL_NODES, _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_holdout import _capture_candidate, _probes
from benchmarks.compare_opening_class_representatives import _verify_arm
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, SECOND_PROBE_NODES, search_opening_probes
from solver import FoundationStats, solve
from trace_io import move_to_dict


CONTROL = "first_3750"
SPLITS = {CONTROL: FIRST_STAGE_NODES, "first_3500": 3500, "first_3250": 3250}
DEALS, RESERVED = source_scan.SOURCE_DEALS, source_scan.RESERVED
SETTINGS = {"total_nodes": TOTAL_NODES, "first_stage_nodes": SPLITS, "tail_expansions": FUSION_TAIL_EXPANSIONS,
            "opening_scoring": FROZEN, "candidate_limit": OPENING_CANDIDATE_LIMIT, "advance": ADVANCE,
            "probe_nodes": [FIRST_PROBE_NODES, SECOND_PROBE_NODES], "retry_options": []}


def _inputs(verification, target):
    _, routing, _, _, refs = source_scan._inputs(verification, target)
    archives = (refs["holdout_inputs"]["first_tie_holdout"], refs["holdout"])
    rows = []
    for archive in archives:
        path, raw = read_file_reference(target, archive["report"])
        rows.extend((path, row) for row in json.loads(raw)["cases"])
    if [row["seed"] for _, row in rows] != DEALS:
        raise ValueError("expected the two observed cohorts in seed order")
    return routing, rows, refs


def _first_stage(first, peak, first_peak):
    return {"first_stage_reason": first.reason, "peak_foundation_cards": str(peak), "first_peak_expansion": str(first_peak)}


def _outcome(result, limit, expanded, opening):
    return {**{field: getattr(result, field) for field in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "solved", "reason")},
            "opening": None if opening is None else move_to_dict(opening), "node_limit": limit,
            "search_start_step": int(opening is not None), "total_expanded_nodes": expanded,
            "path_length": len(result.moves) + int(opening is not None) if result.solved else 0}


def _trial(board, routing, first_nodes, *, should_continue=None, run_probes=search_opening_probes, get_choices=None):
    fallback = TOTAL_NODES - first_nodes
    probes = partial(run_probes, fallback_nodes=fallback)
    live, captured = _capture_candidate(board, routing, probes, first_stage_nodes=first_nodes, fallback_nodes=fallback,
                                        should_continue=should_continue, get_choices=get_choices)
    trial = {"route": live.route, "first_stage_expanded_nodes": live.first.expanded_nodes,
             "first_stage": _first_stage(live.first, live.peak_foundation_cards, live.first_peak_expansion)}
    if captured is None:
        limit = first_nodes if live.route == "first_stage" else TOTAL_NODES
        trial["outcome"] = _outcome(live.result, limit, live.result.expanded_nodes, None)
        return trial, live.result, None
    branch = live.opening_branch
    trial["probes"] = _describe_probes(*captured)
    trial["outcome"] = _opening_outcome(branch, live.first.expanded_nodes)
    return trial, live.result, live.opening_move


def _describe_probes(choices, search):
    shortlist = [choice.index for choice in choices]
    if len(shortlist) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(shortlist):
        raise ValueError("expected eight distinct opening classes")
    return {"shortlist": shortlist, "first_attempts": _probes(choices, search.first), "second_attempts": _probes(choices, search.second),
            "selected_index": None if search.chosen is None else shortlist[search.chosen]}


def _opening_outcome(branch, preceding_expanded):
    return {**_outcome(branch.result, branch.selected_limit or branch.node_limit,
                       preceding_expanded + branch.expanded_nodes, branch.opening_move),
            "opening_probe_phase": branch.phase, "opening_nodes_allocated": branch.node_limit,
            "selected_opening_nodes": branch.selected_limit}


def _check_terminal_control(archived, trial):
    expected = archived["methods"][FROZEN]
    if (trial["route"] != archived["route"] or trial["first_stage"] != archived["first_stage"]
            or trial["outcome"] != {key: value for key, value in expected.items() if key != "trace"}):
        raise ValueError("the split control differs from the verified terminal CLI")


def _check_control(archived, trial):
    _check_terminal_control(archived, trial)
    if trial["route"] == "model_branch":
        details = archived["model_diagnostics"]
        if (trial["probes"] != {"shortlist": details["shortlist"], **details["methods"][FROZEN]}
                or trial["first_stage_expanded_nodes"] != details["first_stage_expanded_nodes"]):
            raise ValueError("the split control changed the archived probes or first-stage cost")


def _path_moves(result, opening):
    return list(map(move_to_dict, result.moves if opening is None else [opening, *result.moves]))


def _record_path(output, seed, method, trial, result, opening, paths):
    moves = _path_moves(result, opening)
    for previous, reference in paths:
        if moves == previous:
            trial["winning_path"] = reference
            return
    path = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
    prefix = () if opening is None else (opening,)
    exact = _result(result, path, output, seed, trial["outcome"]["node_limit"], INITIAL_DEPTH - len(prefix), prefix=prefix)
    trial["winning_path"] = exact["trace"]
    paths.append((moves, exact["trace"]))


def _case(source, archived, routing, output):
    seed = archived["seed"]
    target = output / "comparison.json"
    paths, trials = [], {}
    baseline = archived["methods"][FROZEN]
    if baseline["solved"]:
        path, payload = read_file_reference(source, baseline["trace"])
        paths.append((json.loads(payload)["moves"], _reference(path, payload, target)))
    board = FreeCellGame(seed=seed)
    for method, first_nodes in SPLITS.items():
        trial, result, opening = _trial(board, routing, first_nodes)
        if method == CONTROL:
            _check_control(archived, trial)
        if result.solved:
            _record_path(output, seed, method, trial, result, opening, paths)
        if method == CONTROL and result.solved and trial["winning_path"] != paths[0][1]:
            raise ValueError("the split control changed the archived winning path")
        trials[method] = trial
    return {"seed": seed, "methods": trials}


def _summary(rows, *, splits=SPLITS, control=CONTROL):
    methods, wins, pairs = {}, {}, {}
    for method in splits:
        trials = [row["methods"][method] for row in rows]
        wins[method] = {row["seed"] for row, trial in zip(rows, trials, strict=True) if trial["outcome"]["solved"]}
        methods[method] = {"winning_seeds": sorted(wins[method]), "routes": dict(Counter(trial["route"] for trial in trials)),
                           "total_expanded_nodes": sum(trial["outcome"]["total_expanded_nodes"] for trial in trials),
                           "selected_opening_limits": dict(Counter(str(trial["outcome"]["selected_opening_nodes"]) for trial in trials
                                                                  if trial["route"] == "model_branch"))}
        if method == control:
            continue
        migrations = {}
        for row, trial in zip(rows, trials, strict=True):
            previous, route = row["methods"][control]["route"], trial["route"]
            if previous != route:
                migrations.setdefault(f"{previous}_to_{route}", []).append(row["seed"])
        pairs[method] = {**_paired(wins[method], wins[control]), "route_migrations": migrations,
                         "expanded_nodes_delta": methods[method]["total_expanded_nodes"] - methods[control]["total_expanded_nodes"]}
    return {"methods": methods, "pairs_vs_control": pairs}


def run(verification, output):
    output = output.resolve()
    routing, inputs, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, archived in inputs:
        try:
            rows.append(_case(source, archived, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {archived['seed']}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(inputs)} observed deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows)}


def _audit_trial(board, trial, routing, first_nodes, *, should_continue=None, run_probes=search_opening_probes, advance=ADVANCE,
                 promoted_opening_indices=None, preferred_opening_index=None, second_probe_nodes=SECOND_PROBE_NODES, get_choices=None):
    stats = FoundationStats()
    first = solve(board, first_nodes, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    stage = _first_stage(first, stats.peak_cards, stats.first_peak_expansion)
    if trial["first_stage"] != stage or trial["first_stage_expanded_nodes"] != first.expanded_nodes:
        raise ValueError("independent first-stage search changed the progress record")
    decision = should_continue or partial(tail_peak_improved, tail_expansions=FUSION_TAIL_EXPANSIONS)
    if first.reason != "max_nodes_exceeded":
        route, limit, terminal = "first_stage", first_nodes, first
    elif decision(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes):
        route, limit = "continuation", TOTAL_NODES
        terminal = solve(board, limit, INITIAL_DEPTH, collapse_symmetries=True)
    else:
        route = "model_branch"
    if trial["route"] != route or trial["outcome"]["total_expanded_nodes"] > TOTAL_NODES:
        raise ValueError("the route or global expansion budget is inconsistent")
    if route != "model_branch":
        if "probes" in trial or trial["outcome"] != _outcome(terminal, limit, terminal.expanded_nodes, None):
            raise ValueError("the root search outcome does not match the independent search")
        return terminal, None

    reprobed, terminal, opening = _trial(board, routing, first_nodes, should_continue=should_continue,
                                         run_probes=run_probes, get_choices=get_choices)
    if {key: value for key, value in trial.items() if key != "winning_path"} != reprobed:
        raise ValueError("the live shortlist, probes or selected outcome did not reproduce")
    _audit_opening_branch(board, trial, terminal, opening, first.expanded_nodes, TOTAL_NODES - first_nodes, advance=advance,
                          promoted_opening_indices=promoted_opening_indices, preferred_opening_index=preferred_opening_index,
                          second_probe_nodes=second_probe_nodes)
    return terminal, opening


def _audit_opening_branch(board, trial, terminal, opening, preceding_expanded, fallback, *, advance=ADVANCE,
                          promoted_opening_indices=None, preferred_opening_index=None, second_probe_nodes=SECOND_PROBE_NODES):
    probes, outcome = trial["probes"], trial["outcome"]
    chosen, limit = probes["selected_index"], outcome["selected_opening_nodes"]
    fixed, selected = None, None
    if chosen is not None:
        legal = board.generate_legal_moves()
        child = board.clone()
        if opening != legal[chosen - 1] or not child.apply_move(opening) or not 0 < limit <= fallback:
            raise ValueError("the emitted opening or remaining budget is invalid")
        fixed = _result_fields(solve(child, limit, INITIAL_DEPTH - 1, collapse_symmetries=True))
        if _result_fields(terminal) != fixed:
            raise ValueError("the resumed opening differs from the independent fixed-limit search")
        selected = {key: value for key, value in fixed.items() if key != "moves"}
    _verify_arm({**probes, "phase": outcome["opening_probe_phase"], "selected_limit": limit, "outcome": selected,
                 "allocated_nodes": outcome["opening_nodes_allocated"],
                 "branch_expanded_nodes": outcome["total_expanded_nodes"] - preceding_expanded},
                probes["shortlist"], fixed, fallback_nodes=fallback, advance=advance,
                promoted_opening_indices=promoted_opening_indices, preferred_opening_index=preferred_opening_index,
                second_probe_nodes=second_probe_nodes)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical independent split comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["holdout"]["verification"])
    routing, inputs, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != _summary(report["cases"])):
        raise ValueError("the verified inputs, budget settings or summary changed")
    local_paths, winning_paths = set(), set()
    branches = 0
    for (source, archived), row in zip(inputs, report["cases"], strict=True):
        seed = archived["seed"]
        if row["seed"] != seed or set(row["methods"]) != set(SPLITS):
            raise ValueError("a seed or configuration is missing from the comparison")
        board = FreeCellGame(seed=seed)
        control = row["methods"][CONTROL]
        _check_control(archived, control)
        baseline = archived["methods"][FROZEN]
        baseline_path = (read_file_reference(source, baseline["trace"])[0].resolve() if baseline["solved"] else None)
        for method in SPLITS:
            trial = row["methods"][method]
            terminal, opening = _audit_trial(board, trial, routing, SPLITS[method])
            branches += trial["route"] == "model_branch"
            if not terminal.solved:
                if "winning_path" in trial:
                    raise ValueError("an unsuccessful configuration published a winning path")
                continue
            path, payload = read_file_reference(comparison, trial["winning_path"])
            path = path.resolve()
            if json.loads(payload)["moves"] != _path_moves(terminal, opening) or (method == CONTROL and path != baseline_path):
                raise ValueError("a winning move list differs from the independent search")
            winning_paths.add(path)
            if path == baseline_path:
                continue
            relative = path.relative_to(comparison.parent.resolve())
            if relative not in local_paths:
                copy = reproduction.parent / relative
                if (relative != Path("traces") / f"seed_{seed:06d}" / f"{method}.json"
                        or same_file_path(path, copy) or copy.read_bytes() != payload):
                    raise ValueError("the independently created winning path differs")
                outcome = trial["outcome"]
                _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
                local_paths.add(relative)
        if seed % 20 == 0:
            print(f"independently checked through deal {seed}", file=sys.stderr, flush=True)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != local_paths
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the exact-replay trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "terminal_configurations_reproduced": len(DEALS) * len(SPLITS), "archived_cli_controls_matched": len(DEALS),
            "model_branches_reprobed": branches, "distinct_winning_paths_checked": len(winning_paths),
            "new_winning_traces_exact_replayed": len(local_paths), "byte_identical_files": len(local_paths) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified independent 8101–8200 tie-rule holdout")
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
        print(f"routed budget split comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
