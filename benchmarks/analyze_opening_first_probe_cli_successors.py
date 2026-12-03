"""Search every legal opening of the verified 7351–7450 model branches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.analyze_model_branch_successors import _cause
from benchmarks.analyze_selected_opening_continuation_failures import _coverage
from benchmarks.build_opening_pause_budget_labels import TARGET_NODES
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_first_probe_readout_cli import (
    DEALS, FROZEN, MATCHED, METHODS, REPLICATION_DEALS, SETTINGS as SOURCE_SETTINGS, _diagnose_branch,
)
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.search_all_initial_fallbacks import _measure_successors
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_first_probe_cli_replication import _check_promotion, _tally
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing, load_opening_first_probe_readout
from game_model import FreeCellGame, symmetric_state_key
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import ADVANCE, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, solve
from trace_io import move_to_dict


RESERVED = list(range(7451, 7501))
SOURCE_DEALS = DEALS + REPLICATION_DEALS
STAGES = ("solved", "no_win_at_cap", "outside_shortlist", "not_promoted", "not_selected")
SETTINGS = {"nodes_per_successor": TARGET_NODES, "successor_depth": PROBE_DEPTH, "collapse_symmetries": True,
            "search_priority": DEFAULT_SEARCH_PRIORITY, "search_every_legal_coordinate": True,
            "candidate_limit": OPENING_CANDIDATE_LIMIT, "finalists": ADVANCE, "source_route": "model_branch"}


def _inputs(verification, target):
    summary_key = "summary_independently_recounted"
    recent, latest, recent_ref = _archive(verification, target, summary_key=summary_key)
    earlier, first, earlier_ref = _linked_archive(recent, latest["inputs"]["previous_terminal_holdout"], target,
                                                  summary_key=summary_key)
    proof = json.loads(verification.read_bytes())
    _, payload = read_file_reference(target, earlier_ref["verification"])
    oldest = json.loads(payload)
    if (latest["pooled_deals"] != list(range(7201, 7451)) or first["pooled_deals"] != list(range(7201, 7401))
            or proof["pooled_policy_outcomes_recounted"] != 500 or oldest["pooled_policy_outcomes_recounted"] != 400
            or latest["earlier_summary"] != first["pooled_summary"] or proof["promotions"].keys() != {
                str(row["seed"]) for row in latest["cases"] if row["route"] == "model_branch"}):
        raise ValueError("the 200- and 250-deal terminal comparisons do not link")
    for source, report, deals, receipt in ((earlier, first, DEALS, oldest), (recent, latest, REPLICATION_DEALS, proof)):
        if (report["settings"] != SOURCE_SETTINGS or report["deals"] != deals
                or [row["seed"] for row in report["cases"]] != deals
                or report["summary"] != _tally([(source, row) for row in report["cases"]])
                or any(receipt[key] is not True for key in ("byte_identical_reproduction", "partition_seed_disjointness_verified",
                                                           "pooled_summary_independently_recounted"))
                or receipt["terminal_trials_reproduced"] != 2 * len(deals)):
            raise ValueError("expected two verified terminal cohorts with the same readout and budgets")

    def linked_input(*keys):
        refs = []
        for source, report in ((earlier, first), (recent, latest)):
            ref = report["inputs"]
            for key in keys:
                ref = ref[key]
            refs.append(read_file_reference(source, ref))
        (previous, previous_raw), (path, raw) = refs
        if previous.resolve() != path.resolve() or previous_raw != raw:
            raise ValueError(f"the cohorts used different evidence for {keys[-1]}")
        return path, raw

    manifest, raw = linked_input("frozen_manifest")
    _check_model_splits(manifest, raw, set(SOURCE_DEALS) | set(RESERVED))
    excluded = set().union(*(set(seeds) for key, seeds in latest["splits"].items() if key != "validation_deals"))
    if excluded.intersection(SOURCE_DEALS + RESERVED) or set(RESERVED).intersection(latest["pooled_deals"]):
        raise ValueError("the historical or reserved deals overlap fitted or reviewed seeds")
    window, window_raw = linked_input("window")
    fit, fit_raw = linked_input("fit_74", "verification")
    readout, readout_raw = linked_input("readout_74")
    selected = [(source, row) for source, report in ((earlier, first), (recent, latest)) for row in report["cases"]
                if row["route"] == "model_branch"]
    if len(selected) != 13 or any([row["seed"] for _, row in selected if row["methods"][method]["solved"]] != [7401]
                                  for method in METHODS):
        raise ValueError("expected 13 model branches, with 7401 as the shared win")
    for _, row in selected:
        for method in METHODS:
            outcome = row["methods"][method]
            if (outcome["node_limit"], outcome["selected_opening_nodes"], outcome["opening_nodes_allocated"],
                    outcome["opening_probe_phase"], outcome["search_start_step"]) != (
                        TARGET_NODES, TARGET_NODES, FALLBACK_NODES, "continuation", 1):
                raise ValueError("a source method did not use the live 1,080-node budget")
    base = load_fusion_routing(window)
    routing = {FROZEN: base, MATCHED: load_opening_first_probe_readout(base, fit)}
    return selected, routing, proof["promotions"], {"previous_terminal_holdout": earlier_ref, "terminal_replication": recent_ref,
        "window": _reference(window, window_raw, target), "fit": _reference(fit, fit_raw, target),
        "readout": _reference(readout, readout_raw, target), "frozen_manifest": _reference(manifest, raw, target)}


def _branch_expansions(trial, final_expanded):
    queue_expanded = {probe["opening_index"]: probe["expanded_nodes"] for probe in trial["first_attempts"]}
    queue_expanded.update((probe["opening_index"], probe["expanded_nodes"]) for probe in trial["second_attempts"])
    queue_expanded[trial["selected_index"]] = final_expanded
    return sum(queue_expanded.values())


def _diagnostics(scan, indices, promoted, selected):
    shortlist = [scan["successors"][index - 1] for index in indices]
    coverage = _coverage(scan, shortlist, promoted, selected, indices[0])
    cause = "solved" if coverage["selected_coordinate_wins"] else _cause(scan, coverage)
    if cause not in STAGES:
        raise ValueError("the fixed budget did not classify the selected opening")
    return {"selected_index": selected, "promoted_indices": promoted, "coverage": coverage, "first_missed_stage": cause}


def _measure(source, row, routing, archived_promotions, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    live = _diagnose_branch(row, routing, source)
    promotions = _check_promotion({**row, "model_diagnostics": live})
    if "model_diagnostics" in row and (live != row["model_diagnostics"] or promotions != archived_promotions[str(seed)]):
        raise ValueError("the live diagnostics differ from the archived terminal probes")
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    scan = _measure_successors(seed, board, board.generate_legal_moves(), output, budget=TARGET_NODES)
    methods = {}
    for method in METHODS:
        trial = live["methods"][method]
        selected = trial["selected_index"]
        branch = scan["successors"][selected - 1]
        expected = row["methods"][method]
        total = _branch_expansions(trial, branch["outcome"]["expanded_nodes"])
        _check_cli_outcome(source, output, expected, branch, first.expanded_nodes, total_expanded=total)
        methods[method] = {**_diagnostics(scan, live["shortlist"], promotions[method], selected),
                           "branch_expanded_nodes": total, "total_expanded_nodes": first.expanded_nodes + total}
    return {"seed": seed, "first_stage_expanded_nodes": first.expanded_nodes, "scan": scan, "live_diagnostics": live,
            "methods": methods}


def _summary(rows, methods=METHODS, *, stages=STAGES):
    by_method = {}
    for method in methods:
        by_method[method] = {stage: [row["seed"] for row in rows if row["methods"][method]["first_missed_stage"] == stage]
                             for stage in stages}
    return {"model_branches": len(rows), "legal_coordinates": sum(len(row["scan"]["successors"]) for row in rows),
            "winning_coordinates": sum(len(row["scan"]["solving_indices"]) for row in rows),
            "recoverable_seeds": [row["seed"] for row in rows if row["scan"]["solving_indices"]],
            "winning_symmetry_classes": sum(row["scan"]["solving_symmetry_classes"] for row in rows),
            "mixed_symmetry_seeds": [row["seed"] for row in rows if row["scan"]["mixed_symmetry_classes"]],
            "first_missed_stage": by_method}


def run(verification, output):
    target = output / "successors.json"
    cases, routing, archived_promotions, refs = _inputs(verification, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, case in cases:
        try:
            rows.append(_measure(source, case, routing, archived_promotions, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        print(f"searched every legal opening on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": SOURCE_DEALS, "reserved_validation_deals": RESERVED,
            "deals": [row["seed"] for row in rows], "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical successor reports")
    report = json.loads(raw)
    terminal, _ = read_file_reference(comparison, report["inputs"]["terminal_replication"]["verification"])
    archived, _, _, refs = _inputs(terminal, comparison)
    if (report["inputs"] != refs or report["source_deals"] != SOURCE_DEALS or report["reserved_validation_deals"] != RESERVED
            or report["settings"] != SETTINGS or report["deals"] != [row["seed"] for _, row in archived]):
        raise ValueError("the scan report uses different evidence, settings, or deal lists")
    return _verify_cases(comparison, reproduction, target, raw, report, archived)


def _verify_scan(comparison, reproduction, seed, scan, traces):
    board = FreeCellGame(seed=seed)
    classes, outcomes, winners = {}, defaultdict(set), []
    for index, (move, entry) in enumerate(zip(board.generate_legal_moves(), scan["successors"], strict=True), 1):
        child = board.clone()
        if not child.apply_move(move):
            raise ValueError("could not reproduce a legal opening")
        classification = classes.setdefault(symmetric_state_key(child.state_key()), len(classes) + 1)
        if (index, move_to_dict(move), classification) != (entry["index"], entry["move"], entry["symmetry_class"]):
            raise ValueError("the scan did not keep the original coordinate and symmetry identity")
        outcome = entry["outcome"]
        if not 0 <= outcome["generated_nodes"] < TARGET_NODES:
            raise ValueError("a coordinate exceeded its fixed successor budget")
        outcomes[classification].add(outcome["solved"])
        if not outcome["solved"]:
            if outcome["moves"] or "trace" in outcome:
                raise ValueError("a losing coordinate contains a winning path")
            continue
        winners.append(index)
        trace, payload = read_file_reference(comparison, outcome["trace"])
        relative = trace.resolve().relative_to(comparison.parent.resolve())
        copy = reproduction.parent / relative
        if (relative in traces or same_file_path(trace, copy) or copy.read_bytes() != payload
                or json.loads(payload)["moves"] != [entry["move"], *outcome["moves"]]):
            raise ValueError("a winning coordinate has different or shared reproduction bytes")
        _replay_winner(trace, seed, TARGET_NODES, 1,
                       {**outcome, "opening": entry["move"], "path_length": len(outcome["moves"]) + 1})
        traces.add(relative)
    mixed = [key for key, flags in outcomes.items() if len(flags) > 1]
    winning_classes = sum(True in flags for flags in outcomes.values())
    if (scan["solving_indices"], scan["symmetry_classes"], scan["solving_symmetry_classes"], scan["mixed_symmetry_classes"]) != (
            winners, len(classes), winning_classes, mixed):
        raise ValueError("the scan's winning labels differ from the regenerated legal coordinates")
    return winners, winning_classes, mixed


def _verify_cases(comparison, reproduction, target, raw, report, archived):
    measured = {"model_branches": len(archived), "legal_coordinates": 0, "winning_coordinates": 0,
                "recoverable_seeds": [], "winning_symmetry_classes": 0, "mixed_symmetry_seeds": [],
                "first_missed_stage": {method: {stage: [] for stage in STAGES} for method in METHODS}}
    traces = set()
    for (source, case), row in zip(archived, report["cases"], strict=True):
        seed = case["seed"]
        if row["seed"] != seed:
            raise ValueError("the archived and scanned model branch order differs")
        scan = row["scan"]
        winners, winning_classes, mixed = _verify_scan(comparison, reproduction, seed, scan, traces)
        measured["legal_coordinates"] += len(scan["successors"])
        measured["winning_coordinates"] += len(winners)
        measured["winning_symmetry_classes"] += winning_classes
        if winners:
            measured["recoverable_seeds"].append(seed)
        if mixed:
            measured["mixed_symmetry_seeds"].append(seed)
        live = row["live_diagnostics"]
        if "model_diagnostics" in case and live != case["model_diagnostics"]:
            raise ValueError("the scan changed archived production diagnostics")
        promotions = _check_promotion({**case, "model_diagnostics": live})
        shortlist = [scan["successors"][index - 1] for index in live["shortlist"]]
        winner_set = set(winners)
        for method in METHODS:
            trial = row["methods"][method]
            chosen = live["methods"][method]["selected_index"]
            covered = (bool(winners), bool(winner_set.intersection(live["shortlist"])),
                       bool(winner_set.intersection(promotions[method])), chosen in winner_set)
            cause = next((stage for stage, passed in zip(STAGES[1:], covered, strict=True) if not passed), "solved")
            coverage = _coverage(scan, shortlist, promotions[method], chosen, live["shortlist"][0])
            selected = scan["successors"][chosen - 1]
            cost = _branch_expansions(live["methods"][method], selected["outcome"]["expanded_nodes"])
            if ((trial["first_missed_stage"], trial["selected_index"], trial["promoted_indices"], trial["coverage"])
                    != (cause, chosen, promotions[method], coverage)
                    or trial["branch_expanded_nodes"] != cost or trial["total_expanded_nodes"] != cost + row["first_stage_expanded_nodes"]):
                raise ValueError("the diagnosis assigned the wrong stage, opening or expansion count")
            _check_cli_outcome(source, comparison.parent, case["methods"][method], selected,
                               row["first_stage_expanded_nodes"], total_expanded=trial["branch_expanded_nodes"])
            measured["first_missed_stage"][method][cause].append(seed)
    if measured != report["summary"] or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                            for root in (comparison.parent, reproduction.parent)):
        raise ValueError("independent coverage recount or trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "byte_identical_files": 1 + len(traces), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "fixed_budget_outcomes_reproduced": measured["legal_coordinates"],
            "winning_traces_exact_replayed": len(traces), "selected_terminal_outcomes_checked": len(archived) * len(METHODS),
            "first_missed_stage": measured["first_missed_stage"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 7401–7450 terminal replication")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "successors.json"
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
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening readout successor scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
