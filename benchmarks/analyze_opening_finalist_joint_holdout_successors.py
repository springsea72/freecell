"""Scan every legal opening and the original queue on the independent joint-rank failures."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import analyze_original_leader_holdout_successors as routes
from benchmarks import analyze_paired_promotion_successors as scan
from benchmarks import compare_opening_finalist_joint_holdout as holdout
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_paused_initial_routes import CONTINUE, DECISIONS
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS, load_fusion_routing, load_opening_finalist_60
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES
from solver import solve


METHODS = tuple(holdout.BUDGETS)
CAPS = {holdout.CONTROL: str(holdout.joint.equal.CAP), holdout.CANDIDATE: str(holdout.joint.three.CAP)}
BUDGETS = (CAPS[holdout.CANDIDATE], CAPS[holdout.CONTROL], str(FALLBACK_NODES))
SETTINGS = {**routes.SETTINGS, "methods": list(METHODS), "budgets": list(map(int, BUDGETS)), "actual_finalist_caps": CAPS,
            "minimum_winning_cap": "winning_coordinates_only_with_adjacent_failure_check", "winning_trace_policy": "one_per_cap"}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    rows = report["cases"]
    branches = [row for row in rows if row["methods"][holdout.CONTROL]["route"] == "model_branch"]
    fits = report["splits"]
    if (report["settings"] != holdout.SETTINGS or report["deals"] != holdout.DEALS or [row["seed"] for row in rows] != holdout.DEALS
            or report["reserved_validation_deals"] != holdout.RESERVED or report["summary"] != holdout._summary(rows)
            or receipt["reservation_disjointness_verified"] is not True or receipt["cli_controls_recorded"] != len(rows)
            or receipt["terminal_configurations_reproduced"] != len(rows) * len(METHODS)
            or receipt["model_branches_reprobed"] != len(branches) * len(METHODS)
            or receipt["finalist_pauses_reproduced"] != sum(len(stage) for row in branches for stage in row["observations"].values())):
        raise ValueError("expected the verified first independent joint-rank comparison")
    observed_source, observed, _ = _linked_archive(source, report["inputs"]["observed_joint_comparison"], target,
                                                  summary_key="summary_independently_recounted")
    released_source, released_report, _ = _linked_archive(source, report["inputs"]["released_baseline_holdout"], target,
                                                         summary_key="pooled_summary_independently_recounted")
    cli_proof, cli_raw = read_file_reference(released_source, released_report["inputs"]["terminal_verification"])
    cli_data = json.loads(cli_raw)
    window, _ = read_file_reference(cli_proof, cli_data["inputs"]["window"])
    accepted, _ = read_file_reference(cli_proof, cli_data["inputs"]["independent_comparisons"]["verification"])
    release, _ = read_file_reference(source, report["inputs"]["baseline_cli_verification"])
    promotion, promotion_raw = read_file_reference(source, report["inputs"]["promotion_readout"])
    terminal, terminal_raw = read_file_reference(source, report["inputs"]["terminal_readout"])
    observed_weights, _ = read_file_reference(observed_source, observed["inputs"]["weights"])
    routing = load_fusion_routing(window)
    installed = load_opening_finalist_60(routing, release)
    trained, promoted = json.loads(terminal_raw), json.loads(promotion_raw)
    if (not same_file_path(accepted, release) or not same_file_path(installed.input_paths[-1], promotion)
            or not same_file_path(terminal, observed_weights)
            or trained["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"] or trained["version"] != 1
            or trained["method"] != "within_deal_pairwise" or set(trained["stages"]) != {str(holdout.joint.EARLIER)}
            or promoted["training_seeds"] != fits["updated_readout_training_deals"]
            or trained["training_seeds"] != fits["terminal_readout_training_deals"]
            or receipt["promotion_readout_fit_isolated"] != len(fits["updated_readout_training_deals"])
            or receipt["terminal_readout_fit_isolated"] != len(fits["terminal_readout_training_deals"])
            or set(trained["training_seeds"] + fits["updated_readout_training_deals"]).intersection(holdout.DEALS + holdout.RESERVED)):
        raise ValueError("the promotion or terminal readout no longer matches the verified holdout")
    value, _, torch = routing._opening_models()
    heads = {}
    for stage in map(str, (FIRST_PROBE_NODES, SECOND_PROBE_NODES)):
        head = _load_head(value.model.state_value, promoted["stages"][stage], torch)
        heads[stage] = (head.weight, head.bias)
    terminal_head = _load_head(value.model.state_value, trained["stages"][str(holdout.joint.EARLIER)], torch)
    model = value, torch, heads
    return source, routing, model, (terminal_head.weight, terminal_head.bias), branches, {"joint_holdout": evidence}


def _shortest_win(child, outcome, upper, known_failure, *, recorded=None):
    low, high = known_failure, upper
    if recorded is None:
        while high - low > 1:
            middle = (low + high) // 2
            if solve(child, middle, PROBE_DEPTH, collapse_symmetries=True).solved:
                high = middle
            else:
                low = middle
    else:
        high = recorded
        if type(high) is not int or not low < high <= upper:
            raise ValueError("the minimum is outside the fixed-budget interval")
    win = solve(child, high, PROBE_DEPTH, collapse_symmetries=True)
    below = solve(child, high - 1, PROBE_DEPTH, collapse_symmetries=True)
    if (not win.solved or below.solved or scan._search_result(win) != {k: v for k, v in outcome.items() if k != "trace"}):
        raise ValueError("the minimum cap and neighboring failure did not reproduce the fixed-budget win")
    return {"minimum_nodes": high, "one_below_reason": below.reason}


def _minima(seed, successors, *, recorded=None, budgets=BUDGETS):
    results = {}
    for (_, child, identity), branch in zip(scan._coordinates(seed), successors, strict=True):
        low = 0
        for cap in budgets:
            outcome = branch["outcomes"][cap]
            if outcome["solved"]:
                key = str(identity["index"])
                minimum = None if recorded is None else recorded[key]["minimum_nodes"]
                results[key] = {"first_tested_winning_cap": int(cap),
                                **_shortest_win(child, outcome, int(cap), low, recorded=minimum)}
                break
            low = int(cap)
    return results


def _diagnose(source, archived, root, successors, minima, output):
    control = archived["methods"][holdout.CONTROL]
    first = control["first_stage_expanded_nodes"]
    shortlist = control["probes"]["shortlist"]
    if (root["route"] != CONTINUE or root["first_stage_expanded_nodes"] != first or root["first_stage"] != control["first_stage"]
            or root["outcome"]["node_limit"] != SETTINGS["total_nodes"]):
        raise ValueError("the original queue did not resume the verified first-stage pause")
    selections = {}
    for method, cap in CAPS.items():
        trial = archived["methods"][method]
        outcome = trial["outcome"]
        if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                outcome["opening_nodes_allocated"], outcome["search_start_step"]) != ("continuation", int(cap), int(cap), FALLBACK_NODES, 1):
            raise ValueError("the archived model branch used a different actual cap")
        expected = dict(outcome)
        if outcome["solved"]:
            expected["trace"] = trial["winning_path"]
        selections[method] = scan._selected_trial(source, output, expected, first, trial["probes"], successors, cap=cap)
    budgets = {cap: scan._budget_summary(successors, shortlist, selections, cap) for cap in BUDGETS}
    return {"seed": archived["seed"], "first_stage_expanded_nodes": first, "shortlist": shortlist, "methods": selections,
            "original_queue": root, "successors": successors, "budgets": budgets, "opening_minima": minima}


def _summary(rows):
    summary = scan._summary(rows, methods=METHODS, scan_budgets=BUDGETS)
    roots = {row["seed"] for row in rows if row["original_queue"]["outcome"]["solved"]}
    route_coverage = {}
    for cap in BUDGETS:
        openings = set(summary["budgets"][cap]["recoverable_seeds"])
        route_coverage[cap] = {"original_queue_only": sorted(roots - openings), "opening_only": sorted(openings - roots),
                               "either_route": sorted(roots | openings), "both_routes": sorted(roots & openings)}
    return {**summary, "legal_symmetry_classes": sum(len({item["symmetry_class"] for item in row["successors"]}) for row in rows),
            "original_queue_winning_seeds": sorted(roots), "routes_by_opening_cap": route_coverage,
            "earliest_opening_by_deal": {str(row["seed"]): min(entry["minimum_nodes"] for entry in row["opening_minima"].values())
                                         for row in rows if row["opening_minima"]},
            "first_missed_stage_at_actual_cap": {method: summary["budgets"][cap]["first_missed_stages"][method]
                                                for method, cap in CAPS.items()}}


def _report(refs, rows):
    return {"inputs": refs, "settings": SETTINGS, "source_deals": holdout.DEALS, "reserved_validation_deals": holdout.RESERVED,
            "cases": rows, "summary": _summary(rows)}


def run(verification, output):
    source, routing, _, _, branches, refs = _inputs(verification, output / "successors.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for archived in branches:
        seed = archived["seed"]
        root, result, opening = splits._trial(FreeCellGame(seed=seed), routing, FIRST_STAGE_NODES, should_continue=DECISIONS[CONTINUE])
        if result.solved:
            splits._record_path(output, seed, routes.ROOT, root, result, opening, [])
        successors = [{**identity, "outcomes": scan._measure(seed, identity["index"], move, child, output,
                                                            budgets=BUDGETS, share_unchanged=False)}
                      for move, child, identity in scan._coordinates(seed)]
        rows.append(_diagnose(source, archived, root, successors, _minima(seed, successors), output))
        print(f"scanned all opening coordinates and the original queue on deal {seed}", file=sys.stderr, flush=True)
    return _report(refs, rows)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical all-opening scans")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["joint_holdout"]["verification"])
    source, routing, model, readout, branches, refs = _inputs(verification, comparison)
    traces, root_wins = set(), 0
    rows = []
    for archived, row in zip(branches, report["cases"], strict=True):
        seed = archived["seed"]
        if row["seed"] != seed:
            raise ValueError("the model branch inventory differs")
        board = FreeCellGame(seed=seed)
        for method in METHODS:
            splits._audit_trial(board, archived["methods"][method], routing, FIRST_STAGE_NODES,
                                **holdout._audit_options(method, archived, model, readout))
        observations = holdout._observations(board, archived["methods"][holdout.CANDIDATE], model, readout, independent=True)
        if observations != archived["observations"]:
            raise ValueError("the archived joint finalist pauses did not reproduce")
        root = row["original_queue"]
        root_wins += routes._audit_root(board, seed, root, routing, comparison, reproduction, traces)
        scan._audit_coordinates(comparison, reproduction, row, traces, budgets=BUDGETS, share_unchanged=False)
        minima = _minima(seed, row["successors"], recorded=row["opening_minima"])
        rows.append(_diagnose(source, archived, root, row["successors"], minima, comparison.parent))
    if _report(refs, rows) != report or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                                            for root in (comparison.parent, reproduction.parent)):
        raise ValueError("fixed-budget results, minima or winning trace inventory differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True, "byte_identical_files": len(traces) + 1,
            "fixed_budget_outcomes_reproduced": report["summary"]["legal_coordinates"] * len(BUDGETS),
            "model_branch_trials_reproduced": len(branches) * len(METHODS), "original_queue_trials_reproduced": len(branches),
            "original_queue_wins_exact_replayed": root_wins, "winning_traces_exact_replayed": len(traces),
            "opening_minima_reproduced": sum(len(row["opening_minima"]) for row in rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified joint ranks on the first independent 50 deals")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of successors.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "successors.json"
    try:
        if args.verification is not None:
            target, result = comparison, run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"independent joint-rank opening scan failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
