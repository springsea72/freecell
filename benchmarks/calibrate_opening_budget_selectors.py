"""Compare frozen fusion representatives and state-value selection at two opening budgets."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import FROZEN_RULE, SUMMARY_KEY
from benchmarks.compare_initial_branches import _search
from benchmarks.compare_opening_fusion_probe_holdout import (
    BRANCH_LIMIT, CANDIDATE, WINDOW, _load_inputs as _load_models,
)
from benchmarks.compare_opening_fusion_probes import _load_cases as _load_historical_cases
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from learned_policy import _import_torch
from opening_fusion import fuse_classes, opening_class_ranks
from solver import DEFAULT_SEARCH_PRIORITY
from trace_io import move_to_dict, verify_trace


BUDGETS = (BRANCH_LIMIT, FALLBACK_NODES)
METHODS = ("fusion_first_action", "fusion_first_value", "fusion_second_action", "fusion_second_value", "value_first")
BASELINE = METHODS[0]
SETTINGS = {"opening_budgets": list(BUDGETS), "opening_depth": INITIAL_DEPTH - 1,
            "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True, "selectors": list(METHODS),
            "selection_deals": [4651, 4800], "review_deals": [4801, 5050],
            "selection_order": ["wins_descending", "expanded_nodes_ascending", "selector_order"]}


def _decision(outcome, expanded_before=0):
    return {"solved": outcome["solved"], "expanded_nodes": outcome["expanded_nodes"] + expanded_before}


def _old_row(row, case, measured):
    if measured is None:
        original, branch_start = _decision(case["first_stage"]), None
    else:
        probe = measured["probes"][1]
        if row["decisions"][FROZEN_RULE]["route"] == "continue":
            original, branch_start = _decision(measured["direct"]), None
        elif probe["queue_result"]["solved"]:
            original, branch_start = _decision(probe["queue_result"]), None
        elif probe["peak_growth"] > 0 and probe["pause"] is not None:
            original, branch_start = _decision(measured["direct"]), None
        else:
            branch_start = probe["queue_result"]["expanded_nodes"]
            original = _decision(probe["branch"], branch_start)
    return {"seed": row["seed"], "first_solved": case["first_stage"]["solved"], "fixed_window": _decision(row["decisions"][WINDOW]),
            "original_combo": original, "branch_start_expanded": branch_start}


def _latest_row(case):
    route = case["methods"][CANDIDATE]
    probe = case["candidate_evidence"]["probe"]
    return {"seed": case["seed"], "first_solved": case["first_stage"]["solved"], "fixed_window": _decision(case["methods"][WINDOW]),
            "original_combo": _decision(route), "branch_start_expanded": probe["expanded_nodes"] if route["route"] == "probe_opening" else None}


def _check_retrospective(rows, receipt):
    for name, portion in (("selection", rows[:150]), ("review", rows[150:])):
        baseline = {row["seed"] for row in portion if row["fixed_window"]["solved"]}
        combo = {row["seed"] for row in portion if row["original_combo"]["solved"]}
        if receipt[name] != {"baseline_wins": len(baseline), "candidate_wins": len(combo),
                             "baseline_only_seeds": sorted(baseline - combo), "candidate_only_seeds": sorted(combo - baseline),
                             "expanded_nodes_delta": sum(row["original_combo"]["expanded_nodes"] - row["fixed_window"]["expanded_nodes"]
                                                         for row in portion)}:
            raise ValueError("the replayed combination does not match its verified retrospective")


def _load_inputs(verification, prior_scan_verification, target, torch):
    scan_path, scan, scan_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    linked = partial(_linked_archive, target=target, summary_key=SUMMARY_KEY)
    latest_path, latest, latest_refs = linked(scan_path, scan["inputs"])
    probes_path, probes, probes_refs = linked(latest_path, latest["inputs"]["short_probes"])
    probe_proof, proof_bytes = read_file_reference(target, probes_refs["verification"])
    value, scorer, history, model_refs = _load_models(probe_proof, target, torch)
    peak_path, peak, peak_refs = linked(probes_path, probes["inputs"]["peak_floor_calibration"])
    peak_proof, _ = read_file_reference(target, peak_refs["verification"])
    historical_pairs, _, old_refs = _load_historical_cases(peak_proof, target)
    old_measurements = {row["seed"]: row["measurement"] for row in probes["cases"] if row["measurement"] is not None}
    rows = [_old_row(row, case, old_measurements.get(row["seed"])) for row, case in historical_pairs]
    _check_retrospective(rows, json.loads(proof_bytes)["post_hoc_candidate"])
    rows += [_latest_row(case) for case in latest["cases"]]
    misses = [row["seed"] for row in rows if not row["first_solved"]]
    if ([row["seed"] for row in rows] != list(range(4651, 5051)) or len(misses) != 109
            or set(old_measurements) != set(misses) & set(range(4651, 5001)) or history != 1250):
        raise ValueError("historical comparisons do not cover the 109 first-stage misses")

    window_path, window, _ = linked(peak_path, peak["inputs"]["historical"])
    older_path, older, _ = linked(window_path, window["inputs"]["historical_calibration"])
    sources = [linked(older_path, batch["inputs"]["opening_scan"]) for batch in older["cohorts"]]
    sources += [linked(window_path, part["scan"]) for part in window["inputs"]["review"]]
    previous_path, previous, previous_refs = _archive(prior_scan_verification, target, summary_key=SUMMARY_KEY)
    if _reference(*read_file_reference(previous_path, previous["inputs"]["report"]), target) != model_refs["second_comparison"]["report"]:
        raise ValueError("the preceding opening scan uses a different verified comparison")
    sources.append((previous_path, previous, previous_refs))
    cache, selected = {}, {}
    for path, archive, _ in sources:
        settings = archive["settings"]
        if (settings["nodes_per_successor"] != FALLBACK_NODES or settings["successor_depth"] != INITIAL_DEPTH - 1
                or settings["search_priority"] != DEFAULT_SEARCH_PRIORITY or settings["collapse_symmetries"] is not True):
            raise ValueError("a full-budget opening scan used different search settings")
        for row in archive["cases"]:
            for branch in row["successors"]:
                key = (row["seed"], FALLBACK_NODES, branch["index"])
                if key in cache:
                    raise ValueError("duplicated coordinates across full opening scans")
                cache[key] = path, branch
    for row in scan["cases"]:
        seed = row["seed"]
        for budget, label in ((BRANCH_LIMIT, "reduced"), (FALLBACK_NODES, "full")):
            for branch in row[label]["successors"]:
                cache[seed, budget, branch["index"]] = scan_path, branch
    for seed, row in old_measurements.items():
        index = row["opening_index"]
        selected[seed] = index, row["opening_move"]
        if branch := row["probes"][1]["branch"]:
            cache[seed, BRANCH_LIMIT, index] = probes_path, {"move": row["opening_move"], "outcome": branch}
    for case in latest["cases"]:
        if not case["first_stage"]["solved"]:
            branch, = case["branches"]
            selected[case["seed"]] = branch["index"], branch["move"]
    first_window_path, first_window_buf = read_file_reference(target, model_refs["first_comparison"]["report"])
    for row in json.loads(first_window_buf)["cases"]:
        for branch in row["branches"]:
            cache[row["seed"], FALLBACK_NODES, branch["index"]] = first_window_path, branch
    expected_scan_settings = {key: SETTINGS[key] for key in ("opening_budgets", "opening_depth", "search_priority", "collapse_symmetries")}
    if set(selected) != set(misses) or any(scan["settings"][key] != value for key, value in expected_scan_settings.items()):
        raise ValueError("opening coordinates or budgets do not match the verified cohort")
    refs = {"latest_opening_scan": scan_refs, "latest_comparison": latest_refs, "short_probes": probes_refs,
            "same_budget_full_scans": [ref for _, _, ref in sources], "historical": old_refs, "frozen_models": model_refs}
    return rows, cache, selected, value, scorer, refs


def _use_archived(path, branch, target, seed, budget, move, group):
    if branch["move"] != move or branch.get("symmetry_class", group) != group:
        raise ValueError("archived coordinates differ from their reconstructed move or class")
    outcome = branch["outcome"]
    if outcome["generated_nodes"] + 1 > budget or (outcome["reason"] == "max_nodes_exceeded" and outcome["generated_nodes"] + 1 != budget):
        raise ValueError("archived branch did not use the requested budget")
    if outcome["solved"]:
        trace_path, data = read_file_reference(path, outcome["trace"])
        trace = json.loads(data)
        if (trace["seed"] != seed or trace["max_nodes"] != budget or trace["max_depth"] != INITIAL_DEPTH - 1
                or trace["search_start_step"] != 1 or trace["collapse_symmetries"] is not True
                or trace["moves"] != [move, *outcome["moves"]] or not verify_trace(trace)):
            raise ValueError("archived winning search does not match the selected budget or path")
        outcome = {**outcome, "trace": _reference(trace_path, data, target)}
    return outcome


def _measure(row, known, cache, output, value, scorer, torch):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    legal = board.generate_legal_moves()
    children, classes, _, action, successor_value = opening_class_ranks(board, legal, value, scorer, torch)
    order = fuse_classes(action, successor_value)
    first, second = order[:2]
    indices = (first["action_representative_index"], first["value_representative_index"],
               second["action_representative_index"], second["value_representative_index"],
               next(index for rank, index in successor_value.values() if rank == 1))
    if known != (indices[0], move_to_dict(legal[indices[0] - 1])):
        raise ValueError("the frozen first class representative differs from the verified archive")
    choices = dict(zip(METHODS, indices, strict=True))
    measured = {}
    for budget in BUDGETS:
        branches = {}
        for index in sorted(set(indices)):
            move, group = legal[index - 1], classes[index - 1]
            refs = cache.get((seed, budget, index))
            if refs is None:
                trace = output / "traces" / f"seed_{seed:06d}" / f"move_{index:03d}_nodes_{budget}.json"
                outcome = _search(seed, children[index - 1], budget, INITIAL_DEPTH - 1, trace, output, prefix=(move,))
            else:
                outcome = _use_archived(*refs, output / "comparison.json", seed, budget, move_to_dict(move), group)
            branches[index] = {"move": move_to_dict(move), "symmetry_class": group, "outcome": outcome, "reused": refs is not None}
            if budget != BUDGETS[0] and measured[BUDGETS[0]][index]["outcome"]["solved"]:
                _check_branch(outcome, measured[BUDGETS[0]][index]["outcome"])
        measured[budget] = branches
    return {**row, "fused_order": order, "selected": choices, "branches": measured}


def _totals(pairs):
    wins = [seed for seed, outcome in pairs if outcome["solved"]]
    return {"wins": len(wins), "solved_seeds": wins, "expanded_nodes": sum(outcome["expanded_nodes"] for _, outcome in pairs)}


def _paired(baseline, current):
    base, trial = set(baseline["solved_seeds"]), set(current["solved_seeds"])
    return {"baseline_only_seeds": sorted(base - trial), "candidate_only_seeds": sorted(trial - base),
            "expanded_nodes_delta": current["expanded_nodes"] - baseline["expanded_nodes"]}


def _summary(rows):
    misses = [row for row in rows if not row["first_solved"]]
    routed = [row for row in misses if row["branch_start_expanded"] is not None]
    scans, effects = {}, {}
    for budget in BUDGETS:
        scans[budget] = {name: _totals([(row["seed"], row["branches"][budget][row["selected"][name]]["outcome"]) for row in misses])
                         for name in METHODS}
        effects[budget] = {}
        for name in METHODS[1:]:
            different, same_class_flips, different_class_flips = [], [], []
            for row in misses:
                left, right = row["selected"][BASELINE], row["selected"][name]
                if left == right:
                    continue
                different.append(row["seed"])
                source, trial = (row["branches"][budget][index] for index in (left, right))
                if source["outcome"]["solved"] != trial["outcome"]["solved"]:
                    flips = same_class_flips if source["symmetry_class"] == trial["symmetry_class"] else different_class_flips
                    flips.append(row["seed"])
            effects[budget][name] = {"different_coordinates": different, "win_flips_within_class": same_class_flips,
                                     "win_flips_between_classes": different_class_flips}
    on_route = {name: _totals([(row["seed"], row["branches"][BRANCH_LIMIT][row["selected"][name]]["outcome"]) for row in routed])
                for name in METHODS}
    combination = {name: _totals([(row["seed"], row["original_combo"] if row["branch_start_expanded"] is None else
                                   _decision(row["branches"][BRANCH_LIMIT][row["selected"][name]]["outcome"], row["branch_start_expanded"]))
                                  for row in rows]) for name in METHODS}
    base = _totals([(row["seed"], row["fixed_window"]) for row in rows])
    if combination[BASELINE] != _totals([(row["seed"], row["original_combo"]) for row in rows]):
        raise ValueError("the fixed first representative does not match the combination's archived outcome")
    return {"deals": len(rows), "misses": len(misses), "opening_only": scans, "coordinate_effects": effects,
            "combination_branch_seeds": [row["seed"] for row in routed], "combination_branches": on_route,
            "combination": combination, "fixed_window": base,
            "against_window": {name: _paired(base, combination[name]) for name in METHODS},
            "against_fixed_opening": {name: _paired(combination[BASELINE], combination[name]) for name in METHODS[1:]}}


def _pick(scores):
    return min(METHODS, key=lambda name: (-scores[name]["wins"], scores[name]["expanded_nodes"], METHODS.index(name)))


def run(verification, prior_scan, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, cache, selected, value, scorer, refs = _load_inputs(verification, prior_scan, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    measured = []
    for row in rows:
        seed = row["seed"]
        try:
            measured.append(row if row["first_solved"] else _measure(row, selected[seed], cache, output, value, scorer, torch))
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError, StopIteration) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(measured) % 50 == 0:
            print(f"checked {len(measured)}/{len(rows)} deals", file=sys.stderr, flush=True)
    selection, review = _summary(measured[:150]), _summary(measured[150:])
    return {"inputs": refs, "settings": SETTINGS, "selection": selection, "review": review,
            "selected": {"combination": _pick(selection["combination_branches"]),
                         "opening_only": {budget: _pick(selection["opening_only"][budget]) for budget in BUDGETS}},
            "cases": measured}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5001–5050 opening scan")
    parser.add_argument("--prior-opening-scan", type=Path, required=True, help="verification of the 4951–5000 opening scan")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.prior_opening_scan, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening budget selector calibration failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
