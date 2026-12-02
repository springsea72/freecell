"""Independently verify the 7401–7450 paired terminal run and its reproduction."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_matched_opening_value_holdout import FROZEN, MATCHED
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_probe_search import ADVANCE
from trace_io import move_to_dict


METHODS = (FROZEN, MATCHED)
COHORTS = ("first_holdout", "second_holdout", "confirmation", "previous_terminal_holdout")


def _refs(source, tree):
    if "path" in tree:
        yield read_file_reference(source, tree)
    else:
        for value in tree.values():
            yield from _refs(source, value)


def _tally(records):
    routes, costs = Counter(), Counter()
    totals, wins = dict.fromkeys(METHODS, 0), {method: [] for method in METHODS}
    triggered, changed = [], []
    for _, row in records:
        seed, route = row["seed"], row["route"]
        routes[route] += 1
        if route == "model_branch":
            triggered.append(seed)
        base, candidate = (row["methods"][method] for method in METHODS)
        costs[route] += candidate["total_expanded_nodes"] - base["total_expanded_nodes"]
        if base["opening"] != candidate["opening"]:
            changed.append(seed)
        for method, outcome in zip(METHODS, (base, candidate), strict=True):
            totals[method] += outcome["total_expanded_nodes"]
            if outcome["solved"]:
                wins[method].append(seed)
    methods = {}
    for method, selected in wins.items():
        methods[method] = {"solved": len(selected), "winning_seeds": selected, "total_expanded_nodes": totals[method],
                           "paired_vs_frozen": {"candidate_only": sorted(set(selected) - set(wins[FROZEN])),
                                                "control_only": sorted(set(wins[FROZEN]) - set(selected)),
                                                "both": sorted(set(selected) & set(wins[FROZEN]))}}
    return {"methods": methods, "routes": dict(routes), "expanded_nodes_delta": totals[MATCHED] - totals[FROZEN],
            "expanded_nodes_delta_by_route": dict(costs), "model_branch_seeds": triggered, "changed_opening_seeds": changed}


def _check_promotion(row):
    diagnostics = row["model_diagnostics"]
    shortlist = diagnostics["shortlist"]
    legal = list(map(move_to_dict, FreeCellGame(seed=row["seed"]).generate_legal_moves()))
    if len(set(shortlist)) != len(shortlist) or not all(1 <= index <= len(legal) for index in shortlist):
        raise ValueError("a diagnostic shortlist contains an invalid opening")
    promotions = {}
    for method in METHODS:
        trial = diagnostics["methods"][method]
        selected = trial["selected_index"]
        outcome = row["methods"][method]
        first, second = trial["first_attempts"], trial["second_attempts"]
        phase = outcome["opening_probe_phase"]
        ranked = sorted((i for i, entry in enumerate(first) if entry["score"] is not None),
                        key=lambda i: (-first[i]["score"], i))
        expected = [first[i]["opening_index"] for i in ranked[:ADVANCE]]
        actual = [entry["opening_index"] for entry in second]
        if ([entry["opening_index"] for entry in first] != shortlist[:len(first)]
                or (phase != "first_probe_win" and len(first) != len(shortlist))
                or actual != (expected[:len(actual)] if phase == "second_probe_win" else expected)
                or (selected is not None and selected not in shortlist)
                or (None if selected is None else legal[selected - 1]) != outcome["opening"]):
            raise ValueError(f"promotion or selected opening differs for seed {row['seed']} / {method}")
        if phase == "continuation":
            finalists = [entry for entry in second if entry["score"] is not None]
            best = min(finalists, key=lambda entry: (-entry["score"], shortlist.index(entry["opening_index"])))
            if best["opening_index"] != selected:
                raise ValueError("selected continuation does not match the frozen final scores")
        promotions[method] = actual
    return promotions


def run(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two independent byte-identical comparison reports")
    report = json.loads(raw)
    prior = []
    input_paths = {path.resolve() for path, _ in _refs(comparison, report["inputs"])}
    for name in COHORTS:
        source, payload = read_file_reference(comparison, report["inputs"][name]["report"])
        prior.extend((source, row) for row in json.loads(payload)["cases"])
    recent = [(comparison, row) for row in report["cases"]]
    all_rows = prior + recent
    seeds = [row["seed"] for _, row in all_rows]
    new_seeds = seeds[len(prior):]
    splits = report["splits"]
    historical = set(range(3751, 7401)) | set().union(*(set(splits[key]) for key in splits if key != "validation_deals"))
    if (seeds != list(range(7201, 7451)) or new_seeds != list(range(7401, 7451)) or new_seeds != report["deals"]
            or seeds != report["pooled_deals"] or new_seeds != splits["validation_deals"] or set(new_seeds) & historical
            or report["historical_deals_isolated"] != 3650):
        raise ValueError("reserved seeds overlap existing data or the pooled seed order changed")
    _check_model_splits(*read_file_reference(comparison, report["inputs"]["frozen_manifest"]), set(new_seeds))
    for key, records in (("summary", recent), ("earlier_summary", prior), ("pooled_summary", all_rows)):
        if _tally(records) != report[key]:
            raise ValueError(f"independent count disagrees with the recorded {key}")

    traces, new_traces, promotions = {}, set(), {}
    failures = dict.fromkeys(METHODS, 0)
    for source, row in all_rows:
        recent_row = source == comparison
        if recent_row:
            if row["route"] == "model_branch":
                promotions[str(row["seed"])] = _check_promotion(row)
            elif "model_diagnostics" in row or row["methods"][FROZEN] != row["methods"][MATCHED]:
                raise ValueError("the trial changed an outcome outside the model branch")
        for method in METHODS:
            outcome = row["methods"][method]
            if not outcome["solved"]:
                if recent_row:
                    failures[method] += 1
                continue
            path, payload = read_file_reference(source, outcome["trace"])
            path = path.resolve()
            parameters = row["seed"], outcome["node_limit"], outcome["search_start_step"]
            counts = {key: outcome[key] for key in ("reason", "opening", "path_length", "explored_nodes",
                                                    "generated_nodes", "max_frontier", "expanded_nodes")}
            if path not in traces:
                _replay_winner(path, *parameters, counts)
                traces[path] = (parameters, counts)
            elif traces[path] != (parameters, counts):
                raise ValueError("the same trace was recorded with different search counts")
            if recent_row:
                relative = path.relative_to(comparison.parent.resolve())
                copy = reproduction.parent / relative
                if same_file_path(path, copy) or copy.read_bytes() != payload:
                    raise ValueError("a reproduced winning trace differs from the independently replayed original")
                new_traces.add(relative)
    if (failures != report["failed_outputs_preserved"] or report["terminal_trials_checked"] != 2 * len(recent)
            or any({p.relative_to(root / "traces") for p in (root / "traces").rglob("*.json")}
                   != {p.relative_to("traces") for p in new_traces} for root in (comparison.parent, reproduction.parent))):
        raise ValueError("terminal output protection totals or reproduced trace inventory differs")
    changed_order = [int(seed) for seed, by_method in promotions.items() if by_method[FROZEN] != by_method[MATCHED]]
    changed_members = [int(seed) for seed, by_method in promotions.items() if set(by_method[FROZEN]) != set(by_method[MATCHED])]
    return {"report": _reference(comparison, raw, target), "input_references_verified": len(input_paths),
            "byte_identical_files": 1 + len(new_traces), "byte_identical_reproduction": True,
            "terminal_trials_reproduced": 2 * len(recent), "partition_seed_disjointness_verified": True,
            "summary_independently_recounted": True, "pooled_summary_independently_recounted": True,
            "pooled_policy_outcomes_recounted": 2 * len(all_rows), "pooled_winning_traces_exact_replayed": len(traces),
            "new_winning_traces_exact_replayed": len(new_traces), "failed_outputs_preserved": failures,
            "promotions": promotions, "changed_promotion_order_seeds": changed_order, "changed_promotion_members_seeds": changed_members}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--reproduction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if any(same_file_path(args.output, source) for source in (args.comparison, args.reproduction)):
            raise ValueError("write the verification record to a separate path")
        write_json(args.output, run(args.comparison, args.reproduction, args.output))
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"terminal opening readout replication verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
