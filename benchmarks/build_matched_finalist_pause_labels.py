"""Build 50-node pause labels for queues promoted by either released two-finalist mode."""

import argparse
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.build_opening_pause_budget_labels import TARGET_NODES, _snapshot
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_final_rank_holdout import SETTINGS as HOLDOUT_SETTINGS, _inputs as _holdout_inputs
from benchmarks.compare_matched_opening_final_scores import RESERVED as LAST_DEALS, SUMMARY_KEY
from benchmarks.compare_matched_opening_finalist_counts import _compact_probe
from benchmarks.compare_matched_opening_finalist_holdout import _capture_candidate, _probes, _summary as _terminal_summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, MATCHED, METHODS, _references
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json, write_jsonl
from fusion_routing import MATCHED_OPENING_READOUT_SHA256, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES, paused_opening_node, search_opening_probes
from solver import DEFAULT_SEARCH_PRIORITY, solve, solve_with_continuation
from trace_io import move_to_dict


RESERVED = list(range(7601, 7651))
SOURCE_DEALS = list(range(7201, 7601))
FOLDS = 4
SETTINGS = {"methods": list(METHODS), "readout_sha256": MATCHED_OPENING_READOUT_SHA256,
            "probe_caps": [FIRST_PROBE_NODES, SECOND_PROBE_NODES], "finalists": ADVANCE, "selected_cap": TARGET_NODES,
            "branch_nodes": FALLBACK_NODES, "depth": PROBE_DEPTH, "search_priority": DEFAULT_SEARCH_PRIORITY,
            "collapse_symmetries": True, "deduplication": "deal_seed_and_legal_opening_index", "folds": FOLDS}


def _inputs(verification, target):
    latest, report, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    scores, _ = read_file_reference(latest, report["inputs"]["historical_final_scores"]["verification"])
    window, _, matched, count, splits, refs = _holdout_inputs(scores, target)
    if (report["settings"] != HOLDOUT_SETTINGS or _references(latest, report["inputs"], target) != refs
            or report["deals"] != LAST_DEALS or [row["seed"] for row in report["cases"]] != LAST_DEALS
            or report["historical_deals_isolated"] != count or report["splits"] != splits
            or report["summary"] != _terminal_summary(report["cases"], candidate=HOLDOUT_SETTINGS["candidate"])
            or receipt["reservation_disjointness_verified"] is not True or receipt["byte_identical_reproduction"] is not True
            or receipt["terminal_trials_reproduced"] != 100 or receipt["candidate_trials_reproduced"] != 50):
        raise ValueError("expected the verified 7551–7600 holdout")
    history_count, _ = _replication_plan(target, refs, splits, count, LAST_DEALS, RESERVED)
    recent, recent_raw = read_file_reference(target, refs["replication"]["report"])
    replication = json.loads(recent_raw)
    earlier_counts, counts_raw = read_file_reference(recent, replication["inputs"]["historical_comparison"]["report"])
    counts = json.loads(counts_raw)
    inputs = ((earlier_counts, counts["inputs"][name]["report"]) for name in (
        "first_holdout", "second_holdout", "confirmation", "previous_terminal_holdout", "terminal_replication"))
    payloads = [read_file_reference(source, reference) for source, reference in inputs]
    payloads.extend((read_file_reference(recent, replication["inputs"]["first_holdout"]["report"]),
                     (recent, recent_raw), (latest, latest.read_bytes())))
    records, cohorts = [], []
    for source, raw in payloads:
        batch = json.loads(raw)
        if [row["seed"] for row in batch["cases"]] != batch["deals"]:
            raise ValueError("a terminal archive changed its recorded seed order")
        records.extend((source, row) for row in batch["cases"])
        cohorts.append(_reference(source, raw, target))
    branches = [(source, row) for source, row in records if row["route"] == "model_branch"]
    seeds = [row["seed"] for _, row in branches]
    if (history_count != 3850 or [row["seed"] for _, row in records] != SOURCE_DEALS or len(seeds) != 42
            or set(RESERVED).intersection(seeds) or not {7547, 7551, 7570}.issubset(seeds)):
        raise ValueError("expected every documented model branch and a separate unused cohort")
    return branches, {FROZEN: load_fusion_routing(window), MATCHED: matched}, {
        "latest_holdout": evidence, "cohorts": cohorts, "readout": refs["readout"], "frozen_manifest": refs["frozen_manifest"]}


def _check_probe_archive(row, method, indices, search, observed):
    if "model_diagnostics" in row:
        old = row["model_diagnostics"]
        if old["shortlist"] != indices or old["methods"][method] != observed:
            raise ValueError("live probes differ from the archived production run")
    if "trials" in row:
        old = row["trials"][method]
        for stage in ("first_attempts", "second_attempts"):
            if list(map(_compact_probe, old[stage])) != observed[stage]:
                raise ValueError("live probes differ from the earlier matched comparison")
        if old["selected_index"] != observed["selected_index"] or old["branch_expanded_nodes"] != search.expanded:
            raise ValueError("the earlier selected branch or its cost changed")


def _label(seed, choice, observed, nominations, output):
    snapshots = []
    _, queue = solve_with_continuation(choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True)
    if queue is None:
        raise ValueError("a nominated queue did not reach the first pause")
    second = queue.resume(SECOND_PROBE_NODES, on_pause=snapshots.append, pause_frontier_limit=1)
    node, source = paused_opening_node(second, snapshots)
    if second != observed.result or node != observed.pending or source != observed.source or node is None:
        raise ValueError("the independently reconstructed 50-node pause differs from the live queue")
    continued = queue.resume(TARGET_NODES, on_pause=None)
    if continued != solve(choice.board, TARGET_NODES, PROBE_DEPTH, collapse_symmetries=True):
        raise ValueError("resuming the labeled queue differs from its independent fixed-cap search")
    trace = output / "traces" / f"seed_{seed:06d}" / f"move_{choice.index:03d}.json"
    outcome = _result(continued, trace, output, seed, TARGET_NODES, PROBE_DEPTH, prefix=(choice.move,))
    return {"seed": seed, "index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class,
            "snapshot": _snapshot(_pending_record(node, source), node, second), "nominations": nominations, "outcome": outcome}


def _measure(source, row, routing, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    measured, nominations, methods, first_costs = {}, defaultdict(dict), {}, set()
    common_shortlist = None
    for method, context in routing.items():
        live, (choices, search) = _capture_candidate(board, context, search_opening_probes)
        original = row["methods"][method]
        _check_primary(live, row["route"], row["first_stage"], original)
        if (search.phase != "continuation" or search.limit != TARGET_NODES or search.spent != FALLBACK_NODES
                or len(search.second) != ADVANCE or any(attempt.pending is None for attempt in search.second)):
            raise ValueError("an archived model branch did not expose the fixed two-finalist pause")
        indices = [choice.index for choice in choices]
        if common_shortlist is None:
            common_shortlist = indices
        if common_shortlist != indices:
            raise ValueError("the policies disagree on the initial shortlist")
        selected = choices[search.chosen].index
        observed = {"first_attempts": _probes(choices, search.first), "second_attempts": _probes(choices, search.second),
                    "selected_index": selected}
        _check_probe_archive(row, method, indices, search, observed)
        first_costs.add(live.first.expanded_nodes)
        promoted = []
        for rank, probe in enumerate(search.second, 1):
            choice = choices[probe.position]
            old_choice, old_probe = measured.setdefault(choice.index, (choice, probe))
            if (old_choice.move != choice.move or old_probe.pending != probe.pending or old_probe.result != probe.result
                    or old_probe.source != probe.source or not isclose(old_probe.value, probe.value, abs_tol=1e-6)):
                raise ValueError("the same seed and coordinate yielded different 50-node snapshots")
            promoted.append(choice.index)
            nominations[choice.index][method] = {"promotion_rank": rank, "frozen_value": probe.value, "selected": choice.index == selected}
        methods[method] = {"promoted_indices": promoted, "selected_index": selected, "branch_expanded_nodes": search.expanded,
                           "solved": original["solved"]}
    first_cost, = first_costs
    labels = {index: _label(seed, *measured[index], nominations[index], output) for index in sorted(measured)}
    for method, arm in methods.items():
        _check_cli_outcome(source, output, row["methods"][method], labels[arm["selected_index"]], first_cost,
                           total_expanded=arm["branch_expanded_nodes"])
    return {"seed": seed, "shortlist": common_shortlist, "first_stage_expanded_nodes": first_cost, "methods": methods}, list(labels.values())


def _pair_counts(rows):
    won = sum(row["outcome"]["solved"] for row in rows)
    return won, won * (len(rows) - won)


def _summary(labels):
    grouped = defaultdict(list)
    for row in labels:
        grouped[row["seed"]].append(row)
    groups = {"union": grouped, **{method: {seed: [row for row in rows if method in row["nominations"]]
                                         for seed, rows in grouped.items()} for method in METHODS}}
    metrics = {}
    for name, deals in groups.items():
        counts = {seed: _pair_counts(rows) for seed, rows in deals.items()}
        metrics[name] = {"labels": sum(map(len, deals.values())), "winning_labels": sum(count[0] for count in counts.values()),
                         "mixed_seeds": [seed for seed, (_, pairs) in counts.items() if pairs],
                         "win_loss_pairs": sum(count[1] for count in counts.values())}
    strata = defaultdict(list)
    for seed in sorted(grouped):
        strata[tuple(seed in metrics[name]["mixed_seeds"] for name in ("union", *METHODS))].append(seed)
    ordered = [seed for signature in sorted(strata, reverse=True) for seed in strata[signature]]
    folds = []
    for index in range(FOLDS):
        validation = sorted(ordered[index::FOLDS])
        training = sorted(set(grouped) - set(validation))
        folds.append({"fold": index + 1, "training_seeds": training, "validation_seeds": validation,
                      "validation_mixed_deals": {name: sum(seed in group["mixed_seeds"] for seed in validation)
                                                 for name, group in metrics.items()}})
    return {"deals": len(grouped), "nominations": sum(len(row["nominations"]) for row in labels), "groups": metrics, "folds": folds}


def run(verification, output):
    output = output.resolve()
    cases, routing, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows, labels = [], []
    for source, row in cases:
        try:
            measured, gathered = _measure(source, row, routing, output)
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        rows.append(measured)
        labels.extend(gathered)
        if len(rows) % 10 == 0:
            print(f"labeled promoted queues on {len(rows)}/{len(cases)} triggered deals", file=sys.stderr, flush=True)
    path = output / "finalist_pauses.jsonl"
    write_jsonl(path, labels)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": SOURCE_DEALS, "reserved_validation_deals": RESERVED,
            "deals": [row["seed"] for row in rows], "cases": rows, "summary": _summary(labels),
            "labels": _reference(path, path.read_bytes(), output / "comparison.json")}


def _check_label(label, board, legal, comparison, reproduction):
    seed, index = label["seed"], label["index"]
    if not 1 <= index <= len(legal) or label["move"] != move_to_dict(legal[index - 1]):
        raise ValueError("a finalist label does not name an actual legal opening")
    child = board.clone()
    if not child.apply_move(legal[index - 1]):
        raise ValueError("a stored finalist move could not be applied")
    pauses = []
    result, queue = solve_with_continuation(child, SECOND_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True,
                                            on_pause=pauses.append, pause_frontier_limit=1)
    node, source = paused_opening_node(result, pauses)
    if queue is None or node is None or _snapshot(_pending_record(node, source), node, result) != label["snapshot"]:
        raise ValueError("a directly reconstructed pause differs from its dataset state")
    continued = queue.resume(TARGET_NODES, on_pause=None)
    outcome = label["outcome"]
    if _result_fields(continued) != {key: item for key, item in outcome.items() if key != "trace"}:
        raise ValueError("a directly reconstructed finalist queue differs from its stored target")
    if not outcome["solved"]:
        if "trace" in outcome or outcome["moves"]:
            raise ValueError("a failed finalist recorded a win")
        return None
    path, payload = read_file_reference(comparison, outcome["trace"])
    relative = path.resolve().relative_to(comparison.parent.resolve())
    copy = reproduction.parent / relative
    if (same_file_path(path, copy) or copy.read_bytes() != payload
            or json.loads(payload)["moves"] != [label["move"], *outcome["moves"]]):
        raise ValueError("a finalist trace differs from its reproduction or its stored moves")
    _replay_winner(path, seed, TARGET_NODES, 1, {**outcome, "opening": label["move"], "path_length": len(outcome["moves"]) + 1})
    return relative


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical finalist reports")
    report = json.loads(raw)
    input_proof, _ = read_file_reference(comparison, report["inputs"]["latest_holdout"]["verification"])
    cases, _, refs = _inputs(input_proof, comparison)
    seeds = [row["seed"] for _, row in cases]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != SOURCE_DEALS
            or report["reserved_validation_deals"] != RESERVED or report["deals"] != seeds):
        raise ValueError("the reproduced dataset differs from its verified inputs or fixed seed lists")
    data, payload = read_file_reference(comparison, report["labels"])
    data_copy, copy_payload = read_file_reference(reproduction, report["labels"])
    if same_file_path(data, data_copy) or payload != copy_payload:
        raise ValueError("expected independent byte-identical finalist datasets")
    labels = list(iter_jsonl(data, expected_sha256=report["labels"]["sha256"]))
    grouped = defaultdict(dict)
    for label in labels:
        by_index = grouped[label["seed"]]
        if label["index"] in by_index:
            raise ValueError("a deal and legal coordinate occur twice in the dataset")
        by_index[label["index"]] = label
    if list(grouped) != seeds:
        raise ValueError("the dataset does not cover exactly the archived model branches")
    traces = set()
    for (source, archived), row in zip(cases, report["cases"], strict=True):
        seed = row["seed"]
        if seed != archived["seed"]:
            raise ValueError("the model branch order changed")
        inventory = grouped[seed]
        expected = defaultdict(dict)
        for method in METHODS:
            arm = row["methods"][method]
            original = archived["methods"][method]
            promoted, selected = arm["promoted_indices"], arm["selected_index"]
            if len(set(promoted)) != ADVANCE or selected not in promoted or not set(promoted).issubset(row["shortlist"]):
                raise ValueError("the selected coordinate is outside the recorded shortlist or promotion")
            for rank, index in enumerate(promoted, 1):
                expected[index][method] = (rank, index == selected)
            if arm["solved"] != original["solved"] or inventory[selected]["outcome"]["solved"] != original["solved"]:
                raise ValueError("a selected finalist does not reproduce its terminal outcome")
            _check_cli_outcome(source, comparison.parent, original, inventory[selected], row["first_stage_expanded_nodes"],
                               total_expanded=arm["branch_expanded_nodes"])
        if set(inventory) != set(expected):
            raise ValueError("the nominee union and dataset indices differ")
        board = FreeCellGame(seed=seed)
        legal = board.generate_legal_moves()
        for index, label in inventory.items():
            nominations = {key: (value["promotion_rank"], value["selected"]) for key, value in label["nominations"].items()}
            if nominations != expected[index]:
                raise ValueError("a finalist label has conflicting terminal memberships")
            trace = _check_label(label, board, legal, comparison, reproduction)
            if trace is not None:
                if trace in traces:
                    raise ValueError("two finalist labels share a coordinate trace")
                traces.add(trace)
    validation_seeds = []
    for fold in report["summary"]["folds"]:
        validation = set(fold["validation_seeds"])
        training = set(fold["training_seeds"])
        if (training & validation or training | validation != set(seeds)
                or (training | validation).intersection(RESERVED)):
            raise ValueError("a grouped fold crosses a seed boundary")
        validation_seeds.extend(fold["validation_seeds"])
    if (sorted(validation_seeds) != seeds or report["summary"] != _summary(labels)
            or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independent pair recount, fold inventory or trace list differs")
    return {"report": _reference(comparison, raw, target), SUMMARY_KEY: True, "byte_identical_reproduction": True,
            "byte_identical_files": 2 + len(traces), "reservation_disjointness_verified": True, "grouped_folds_verified": True,
            "archived_selected_outcomes_checked": len(cases) * len(METHODS), "pause_labels_exact_reconstructed": len(labels),
            "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified final-rank holdout")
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
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched finalist pause labels failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
