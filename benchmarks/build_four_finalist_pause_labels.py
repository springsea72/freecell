"""Build separate fit and review labels for the frozen four-finalist schedule."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_frontier_scores as earlier
from benchmarks import compare_four_finalist_frontier as recent
from benchmarks.build_matched_finalist_pause_labels import _pair_counts
from benchmarks.build_opening_pause_budget_labels import _snapshot
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_holdout import _probes
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, _references
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json, write_jsonl
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, paused_opening_node, search_opening_probes
from solver import DEFAULT_SEARCH_PRIORITY, solve, solve_with_continuation
from trace_io import move_to_dict


PARTITIONS = ("fit", "review")
ADVANCE, SECOND_NODES = recent.schedules.SCHEDULES[recent.FOUR]
CAP = recent.schedules.TARGET_NODES
RESERVED = recent.wide.RESERVED
SETTINGS = {"first_score": FROZEN, "final_score": FROZEN, "probe_caps": [FIRST_PROBE_NODES, SECOND_NODES],
            "finalists": ADVANCE, "selected_cap": CAP, "branch_nodes": FALLBACK_NODES, "depth": PROBE_DEPTH,
            "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True, "partitions": list(PARTITIONS)}


def _inputs(fit_proof, review_proof, target):
    fit, report, fit_refs = _archive(fit_proof, target, summary_key="summary_independently_recounted")
    older, _ = read_file_reference(fit, report["inputs"]["promotion_holdouts"]["verification"])
    fit_cases, contexts, refs = earlier._inputs(older, fit)
    fit_seeds = [case["seed"] for _, case, _ in fit_cases]
    fit_receipt = json.loads(fit_proof.read_bytes())
    if (report["inputs"] != refs or report["settings"] != earlier.SETTINGS or report["deals"] != fit_seeds
            or report["reserved_validation_deals"] != earlier.RESERVED
            or [row["seed"] for row in report["cases"]] != fit_seeds or report["summary"] != earlier._summary(report["cases"])
            or fit_receipt["terminal_baselines_checked"] != 2 * len(fit_cases)
            or fit_receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the verified 7351–7900 finalist comparison")
    review, report, review_refs = _archive(review_proof, target, summary_key="summary_independently_recounted")
    prior_proof, _ = read_file_reference(review, report["inputs"]["promotion_schedules"]["verification"])
    schedules, review_cases, routing, refs = recent._inputs(prior_proof, target)
    review_seeds = [case["seed"] for (_, case, _), _ in review_cases]
    receipt = json.loads(review_proof.read_bytes())
    if (_references(review, report["inputs"], target) != refs or report["settings"] != recent.SETTINGS
            or report["source_deals"] != recent.wide.SOURCE_DEALS
            or [row["seed"] for row in report["cases"]] != review_seeds or report["summary"] != recent._summary(report["cases"])
            or report["reserved_validation_deals"] != RESERVED or receipt["reservation_disjointness_verified"] is not True
            or receipt["four_finalist_trials_checked"] != 2 * len(review_cases)
            or receipt["two_finalist_references_checked"] != len(review_cases)):
        raise ValueError("expected the verified 7901–8050 four-finalist comparison")
    if (len(fit_seeds) != 49 or len(review_seeds) != 25 or fit_seeds != sorted(set(fit_seeds)) or review_seeds != sorted(set(review_seeds))
            or not set(fit_seeds).issubset(range(7351, 7901)) or not set(review_seeds).issubset(range(7901, 8051))
            or set(fit_seeds).intersection(review_seeds) or set(fit_seeds + review_seeds).intersection(RESERVED)
            or any(not same_file_path(getattr(contexts[0], name), getattr(routing, name))
                   for name in ("action_checkpoint", "value_checkpoint"))):
        raise ValueError("the fit or review seeds overlap or use another frozen checkpoint")
    fit_rows = [(source, case, live, None) for source, case, live in fit_cases]
    review_rows = [(source, case, live, baseline["four_at_30"][recent.SINGLE])
                   for (source, case, live), baseline in zip((case for case, _ in review_cases), report["cases"], strict=True)]
    return {"fit": fit_rows, "review": review_rows}, routing, {
        "fit_finalists": fit_refs, "review_finalists": review_refs,
        "review_schedule_reference": _reference(schedules, schedules.read_bytes(), target),
        "frozen_value_checkpoint": _reference(routing.value_checkpoint, routing.value_checkpoint.read_bytes(), target),
    }


def _plan(case, live, accepted, models):
    choices = earlier._shortlist(case, live, models)
    indices = [choice.index for choice in choices]
    model, _, torch = models

    def score(_stage, nodes):
        return score_pending_openings(nodes, model, torch)

    search = search_opening_probes((choice.board for choice in choices), score, advance=ADVANCE, second_probe_nodes=SECOND_NODES)
    first, second = _probes(choices, search.first), _probes(choices, search.second)
    selected = None if search.chosen is None else indices[search.chosen]
    observed = {"first_attempts": first, "second_attempts": second, "selected_index": selected,
                "phase": search.phase, "selected_limit": search.limit, "allocated_nodes": search.spent,
                "branch_expanded_nodes": search.expanded}
    if (first != live["methods"][FROZEN]["first_attempts"]
            or (search.phase == "continuation" and (search.limit, search.spent, len(second)) != (CAP, FALLBACK_NODES, ADVANCE))
            or (accepted is not None and any(accepted[key] != value for key, value in observed.items()))):
        raise ValueError("the actual four-finalist schedule differs from the archived frozen probes or selected cap")
    return choices, search, {"seed": case["seed"], "shortlist": indices, **observed}


def _pause_result(board, *, staged, second_nodes=SECOND_NODES, cap=CAP):
    pauses = []
    if staged:
        _, queue = solve_with_continuation(board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True)
        if queue is None:
            raise ValueError("an actual ranked finalist did not preserve its first-probe queue")
        second = queue.resume(second_nodes, on_pause=pauses.append, pause_frontier_limit=1)
    else:
        second, queue = solve_with_continuation(board, second_nodes, PROBE_DEPTH, collapse_symmetries=True,
                                                on_pause=pauses.append, pause_frontier_limit=1)
    node, source = paused_opening_node(second, pauses)
    if node is not None and queue is None:
        raise ValueError("a finalist pause has no resumable queue")
    result = second if node is None else queue.resume(cap, on_pause=None)
    return second, node, source, result


def _label(seed, choice, rank, probe, measured, outcome):
    second, node, source, result = measured
    if (second, node, source) != (probe.result, probe.pending, probe.source):
        raise ValueError("the reconstructed finalist pause differs from the live search")
    snapshot = None if node is None else _snapshot(_pending_record(node, source), node, second)
    return {"seed": seed, "index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class,
            "promotion_rank": rank, "frozen_value": probe.value, "snapshot": snapshot, "outcome": outcome,
            "continuation_expanded_nodes": result.expanded_nodes - second.expanded_nodes}


def _trace(seed, index):
    return Path("traces") / f"seed_{seed:06d}" / f"move_{index:03d}.json"


def _case_labels(source, case, live, accepted, models, output):
    choices, search, row = _plan(case, live, accepted, models)
    labels = []
    for rank, probe in enumerate(search.second, 1):
        choice = choices[probe.position]
        measured = _pause_result(choice.board, staged=True)
        outcome = _result(measured[-1], output / _trace(row["seed"], choice.index), output, row["seed"], CAP, PROBE_DEPTH,
                          prefix=(choice.move,))
        labels.append(_label(row["seed"], choice, rank, probe, measured, outcome))
        earlier._archive_fixed(source, case, live, choice.index, labels[-1], output)
        if choice.index == row["selected_index"]:
            _check_result(search.result, outcome)
    return row, labels


def _summary(labels):
    groups = defaultdict(list)
    for label in labels:
        groups[label["seed"]]
        if label["snapshot"] is not None:
            groups[label["seed"]].append(label)
    counts = {seed: _pair_counts(rows) for seed, rows in groups.items()}
    return {"labels": len(labels), "pausable_labels": sum(map(len, groups.values())), "winning_labels": sum(
                label["outcome"]["solved"] for label in labels), "pausable_winning_labels": sum(wins for wins, _ in counts.values()),
            "mixed_seeds": sorted(seed for seed, (_, pairs) in counts.items() if pairs), "win_loss_pairs": sum(pairs for _, pairs in counts.values())}


def run(fit, review, output):
    output = output.resolve()
    target = output / "comparison.json"
    cases, routing, refs = _inputs(fit, review, target)
    models = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    partitions = {}
    for name in PARTITIONS:
        rows, labels = [], []
        for source, case, live, accepted in cases[name]:
            try:
                row, results = _case_labels(source, case, live, accepted, models, output)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {case['seed']}: {exc}") from exc
            rows.append(row)
            labels.extend(results)
            if len(rows) % 10 == 0 or len(rows) == len(cases[name]):
                print(f"labeled {len(rows)}/{len(cases[name])} {name} deals", file=sys.stderr, flush=True)
        path = output / f"{name}_finalist_pauses.jsonl"
        write_jsonl(path, labels)
        partitions[name] = {"deals": [row["seed"] for row in rows], "cases": rows, "summary": _summary(labels),
                            "labels": _reference(path, path.read_bytes(), target)}
    return {"inputs": refs, "settings": SETTINGS, "reserved_validation_deals": RESERVED, "partitions": partitions}


def _audit_label(label, row, choice, rank, probe, comparison, reproduction, *, second_nodes=SECOND_NODES, cap=CAP):
    measured = _pause_result(choice.board, staged=False, second_nodes=second_nodes, cap=cap)
    outcome = label["outcome"]
    _check_result(measured[-1], outcome)
    _check_result(solve(choice.board, cap, PROBE_DEPTH, collapse_symmetries=True), outcome)
    if label != _label(row["seed"], choice, rank, probe, measured, outcome):
        raise ValueError("a directly reconstructed finalist sample differs from its label")
    if not outcome["solved"]:
        if "trace" in outcome:
            raise ValueError("a failed finalist has a winning trace")
        return None
    path, payload = read_file_reference(comparison, outcome["trace"])
    relative = _trace(row["seed"], choice.index)
    copy = reproduction.parent / relative
    if (path.resolve() != (comparison.parent / relative).resolve() or same_file_path(path, copy)
            or copy.read_bytes() != payload or json.loads(payload)["moves"] != [label["move"], *outcome["moves"]]):
        raise ValueError("the winning trace does not match its coordinate, moves or independent reproduction")
    _replay_winner(path, row["seed"], cap, 1, {**outcome, "opening": label["move"], "path_length": len(outcome["moves"]) + 1})
    return relative


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical finalist dataset reports")
    report = json.loads(raw)
    fit, review = (read_file_reference(comparison, report["inputs"][key]["verification"])[0] for key in ("fit_finalists", "review_finalists"))
    cases, routing, refs = _inputs(fit, review, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["reserved_validation_deals"] != RESERVED
            or report["partitions"].keys() != set(PARTITIONS)):
        raise ValueError("dataset settings, partitions or verified inputs changed")
    models = routing._opening_models()
    traces, count = set(), 0
    for name in PARTITIONS:
        part = report["partitions"][name]
        data, payload = read_file_reference(comparison, part["labels"])
        copy, copy_payload = read_file_reference(reproduction, part["labels"])
        if data.resolve() != (comparison.parent / f"{name}_finalist_pauses.jsonl").resolve() or same_file_path(data, copy) or payload != copy_payload:
            raise ValueError("the separate physical datasets do not match their reproduction")
        labels = list(iter_jsonl(data, expected_sha256=part["labels"]["sha256"]))
        inventory = {(label["seed"], label["index"]): label for label in labels}
        if len(inventory) != len(labels) or part["deals"] != [case["seed"] for _, case, _, _ in cases[name]]:
            raise ValueError("the dataset duplicates a coordinate or crosses the fixed deal partition")
        observed = []
        for (_, case, live, accepted), row in zip(cases[name], part["cases"], strict=True):
            choices, search, rebuilt = _plan(case, live, accepted, models)
            if rebuilt != row:
                raise ValueError("live four-finalist probes did not reproduce the dataset plan")
            for rank, probe in enumerate(search.second, 1):
                choice = choices[probe.position]
                key = row["seed"], choice.index
                observed.append(key)
                trace = _audit_label(inventory[key], row, choice, rank, probe, comparison, reproduction)
                if trace is not None:
                    traces.add(trace)
        if list(inventory) != observed or part["summary"] != _summary(labels):
            raise ValueError("the promotion inventory or independent win/loss pair recount differs")
        count += len(labels)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent winning trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "pause_labels_exact_reconstructed": count, "winning_traces_exact_replayed": len(traces),
            "byte_identical_files": 1 + len(PARTITIONS) + len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, nargs=2, metavar=("FIT_FINALISTS", "REVIEW_FINALISTS"))
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(*args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"four-finalist label build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
