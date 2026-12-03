"""Build fixed two-finalist pause supervision on 8101–8300."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_four_finalist_pause_labels as labels
from benchmarks import compare_paused_initial_routes as routes
from benchmarks import compare_paused_route_values as source_values
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_holdout import _capture_candidate
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes
from solver import DEFAULT_SEARCH_PRIORITY


PARTITIONS = ("fit", "review")
FIT_END = 8250
PROBE_OVERHEAD = (OPENING_CANDIDATE_LIMIT - ADVANCE) * FIRST_PROBE_NODES + (ADVANCE - 1) * SECOND_PROBE_NODES
CAP = FALLBACK_NODES - PROBE_OVERHEAD
DEALS, RESERVED = source_values.DEALS, source_values.RESERVED
SETTINGS = {"first_score": FROZEN, "final_score": FROZEN, "probe_caps": [FIRST_PROBE_NODES, SECOND_PROBE_NODES],
            "finalists": ADVANCE, "selected_cap": CAP, "branch_nodes": FALLBACK_NODES, "depth": PROBE_DEPTH,
            "search_priority": DEFAULT_SEARCH_PRIORITY, "collapse_symmetries": True, "partitions": list(PARTITIONS),
            "fit_last_seed": FIT_END}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    queue_proof, _ = read_file_reference(source, report["inputs"]["queue_signal_review"]["verification"])
    routing, paused, finished, refs = source_values._inputs(queue_proof, source)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != source_values.SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["completed_first_stages"] != finished
            or report["summary"] != source_values._summaries(rows, finished) or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["paired_pauses_reproduced"] != len(paused)
            or receipt["new_routes_reproduced"] != sum(len(row["measured_routes"]) for row in rows)):
        raise ValueError("expected the verified paired route scores and unused reserved deals")
    groups = {name: [] for name in PARTITIONS}
    for (seed, control, known), row in zip(paused, rows, strict=True):
        if row["seed"] != seed or row["actual_window_route"] != control or set(row["routes"]) != set(routes.ROUTES):
            raise ValueError("the route-value report changed the paused deal inventory")
        route = routes.MODEL
        model = row["routes"][route]
        if route in known:
            owner, observed = known[route]
            expected = dict(observed)
            if "winning_path" in observed:
                expected["winning_path"] = _reference(*read_file_reference(owner, observed["winning_path"]), source)
            if model != expected or route in row["measured_routes"]:
                raise ValueError("the measured model route differs from the original branch archive")
        elif route not in row["measured_routes"]:
            raise ValueError("a model route is missing its paired search evidence")
        outcome, probes = model["outcome"], model["probes"]
        if (outcome["opening_probe_phase"], outcome["node_limit"], outcome["selected_opening_nodes"],
                outcome["opening_nodes_allocated"], len(probes["second_attempts"])) != ("continuation", CAP, CAP, FALLBACK_NODES, ADVANCE):
            raise ValueError("the model route did not use the fixed two-finalist schedule")
        groups["fit" if seed <= FIT_END else "review"].append((seed, model))
    fit, review = ({seed for seed, _ in groups[name]} for name in PARTITIONS)
    if (not fit or not review or len(fit) + len(review) != len(paused) or fit.intersection(review)
            or (fit | review).intersection(RESERVED)):
        raise ValueError("the label partitions are empty, overlapping or include reserved deals")
    return source, routing, groups, {"paired_route_values": evidence}


def _plan(seed, routing, model):
    board = FreeCellGame(seed=seed)
    live, (choices, search) = _capture_candidate(board, routing, search_opening_probes, should_continue=routes.DECISIONS[routes.MODEL])
    stage = splits._first_stage(live.first, live.peak_foundation_cards, live.first_peak_expansion)
    probes = splits._describe_probes(choices, search)
    outcome = splits._opening_outcome(live.opening_branch, live.first.expanded_nodes)
    if (stage != model["first_stage"] or live.first.expanded_nodes != model["first_stage_expanded_nodes"]
            or probes != model["probes"] or outcome != model["outcome"] or len(search.second) != ADVANCE
            or any(probe.pending is None for probe in search.second)):
        raise ValueError("the live 50-node pauses or terminal outcome differ from the archived actual queues")
    return choices, search, {"seed": seed, "first_stage_expanded_nodes": live.first.expanded_nodes,
                             "first_stage": stage, **probes, "selected_outcome": outcome}


def _check_selected(source, model, search, label, output):
    outcome = label["outcome"]
    _check_result(search.result, outcome)
    if outcome["solved"]:
        _, archived = read_file_reference(source, model["winning_path"])
        _, recorded = read_file_reference(output / "comparison.json", outcome["trace"])
        if archived != recorded:
            raise ValueError("the selected finalist's winning path differs from its archived byte sequence")


def _case(source, seed, model, routing, output):
    choices, search, row = _plan(seed, routing, model)
    gathered = []
    for rank, probe in enumerate(search.second, 1):
        choice = choices[probe.position]
        measured = labels._pause_result(choice.board, staged=True, second_nodes=SECOND_PROBE_NODES, cap=CAP)
        outcome = _result(measured[-1], output / labels._trace(seed, choice.index), output, seed, CAP, PROBE_DEPTH,
                          prefix=(choice.move,))
        label = labels._label(seed, choice, rank, probe, measured, outcome)
        if choice.index == row["selected_index"]:
            _check_selected(source, model, search, label, output)
        gathered.append(label)
    return row, gathered


def run(verification, output):
    output = output.resolve()
    source, routing, groups, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    partitions = {}
    for name, cases in groups.items():
        rows, samples = [], []
        for seed, model in cases:
            try:
                row, gathered = _case(source, seed, model, routing, output)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            rows.append(row)
            samples.extend(gathered)
            if len(rows) % 10 == 0 or len(rows) == len(cases):
                print(f"labeled {len(rows)}/{len(cases)} {name} deals", file=sys.stderr, flush=True)
        path = output / f"{name}_finalist_pauses.jsonl"
        write_jsonl(path, samples)
        partitions[name] = {"deals": [row["seed"] for row in rows], "cases": rows,
                            "summary": labels._summary(samples), "labels": _reference(path, path.read_bytes(), output / "comparison.json")}
    return {"inputs": refs, "settings": SETTINGS, "source_deals": DEALS, "reserved_validation_deals": RESERVED, "partitions": partitions}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical two-finalist dataset reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["paired_route_values"]["verification"])
    source, routing, groups, refs = _inputs(proof, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or set(report["partitions"]) != set(PARTITIONS)):
        raise ValueError("the label settings, partitions or protected reservation changed")
    traces, count = set(), 0
    for name, cases in groups.items():
        part = report["partitions"][name]
        data, payload = read_file_reference(comparison, part["labels"])
        copy, copy_payload = read_file_reference(reproduction, part["labels"])
        if data.resolve() != (comparison.parent / f"{name}_finalist_pauses.jsonl").resolve() or same_file_path(data, copy) or payload != copy_payload:
            raise ValueError("the separate physical datasets do not match their reproduction")
        samples = list(iter_jsonl(data, expected_sha256=part["labels"]["sha256"]))
        inventory = {(label["seed"], label["index"]): label for label in samples}
        if len(inventory) != len(samples) or part["deals"] != [seed for seed, _ in cases]:
            raise ValueError("a label duplicates a coordinate or crosses its fixed deal partition")
        observed = []
        for (seed, model), row in zip(cases, part["cases"], strict=True):
            choices, search, rebuilt = _plan(seed, routing, model)
            if rebuilt != row:
                raise ValueError("the frozen model probes did not reproduce the paired dataset plan")
            for rank, probe in enumerate(search.second, 1):
                choice = choices[probe.position]
                key = seed, choice.index
                observed.append(key)
                label = inventory[key]
                trace = labels._audit_label(label, row, choice, rank, probe, comparison, reproduction,
                                            second_nodes=SECOND_PROBE_NODES, cap=CAP)
                if trace is not None:
                    traces.add(trace)
                if choice.index == row["selected_index"]:
                    _check_selected(source, model, search, label, comparison.parent)
        if list(inventory) != observed or part["summary"] != labels._summary(samples):
            raise ValueError("the ordered promotion inventory or same-deal pair count differs")
        count += len(samples)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent winning trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "pause_labels_exact_reconstructed": count, "archived_model_trials_reproduced": sum(map(len, groups.values())),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": 1 + len(PARTITIONS) + len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified paired route value comparison")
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
        print(f"two-finalist label build failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
