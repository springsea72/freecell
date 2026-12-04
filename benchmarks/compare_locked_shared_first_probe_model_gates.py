"""Replay the locked shared first-probe gate on its 50 reserved deals."""

import argparse
from collections import Counter
from functools import partial
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_locked_root_first_single_opening as holdout
from benchmarks import compare_shared_first_probe_model_gates as study
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, paused_opening_node
from solver import solve_with_continuation
from trace_io import move_to_dict, trace_search_start_step, verify_trace


paired = study.paired
DEALS = study.previous.labels.RESERVED
INCUMBENT, LOCKED = "incumbent", "locked"
METHOD = study.FROZEN
SETTINGS = {
    "methods": [INCUMBENT, LOCKED], "locked_method": METHOD,
    "whole_game_limit": paired.TOTAL, "first_stage_limit": FIRST_STAGE_NODES,
    "initial_tail_window": paired.holdout.WINDOW, "shortlist_width": OPENING_CANDIDATE_LIMIT,
    "first_probe": FIRST_PROBE_NODES, "shared_charge": study.CHARGE, "shared_opening_limit": study.CAP,
    "qualification": "retain_every_incumbent_win_and_add_at_least_one_on_all_50_independent_deals",
}


def _inputs(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    verified = json.loads(proof.read_bytes())
    earlier_proof, _ = read_file_reference(source, report["inputs"]["verified_pre_probe_gates"]["verification"])
    rows, groups, runtime, _, excluded, _ = study._inputs(earlier_proof, target)
    readouts, raw = read_file_reference(source, report["inputs"][study.previous.READOUTS])
    fitted = json.loads(raw)
    lock = fitted["locked"]
    train = [row["seed"] for row in rows]
    held = [case for block in report["blocks"] for case in block["cases"]]
    wins = study._summary(held)
    blocked_ranges = {seed for block in groups for seed in range(block["first_seed"], block["last_seed"] + 1)}
    if (report["settings"] != study.SETTINGS or report["locked"] != METHOD or verified["locked"] != METHOD
            or not verified["byte_identical_reproduction"] or verified["reserved_or_observed_deals_used_for_training"] is not False
            or verified["held_out_model_routes_reproduced"] != len(train) or verified["outer_blocks_reproduced"] != len(groups)
            or train != [case["seed"] for case in held] or len(train) != len(set(train))
            or report["summary"] != wins or METHOD not in report["qualified"] or not wins[METHOD]["added"] or wins[METHOD]["lost"]
            or report["reserved_validation_deals"] != DEALS or DEALS != list(range(12651, 12701))
            or report["excluded_observation_deals"] != excluded or set(DEALS).intersection(blocked_ranges | set(excluded))
            or lock["method"] != METHOD or lock["training_deals"] != train or lock["opening"] is not None
            or set(lock["gates"]) != {METHOD}):
        raise ValueError("expected the verified frozen-value lock and its separate 50-deal reservation")
    for group, fold in zip(groups, fitted["folds"], strict=True):
        expected = group["training_deals"]
        if fold["held_out_deals"] != expected or sorted(fold["training_deals"]) != sorted(set(train) - set(expected)):
            raise ValueError("the lock references a different historical holdout partition")
    route_window = runtime[0].input_paths[1]
    manifest, payload = read_file_reference(route_window, json.loads(route_window.read_bytes())["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, payload, set(DEALS))
    gate = lock["gates"][METHOD]
    cutoff = gate["margin"]
    if type(cutoff) not in (int, float) or not isfinite(cutoff):
        raise ValueError("the locked threshold must be finite")
    _, (_, torch, _), _ = runtime
    return runtime, (holdout._restore(gate, 8, torch), cutoff), excluded, {
        "verified_locked_candidate": evidence, "locked_readouts": _reference(readouts, raw, target),
        "frozen_manifest": _reference(manifest, payload, target),
    }


def _probe_record(probes, choices, *, audit):
    attempts = []
    for probe, choice in zip(probes, choices[:len(probes)], strict=True):
        if audit:
            pauses = []
            result, _ = solve_with_continuation(choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True,
                                                on_pause=pauses.append, pause_frontier_limit=1)
            if result != probe.result or paused_opening_node(result, pauses) != (probe.pending, probe.source):
                raise ValueError("the shared first probe differs from its independent queue and pending state")
        attempts.append({"index": choice.index, "position": probe.position + 1, "move": move_to_dict(choice.move),
                         "symmetry_class": choice.symmetry_class, "score": probe.value, "source": probe.source,
                         "node_id": probe.pending.node_id if probe.pending is not None else None,
                         "outcome": paired.collection._head(probe.result)})
    return {"allocated": len(probes) * FIRST_PROBE_NODES,
            "expanded": sum(probe.result.expanded_nodes for probe in probes), "attempts": attempts}


def _model_trial(seed, choices, first, stats, *, runtime, output, gate, audit):
    decision = None
    _, (_, torch, _), _ = runtime

    def choose(probes, spent, expanded):
        nonlocal decision
        if gate is None or len(probes) != OPENING_CANDIDATE_LIMIT or any(probe.pending is None for probe in probes):
            return None
        if spent != study.CHARGE or expanded != sum(probe.result.expanded_nodes for probe in probes):
            raise ValueError("the live shared checkpoint must charge all first probes")
        scores = [probe.value for probe in probes]
        position = study._rank(scores)[0]
        root_stats = [(first.expanded_nodes - stats.first_peak_expansion) / FIRST_STAGE_NODES, (stats.peak_cards or 0) / 52]
        features = study._gate_features({"frozen": scores, "root_stats": root_stats}, {"position": position})
        head, cutoff = gate
        score = study.earlier.prior.base._score_entry(head, seed, features, torch)
        switched = score >= cutoff
        decision = {"index": choices[position].index, "position": position + 1, "features": features,
                    "score": score, "cutoff": cutoff, "switched": switched}
        return position if switched else None

    search = paired.first_probe._probe(choices, runtime, select_after_first_probe=choose if gate is not None else None)
    prefix = _probe_record(search.first, choices, audit=audit and gate is not None)
    if gate is not None and len(search.first) == OPENING_CANDIDATE_LIMIT and all(p.pending is not None for p in search.first):
        if decision is None:
            raise ValueError("the locked gate did not score an eligible shared prefix")
    payload = paired._model_arm(seed, search, choices, first, output, {}, audit=audit)
    switched = decision is not None and decision["switched"]
    if switched:
        other_expanded = prefix["expanded"] - search.first[search.chosen].result.expanded_nodes
        if (payload["phase"] != "first_probe_continuation" or payload["finalists"] or payload["selected"] != decision["index"]
                or payload["terminal_cap"] != study.CAP or payload["allocated"] != paired.TOTAL
                or payload["expanded"] != first.expanded_nodes + other_expanded + search.result.expanded_nodes):
            raise ValueError("the locked route did not resume the live first-probe queue with the exact balance")
    return {**payload, "route": study.earlier.OPENING if switched else paired.MODEL, "shared_probe": prefix, "decision": decision}


def _case(seed, runtime, gate, output, *, audit):
    policy = partial(_model_trial, runtime=runtime, output=output, audit=audit)
    results = {method: holdout._trial(seed, holdout.INCUMBENT, runtime, None, output, audit=audit,
                                     model_trial=partial(policy, gate=fit))
               for method, fit in ((INCUMBENT, None), (LOCKED, gate))}
    control, locked = results[INCUMBENT], results[LOCKED]
    if any(not 0 <= arm["expanded"] <= arm["allocated"] <= paired.TOTAL for arm in results.values()):
        raise ValueError("an arm exceeded the whole-game limit")
    if any(control.get(key) != locked.get(key) for key in ("initial_route", "first_stage", "shared_probe")):
        raise ValueError("the locked policy changed the initial route or the shared probe")
    if locked["route"] != study.earlier.OPENING and (
        {key: value for key, value in control.items() if key != "decision"}
        != {key: value for key, value in locked.items() if key != "decision"}
    ):
        raise ValueError("a deal that kept its incumbent route changed its search result")
    return {"seed": seed, "methods": results}


def _summary(rows):
    wins = {method: [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]]
            for method in (INCUMBENT, LOCKED)}
    added = sorted(set(wins[LOCKED]) - set(wins[INCUMBENT]))
    lost = sorted(set(wins[INCUMBENT]) - set(wins[LOCKED]))
    model = [row for row in rows if row["methods"][INCUMBENT]["initial_route"] == paired.MODEL]
    entered = [row["seed"] for row in model if row["methods"][LOCKED]["decision"] is not None]
    switched = [row["seed"] for row in model if row["methods"][LOCKED]["route"] == study.earlier.OPENING]
    expanded = {method: sum(row["methods"][method]["expanded"] for row in rows) for method in wins}
    groups = {}
    for name, deals in (("switched", set(switched)), ("kept", {row["seed"] for row in rows} - set(switched))):
        groups[name] = {method: sum(row["methods"][method]["expanded"] for row in rows if row["seed"] in deals) for method in wins}
    return {"wins": wins, "added": added, "lost": lost, "qualifies": bool(added and not lost),
            "routes": {method: dict(Counter(row["methods"][method]["route"] for row in rows)) for method in wins},
            "model_deals": [row["seed"] for row in model], "gate_scored": entered, "switched": switched,
            "expanded_nodes": expanded, "expanded_delta": expanded[LOCKED] - expanded[INCUMBENT],
            "expanded_nodes_by_switch": groups}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    runtime, gate, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    cases = []
    for seed in DEALS:
        try:
            cases.append(_case(seed, runtime, gate, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        if len(cases) % 10 == 0:
            print(f"compared both routes on {len(cases)}/{len(DEALS)} reserved deals", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "deals": DEALS, "cases": cases,
            "excluded_observation_deals": sorted(set(excluded) | set(DEALS)), "summary": _summary(cases)}


def _winning_traces(report, target):
    paths = set()
    for row in report["cases"]:
        for arm in row["methods"].values():
            outcome = arm["outcome"]
            if outcome["solved"] != ("trace" in outcome):
                raise ValueError("each solved arm must have an archived winning trace")
            if not outcome["solved"]:
                continue
            path, raw = read_file_reference(target, outcome["trace"])
            trace = json.loads(raw)
            is_opening = arm["route"] in (paired.MODEL, study.earlier.OPENING)
            cap = arm["terminal_cap"] if is_opening else arm["allocated"]
            if (trace["seed"] != row["seed"] or trace["max_nodes"] != cap
                    or trace_search_start_step(trace, len(trace["moves"])) != int(is_opening)):
                raise ValueError("a winning trace does not match its deal, start, or limit")
            if is_opening:
                selected = [item["move"] for item in arm["shared_probe"]["attempts"] if item["index"] == arm["selected"]]
                if len(selected) != 1 or selected != trace["moves"][:1]:
                    raise ValueError("the archived trace starts with a different opening")
            if path not in paths and not verify_trace(trace):
                raise ValueError("an archived winning trace is not a valid solution")
            paths.add(path)
    return {path.relative_to(target.parent) for path in paths}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical 50-deal comparisons")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_locked_candidate"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        generated = output / primary.name
        write_json(generated, report)
        traces = _winning_traces(report, generated)
        for root in (primary.parent, duplicate.parent, output):
            if traces != {path.relative_to(root) for path in (root / "traces").rglob("*.json")}:
                raise ValueError("the independently reproduced winning trace inventories differ")
        for name in (Path(primary.name), *sorted(traces)):
            original = primary.parent / name
            replayed = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(original, replayed) or original.read_bytes() != replayed.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent cold reproduction changed {name}")
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "deals_reproduced": len(report["cases"]), "full_game_arms_reproduced": 2 * len(report["cases"]),
            "first_probes_cold_checked": sum(len(row["methods"][LOCKED].get("shared_probe", {}).get("attempts", []))
                                             for row in report["cases"]),
            "winning_traces_reproduced": len(traces), "gate_scores_reproduced": len(summary["gate_scored"]),
            "switches_reproduced": len(summary["switched"]), "qualifies": summary["qualifies"],
            "training_reservation_disjointness_verified": True, "locked_readouts_used_without_refitting": True}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = primary, _run(args.verification.resolve(), output)
        else:
            duplicate = args.compare_to.resolve()
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, duplicate)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, duplicate, target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"locked shared first-probe holdout failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
