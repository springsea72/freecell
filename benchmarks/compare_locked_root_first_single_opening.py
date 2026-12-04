"""Replay the incumbent and the locked root-first single-opening policy on 50 new deals."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_root_first_single_opening_gates as study
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from solver import FoundationStats, solve, solve_with_continuation


paired = study.paired
DEALS = paired.RESERVED
INCUMBENT, CANDIDATE = "incumbent", "locked"
METHOD = "4100_supervised_value"
ROOT_CAP, SELECTOR = study.METHODS[METHOD]
OPENING_CAP = paired.TOTAL - ROOT_CAP
SETTINGS = {
    "methods": [INCUMBENT, CANDIDATE], "locked_method": METHOD, "total_nodes_per_arm": paired.TOTAL,
    "first_stage_nodes": FIRST_STAGE_NODES, "root_checkpoint": ROOT_CAP, "single_opening_nodes": OPENING_CAP,
    "initial_tail_window": paired.holdout.WINDOW, "shortlist_width": paired.OPENING_CANDIDATE_LIMIT,
    "qualification": "retain_every_incumbent_win_and_add_at_least_one_on_all_50_independent_deals",
}


def _restore(data, width, torch):
    weight, center, scale = (data[key] for key in ("weight", "center", "scale"))
    bias = data["bias"]
    if (any(len(row) != width for row in (weight, center, scale))
            or any(type(value) not in (int, float) or not isfinite(value) for value in [*weight, *center, *scale, bias])
            or not all(value > 0 for value in scale)):
        raise ValueError("invalid coefficients or normalization in the locked readout")
    head = torch.nn.Linear(width, 1)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([weight], dtype=torch.float32))
        head.bias.copy_(torch.tensor([bias], dtype=torch.float32))
    return head.eval(), torch.tensor(center, dtype=torch.float32), torch.tensor(scale, dtype=torch.float32)


def _inputs(proof, target):
    source, report, refs = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    training_proof, _ = read_file_reference(source, report["inputs"]["verified_single_opening_labels"]["verification"])
    rows, groups, ranges, _, _, runtime, _, excluded, _ = study._inputs(training_proof, target)
    artifact, raw = read_file_reference(source, report["inputs"][study.READOUTS])
    exported = json.loads(raw)
    lock = exported["locked"]
    training = [row["seed"] for row in rows]
    held = [row for block in report["blocks"] for row in block["cases"]]
    summary = study._summary(held)
    blocked = {seed for low, high in ranges for seed in range(low, high + 1)} | set(excluded)
    if (report["settings"] != study.SETTINGS or lock["method"] != METHOD or report["locked"] != METHOD
            or report["qualified"] != [METHOD] or summary != report["summary"]
            or not summary[METHOD]["added"] or summary[METHOD]["lost"] or report["reserved_validation_deals"] != DEALS
            or report["excluded_observation_deals"] != excluded or lock["training_deals"] != training
            or training != [row["seed"] for row in held] or report["incumbent_wins"] != [row["seed"] for row in rows if row["incumbent"]]
            or len(DEALS) != 50 or DEALS != list(range(12551, 12601)) or blocked.intersection(DEALS)
            or receipt["locked"] != METHOD or not receipt["byte_identical_reproduction"]
            or receipt["outer_blocks_reproduced"] != len(groups) or receipt["held_out_deals_reproduced"] != len(training)
            or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected the verified locked single-opening policy and its independent reservation")
    for group, fold in zip(groups, exported["folds"], strict=True):
        seeds = [row["seed"] for row in group]
        if fold["held_out_deals"] != seeds or set(fold["training_deals"]) != set(training).difference(seeds):
            raise ValueError("the archived fit partition differs from the verified six held-out cohorts")
    route_window = runtime[0].input_paths[1]
    manifest, data = read_file_reference(route_window, json.loads(route_window.read_bytes())["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, data, set(DEALS))
    _, (value, torch, _), _ = runtime
    width = value.model.state_value.in_features
    if set(lock["opening"]) != {str(ROOT_CAP)} or set(lock["gates"]) != {METHOD}:
        raise ValueError("the lock must contain the selected opening and its fitted gate")
    gate = lock["gates"][METHOD]
    cutoff = gate["margin"]
    if type(cutoff) not in (int, float) or not isfinite(cutoff):
        raise ValueError("the qualified lock must have a finite gate threshold")
    fits = (_restore(lock["opening"][str(ROOT_CAP)], width + 3, torch), _restore(gate, width + 8, torch), cutoff)
    return runtime, fits, excluded, {"verified_locked_candidate": refs, "locked_readouts": _reference(artifact, raw, target),
                                    "frozen_manifest": _reference(manifest, data, target)}


def _root_result(seed, terminal, route, limit, output):
    outcome = paired.collection._head(terminal)
    if terminal.solved:
        outcome["trace"] = paired._arm(seed, terminal, output, f"root_{limit}.json", limit, INITIAL_DEPTH)["trace"]
    return {"route": route, "allocated": limit, "expanded": terminal.expanded_nodes, "outcome": outcome}


def _audit_root(board, seed, cap, result, snapshot):
    cold_stats, cold_pauses = FoundationStats(), []
    cold, _ = solve_with_continuation(board, cap, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=cold_stats,
                                      on_pause=cold_pauses.append)
    expected = study.reader._pause_record(seed, cold, cold_stats, cold_pauses[0]) if cold_pauses else None
    if cold != result or snapshot != expected or len(cold_pauses) > 1:
        raise ValueError("an independently capped root search changed its result or pending frontier")


def _trial(seed, method, runtime, fits, output, *, audit, model_trial=None):
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    frontier_limit = study.reader.COUNT
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                           on_pause=pauses.append, pause_frontier_limit=frontier_limit)
    if len(pauses) != int(queue is not None):
        raise ValueError("the original first-stage pause differs from its retained queue")
    snapshot = study.reader._pause_record(seed, first, stats, pauses[0]) if pauses else None
    if audit:
        _audit_root(board, seed, FIRST_STAGE_NODES, first, snapshot)
    stage = {"outcome": paired.collection._head(first), "peak_cards": stats.peak_cards,
             "first_peak_expansion": stats.first_peak_expansion}
    if queue is None:
        return {"first_stage": stage, "initial_route": paired.FIRST, **_root_result(seed, first, paired.FIRST, FIRST_STAGE_NODES, output)}
    if not tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=paired.holdout.WINDOW):
        choices = paired.promotion._choices(seed, runtime)
        if model_trial is None:
            search = paired.first_probe._probe(choices, runtime)
            trial = paired._model_arm(seed, search, choices, first, output, {}, audit=audit)
        else:
            trial = model_trial(seed, choices, first, stats)
        return {"first_stage": stage, "initial_route": paired.MODEL, "route": paired.MODEL, **trial}
    arm = {"first_stage": stage, "initial_route": paired.ROOT}
    if method == CANDIDATE:
        pauses.clear()
        root = queue.resume(ROOT_CAP, on_pause=pauses.append, pause_frontier_limit=frontier_limit)
        if len(pauses) != int(root.reason == "max_nodes_exceeded"):
            raise ValueError("the lock's checkpoint does not match its retained root queue")
        frontier = study.reader._pause_record(seed, root, stats, pauses[0]) if pauses else None
        if audit:
            _audit_root(board, seed, ROOT_CAP, root, frontier)
        arm["checkpoint"] = {"cap": ROOT_CAP, "outcome": paired.collection._head(root), "frontier": frontier}
        if frontier is None:
            return {**arm, **_root_result(seed, root, study.EARLY, ROOT_CAP, output)}
        choices, entries, vectors = study._unprobed_features(seed, runtime)
        if len(entries) != paired.OPENING_CANDIDATE_LIMIT or len({item["symmetry_class"] for item in entries}) != len(entries):
            raise ValueError("the locked decision requires the verified eight candidate classes")
        opening, gate, cutoff = fits
        _, (_, torch, _), _ = runtime
        by_index = {item["index"]: item for item in entries}
        proposed = study._pick(seed, SELECTOR, by_index, vectors, opening, torch)
        vector = study._gate_features(study._frontier([frontier], runtime)[seed], {"seed": seed, "candidates": entries}, proposed, vectors)
        score = study.prior.base._score_entry(gate, seed, vector, torch)
        arm["decision"] = {"candidates": entries, "proposed": proposed, "score": score, "cutoff": cutoff}
        if score >= cutoff:
            choice = next(choice for choice in choices if choice.index == proposed)
            outcome = study.prior._candidate(seed, choice, OPENING_CAP, output, {}, audit=audit)
            return {**arm, "route": study.OPENING, "selected": proposed, "opening_budget": OPENING_CAP,
                    "allocated": ROOT_CAP + OPENING_CAP, "expanded": root.expanded_nodes + outcome["expanded_nodes"], "outcome": outcome}
    terminal = queue.resume(paired.TOTAL, on_pause=None)
    if audit and solve(board, paired.TOTAL, INITIAL_DEPTH, collapse_symmetries=True) != terminal:
        raise ValueError("cold root search differs from its resumed 5,000-node route")
    return {**arm, **_root_result(seed, terminal, study.ROOT, paired.TOTAL, output)}


def _case(seed, runtime, fits, output, *, audit):
    methods = {name: _trial(seed, name, runtime, fits, output, audit=audit) for name in (INCUMBENT, CANDIDATE)}
    first, other = methods[INCUMBENT], methods[CANDIDATE]
    for trial in methods.values():
        if not 0 <= trial["expanded"] <= trial["allocated"] <= paired.TOTAL:
            raise ValueError("a paired arm exceeded the full-deal budget")
    if first["first_stage"] != other["first_stage"] or first["initial_route"] != other["initial_route"]:
        raise ValueError("the lock changed the incumbent initial search or route")
    if first["initial_route"] != paired.ROOT and first != other:
        raise ValueError("an unaffected route differed between the paired runs")
    if first["initial_route"] == paired.ROOT and other["route"] != study.OPENING:
        baseline, locked = (trial["outcome"] for trial in (first, other))
        if {k: v for k, v in baseline.items() if k != "trace"} != {k: v for k, v in locked.items() if k != "trace"}:
            raise ValueError("the earlier checkpoint or abstention changed the incumbent root result")
        if baseline["solved"]:
            target = output / "comparison.json"
            paths = [json.loads(read_file_reference(target, outcome["trace"])[1]) for outcome in (baseline, locked)]
            if paths[0]["moves"] != paths[1]["moves"]:
                raise ValueError("an unchanged root route produced different winning moves")
    return {"seed": seed, "methods": methods}


def _summary(rows):
    wins = {name: [row["seed"] for row in rows if row["methods"][name]["outcome"]["solved"]] for name in (INCUMBENT, CANDIDATE)}
    added, lost = sorted(set(wins[CANDIDATE]) - set(wins[INCUMBENT])), sorted(set(wins[INCUMBENT]) - set(wins[CANDIDATE]))
    expanded = {name: sum(row["methods"][name]["expanded"] for row in rows) for name in wins}
    routes = {name: dict(Counter(row["methods"][name]["route"] for row in rows)) for name in wins}
    return {"wins": wins, "routes": routes, "expanded_nodes": expanded, "expanded_delta": expanded[CANDIDATE] - expanded[INCUMBENT],
            "root_gate_scores": [row["seed"] for row in rows if "decision" in row["methods"][CANDIDATE]],
            "switched": [row["seed"] for row in rows if row["methods"][CANDIDATE]["route"] == study.OPENING],
            "added": added, "lost": lost, "qualifies": bool(added and not lost)}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    runtime, fits, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    cases = []
    for seed in DEALS:
        try:
            cases.append(_case(seed, runtime, fits, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        if len(cases) % 10 == 0:
            print(f"replayed both locked-holdout arms on {len(cases)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "deals": DEALS, "excluded_observation_deals": excluded,
            "summary": _summary(cases), "cases": cases}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical locked-holdout reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_locked_candidate"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for root in (primary.parent, duplicate.parent):
            if traces != {path.relative_to(root) for path in (root / "traces").rglob("*.json")}:
                raise ValueError("the independent winning trace inventories differ")
        for name in (Path(primary.name), *sorted(traces)):
            main = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent holdout reproduction differs for {name}")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "full_game_arms_reproduced": 2 * len(report["cases"]), "winning_traces_reproduced": len(traces),
            "gate_scores_reproduced": len(report["summary"]["root_gate_scores"]), "switches_reproduced": len(report["summary"]["switched"]),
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
        print(f"locked single-opening holdout failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
