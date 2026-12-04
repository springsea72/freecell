"""Evaluate the locked terminal readout on 50 new deals without refitting."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_backup_holdout as backup
from benchmarks import compare_fixed_panel_terminal_readouts as fixed
from benchmarks import compare_routed_initial_budget_splits as trials
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation


DEALS = list(range(12001, 12051))
CONTROL, CANDIDATE = fixed.CONTROL, "all_openings_agreement"
METHODS = (CONTROL, CANDIDATE)
TOTAL = FIRST_STAGE_NODES + FALLBACK_NODES
WINDOW = fixed.inventory.peak.WINDOW
SETTINGS = {
    "methods": list(METHODS), "first_stage_nodes": FIRST_STAGE_NODES, "total_nodes_per_arm": TOTAL,
    "route_window": WINDOW, "shortlist_width": OPENING_CANDIDATE_LIMIT,
    "finalists": fixed.collection.SETTINGS["finalists"], "first_probe_nodes": FIRST_PROBE_NODES,
    "terminal_readout_stages": list(map(int, fixed.STAGES)), "terminal_cap_with_full_panel": fixed.CAP,
    "qualification": fixed.SETTINGS["qualification"],
}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    training_proof, _ = read_file_reference(source, report["inputs"]["verified_terminal_training"]["verification"])
    _, records, _, _, runtime, reserved, _, _ = fixed._inputs(training_proof, source)
    path, raw = read_file_reference(source, report["inputs"]["readouts"])
    lock = json.loads(raw)["locked_independent_candidate"]
    rows = [row for block in report["blocks"] for row in block["cases"]]
    candidate = fixed._summary(rows)[CANDIDATE]
    old_scope = {seed for block in fixed.BLOCKS for seed in block}
    if (report["settings"] != fixed.SETTINGS or not report["locked_candidate"] or report["selected"] != CANDIDATE
            or report["eligible_for_independent_evaluation"] != [CANDIDATE] or not candidate["added"] or candidate["lost"]
            or candidate != report["summary"][CANDIDATE] or lock["method"] != CANDIDATE
            or list(records) != lock["training_seeds"] or sorted(records) != sorted(row["seed"] for row in rows)
            or not records.keys() <= old_scope or report["excluded_observation_deals"] != reserved
            or receipt["observation_deals_used"] is not False or not receipt["byte_identical_reproduction"]
            or receipt["held_out_blocks_reproduced"] != len(fixed.BLOCKS) or receipt["held_out_deals_reproduced"] != len(rows)
            or DEALS[0] != max(old_scope) + 1 or set(DEALS) & (old_scope | set(reserved))):
        raise ValueError("expected the verified lock and an independent 50-deal batch after all five training blocks")
    window = runtime[0].input_paths[1]
    manifest, data = read_file_reference(window, json.loads(window.read_bytes())["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, data, set(DEALS))
    value, torch, _ = runtime[1]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if set(lock["weights"]) != set(fixed.STAGES):
        raise ValueError("the lock does not contain both terminal readouts")
    readouts = []
    for stage in fixed.STAGES:
        weights = lock["weights"][stage]
        if (len(weights["weight"]) != value.model.state_value.in_features
                or not all(map(isfinite, [*weights["weight"], weights["bias"]]))):
            raise ValueError(f"invalid locked coefficients at {stage} nodes")
        readouts.append((torch.tensor([weights["weight"]], dtype=torch.float32),
                         torch.tensor([weights["bias"]], dtype=torch.float32)))
    return runtime, readouts, reserved, {"verified_candidate": reference, "locked_readouts": _reference(path, raw, target),
                                        "frozen_manifest": _reference(manifest, data, target)}


def _decision(choices, paused, runtime, readouts, *, audit):
    _, (value, torch, _), incumbent_head = runtime
    late = [probe for probe in paused.second if probe.pending is not None]
    earlier = {probe.position: probe for probe in paused.intermediate}
    early = [earlier[probe.position] for probe in late]
    if audit:
        for first, last in zip(early, late, strict=True):
            observations, _ = fixed.collection.snapshots._measure_pauses(
                choices[last.position].board, fixed=True, stages=tuple(map(int, fixed.STAGES)), cap=None,
            )
            if observations != [(probe.pending, probe.source, probe.result) for probe in (first, last)]:
                raise ValueError("independently capped terminal pause changed")
    positions = [probe.position for probe in late]
    pending_early, pending_late = ([probe.pending for probe in probes] for probes in (early, late))
    current = (score_pending_openings_with_readout(pending_early, value, torch, incumbent_head),
               score_pending_openings(pending_late, value, torch))
    fitted = [score_pending_openings_with_readout(nodes, value, torch, head)
              for nodes, head in zip((pending_early, pending_late), readouts, strict=True)]
    scores = fixed._scores(positions, current, {"all_openings": fitted})

    def winner(vector):
        return max(zip(positions, vector, strict=True), key=lambda pair: (pair[1], -pair[0]))[0]

    selections = {name: winner(scores[name]) for name in METHODS}
    if (selections[CONTROL] != paused.chosen or scores[CONTROL] != [probe.value for probe in late]
            or set(positions) != paused.finalist_continuations.keys()):
        raise ValueError("the incumbent selection does not match the live terminal ranking")
    return selections, {"pending": [choices[position].index for position in positions],
                        "current_joint": scores[CONTROL], "fitted_40": fitted[0], "fitted_120": fitted[1],
                        "fitted_first_choices": [choices[winner(vector)].index for vector in fitted]}


def _branch(seed, method, runtime, readouts, first, *, audit):
    choices = fixed.collection.correction.promotion._choices(seed, runtime)
    paused = fixed.inventory.first_probe._probe(choices, runtime, pause_at_finalists=True)
    probes = backup._probe_record(choices, paused)
    if (len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(choices)
            or len(paused.second) > SETTINGS["finalists"] or not paused.expanded <= paused.spent <= FALLBACK_NODES):
        raise ValueError("the standard opening probes exceeded the shortlist, promotion or budget")
    chosen, terminal, limit, phase = paused.chosen, paused.result, paused.limit, paused.phase
    spent, expanded = paused.spent, paused.expanded
    decision = None
    if phase == "finalist_pause":
        selected, decision = _decision(choices, paused, runtime, readouts, audit=audit)
        chosen = selected[method]
        limit += FALLBACK_NODES - spent
        terminal = paused.finalist_continuations[chosen].resume(limit, on_pause=None)
        expanded += terminal.expanded_nodes - next(probe.result.expanded_nodes for probe in paused.second if probe.position == chosen)
        spent, phase = FALLBACK_NODES, "continuation"
        if len(paused.second) == SETTINGS["finalists"] and limit != fixed.CAP:
            raise ValueError("the complete three-finalist panel changed the terminal budget")
    choice = choices[chosen] if chosen is not None else None
    if audit:
        if terminal is not None and solve(choice.board, limit, PROBE_DEPTH, collapse_symmetries=True) != terminal:
            raise ValueError("independent capped opening differs from the selected queue")
        if method == CONTROL:
            ordinary = fixed.inventory.first_probe._probe(choices, runtime)
            if ((ordinary.phase, ordinary.chosen, ordinary.result, ordinary.limit, ordinary.spent, ordinary.expanded)
                    != (phase, chosen, terminal, limit, spent, expanded) or backup._probe_record(choices, ordinary) != probes):
                raise ValueError("the ordinary joint terminal search differs from the comparator")
    opening = choice.move if choice is not None else None
    total_expanded = first.expanded_nodes + expanded
    outcome = ({"solved": False, "reason": phase, "total_expanded_nodes": total_expanded} if terminal is None
               else trials._outcome(terminal, limit, total_expanded, opening))
    return {"route": fixed.inventory.peak.MODEL, "probes": probes, "decision": decision, "phase": phase,
            "selected": choice.index if choice is not None else None, "allocated": FIRST_STAGE_NODES + spent,
            "outcome": outcome}, terminal, opening


def _trial(seed, method, runtime, readouts, *, audit):
    board, stats = FreeCellGame(seed=seed), FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    first_stage = {"result": fixed.collection._head(first), "peak_cards": stats.peak_cards, "first_peak_expansion": stats.first_peak_expansion}
    if audit:
        independent = FoundationStats()
        if (solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=independent) != first
                or independent != stats):
            raise ValueError("independently capped initial search differs")
    if queue is not None and not tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=WINDOW):
        del queue
        trial, terminal, opening = _branch(seed, method, runtime, readouts, first, audit=audit)
        return {**trial, "first_stage": first_stage}, terminal, opening
    route, limit, terminal = "first_stage", FIRST_STAGE_NODES, first
    if queue is not None:
        route, limit = fixed.inventory.peak.CONTINUE, TOTAL
        terminal = queue.resume(limit, on_pause=None)
        if audit and solve(board, limit, INITIAL_DEPTH, collapse_symmetries=True) != terminal:
            raise ValueError("independent capped root continuation differs")
    return {"route": route, "first_stage": first_stage, "selected": None, "allocated": limit,
            "outcome": trials._outcome(terminal, limit, terminal.expanded_nodes, None)}, terminal, None


def _case(seed, runtime, readouts, output, *, audit):
    methods, paths = {}, []
    for name in METHODS:
        trial, terminal, opening = _trial(seed, name, runtime, readouts, audit=audit)
        if not 0 <= trial["outcome"]["total_expanded_nodes"] <= trial["allocated"] <= TOTAL:
            raise ValueError("an arm exceeded its full-game node budget")
        if trial["outcome"]["solved"]:
            trials._record_path(output, seed, name, trial, terminal, opening, paths)
        methods[name] = trial
    current, candidate = (methods[name] for name in METHODS)
    shared = ("route", "first_stage", "probes", "decision", "phase", "allocated")
    if any(current.get(key) != candidate.get(key) for key in shared):
        raise ValueError("the readout changed routing, promotion, or the full-game allocation")
    if current["selected"] == candidate["selected"] and current != candidate:
        raise ValueError("the same selected queue produced different full-game results")
    return {"seed": seed, "methods": methods}


def _summary(rows):
    wins = {name: [row["seed"] for row in rows if row["methods"][name]["outcome"]["solved"]] for name in METHODS}
    added, lost = sorted(set(wins[CANDIDATE]) - set(wins[CONTROL])), sorted(set(wins[CONTROL]) - set(wins[CANDIDATE]))
    expanded = {name: sum(row["methods"][name]["outcome"]["total_expanded_nodes"] for row in rows) for name in METHODS}
    pairs = [(row["seed"], row["methods"][CONTROL], row["methods"][CANDIDATE]) for row in rows]
    return {"routes": dict(Counter(current["route"] for _, current, _ in pairs)), "wins": wins,
            "terminal_decisions": [seed for seed, current, _ in pairs if current.get("decision") is not None],
            "agreed": [seed for seed, _, trial in pairs if trial.get("decision") is not None
                       and len(set(trial["decision"]["fitted_first_choices"])) == 1],
            "changed": [seed for seed, current, trial in pairs if current["selected"] != trial["selected"]],
            "expanded_nodes": expanded, "expanded_nodes_delta": expanded[CANDIDATE] - expanded[CONTROL],
            "added": added, "lost": lost, "qualifies": bool(added and not lost)}


def _run(proof, output, *, audit=False):
    runtime, readouts, reserved, refs = _inputs(proof, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=audit)
    print("verified the fixed 40/120-node lock and isolated 50 new deals", file=sys.stderr, flush=True)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_case(seed, runtime, readouts, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared both terminal rules on {len(rows)}/{len(DEALS)} independent deals", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "deals": DEALS, "excluded_observation_deals": reserved,
            "summary": _summary(rows), "cases": rows}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical 50-deal reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_candidate"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (primary.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the independent winning trace inventories differ")
        for name in {Path(primary.name), *traces}:
            original = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent search or winning trace changed {name}")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "full_game_arms_reproduced": len(report["cases"]) * len(METHODS),
            "terminal_decisions_reproduced": len(report["summary"]["terminal_decisions"]) * len(METHODS),
            "winning_traces_reproduced": len(traces), "training_reservation_disjointness_verified": True,
            "locked_readouts_used_without_refitting": True}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = primary, _run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            duplicate = args.compare_to.resolve()
            if any(same_file_path(target, path) for path in (primary, duplicate)):
                raise ValueError("write verification to a separate file")
            result = _verify(primary, duplicate, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"locked terminal comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
