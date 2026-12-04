"""Compare the pre-locked backup gate on the 50 reserved deals."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_backup_gates as gates
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_fusion import score_pending_openings
from opening_probe_search import PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation


backup, collection, limits = gates.backup, gates.collection, gates.limits
DEALS = list(range(8951, 9001))
CONTROL, CANDIDATE = "incumbent", "locked_backup_gate"
METHODS = (CONTROL, CANDIDATE)
METHOD = f"{backup.JOINT}__margin_120_high"
SETTINGS = {"search": collection.SETTINGS, "holdout": "reserved_deals_once_without_refitting",
            "methods": list(METHODS), "continuation_order": "incumbent_then_backup",
            "gate": "preserve_every_incumbent_win_and_add_at_least_one"}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    fit = report["locked_gate_for_independent_validation"]
    aggregate = report["summary"][gates.COMBINED]
    if (report["settings"] != gates.SETTINGS or report["reserved_validation_deals"] != DEALS
            or receipt["held_out_blocks_reproduced"] != 4 or receipt["model_panels_reproduced"] != len(report["cases"])
            or receipt["reserved_deals_used"] is not False or not aggregate["qualifies"] or not aggregate["added"] or aggregate["lost"]
            or fit is None or fit["rule"] != METHOD or type(fit["reserve"]) is not int
            or not 1 <= fit["reserve"] <= limits.REMAINDER or not isfinite(fit["threshold"])):
        raise ValueError("expected the qualifying, locked joint-runner-up gate and its untouched 50 deals")
    prior, _ = read_file_reference(source, report["inputs"]["verified_backup_scores"]["verification"])
    cases, _, budget, reservation, _ = gates._inputs(prior, target)
    runtime, reserved, _, _ = collection._inputs(budget, target, cases)
    if reservation != DEALS or reserved != DEALS or set(DEALS) & (cases.keys() | {row["seed"] for row in report["cases"]}):
        raise ValueError("the independent holdout intersects the verified training cohorts")
    return runtime, fit, {"verified_training_gate": reference}


def _probe(choices, runtime, *, pause):
    _, (value, torch, _), readout = runtime
    search = collection.previous.ranks._search(runtime[1], readout, {}, second_probe_nodes=limits.PROBE)
    return search((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                  pause_at_finalists=pause)


def _probe_record(choices, paused):
    def entry(probe):
        return {"index": choices[probe.position].index, "reason": probe.result.reason, "score": probe.value,
                "expanded_nodes": probe.result.expanded_nodes, "pause_source": probe.source}

    return {"shortlist": [choice.index for choice in choices], "first": [entry(probe) for probe in paused.first],
            "finalists": [entry(probe) for probe in paused.second]}


def _gate(choices, runtime, paused, fit, *, audit):
    pending = sorted((probe for probe in paused.second if probe.pending is not None), key=lambda probe: (-probe.value, probe.position))
    incumbent = choices[paused.chosen].index
    if pending[0].position != paused.chosen:
        raise ValueError("the retained joint terminal score changed its winner")
    if (len(pending), paused.spent) != (collection.SETTINGS["finalists"], collection.previous.PROBE_COST):
        return {"incumbent": incumbent, "backup": None, "triggered": False, "reserve": 0}
    _, (value, torch, _), _ = runtime
    scores = {}
    for probe in pending[:2]:
        choice = choices[probe.position]
        score = score_pending_openings([probe.pending], value, torch)[0]
        if audit:
            readings, _ = collection._probe_records(choice, probe, audit=True, cap=None)
            _, fixed = collection.terminal._independent_scores({"snapshots": readings}, runtime)
            if fixed != score:
                raise ValueError(f"independent 120-node score changed on {choice.index}")
        scores[str(choice.index)] = score
    alternative = choices[pending[1].position].index
    gap = scores[str(alternative)] - scores[str(incumbent)]
    triggered = gap >= fit["threshold"]
    return {"incumbent": incumbent, "backup": alternative, "frozen_scores_120": scores, "backup_minus_incumbent": gap,
            "triggered": triggered, "reserve": fit["reserve"] if triggered else 0}


def _play(seed, method, choices, paused, plan, output, *, audit):
    by_index = {choices[probe.position].index: probe for probe in paused.second}
    attempts, allocated, expanded = [], paused.spent, paused.expanded
    for index, cap in plan:
        probe = by_index[index]
        choice = choices[probe.position]
        result = paused.finalist_continuations[probe.position].resume(cap, on_pause=None)
        if audit and solve(choice.board, cap, PROBE_DEPTH, collapse_symmetries=True) != result:
            raise ValueError(f"independent capped search changed on {seed}/{method}/{index}")
        extra = cap - paused.limit
        extra_expanded = result.expanded_nodes - probe.result.expanded_nodes
        allocated += extra
        expanded += extra_expanded
        attempts.append({"index": index, "queue_cap": cap, "allocated": extra, "expanded": extra_expanded,
                         "result": collection._head(result)})
        if result.solved:
            break
    if expanded > allocated or allocated > FALLBACK_NODES:
        raise ValueError(f"the actual continuation exceeded the search budget on {seed}/{method}")
    outcome = collection._head(result)
    if result.solved:
        saved = _arm(seed, result, output, f"{method}.json", cap, PROBE_DEPTH, opening=choice.move)
        outcome["trace"] = saved["trace"]
    trial = {"plan": [[index, cap] for index, cap in plan], "attempts": attempts,
             "phase": "continuation", "allocated": allocated, "expanded": expanded, "outcome": outcome}
    return trial, result


def _branch(seed, runtime, fit, output, *, audit):
    choices = collection.correction.promotion._choices(seed, runtime)
    paused = _probe(choices, runtime, pause=True)
    report = _probe_record(choices, paused)
    if len(choices) != collection.OPENING_CANDIDATE_LIMIT or paused.expanded > paused.spent or paused.spent > FALLBACK_NODES:
        raise ValueError(f"the live branch exceeded its shortlist or probe budget on {seed}")
    if paused.phase != "finalist_pause":
        terminal = paused.result
        outcome = {"solved": False, "reason": paused.phase} if terminal is None else collection._head(terminal)
        if terminal is not None:
            choice = choices[paused.chosen]
            if audit and solve(choice.board, paused.limit, PROBE_DEPTH, collapse_symmetries=True) != terminal:
                raise ValueError(f"independent early probe changed on {seed}")
            if terminal.solved:
                outcome["trace"] = _arm(seed, terminal, output, "early_probe.json", paused.limit, PROBE_DEPTH, opening=choice.move)["trace"]
        trial = {"phase": paused.phase, "plan": [], "attempts": [], "allocated": paused.spent, "expanded": paused.expanded, "outcome": outcome}
        if audit and paused != _probe(choices, runtime, pause=False):
            raise ValueError(f"the ordinary single-queue search changed the early probe on {seed}")
        return report, None, dict.fromkeys(METHODS, trial)
    decision = _gate(choices, runtime, paused, fit, audit=audit)
    current = decision["incumbent"]
    cap = paused.limit + FALLBACK_NODES - paused.spent
    full, result = _play(seed, CONTROL, choices, paused, ((current, cap),), output, audit=audit)
    if audit:
        ordinary = _probe(choices, runtime, pause=False)
        if (ordinary.result != result or ordinary.limit != cap or ordinary.spent != full["allocated"]
                or ordinary.expanded != full["expanded"] or _probe_record(choices, ordinary) != report):
            raise ValueError(f"the ordinary single-queue comparator changed on {seed}")
    changed = full
    if decision["triggered"]:
        retained = _probe(choices, runtime, pause=True)
        if (_probe_record(choices, retained) != report or retained.spent != paused.spent or retained.expanded != paused.expanded
                or retained.chosen != paused.chosen or retained.limit != paused.limit):
            raise ValueError(f"both methods did not start from the same real retained queues on {seed}")
        plan = backup._schedule(current, decision["backup"], decision["reserve"])
        changed, _ = _play(seed, CANDIDATE, choices, retained, plan, output, audit=audit)
    return report, decision, {CONTROL: full, CANDIDATE: changed}


def _case(seed, runtime, fit, output, *, audit):
    board, stats = FreeCellGame(seed=seed), FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if audit:
        checked = FoundationStats()
        if (solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=checked) != first
                or (checked.peak_cards, checked.first_peak_expansion) != (stats.peak_cards, stats.first_peak_expansion)):
            raise ValueError(f"independent first-stage search changed on {seed}")
    row = {"seed": seed, "first": collection._head(first), "peak_cards": stats.peak_cards,
           "first_peak_expansion": stats.first_peak_expansion}
    if queue is not None and not tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes,
                                                       tail_expansions=collection.peak.WINDOW):
        del queue
        probes, decision, methods = _branch(seed, runtime, fit, output, audit=audit)
        return {**row, "route": collection.peak.MODEL, "probes": probes, "decision": decision,
                "methods": {name: {**trial, "total_expanded": first.expanded_nodes + trial["expanded"]} for name, trial in methods.items()}}
    route, cap, result = "first_stage", FIRST_STAGE_NODES, first
    if queue is not None:
        route, cap = collection.peak.CONTINUE, FIRST_STAGE_NODES + FALLBACK_NODES
        result = queue.resume(cap, on_pause=None)
        if audit and solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True) != result:
            raise ValueError(f"independent original-queue continuation changed on {seed}")
    outcome = collection._head(result)
    if result.solved:
        outcome["trace"] = _arm(seed, result, output, f"{route}.json", cap, INITIAL_DEPTH)["trace"]
    row.update(route=route, methods=dict.fromkeys(METHODS, {"allocated": cap, "total_expanded": result.expanded_nodes, "outcome": outcome}))
    return row


def _summary(rows):
    if any(trial["total_expanded"] > FIRST_STAGE_NODES + FALLBACK_NODES for row in rows for trial in row["methods"].values()):
        raise ValueError("a holdout arm exceeded the total game budget")
    wins = {name: [row["seed"] for row in rows if row["methods"][name]["outcome"]["solved"]] for name in METHODS}
    added = sorted(set(wins[CANDIDATE]) - set(wins[CONTROL]))
    lost = sorted(set(wins[CONTROL]) - set(wins[CANDIDATE]))
    triggered = [row for row in rows if row.get("decision") and row["decision"]["triggered"]]
    return {"routes": dict(Counter(row["route"] for row in rows)), "wins": wins,
            "expanded_nodes": {name: sum(row["methods"][name]["total_expanded"] for row in rows) for name in METHODS},
            "triggered_deals": [row["seed"] for row in triggered],
            "backup_attempted": [row["seed"] for row in triggered if len(row["methods"][CANDIDATE]["attempts"]) == 2],
            "added": added, "lost": lost, "qualifies_for_trial": bool(added and not lost)}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    runtime, fit, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    print(f"bound the training lock and isolated {len(DEALS)} reserved deals before searching", file=sys.stderr, flush=True)
    rows = []
    for seed in DEALS:
        rows.append(_case(seed, runtime, fit, output, audit=audit))
        if len(rows) % 10 == 0:
            print(f"compared the locked gate on {len(rows)}/50 held-out deals", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "locked_gate": fit, "deals": DEALS, "summary": _summary(rows), "cases": rows}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical 50-deal comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_training_gate"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        rebuilt = _run(proof, output, audit=True)
        write_json(output / comparison.name, rebuilt)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (comparison.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the independent 50-deal trace inventory changed")
        for name in {Path(comparison.name), *traces}:
            primary = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent 50-deal comparison changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "holdout_deals_reproduced": len(rebuilt["cases"]), "winning_traces_reproduced": len(traces),
            "model_branches_reproduced": rebuilt["summary"]["routes"].get(collection.peak.MODEL, 0),
            "gated_schedules_reproduced": len(rebuilt["summary"]["triggered_deals"]),
            "training_reservation_disjointness_verified": True, "locked_gate_used_without_refitting": True}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"independent backup gate comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
