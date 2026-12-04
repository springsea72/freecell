"""Collect budget-matched route and partner labels for every paused deal in a new block."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_queue_state_routes as root_features
from benchmarks import measure_locked_terminal_misses as diagnosis
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_finalist_panel_supervision import _panels
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, paused_opening_node, score_opening_promotion
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


holdout, fixed = diagnosis.holdout, diagnosis.fixed
first_probe, checkpoint, collection, promotion = diagnosis.first_probe, diagnosis.checkpoint, diagnosis.collection, diagnosis.promotion
ROOT, MODEL, FIRST = diagnosis.ROOT, diagnosis.MODEL, "first_stage"
TOTAL, CAP, SIGNALS = diagnosis.TOTAL, diagnosis.CAP, "route_signals.jsonl"
DEALS, RESERVED = list(range(12051, 12551)), list(range(12551, 12601))
SETTINGS = {"first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL, "incumbent_window": holdout.WINDOW,
            "terminal_cap_with_full_panel": CAP, "route_training_only": True,
            "root_methods": ["direct", "after_20", "after_40"],
            "replacement": "all_legal_single_partner_replacements_keep_the_frozen_leader",
            "model_after_40": "continue_from_shared_finalist_checkpoint",
            "first_stage_signals": ["foundation_progress", "first_four_pending_boards"],
            "opening_signals": [20, 40, 120]}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="byte_identical_reproduction")
    receipt = json.loads(proof.read_bytes())
    holdout_proof, _ = read_file_reference(source, report["inputs"]["verified_holdout"]["verification"])
    prior_cases, runtime, _, reserved, holdout_refs = diagnosis._inputs(holdout_proof, source)
    observation = holdout.DEALS
    previous = {seed for block in fixed.BLOCKS for seed in block} | set(observation) | set(reserved)
    forbidden = set(DEALS + RESERVED)
    if (report["settings"] != diagnosis.SETTINGS or report["inputs"] != holdout_refs
            or report["diagnostic_deals"] != [row["seed"] for row in prior_cases]
            or report["summary"] != diagnosis._summary(report["cases"])
            or report["excluded_observation_deals"] != reserved or receipt["diagnostic_deals_used_for_fitting"] is not False
            or receipt["original_queues_reproduced"] != len(prior_cases)
            or receipt["candidate_queues_reproduced"] != len(prior_cases) * OPENING_CANDIDATE_LIMIT
            or forbidden & previous or len(forbidden) != len(DEALS) + len(RESERVED)
            or DEALS[0] != observation[-1] + 1 or RESERVED[0] != DEALS[-1] + 1):
        raise ValueError("the new training block or independent reservation overlaps earlier data")
    window = runtime[0].input_paths[1]
    manifest, raw = read_file_reference(window, json.loads(window.read_bytes())["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, raw, forbidden)
    return runtime, reserved, {"verified_diagnosis": reference, "frozen_manifest": _reference(manifest, raw, target)}


def _probe_stages(choices, runtime):
    observed = {}

    def capture_first(first, allocated, expanded):
        observed["first"] = first, allocated, expanded
        return True

    def capture_finalists(first, finalists, allocated, expanded):
        observed["finalists"] = first, finalists, allocated, expanded
        return True

    staged = first_probe._probe(choices, runtime, capture_first, finalist_decision=capture_finalists)
    ordinary = first_probe._probe(choices, runtime, pause_at_finalists=True)
    if staged.first != ordinary.first:
        raise ValueError("observing the checkpoints changed the first-probe candidates or scores")
    return ordinary, staged, observed


def _root_arms(seed, board, first, queue, observed, output, *, audit):
    charges = {"direct": (0, 0)}
    if "first" in observed:
        _, allocated, expanded = observed["first"]
        if allocated != first_probe.FIRST_PROBE_ALLOCATION:
            raise ValueError("the 20-node checkpoint did not charge all eight probes")
        charges["after_20"] = allocated, expanded
    if "finalists" in observed:
        _, finalists, allocated, expanded = observed["finalists"]
        expected = first_probe.FIRST_PROBE_ALLOCATION + len(finalists) * (checkpoint.FINALIST_CAP - first_probe.FIRST_PROBE_NODES)
        if allocated != expected:
            raise ValueError("the 40-node checkpoint did not charge its actual promotions")
        charges["after_40"] = allocated, expanded
    return _resume_root_arms(seed, board, first, queue, charges, output, audit=audit)


def _resume_root_arms(seed, board, first, queue, charges, output, *, audit):
    current, previous_cap, rows = first, FIRST_STAGE_NODES, {}
    for method, (allocated, expanded) in sorted(charges.items(), key=lambda row: -row[1][0]):
        cap = TOTAL - allocated
        if cap > previous_cap and current.reason == "max_nodes_exceeded":
            current = queue.resume(cap, on_pause=None)
        previous_cap = cap
        if (not 0 <= expanded <= allocated or not expanded + current.expanded_nodes <= cap + allocated == TOTAL
                or audit and solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True) != current):
            raise ValueError("a charged root return disagrees with its independent result or total budget")
        outcome = collection._head(current)
        if current.solved:
            outcome["trace"] = _arm(seed, current, output, f"root_{method}.json", cap, INITIAL_DEPTH)["trace"]
        rows[method] = {"root_cap": cap, "probe_allocated": allocated, "probe_expanded": expanded,
                        "allocated": TOTAL, "expanded": current.expanded_nodes + expanded, "outcome": outcome}
    return rows


def _terminal_signals(seed, paused, choices, runtime, *, audit):
    rows = {}
    if paused.phase != "finalist_pause":
        return rows
    _, (value, torch, _), early_head = runtime
    for stage, probes in zip((checkpoint.FINALIST_CAP, diagnosis.LATE), (paused.intermediate, paused.second), strict=True):
        pending = [probe for probe in probes if probe.pending is not None]
        nodes = [probe.pending for probe in pending]
        frozen = score_pending_openings(nodes, value, torch)
        early = score_pending_openings_with_readout(nodes, value, torch, early_head) if stage == checkpoint.FINALIST_CAP else frozen
        samples = []
        for probe, score, current in zip(pending, frozen, early, strict=True):
            choice = choices[probe.position]
            if audit:
                measured, _ = collection.snapshots._measure_pauses(choice.board, fixed=True, stages=(stage,), cap=None)
                if measured != [(probe.pending, probe.source, probe.result)]:
                    raise ValueError(f"the retained {stage}-node board changed on {seed}/{choice.index}")
            node = collection.snapshots._pending_record(probe.pending, probe.source)
            samples.append({"index": choice.index, "position": probe.position + 1, "frozen_score": score, "current_score": current,
                            "snapshot": collection.snapshots._snapshot(node, probe.pending, probe.result)})
        rows[str(stage)] = samples
    return rows


def _model_arm(seed, search, choices, first, output, checked, *, audit):
    position, limit, terminal = search.chosen, search.limit, search.result
    spent, expanded, phase = search.spent, search.expanded, search.phase
    if phase == "finalist_pause":
        limit += FALLBACK_NODES - spent
        terminal = search.finalist_continuations[position].resume(limit, on_pause=None)
        expanded += terminal.expanded_nodes - search.result.expanded_nodes
        phase, spent = "continuation", FALLBACK_NODES
    selected = choices[position].index if position is not None else None
    total = first.expanded_nodes + expanded
    if not 0 <= total <= FIRST_STAGE_NODES + spent <= TOTAL:
        raise ValueError("the model arm exceeded its whole-game budget")
    finalists = [choices[probe.position].index for probe in search.second]
    outcome = {"solved": False, "reason": phase}
    if terminal is not None:
        choice = choices[position]
        key = selected, limit
        if key not in checked:
            if audit and solve(choice.board, limit, PROBE_DEPTH, collapse_symmetries=True) != terminal:
                raise ValueError("the selected queue differs from independent capped search")
            trace = (_arm(seed, terminal, output, f"opening_{selected}_{limit}.json", limit, PROBE_DEPTH, opening=choice.move)["trace"]
                     if terminal.solved else None)
            checked[key] = terminal, trace
        result, trace = checked[key]
        if result != terminal:
            raise ValueError("the same first step and budget produced different search outcomes")
        outcome = collection._head(terminal)
        if trace is not None:
            outcome["trace"] = trace
    if phase == "continuation" and len(finalists) == checkpoint.FINALIST_COUNT and limit != CAP:
        raise ValueError("a complete panel changed the terminal cap")
    return {"phase": phase, "selected": selected, "finalists": finalists, "terminal_cap": limit,
            "allocated": FIRST_STAGE_NODES + spent, "expanded": total, "outcome": outcome}


def _opening_limits(seed, choices, ordinary, output, *, audit):
    labels, checked = [], {}
    for position, choice in enumerate(choices):
        result = solve(choice.board, CAP, PROBE_DEPTH, collapse_symmetries=True)
        if audit:
            pauses = []
            opening, queue = solve_with_continuation(choice.board, first_probe.FIRST_PROBE_NODES, PROBE_DEPTH,
                                                      collapse_symmetries=True, on_pause=pauses.append, pause_frontier_limit=1)
            if position < len(ordinary.first):
                probe = ordinary.first[position]
                if opening != probe.result or paused_opening_node(opening, pauses) != (probe.pending, probe.source):
                    raise ValueError("a standalone candidate changed its recorded 20-node probe")
            resumed = queue.resume(CAP, on_pause=None) if queue is not None else opening
            if resumed != result:
                raise ValueError("fixed and resumed candidate caps produced different outcomes")
        outcome = collection._head(result)
        trace = None
        if result.solved:
            trace = _arm(seed, result, output, f"opening_{choice.index}_{CAP}.json", CAP, PROBE_DEPTH, opening=choice.move)["trace"]
            outcome["trace"] = trace
        checked[(choice.index, CAP)] = result, trace
        labels.append({"index": choice.index, "position": position + 1, "move": move_to_dict(choice.move),
                       "symmetry_class": choice.symmetry_class, "terminal_cap": CAP, "outcome": outcome})
    return labels, checked


def _replacement_arm(seed, choices, first, ordinary, runtime, output, checked, requested, *, audit):
    search = promotion._trial_search(choices, runtime, promotion.CONTROL, {}, finalists=requested)
    if search.first != ordinary.first:
        raise ValueError("a partner replacement changed the 20-node probes")
    trial = _model_arm(seed, search, choices, first, output, checked, audit=audit)
    if trial["finalists"] != requested[:len(trial["finalists"])]:
        raise ValueError("a replacement changed the requested finalist order")
    return trial


def _model_arms(seed, choices, first, ordinary, staged, observed, runtime, output, *, audit, candidate_limits=None):
    checked = {} if candidate_limits is None else candidate_limits
    model = _model_arm(seed, ordinary, choices, first, output, checked, audit=audit)
    after_40 = _model_arm(seed, staged, choices, first, output, checked, audit=audit) if "finalists" in observed else None
    if (after_40 is not None and model["phase"] == after_40["phase"] == "continuation" and model != after_40):
        raise ValueError("a complete staged checkpoint changed the ordinary model arm")
    if "first" not in observed:
        return model, after_40, [], []
    _, (value, torch, heads), _ = runtime
    ranked = sorted((probe for probe in ordinary.first if probe.pending is not None), key=lambda p: (-p.value, p.position))
    nominated, _ = score_opening_promotion(
        ranked, checkpoint.FINALIST_COUNT, lambda nodes: score_pending_openings_with_readout(nodes, value, torch, heads["20"]),
        preserve_frozen_leader=True,
    )
    roster = [choices[probe.position].index for probe in nominated]
    if model["finalists"] != roster[:len(model["finalists"])]:
        raise ValueError("the actual model probes disagreed with the preserved leader and two partners")
    if len(roster) != checkpoint.FINALIST_COUNT:
        return model, after_40, roster, []
    eligible = {choices[probe.position].index for probe in ranked}
    # With a full panel, each nominated queue runs to at most CAP. An earlier win
    # would also solve at CAP, and exhaustion does not refund a probe's allocation.
    bounded = candidate_limits is not None and model["phase"] == "continuation" and model["terminal_cap"] == CAP
    audited_bound = False
    replacements = []
    for slot, incoming, requested in _panels(roster, [choice.index for choice in choices]):
        if incoming not in eligible:
            continue
        if bounded and all(not candidate_limits[index, CAP][0].solved for index in requested):
            if audit and not audited_bound:
                replay = _replacement_arm(seed, choices, first, ordinary, runtime, output, checked, requested, audit=audit)
                if replay["outcome"]["solved"] or replay["terminal_cap"] not in (None, CAP):
                    raise ValueError("a live replacement contradicted the common candidate cap")
                audited_bound = True
            trial = {"bounded_by_candidate_cap": True, "terminal_cap": CAP, "outcome": {"solved": False}}
        else:
            trial = _replacement_arm(seed, choices, first, ordinary, runtime, output, checked, requested, audit=audit)
        replacements.append({"slot": slot + 1, "incoming": incoming, "outgoing": roster[slot],
                             "requested_finalists": requested, **trial})
    return model, after_40, roster, replacements


def _case(seed, runtime, output, *, audit, label_openings=False):
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                           on_pause=pauses.append, pause_frontier_limit=root_features.COUNT)
    if bool(pauses) != (queue is not None) or len(pauses) > 1:
        raise ValueError("the root pause does not describe the retained queue")
    root_signal = root_features._pause_record(seed, first, stats, pauses[0]) if pauses else None
    if audit:
        independent, all_pauses = FoundationStats(), []
        full, _ = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                          foundation_stats=independent, on_pause=all_pauses.append)
        full_signal = root_features._pause_record(seed, full, independent, all_pauses[0]) if all_pauses else None
        if full != first or independent != stats or full_signal != root_signal:
            raise ValueError("independent initial search changed the pause or frontier")
    data = {"seed": seed, "first_stage": collection._head(first), "peak_cards": stats.peak_cards,
            "first_peak_expansion": stats.first_peak_expansion}
    if queue is None:
        return {**data, "route": FIRST, "won": first.solved}, None
    route = ROOT if tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes,
                                       tail_expansions=holdout.WINDOW) else MODEL
    choices = promotion._choices(seed, runtime)
    if len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(choices):
        raise ValueError("the model did not start with eight distinct opening classes")
    ordinary, staged, observed = _probe_stages(choices, runtime)
    root = _root_arms(seed, board, first, queue, observed, output, audit=audit)
    signals = {"seed": seed, "root_pause": root_signal,
               "first_probe": first_probe._signals(seed, choices, observed["first"], runtime, audit=audit) if "first" in observed else None,
               "finalist_probe": checkpoint._signals(seed, choices, observed["finalists"], runtime, audit=audit) if "finalists" in observed else None,
               "terminal_probes": _terminal_signals(seed, ordinary, choices, runtime, audit=audit)}
    labels, limits = _opening_limits(seed, choices, ordinary, output, audit=audit) if label_openings else (None, None)
    model, after_40, roster, replacements = _model_arms(seed, choices, first, ordinary, staged, observed, runtime, output,
                                                       audit=audit, candidate_limits=limits)
    if labels is not None:
        data["opening_limits"] = labels
    won = root["direct"]["outcome"]["solved"] if route == ROOT else model["outcome"]["solved"]
    return {**data, "route": route, "won": won, "root": root, "model": model, "model_after_40": after_40,
            "nominated_finalists": roster, "replacements": replacements}, signals


def _pair(rows, root_key, model_key):
    pairs = {"both_win": [], "root_only": [], "model_only": [], "neither_wins": []}
    outcomes = {(True, True): "both_win", (True, False): "root_only", (False, True): "model_only", (False, False): "neither_wins"}
    for row in rows:
        if root_key in row["root"] and row[model_key] is not None:
            root = row["root"][root_key]["outcome"]["solved"]
            model = row[model_key]["outcome"]["solved"]
            pairs[outcomes[root, model]].append(row["seed"])
    return pairs


def _delta(rows, arm):
    added, lost = [], []
    for row in rows:
        trial = arm(row)
        if trial is None:
            continue
        won = trial["outcome"]["solved"]
        if won != row["won"]:
            (added if won else lost).append(row["seed"])
    return {"added": added, "lost": lost}


def _summary(rows):
    paused = [row for row in rows if row["route"] != FIRST]
    source_routes = {route: [row for row in paused if row["route"] == route] for route in (ROOT, MODEL)}
    options = {}
    for route, group in source_routes.items():
        options[route] = {
            "model": _delta(group, lambda row: row["model"]),
            "model_after_40": _delta(group, lambda row: row["model_after_40"]),
            "root_direct": _delta(group, lambda row: row["root"]["direct"]),
            "root_after_20": _delta(group, lambda row: row["root"].get("after_20")),
            "root_after_40": _delta(group, lambda row: row["root"].get("after_40")),
            "winning_replacements_on_incumbent_losses": [row["seed"] for row in group if not row["won"]
                                                         and any(a["outcome"]["solved"] for a in row["replacements"])],
        }
    replacements = [(row, arm) for row in paused for arm in row["replacements"]]
    return {"routes": dict(Counter(row["route"] for row in rows)), "wins_by_route": dict(Counter(row["route"] for row in rows if row["won"])),
            "paused_deals": len(paused), "charged_20": sum("after_20" in row["root"] for row in paused),
            "charged_40": sum("after_40" in row["root"] for row in paused),
            "paired": {"entry": _pair(paused, "direct", "model"), "20": _pair(paused, "after_20", "model"),
                       "40": _pair(paused, "after_40", "model_after_40")}, "vs_incumbent_by_route": options,
            "replacement_trials": len(replacements), "winning_replacements": sum(a["outcome"]["solved"] for _, a in replacements),
            "replacement_wins_added_vs_model": sum(a["outcome"]["solved"] and not row["model"]["outcome"]["solved"] for row, a in replacements),
            "replacement_wins_lost_vs_model": sum(row["model"]["outcome"]["solved"] and not a["outcome"]["solved"] for row, a in replacements)}


def _run(proof, output, *, audit=False):
    runtime, reserved, refs = _inputs(proof, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=audit)
    rows, signals = [], []
    for seed in DEALS:
        try:
            row, signal = _case(seed, runtime, output, audit=audit)
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {seed}: {exc}") from exc
        rows.append(row)
        if signal is not None:
            signals.append(signal)
        if len(rows) % 50 == 0:
            print(f"scanned {len(rows)}/{len(DEALS)} deals with {len(signals)} paired root and model labels", file=sys.stderr, flush=True)
    path = output / SIGNALS
    write_jsonl(path, signals)
    refs["route_signals"] = _reference(path, path.read_bytes(), output / "comparison.json")
    return {"settings": SETTINGS, "inputs": refs, "training_deals": DEALS, "reserved_validation_deals": RESERVED,
            "excluded_observation_deals": sorted(holdout.DEALS + reserved), "summary": _summary(rows), "cases": rows}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical route training reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_diagnosis"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for root in (primary.parent, duplicate.parent):
            if {path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces:
                raise ValueError("the reproduced winning trace inventories differ")
        for name in {Path(primary.name), Path(SIGNALS), *traces}:
            original = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent route or replacement labels differ for {name}")
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "training_reservation_disjointness_verified": True, "first_stages_reproduced": len(report["cases"]),
            "paired_deals_reproduced": summary["paused_deals"], "charged_root_returns_reproduced": summary["charged_20"] + summary["charged_40"],
            "replacement_trials_reproduced": summary["replacement_trials"], "winning_traces_reproduced": len(traces),
            "reserved_or_observed_deals_used_for_training": False}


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
            target, data = primary, _run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"bidirectional route training collection failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
