"""Measure root-first budget splits with reduced-cost model alternatives."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_preprobe_root_gates as preprobe
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


base, paired = preprobe.base, preprobe.paired
ROOT_CAPS = {4500: 120, 4700: 60}
FINALISTS = paired.checkpoint.FINALIST_COUNT
FOCUS = (9734, 9853, 9984, 10096, 10317, 10872, 11025, 11138, 11769)
CASES, SNAPSHOTS = "cases.jsonl", "root_snapshots.jsonl"
SETTINGS = {
    "total_nodes": paired.TOTAL,
    "root_caps": list(ROOT_CAPS),
    "uncharged_shortlist_size": OPENING_CANDIDATE_LIMIT,
    "model_first_probe_nodes": FIRST_PROBE_NODES,
    "model_finalist_nodes": [[cap, paired.checkpoint.FINALIST_CAP, late] for cap, late in ROOT_CAPS.items()],
    "panels": "incumbent_and_all_single_partner_replacements_with_the_same_frozen_leader",
    "panel_bound": "all_requested_candidates_lose_at_the_complete_panel_terminal_cap_and_no_first_probe_wins",
    "candidate_labels": "one_candidate_with_all_remaining_nodes_and_at_the_complete_panel_terminal_cap",
}


def _inputs(proof, target):
    source, study, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, study["inputs"]["verified_preview_gate"]["verification"])
    groups, ranges, signals, runtime, excluded, opportunities, refs = preprobe._inputs(previous, target)
    rows = [row for group in groups for row in group]
    seeds = [row["seed"] for row in rows]
    observed = [row for block in study["blocks"] for row in block["cases"]]
    observed_ranges = [(block["first_seed"], block["last_seed"]) for block in study["blocks"]]
    if (study["settings"] != preprobe.SETTINGS or study["excluded_observation_deals"] != excluded
            or study["reserved_validation_deals"] != paired.RESERVED or study["qualified"] or study["locked"]
            or study["summary"] != base._summarize(observed, preprobe.METHODS) or observed_ranges != ranges
            or seeds != [row["seed"] for row in observed] or study["incumbent_wins"] != [row["seed"] for row in rows if row["won"]]
            or opportunities != [row["seed"] for row in study["gain_opportunities"]]
            or not receipt["byte_identical_reproduction"] or receipt["held_out_deals_reproduced"] != len(seeds)
            or receipt["outer_blocks_reproduced"] != len(ranges) or receipt["reserved_or_observed_deals_used_for_training"] is not False
            or set(seeds).intersection(excluded + paired.RESERVED)):
        raise ValueError("expected the verified pre-probe comparison with unchanged cohorts and reservations")
    return groups, ranges, signals, runtime, excluded, opportunities, {"verified_preprobe_gate": reference, **refs}


def _root_checkpoints(row, recorded, output, *, audit, caps=ROOT_CAPS):
    seed = row["seed"]
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    frontier_limit = base.root_reader.COUNT
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                           on_pause=pauses.append, pause_frontier_limit=frontier_limit)
    head = paired.collection._head
    pause_record = base.root_reader._pause_record
    if (queue is None or len(pauses) != 1 or head(first) != row["first_stage"]
            or pause_record(seed, first, stats, pauses[0]) != recorded):
        raise ValueError("the original root queue differs from the verified first-stage pause")
    if audit:
        baseline = solve(board, paired.TOTAL, INITIAL_DEPTH, collapse_symmetries=True)
        if head(baseline) != {k: v for k, v in row["root"]["direct"]["outcome"].items() if k != "trace"}:
            raise ValueError("the independent incumbent root outcome changed")
    result, terminal_cap, outcome = first, None, None
    for cap in caps:
        pauses.clear()
        if terminal_cap is None:
            result = queue.resume(cap, on_pause=pauses.append, pause_frontier_limit=frontier_limit)
            outcome = head(result)
            if result.reason != "max_nodes_exceeded":
                terminal_cap = cap
                if result.solved:
                    if not row["won"] or outcome != {k: v for k, v in row["root"]["direct"]["outcome"].items() if k != "trace"}:
                        raise ValueError("the earlier win differs from the incumbent route")
                    outcome["trace"] = paired._arm(seed, result, output, f"root_{cap}.json", cap, INITIAL_DEPTH)["trace"]
        if result.expanded_nodes > cap or (len(pauses) == 1) != (terminal_cap is None):
            raise ValueError("the root result disagrees with its allocation or retained pause")
        signal = pause_record(seed, result, stats, pauses[0]) if pauses else None
        if audit:
            scratch_stats, scratch_pauses = FoundationStats(), []
            cold, _ = solve_with_continuation(board, cap, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=scratch_stats,
                                              on_pause=scratch_pauses.append)
            cold_signal = pause_record(seed, cold, scratch_stats, scratch_pauses[0]) if scratch_pauses else None
            if cold != result or cold_signal != signal:
                raise ValueError("a standalone root checkpoint changed the outcome or frontier")
        yield cap, {"cap": cap, "terminal_cap": terminal_cap, "outcome": outcome}, signal


def _candidate(seed, choice, cap, output, outcomes, *, audit, measured=None):
    key = choice.index, cap
    if key in outcomes:
        outcome, result = outcomes[key]
    else:
        result = solve(choice.board, cap, PROBE_DEPTH, collapse_symmetries=True) if measured is None or audit else measured
        if audit and measured is None:
            initial, queue = solve_with_continuation(choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True)
            resumed = queue.resume(cap, on_pause=None) if queue is not None else initial
            if resumed != result:
                raise ValueError("standalone candidate and resumed candidate differ at the same cap")
        outcome = paired.collection._head(result)
        if result.solved:
            name = f"opening_{choice.index}_{cap}.json"
            outcome["trace"] = paired._arm(seed, result, output, name, cap, PROBE_DEPTH, opening=choice.move)["trace"]
        outcomes[key] = outcome, result
    if result.expanded_nodes > cap or measured is not None and result != measured:
        raise ValueError("the selected opening exceeded its allocation or changed its deterministic outcome")
    return outcome


def _panel(seed, choices, lookup, plan, runtime, root, late, remaining, terminal, output, outcomes, *, audit, first_signal=None):
    _, models, readout = runtime
    value, torch, _ = models
    positions = None if first_signal is not None else [lookup[index] for index in plan]
    search = paired.promotion.ranks._search(models, readout, {}, second_probe_nodes=late, promoted_positions=positions)
    result = search((choice.board for choice in choices), lambda _cap, nodes: score_pending_openings(nodes, value, torch),
                    fallback_nodes=remaining)
    if first_signal is not None:
        first = result.first, OPENING_CANDIDATE_LIMIT * FIRST_PROBE_NODES, sum(p.result.expanded_nodes for p in result.first)
        if paired.first_probe._signals(seed, choices, first, runtime, audit=audit) != first_signal:
            raise ValueError("the reduced allocation changed the verified 20-node shortlist or feature record")
    else:
        if len(result.first) != OPENING_CANDIDATE_LIMIT or any(item.result.solved for item in result.first):
            raise ValueError("a known pending first probe changed under the same shortlist")
    finalists = [choices[probe.position].index for probe in result.second]
    if (finalists != plan[:len(finalists)] or result.phase == "continuation" and (finalists != plan or result.limit != terminal)
            or result.phase not in ("second_probe_win", "continuation", "exhausted")
            or not 0 <= result.expanded <= result.spent <= remaining):
        raise ValueError("the reduced model plan changed its shortlist, terminal cap, or charged budget")
    chosen = choices[result.chosen] if result.chosen is not None else None
    outcome = {"solved": False, "reason": result.phase}
    if chosen is not None:
        outcome = _candidate(seed, chosen, result.limit, output, outcomes, audit=audit, measured=result.result)
    return {"requested_finalists": plan, "finalists": finalists, "selected": None if chosen is None else chosen.index,
            "terminal_cap": result.limit, "phase": result.phase, "model_allocated": result.spent,
            "model_expanded": result.expanded, "total_allocated": root + result.spent, "outcome": outcome}


def _alternatives(seed, cap, root, choices, plans, runtime, signal, output, outcomes, *, audit):
    late, remaining = ROOT_CAPS[cap], paired.TOTAL - cap
    terminal = remaining - (OPENING_CANDIDATE_LIMIT - 1) * FIRST_PROBE_NODES - (FINALISTS - 1) * (late - FIRST_PROBE_NODES)
    lookup = {choice.index: i for i, choice in enumerate(choices)}
    candidates = [{"index": choice.index, "solo": _candidate(seed, choice, remaining, output, outcomes, audit=audit),
                   "panel_cap": _candidate(seed, choice, terminal, output, outcomes, audit=audit)} for choice in choices]
    eligible = {candidate["index"] for candidate in candidates if candidate["panel_cap"]["solved"]}
    results = []
    for i, plan in enumerate(plans):
        bounded = not eligible.intersection(plan)
        if i == 0 or not bounded or audit and i == 1:
            trial = _panel(seed, choices, lookup, plan, runtime, cap, late, remaining, terminal, output, outcomes,
                           audit=audit, first_signal=signal if i == 0 else None)
            if trial["outcome"]["solved"] and (i > 0 and bounded or trial["selected"] not in eligible):
                raise ValueError("a charged panel win exceeded a standalone candidate bound")
        if i > 0 and bounded:
            trial = {"requested_finalists": plan, "bounded_by_candidate_cap": True, "outcome": {"solved": False}}
        results.append(trial)
    return {"root": root, "model_budget": remaining, "panel_terminal_cap": terminal, "candidates": candidates, "panels": results}


def _case(row, signals, runtime, output, *, audit):
    seed, choices, plans = row["seed"], None, None
    variants, snapshots, outcomes = {}, {}, {}
    for cap, root, snapshot in _root_checkpoints(row, signals["root_pause"], output, audit=audit):
        if root["outcome"]["solved"]:
            variants[str(cap)] = {"root": root, "model_budget": paired.TOTAL - cap, "candidates": [], "panels": []}
            continue
        if choices is None:
            choices = paired.promotion._choices(seed, runtime)
            expected = [(row["index"], row["move"], row["symmetry_class"]) for row in signals["first_probe"]["openings"]]
            actual = [(choice.index, move_to_dict(choice.move), choice.symmetry_class) for choice in choices]
            if len(choices) != OPENING_CANDIDATE_LIMIT or expected != actual:
                raise ValueError("opening positions differ from the original eight candidates")
            roster = row["nominated_finalists"]
            plans = [roster, *[arm["requested_finalists"] for arm in row["replacements"]]]
            calculated = [roster, *[plan for _, _, plan in base.panels._panels(roster, [choice.index for choice in choices])]]
            if plans != calculated:
                raise ValueError("the original panels differ from the legal single-partner replacements")
        variants[str(cap)] = _alternatives(seed, cap, root, choices, plans, runtime, signals["first_probe"], output, outcomes, audit=audit)
        if snapshot is not None:
            snapshots[str(cap)] = snapshot
    return {"seed": seed, "incumbent": row["won"], "variants": variants}, {"seed": seed, "snapshots": snapshots}


def _counts(rows, cap):
    summary = {"root_wins": [], "incumbent_remaining": [], "candidate_added": [], "candidate_kept": [],
               "ordinary_added": [], "ordinary_kept": [], "replacement_added": [], "replacement_kept": [],
               "candidates_measured": 0, "ordinary_measured": 0, "replacements_measured": 0, "replacements_bounded": 0}
    for row in rows:
        seed, incumbent, variant = row["seed"], row["incumbent"], row["variants"][str(cap)]
        if variant["root"]["outcome"]["solved"]:
            summary["root_wins"].append(seed)
            continue
        if incumbent:
            summary["incumbent_remaining"].append(seed)
        ordinary, *replacements = variant["panels"]
        summary["candidates_measured"] += len(variant["candidates"])
        summary["ordinary_measured"] += 1
        bounded = sum(trial.get("bounded_by_candidate_cap", False) for trial in replacements)
        summary["replacements_measured"] += len(replacements) - bounded
        summary["replacements_bounded"] += bounded
        suffix = "kept" if incumbent else "added"
        if any(candidate["solo"]["solved"] for candidate in variant["candidates"]):
            summary[f"candidate_{suffix}"].append(seed)
        if ordinary["outcome"]["solved"]:
            summary[f"ordinary_{suffix}"].append(seed)
        if any(trial["outcome"]["solved"] for trial in replacements):
            summary[f"replacement_{suffix}"].append(seed)
    return summary


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, ranges, signals, runtime, excluded, opportunities, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    all_rows, all_snapshots, blocks = [], [], []
    for (first, last), group in zip(ranges, groups, strict=True):
        rows = []
        for row in group:
            seed = row["seed"]
            try:
                evaluated, snapshot = _case(row, signals[seed], runtime, output, audit=audit)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            rows.append(evaluated)
            all_snapshots.append(snapshot)
        all_rows.extend(rows)
        blocks.append({"first_seed": first, "last_seed": last, "deals": [row["seed"] for row in rows],
                       "summary": {str(cap): _counts(rows, cap) for cap in ROOT_CAPS}})
        print(f"measured {len(rows)} root deals in {first}–{last}", file=sys.stderr, flush=True)
    for name, rows in ((CASES, all_rows), (SNAPSHOTS, all_snapshots)):
        path = output / name
        write_jsonl(path, rows)
        refs[name] = _reference(path, path.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "reserved_validation_deals": paired.RESERVED,
            "incumbent_wins": [row["seed"] for row in all_rows if row["incumbent"]], "prior_gain_opportunities": opportunities,
            "focus_deals": list(FOCUS), "blocks": blocks, "summary": {str(cap): _counts(all_rows, cap) for cap in ROOT_CAPS}}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical root-first reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_preprobe_gate"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {file.relative_to(output) for file in (output / "traces").rglob("*.json")}
        for root in (primary.parent, duplicate.parent):
            if traces != {file.relative_to(root) for file in (root / "traces").rglob("*.json")}:
                raise ValueError("the winning trace inventories differ")
        for name in (Path(primary.name), Path(CASES), Path(SNAPSHOTS), *sorted(traces)):
            original = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent root-first result differs for {name}")
    counts = list(report["summary"].values())
    deals = sum(len(block["deals"]) for block in report["blocks"])
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True, "deals_reproduced": deals,
            "root_checkpoints_reproduced": deals * len(ROOT_CAPS), "winning_traces_reproduced": len(traces),
            "candidate_outcomes_reproduced": sum(2 * row["candidates_measured"] for row in counts),
            "ordinary_panels_reproduced": sum(row["ordinary_measured"] for row in counts),
            "replacement_panels_reproduced": sum(row["replacements_measured"] for row in counts),
            "bounded_replacement_panels_verified": sum(row["replacements_bounded"] for row in counts),
            "training_reservation_disjointness_verified": True, "reserved_or_observed_deals_used_for_training": False}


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
        print(f"root-first budget labels failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
