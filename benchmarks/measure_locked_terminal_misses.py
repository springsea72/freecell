"""Diagnose the unsuccessful deals in the verified 50-deal terminal comparison."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_locked_terminal_readout as holdout
from benchmarks import verify_finalist_probe_route_choice as checkpoint
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_finalist_panel_supervision import _panels
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_fusion import score_pending_openings
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


fixed, trials = holdout.fixed, holdout.trials
inventory, collection = fixed.inventory, fixed.collection
promotion = collection.correction.promotion
first_probe = inventory.first_probe
LATE = int(fixed.LATE)
ROOT, MODEL = inventory.peak.CONTINUE, inventory.peak.MODEL
CAP, TOTAL = fixed.CAP, holdout.TOTAL
PROBE_ALLOCATION = FALLBACK_NODES + LATE - CAP
SETTINGS = {
    "holdout": holdout.SETTINGS, "candidate_queue_cap": CAP, "candidate_scope": "all_eight_shortlist_representatives",
    "root_costs_after_model_probes": {"20": first_probe.FIRST_PROBE_ALLOCATION, "40": checkpoint.ALLOCATION,
                                      "120": PROBE_ALLOCATION},
    "replacement": "one_partner_only_keep_frozen_leader_and_normal_terminal_scores",
    "usage": "diagnostic_only_no_fitting_or_policy_selection",
}


def _inputs(proof, target):
    source, report, ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    lock, _ = read_file_reference(source, report["inputs"]["verified_candidate"]["verification"])
    runtime, readouts, reserved, refs = holdout._inputs(lock, source)
    rows = report["cases"]
    if (report["settings"] != holdout.SETTINGS or report["inputs"] != refs or report["deals"] != holdout.DEALS
            or [row["seed"] for row in rows] != holdout.DEALS or report["excluded_observation_deals"] != reserved
            or set(holdout.DEALS) & set(reserved) or report["summary"] != holdout._summary(rows)
            or not receipt["byte_identical_reproduction"] or not receipt["locked_readouts_used_without_refitting"]
            or receipt["full_game_arms_reproduced"] != len(rows) * len(holdout.METHODS)):
        raise ValueError("expected the verified, disjoint 50-deal terminal comparison")
    missed = [row for row in rows if not row["methods"][holdout.CONTROL]["outcome"]["solved"]]
    return missed, runtime, readouts, reserved, {"verified_holdout": ref}


def _initial(seed):
    board, stats = FreeCellGame(seed=seed), FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    evidence = {"result": collection._head(first), "peak_cards": stats.peak_cards, "first_peak_expansion": stats.first_peak_expansion}
    if queue is None:
        raise ValueError("a follow-up failure did not reach the first-stage node limit")
    return board, first, queue, evidence


def _play(paused, choices, position, first_expanded, expected):
    cap = paused.limit + FALLBACK_NODES - paused.spent
    starting = next(probe for probe in paused.second if probe.position == position)
    move = choices[position].move
    result = paused.finalist_continuations[position].resume(cap, on_pause=None)
    expanded = first_expanded + paused.expanded + result.expanded_nodes - starting.result.expanded_nodes
    if cap != CAP or result != expected or not 0 <= expanded <= FIRST_STAGE_NODES + paused.spent + cap - paused.limit == TOTAL:
        raise ValueError("the live finalist continuation differs from the independent cap or whole-deal allocation")
    return trials._outcome(result, cap, expanded, move)


def _label(seed, first, choice, finalists, output):
    result = solve(choice.board, CAP, PROBE_DEPTH, collapse_symmetries=True)
    outcome = collection._head(result)
    if result.solved:
        outcome["trace"] = _arm(seed, result, output, f"opening_{choice.index}.json", CAP, PROBE_DEPTH, opening=choice.move)["trace"]
    return {"index": choice.index, "position": first.position + 1, "move": move_to_dict(choice.move),
            "symmetry_class": choice.symmetry_class, "promoted": first.position in finalists, "outcome": outcome}, result


def _charged_root(seed, choices, runtime, paused, output, *, audit):
    stopped = {
        "20": first_probe._probe(choices, runtime, decision=lambda *_: False),
        "40": first_probe._probe(choices, runtime, finalist_decision=lambda *_: False),
        "120": paused,
    }
    stages = dict(zip(stopped, ("first_probe_stop", "finalist_probe_stop", "finalist_pause"), strict=True))
    rows = {}
    for stage, probe in stopped.items():
        board, _, queue, _ = _initial(seed)
        cap = TOTAL - probe.spent
        result = queue.resume(cap, on_pause=None)
        if (probe.phase != stages[stage] or probe.spent != SETTINGS["root_costs_after_model_probes"][stage]
                or not result.expanded_nodes + probe.expanded <= cap + probe.spent == TOTAL
                or audit and solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True) != result):
            raise ValueError("the charged root return changed its pause, allocation or result")
        outcome = trials._outcome(result, cap, result.expanded_nodes + probe.expanded, None)
        if result.solved:
            outcome["trace"] = _arm(seed, result, output, f"root_after_{stage}.json", cap, INITIAL_DEPTH)["trace"]
        rows[stage] = {"probe_allocated": probe.spent, "probe_expanded": probe.expanded, "outcome": outcome}
    return rows


def _replacement(choices, runtime, roster):
    _, (value, torch, _), readout = runtime
    positions = {choice.index: position for position, choice in enumerate(choices)}
    search = collection.previous.ranks._search(runtime[1], readout, {}, second_probe_nodes=LATE,
                                               promoted_positions=[positions[index] for index in roster])
    return search((choice.board for choice in choices), lambda _stage, pending: score_pending_openings(pending, value, torch),
                  pause_at_finalists=True)


def _winning_panels(choices, runtime, paused, known, first_expanded):
    roster = [choices[probe.position].index for probe in paused.second]
    winners = {index for index, result in known.items() if result.solved}
    panels = [(None, None, roster)]
    panels.extend(entry for entry in _panels(roster, list(known)) if entry[1] in winners)
    rows = []
    for slot, incoming, target in panels:
        winning = winners.intersection(target)
        if not winning:
            continue
        fresh = (first_probe._probe(choices, runtime, pause_at_finalists=True) if slot is None
                 else _replacement(choices, runtime, target))
        if (fresh.phase != "finalist_pause" or [choices[probe.position].index for probe in fresh.second] != target
                or fresh.first != paused.first or fresh.spent != paused.spent):
            raise ValueError("the winning panel did not preserve the live probes or allocation")
        selected = choices[fresh.chosen].index
        observed = _play(fresh, choices, fresh.chosen, first_expanded, known[selected])
        forced = {str(index): _play(fresh, choices, position, first_expanded, known[index])
                  for position, choice in enumerate(choices) if (index := choice.index) in winning and index != selected}
        rows.append({"finalists": target, "replaced_slot": None if slot is None else slot + 1, "incoming": incoming,
                     "selected": selected, "joint": observed, "forced_winners": forced})
    return rows


def _case(archived, runtime, readouts, output, *, audit):
    seed = archived["seed"]
    current, candidate = (archived["methods"][name] for name in holdout.METHODS)
    board, first, queue, evidence = _initial(seed)
    route = ROOT if tail_peak_improved(evidence["peak_cards"], evidence["first_peak_expansion"], first.expanded_nodes,
                                        tail_expansions=holdout.WINDOW) else MODEL
    if evidence != current["first_stage"] or evidence != candidate["first_stage"] or route != current["route"] or route != candidate["route"]:
        raise ValueError("the original first stage or route changed")
    root = queue.resume(TOTAL, on_pause=None)
    original = trials._outcome(root, TOTAL, root.expanded_nodes, None)
    if route == ROOT and (original != current["outcome"] or original != candidate["outcome"]):
        raise ValueError("the real original queue did not match the archived failure")
    if audit and solve(board, TOTAL, INITIAL_DEPTH, collapse_symmetries=True) != root:
        raise ValueError("the independently capped original queue changed")
    if root.solved:
        minimum = root.generated_nodes + 1
        if solve(board, minimum - 1, INITIAL_DEPTH, collapse_symmetries=True).solved or solve(
            board, minimum, INITIAL_DEPTH, collapse_symmetries=True,
        ) != root:
            raise ValueError("the root winning budget boundary did not reproduce")
        original["minimum_winning_budget"] = minimum
        original["trace"] = _arm(seed, root, output, "original_queue.json", TOTAL, INITIAL_DEPTH)["trace"]

    choices = promotion._choices(seed, runtime)
    paused = first_probe._probe(choices, runtime, pause_at_finalists=True)
    finalists = {probe.position: probe for probe in paused.second}
    if (paused.phase != "finalist_pause" or paused.limit != LATE or paused.spent != PROBE_ALLOCATION
            or len(finalists) != holdout.SETTINGS["finalists"] or finalists.keys() != paused.finalist_continuations.keys()
            or len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != len(choices)):
        raise ValueError("expected the full unchanged three-finalist search")
    probes = holdout.backup._probe_record(choices, paused)
    selections, decision = holdout._decision(choices, paused, runtime, readouts, audit=audit)
    labels, known = [], {}
    for probe in paused.first:
        choice = choices[probe.position]
        label, result = _label(seed, probe, choice, finalists, output)
        labels.append(label)
        known[choice.index] = result
        if audit:
            inventory._check_resumed(choice, probe, finalists.get(probe.position), paused.finalist_continuations, result)
    ordinary = promotion._trial_search(choices, runtime, promotion.CONTROL, {})
    selected = choices[ordinary.chosen].index
    terminal = trials._outcome(ordinary.result, ordinary.limit, first.expanded_nodes + ordinary.expanded, choices[ordinary.chosen].move)
    if (ordinary.chosen != selections[holdout.CONTROL] or holdout.backup._probe_record(choices, ordinary) != probes
            or (ordinary.phase, ordinary.limit, ordinary.spent) != ("continuation", CAP, FALLBACK_NODES)
            or ordinary.result != known[selected] or terminal["total_expanded_nodes"] > TOTAL):
        raise ValueError("the ordinary model route did not match the original probes, budget or candidate label")
    if route == MODEL:
        for method, reference in ((holdout.CONTROL, current), (holdout.CANDIDATE, candidate)):
            index = choices[selections[method]].index
            expected = terminal if method == holdout.CONTROL else trials._outcome(
                known[index], CAP, first.expanded_nodes + paused.expanded + known[index].expanded_nodes
                - finalists[selections[method]].result.expanded_nodes, choices[selections[method]].move,
            )
            if (probes != reference["probes"] or decision != reference["decision"] or index != reference["selected"]
                    or expected != reference["outcome"] or reference["allocated"] != TOTAL):
                raise ValueError("a real model route does not match the previous comparison")
    winning = [row["index"] for row in labels if row["outcome"]["solved"]]
    promoted = [row["index"] for row in labels if row["outcome"]["solved"] and row["promoted"]]
    charged_root = _charged_root(seed, choices, runtime, paused, output, audit=audit) if route == MODEL and root.solved else {}
    panels = _winning_panels(choices, runtime, paused, known, first.expanded_nodes) if winning else []
    return {"seed": seed, "observed_route": route, "first_stage": evidence, "original_queue": original,
            "model": {"finalists": [choices[probe.position].index for probe in paused.second], "selected": selected,
                      "outcome": terminal, "probes": probes, "terminal_scores": decision},
            "winning_openings": winning, "promoted_winners": promoted, "candidates": labels,
            "root_returns": charged_root, "winning_panels": panels}


def _summary(rows):
    return {"deals": len(rows), "routes": dict(Counter(row["observed_route"] for row in rows)),
            "candidate_labels": sum(len(row["candidates"]) for row in rows),
            "winning_candidates": sum(len(row["winning_openings"]) for row in rows),
            "model_routed_with_root_win": [row["seed"] for row in rows if row["observed_route"] == MODEL and row["original_queue"]["solved"]],
            "root_routed_with_model_option": [row["seed"] for row in rows if row["observed_route"] == ROOT and row["winning_openings"]],
            "with_unpromoted_winner": [row["seed"] for row in rows if set(row["winning_openings"]) - set(row["promoted_winners"])],
            "with_unselected_promoted_winner": [row["seed"] for row in rows if set(row["promoted_winners"]) - {row["model"]["selected"]}],
            "without_a_winning_queue": [row["seed"] for row in rows if not row["winning_openings"] and not row["original_queue"]["solved"]]}


def _run(proof, output, *, audit=False):
    archived, runtime, readouts, reserved, refs = _inputs(proof, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for row in archived:
        try:
            rows.append(_case(row, runtime, readouts, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {row['seed']}: {exc}") from exc
        print(f"checked original queue and eight candidates on {row['seed']}", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "diagnostic_deals": [row["seed"] for row in rows],
            "excluded_observation_deals": reserved, "summary": _summary(rows), "cases": rows}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical failure diagnoses")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_holdout"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for directory in (primary.parent, duplicate.parent):
            if {path.relative_to(directory) for path in (directory / "traces").rglob("*.json")} != traces:
                raise ValueError("the reproduced winning trace inventories differ")
        for name in {Path(primary.name), *traces}:
            original = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent root or opening search differs for {name}")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "original_queues_reproduced": len(report["cases"]), "candidate_queues_reproduced": report["summary"]["candidate_labels"],
            "charged_root_returns_reproduced": sum(len(row["root_returns"]) for row in report["cases"]),
            "winning_panels_reproduced": sum(len(row["winning_panels"]) for row in report["cases"]),
            "winning_traces_reproduced": len(traces), "diagnostic_deals_used_for_fitting": False}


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
        print(f"terminal failure diagnosis failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
