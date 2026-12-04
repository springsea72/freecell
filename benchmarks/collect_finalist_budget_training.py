"""Collect fresh terminal budget labels only where the incumbent routes to the model."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_augmented_terminal_corrections as correction
from benchmarks import measure_corrected_finalist_budget_intervals as limits
from benchmarks.analyze_opening_finalist_joint_holdout_successors import _shortest_win
from benchmarks.build_additional_route_training import _arm
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.measure_winning_node_limits import _scan_to_win
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_fusion import score_pending_openings
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


peak, terminal, previous = limits.peak, correction.terminal, limits.previous
snapshots = correction.promotion.collection.snapshots
DEALS = list(range(9501, 10001))
EXTENSION_BLOCKS = (range(10001, 10501), range(10501, 11001), range(11001, 11501))
STAGES = (40, limits.PROBE)
SETTINGS = {"routing": peak.BASELINE, "first_stage_cap": FIRST_STAGE_NODES,
            "full_game_cap": FIRST_STAGE_NODES + FALLBACK_NODES, "shortlist_width": OPENING_CANDIDATE_LIMIT,
            "stages": list(STAGES), "finalists": 3, "branch_probe_cost": previous.PROBE_COST,
            "finalist_cap": limits.CAP, "selector": correction.AUGMENTED,
            "partition": "budget_training_only", "observation_usage": "none"}


def _inputs(proof, target, deals):
    source, budget, budget_ref = _archive(proof, target, summary_key="disjoint_training_and_reservation_verified")
    receipt = json.loads(proof.read_bytes())
    corrected_path, comparison, corrected_ref = _linked_archive(
        source, budget["inputs"]["verified_corrected_finalists"], target, summary_key="lock_reproduced_before_observation")
    anchor, _ = read_file_reference(corrected_path, comparison["inputs"]["verified_independent_scores"]["verification"])
    lock_path, lock_raw = read_file_reference(corrected_path, comparison["inputs"]["selection"])
    lock = json.loads(lock_raw)
    data, *_ = correction._inputs(anchor, target)
    _, _, _, _, _, runtimes, reserved, _, _, _, routes, _, _ = data
    prior_deals = {row["seed"] for group in budget["groups"].values() for row in group}
    fit_deals = {seed for fold in lock["folds"] for seed in fold["validation_seeds"]}
    forbidden = set(deals) | set(reserved)
    if (budget["settings"] != limits.SETTINGS or comparison["settings"] != correction.SETTINGS
            or len(prior_deals) != receipt["matched_deals"] or not fit_deals <= prior_deals
            or prior_deals & forbidden or set(deals) & set(reserved)
            or receipt["reserved_deals_used"] is not False or budget["reserved_validation_deals"] != reserved
            or comparison["reserved_validation_deals"] != reserved or lock["selected"] != correction.CONTROL):
        raise ValueError("expected the verified incumbent, the locked experimental correction, and a disjoint training batch")
    label_proof = corrected_path.parent.parent / "additional_route_training_9201_9500" / "verification.json"
    label_path, labels, label_ref = _archive(label_proof, target, summary_key="training_reservation_disjointness_verified")
    manifest, manifest_raw = read_file_reference(label_path, labels["inputs"]["frozen_manifest"])
    fitting, fitting_raw = read_file_reference(label_path, labels["inputs"]["opening_fit_splits"])
    _check_model_splits(manifest, manifest_raw, forbidden)
    if (any(forbidden & set(seeds) for seeds in json.loads(fitting_raw)["splits"].values())
            or any(forbidden & group.keys() for group in routes.values()) or labels["reserved_validation_deals"] != reserved):
        raise ValueError("new terminal budget labels overlap existing training or validation splits")
    refs = {"verified_budget_intervals": budget_ref, "verified_corrected_finalists": corrected_ref,
            "selection": _reference(lock_path, lock_raw, target), "verified_route_training": label_ref,
            "frozen_manifest": _reference(manifest, manifest_raw, target), "opening_fit_splits": _reference(fitting, fitting_raw, target)}
    return runtimes["additional_training_deals"], reserved, lock, refs


def _head(result):
    return {"solved": result.solved, "reason": result.reason, "expanded_nodes": result.expanded_nodes,
            "generated_nodes": result.generated_nodes}


def _probe_records(choice, attempt, *, audit, cap=limits.CAP):
    observed, full = snapshots._measure_pauses(choice.board, fixed=audit, stages=STAGES, cap=cap)
    late, _, late_result = observed[-1]
    if late_result != attempt.result or late != attempt.pending:
        raise ValueError(f"the 120-node readout changed for opening {choice.index}")
    readings = {str(stage): snapshots._snapshot(snapshots._pending_record(node, source), node, result)
                for stage, (node, source, result) in zip(STAGES, observed, strict=True)}
    return readings, full


def _minimum(seed, choice, probe, queue, full, output, *, audit):
    cap, below, won = _scan_to_win(probe.result, queue, limits.PROBE, limits.CAP)
    if won != full or cap != won.generated_nodes + 1:
        raise ValueError(f"retained winning queue changed on {seed}/{choice.index}")
    minimum = {"minimum_nodes": cap, "one_below_reason": below.reason}
    if audit and _shortest_win(choice.board, _result_fields(full), limits.CAP, limits.PROBE) != minimum:
        raise ValueError(f"independent cap search changed on {seed}/{choice.index}")
    saved = _arm(seed, won, output, f"index_{choice.index}_minimum.json", cap, PROBE_DEPTH, opening=choice.move)
    return {**minimum, "winning_trace": saved["trace"]}


def _readout(record, runtime, anchor, coefficients):
    _, (value, torch, _), _ = runtime
    first, last = (record["snapshots"][str(stage)]["state"] for stage in STAGES)
    independent = terminal._independent_scores(record, runtime)
    base = terminal._scores(anchor, {record["index"]: independent})[record["index"]]
    delta = correction._residual(coefficients, [correction._delta(first, last, value.model, torch)], torch)[0]
    return {"independent_scores": list(independent), "anchor_score": base,
            "encoded_correction": delta, "corrected_score": base + delta}


def _panel(row, paused, choices, runtime, lock, output, *, audit):
    if (paused.spent != previous.PROBE_COST or len(paused.second) != SETTINGS["finalists"] or paused.expanded > paused.spent):
        raise ValueError(f"the fresh 120-node panel changed the shared budget on {row['seed']}")
    seed = row["seed"]
    _, (_, torch, _), _ = runtime
    weight = lock["corrections"][correction.AUGMENTED]
    coefficients = torch.tensor([weight], dtype=torch.float32)
    records, outcomes, scores, minima = [], {}, {}, {}
    for probe in paused.second:
        choice = choices[probe.position]
        index = choice.index
        readings, full = _probe_records(choice, probe, audit=audit)
        outcomes[index] = _result_fields(full)
        record = {"index": index, "probe_order": probe.position + 1, "move": move_to_dict(choice.move),
                  "symmetry_class": choice.symmetry_class, "snapshots": readings, "outcome": _head(full)}
        if probe.pending is not None:
            readout = _readout(record, runtime, lock["anchor"], coefficients)
            scores[index] = readout["corrected_score"]
            record.update(readout, baseline_joint_score=probe.value)
        if full.solved:
            minima[str(index)] = _minimum(seed, choice, probe, paused.finalist_continuations[probe.position], full, output, audit=audit)
        records.append(record)
    incumbent = choices[paused.chosen].index
    position = {choice.index: i for i, choice in enumerate(choices)}
    alternative = max(scores, key=lambda index: (scores[index], -position[index]))
    if audit:
        evaluate = correction._live_correction(weight, runtime)
        for expected, anchor, adjust in ((incumbent, None, None), (alternative, lock["anchor"], evaluate)):
            live = terminal._live(choices, runtime, outcomes, anchor, None, gated=False, correction=adjust)
            if live["selected"] != expected or live["finalists"] != [item["index"] for item in records]:
                raise ValueError(f"the complete live selector or promotion changed on {seed}")
    row.update(won=outcomes[incumbent]["solved"], corrected_won=outcomes[alternative]["solved"],
               incumbent=incumbent, alternative=alternative, corrected_gap=scores[alternative] - scores[incumbent],
               finalists=records, minimum_caps=minima, bounds=limits._bounds(incumbent, alternative, minima))


def _case(seed, runtime, lock, output, *, audit):
    board, stats = FreeCellGame(seed=seed), FoundationStats()
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if audit:
        independent = FoundationStats()
        if (solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=independent) != first
                or (stats.peak_cards, stats.first_peak_expansion) != (independent.peak_cards, independent.first_peak_expansion)):
            raise ValueError(f"independent first-stage search changed on {seed}")
    row = {"seed": seed, "first": _head(first), "peak_cards": stats.peak_cards,
           "first_peak_expansion": stats.first_peak_expansion}
    if queue is None:
        return {**row, "route": "first_stage", "won": first.solved}
    if tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=peak.WINDOW):
        cap = SETTINGS["full_game_cap"]
        root = solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True) if audit else queue.resume(cap, on_pause=None)
        return {**row, "route": peak.CONTINUE, "won": root.solved, "root": _head(root)}
    del queue
    choices = correction.promotion._choices(seed, runtime)
    _, (value, torch, _), readout = runtime
    search = previous.ranks._search(runtime[1], readout, {}, second_probe_nodes=limits.PROBE)
    paused = search((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                    pause_at_finalists=True)
    row.update(route=peak.MODEL, phase=paused.phase, shortlist=[choice.index for choice in choices],
               probe_expanded=paused.expanded, probe_allocated=paused.spent)
    if (len(choices) != OPENING_CANDIDATE_LIMIT or paused.expanded > paused.spent or paused.spent > FALLBACK_NODES):
        raise ValueError(f"actual model branch violated the fixed shortlist or probe budget on {seed}")
    if paused.phase == "finalist_pause":
        _panel(row, paused, choices, runtime, lock, output, audit=audit)
    else:
        row["won"] = paused.result is not None and paused.result.solved
        if row["won"]:
            choice = choices[paused.chosen]
            if audit and solve(choice.board, paused.limit, PROBE_DEPTH, collapse_symmetries=True) != paused.result:
                raise ValueError(f"independent early model victory changed on {seed}")
            row["early_win"] = _arm(seed, paused.result, output, "early_model_win.json", paused.limit, PROBE_DEPTH, opening=choice.move)
    return row


def _summary(rows):
    panels = [row for row in rows if "bounds" in row]
    changed = [row for row in panels if not row["bounds"]["agreed"]]
    return {"routes": dict(Counter(row["route"] for row in rows)), "incumbent_wins": sum(row["won"] for row in rows),
            "terminal_panels": len(panels), "finalist_pairs_of_readouts": sum(len(row["finalists"]) for row in panels),
            "winning_minima": sum(len(row["minimum_caps"]) for row in panels), "disagreements": len(changed),
            "changed_adds_a_win": [row["seed"] for row in changed if row["corrected_won"] and not row["won"]],
            "changed_loses_a_win": [row["seed"] for row in changed if row["won"] and not row["corrected_won"]],
            "changed_both_solve": [row["seed"] for row in changed if row["won"] and row["corrected_won"]],
            "changed_neither_solves": [row["seed"] for row in changed if not row["won"] and not row["corrected_won"]]}


def _extension(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    budget, _ = read_file_reference(source, report["inputs"]["verified_budget_intervals"]["verification"])
    if (report["settings"] != SETTINGS or report["training_deals"] != DEALS
            or [row["seed"] for row in report["cases"]] != DEALS or report["summary"] != _summary(report["cases"])
            or receipt["first_stages_independently_reproduced"] != len(DEALS)
            or receipt["full_live_selectors_reproduced"] != 2 * report["summary"]["terminal_panels"]
            or receipt["reserved_deals_used"] is not False):
        raise ValueError("expected the verified 9501–10000 budget training collection")
    return budget, report, reference


def _collect(deals, runtime, lock, output, *, audit):
    rows = []
    for count, seed in enumerate(deals, 1):
        rows.append(_case(seed, runtime, lock, output, audit=audit))
        if count % 50 == 0:
            print(f"collected routed terminal budgets on {count}/{len(deals)} deals", file=sys.stderr, flush=True)
    return rows


def _run(proof, output, *, audit=False, extended=False):
    target = output / "comparison.json"
    if extended:
        budget, earlier, extension_ref = _extension(proof, target)
        deals = [seed for block in EXTENSION_BLOCKS for seed in block]
    else:
        budget, deals = proof, DEALS
    runtime, reserved, lock, refs = _inputs(budget, target, deals)
    if extended:
        if (set(deals) & set(earlier["training_deals"]) or earlier["reserved_validation_deals"] != reserved
                or any(earlier["inputs"][name]["sha256"] != refs[name]["sha256"]
                       for name in ("selection", "frozen_manifest", "opening_fit_splits"))):
            raise ValueError("extension must be deal-isolated and use the same locked scores")
        refs["previous_training_collection"] = extension_ref
    output.mkdir(parents=True, exist_ok=audit)
    rows = _collect(deals, runtime, lock, output, audit=audit)
    report = {"settings": SETTINGS, "inputs": refs, "training_deals": deals, "reserved_validation_deals": reserved,
              "summary": _summary(rows), "cases": rows}
    if extended:
        by_seed = {row["seed"]: row for row in rows}
        report["blocks"] = [{"first_seed": block[0], "last_seed": block[-1],
                             "summary": _summary([by_seed[seed] for seed in block])} for block in EXTENSION_BLOCKS]
    return report


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical budget training collections")
    report = json.loads(raw)
    extended = "previous_training_collection" in report["inputs"]
    origin = "previous_training_collection" if extended else "verified_budget_intervals"
    proof, _ = read_file_reference(comparison, report["inputs"][origin]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        rebuilt = _run(proof, output, audit=True, extended=extended)
        write_json(output / comparison.name, rebuilt)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (comparison.parent, duplicate.parent):
            if {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")} != traces:
                raise ValueError("the new trace inventory changed on replay")
        for name in {Path(comparison.name), *traces}:
            primary = comparison.parent / name
            copy = duplicate if name == Path(comparison.name) else duplicate.parent / name
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the fixed re-search differs for {name}")
    summary = report["summary"]
    receipt = {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
               "training_reservation_disjointness_verified": True, "reserved_deals_used": False,
               "first_stages_independently_reproduced": len(report["cases"]), "routes_reproduced": summary["routes"],
               "full_live_selectors_reproduced": 2 * summary["terminal_panels"],
               "fixed_and_resumed_minima_reproduced": summary["winning_minima"], "winning_traces_reproduced": len(traces)}
    if extended:
        receipt["training_blocks_reproduced"] = [[block["first_seed"], block["last_seed"]] for block in report["blocks"]]
    return receipt


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--extend-from", type=Path, help="verified 9501–10000 collection to extend to 11500")
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            source = args.verification if args.verification is not None else args.extend_from
            data = _run(source.resolve(), comparison.parent, extended=args.extend_from is not None)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"terminal budget training collection failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
