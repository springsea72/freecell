"""Collect paid root returns and verify queue reuse through 5-, 10-, and 20-node probes."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_root_probe_protection as protection
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, paused_opening_node
from solver import FoundationStats, solve_with_continuation


base = protection.base
paired = base.paired
BUCKETS = (5, 10)
SIGNALS = "preview_signals.jsonl"
SETTINGS = {"source": protection.SETTINGS, "preview_nodes_per_opening": list(BUCKETS),
            "first_probe_nodes_per_opening": paired.first_probe.FIRST_PROBE_NODES,
            "first_stage_nodes": FIRST_STAGE_NODES, "total_nodes": paired.TOTAL,
            "preview_readout": "frozen_scores_and_existing_20_node_readout_on_shallower_states",
            "comparison": "paid_return_or_resume_unchanged_20_node_model_from_same_live_opening_queues"}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    previous, _ = read_file_reference(source, report["inputs"]["verified_root_probe_gates"]["verification"])
    groups, ranges, signals, runtime, excluded, _, _, refs = protection._inputs(previous, target)
    receipt = json.loads(proof.read_bytes())
    rows = [row for group in groups for row in group]
    recorded = [row for block in report["blocks"] for row in block["cases"]]
    seeds = [row["seed"] for row in rows]
    opportunities = report["opportunities"]["seeds"]
    if (report["settings"] != protection.SETTINGS or report["reserved_validation_deals"] != paired.RESERVED
            or report["excluded_observation_deals"] != excluded or report["qualified"] or report["locked"]
            or seeds != [row["seed"] for row in recorded] or seeds != list(signals) or len(seeds) != 546
            or report["incumbent_wins"] != [row["seed"] for row in rows if row["won"]]
            or set(seeds).intersection(excluded + paired.RESERVED)
            or len(opportunities) != 26 or not set(opportunities).issubset(seeds)
            or [row["seed"] for row in report["focus"]] != list(protection.FOCUS)
            or receipt["held_out_deals_reproduced"] != len(seeds) or receipt["gain_opportunities_recounted"] != len(opportunities)
            or not receipt["byte_identical_reproduction"] or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected the already verified six disjoint root cohorts and their observed-model opportunities")
    return groups, ranges, signals, runtime, excluded, opportunities, {"verified_root_probe_protection": reference, **refs}


def _preview_signal(seed, choices, checkpoint, runtime, *, audit):
    limit, probes, allocated, expanded = checkpoint
    if (len(probes) != OPENING_CANDIDATE_LIMIT or allocated != len(probes) * limit
            or expanded != sum(probe.result.expanded_nodes for probe in probes) or expanded > allocated):
        raise ValueError("the preview frontier did not charge each opening exactly once")
    if audit:
        for choice, probe in zip(choices, probes, strict=True):
            pauses, stats = [], FoundationStats()
            cold, _ = solve_with_continuation(choice.board, limit, PROBE_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                               on_pause=pauses.append, pause_frontier_limit=1)
            if (cold != probe.result or paused_opening_node(cold, pauses) != (probe.pending, probe.source)
                    or probe.foundation_peak != (stats.peak_cards, stats.first_peak_expansion)):
                raise ValueError(f"independent {limit}-node opening state changed for {seed}/{probe.position}")
    return {"nodes_per_opening": limit, **paired.first_probe._signals(seed, choices, (probes, allocated, expanded), runtime, audit=False)}


def _search_previews(choices, runtime, saved):
    previews, first = {}, []

    def report_preview(limit, probes, allocated, expanded):
        previews[limit] = (limit, probes, allocated, expanded)
        return True

    def report_first(probes, allocated, expanded):
        first.append((probes, allocated, expanded))
        return True

    model = paired.first_probe._probe(choices, runtime, decision=report_first, preview_nodes=BUCKETS, preview_decision=report_preview)
    if tuple(previews) != BUCKETS or len(first) != 1:
        raise ValueError("expected both previews and the recorded full first-probe checkpoint")
    _, spent, expanded = first[0]
    if spent != saved["allocated"] or expanded != saved["expanded"]:
        raise ValueError("resuming the previews changed the paid 20-node frontier")
    return model, previews, first[0]


def _stop_charges(choices, runtime, previews):
    charges = {}
    for cap in BUCKETS:
        def stop(limit, probes, allocated, expanded):
            if previews[limit] != (limit, probes, allocated, expanded):
                raise ValueError("stopping at the preview changed the resumed opening queues")
            return limit < cap

        stopped = paired.first_probe._probe(choices, runtime, preview_nodes=BUCKETS, preview_decision=stop)
        _, probes, allocated, expanded = previews[cap]
        if (stopped.phase != "preview_probe_stop" or stopped.chosen is not None or stopped.second
                or stopped.limit != cap or tuple(stopped.first) != probes or stopped.spent != allocated or stopped.expanded != expanded):
            raise ValueError("the return plan spent nodes beyond the chosen preview")
        charges[f"after_{cap}"] = stopped.spent, stopped.expanded
    return charges


def _case(row, archival, runtime, source, output, scratch, *, audit):
    seed = row["seed"]
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True,
                                           foundation_stats=stats, on_pause=pauses.append, pause_frontier_limit=base.root_reader.COUNT)
    if (queue is None or len(pauses) != 1 or row["first_stage"] != paired.collection._head(first)
            or not tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=paired.holdout.WINDOW)
            or base.root_reader._pause_record(seed, first, stats, pauses[0]) != archival["root_pause"]):
        raise ValueError("the staged comparison changed the incumbent root checkpoint")
    choices = paired.promotion._choices(seed, runtime)
    model_search, checkpoints, full = _search_previews(choices, runtime, archival["first_probe"])
    if paired.first_probe._signals(seed, choices, full, runtime, audit=False) != archival["first_probe"]:
        raise ValueError("resuming to 20 nodes changed a first-probe board, score or outcome")
    model = paired._model_arm(seed, model_search, choices, first, scratch, {}, audit=audit)
    replay = base._bind_outcome(model, row["model"], source, scratch, output / "comparison.json")
    charges = _stop_charges(choices, runtime, checkpoints)
    arms = paired._resume_root_arms(seed, board, first, queue, charges, output, audit=audit)
    for cap in BUCKETS:
        route = arms[f"after_{cap}"]
        if route["outcome"]["solved"] and not row["won"]:
            raise ValueError("the lower-budget root return solved a deal the original root lost")
    if arms["after_10"]["outcome"]["solved"] and not arms["after_5"]["outcome"]["solved"]:
        raise ValueError("the larger root allowance changed a verified win")
    if row["root"]["after_20"]["outcome"]["solved"] and not arms["after_10"]["outcome"]["solved"]:
        raise ValueError("the prior paid root win did not survive a smaller preview charge")
    signal = {"seed": seed, "root_pause": archival["root_pause"],
              "previews": [_preview_signal(seed, choices, checkpoints[cap], runtime, audit=audit) for cap in BUCKETS]}
    return {"seed": seed, "direct_root": row["won"], "paid_root_after_20": row["root"]["after_20"]["outcome"]["solved"],
            "paid_root": arms, "continued_model": replay}, signal


def _summary(rows):
    risk = [row for row in rows if row["direct_root"] and not row["paid_root_after_20"]]
    return {"deals": len(rows), "incumbent_wins": sum(row["direct_root"] for row in rows),
            "wins_after_20": sum(row["paid_root_after_20"] for row in rows),
            "lost_after_20": [row["seed"] for row in risk],
            "wins_continued_model": [row["seed"] for row in rows if row["continued_model"]["outcome"]["solved"]],
            "levels": {str(cap): {
                "wins": sum(row["paid_root"][f"after_{cap}"]["outcome"]["solved"] for row in rows),
                "lost_vs_direct": [row["seed"] for row in rows if row["direct_root"] and not row["paid_root"][f"after_{cap}"]["outcome"]["solved"]],
                "saved_vs_20": [row["seed"] for row in risk if row["paid_root"][f"after_{cap}"]["outcome"]["solved"]],
                "probe_expanded_total": sum(row["paid_root"][f"after_{cap}"]["probe_expanded"] for row in rows),
            } for cap in BUCKETS}}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, ranges, archived, runtime, excluded, opportunities, refs = _inputs(proof, target)
    history, _ = read_file_reference(target, refs["verified_historical_root_training"]["report"])
    recent, _ = read_file_reference(target, refs["verified_bidirectional_training"]["report"])
    output.mkdir(parents=True, exist_ok=audit)
    signals, blocks = [], []
    with TemporaryDirectory(dir=output.parent) as scratch_dir:
        scratch = Path(scratch_dir)
        for (lower, upper), group in zip(ranges, groups, strict=True):
            cases = []
            for row in group:
                seed = row["seed"]
                source = history if seed < paired.DEALS[0] else recent
                try:
                    actual, signal = _case(row, archived[seed], runtime, source, output, scratch, audit=audit)
                except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                    raise ValueError(f"deal {seed}: {exc}") from exc
                cases.append(actual)
                signals.append(signal)
            blocks.append({"first_seed": lower, "last_seed": upper, "cases": cases, "summary": _summary(cases)})
            print(f"replayed both preview returns and the 20-node model on {len(cases)} deals in {lower}–{upper}", file=sys.stderr, flush=True)
    rows = [row for block in blocks for row in block["cases"]]
    if [row["seed"] for row in rows] != list(archived) or [row["seed"] for row in signals] != list(archived):
        raise ValueError("a preview replay did not preserve its cohort and deal order")
    signal_path = output / SIGNALS
    write_jsonl(signal_path, signals)
    refs["preview_signals"] = _reference(signal_path, signal_path.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "summary": _summary(rows), "blocks": blocks,
            "focus": [row for row in rows if row["seed"] in protection.FOCUS],
            "gain_opportunities": [row for row in rows if row["seed"] in opportunities],
            "excluded_observation_deals": excluded, "reserved_validation_deals": paired.RESERVED}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical preview reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_root_probe_protection"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for root in (primary.parent, duplicate.parent):
            if {path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces:
                raise ValueError("the paid-root trace sets differ")
        for name in {Path(primary.name), Path(SIGNALS), *traces}:
            original = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent preview, outcome or trace changed in {name}")
    count = report["summary"]["deals"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True, "deals_reproduced": count,
            "preview_returns_reproduced": count * len(BUCKETS), "preview_states_independently_checked": count * len(BUCKETS) * OPENING_CANDIDATE_LIMIT,
            "continued_20_node_models_reproduced": count, "paid_root_winning_traces_reproduced": len(traces),
            "focus_deals_reproduced": len(report["focus"]), "gain_opportunities_recounted": len(report["gain_opportunities"]),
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
        print(f"root probe preview collection failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
