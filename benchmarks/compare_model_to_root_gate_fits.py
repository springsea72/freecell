"""Compare one-way route gates on four isolated blocks of actual model branches."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_directional_route_gates as direction
from benchmarks import compare_queue_state_routes as queue_features
from benchmarks import measure_routed_opening_opportunities as inventory
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import FoundationStats, solve, solve_with_continuation
from trace_io import move_to_dict


backup, collection, peak = inventory.backup, inventory.collection, queue_features.peak
BASELINE = queue_features.INCUMBENT
FEATURES = queue_features.CANDIDATES
METHODS = (BASELINE, *FEATURES)
DATASET, READOUTS = "first_pause_snapshots.jsonl", "route_readouts.json"
SETTINGS = {"source": inventory.SETTINGS, "features": queue_features.SETTINGS,
            "decision": "override_model_to_original_queue_only", "folds": "leave_one_existing_500_deal_block_out",
            "calibration": "preserve_every_training_win_then_maximize_added_wins_then_minimize_switches",
            "qualification": "preserve_all_held_out_incumbent_wins_and_add_at_least_one", "observation_usage": "none"}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_backup_scores"]["verification"])
    routed, runtime, reserved, _ = inventory._inputs(previous, target)
    if (report["settings"] != inventory.SETTINGS or report["excluded_observation_deals"] != reserved
            or receipt["original_queues_reproduced"] != len(routed) or receipt["observation_deals_used"] is not False
            or [row["seed"] for _, row in routed] != [row["seed"] for row in report["cases"]]
            or {row["seed"] for row in report["cases"]} & set(reserved)):
        raise ValueError("expected the verified original-queue and model outcomes for the four training blocks")
    cases = {}
    for (_, archived), known in zip(routed, report["cases"], strict=True):
        seed = archived["seed"]
        model = next(candidate["outcome"] for candidate in known["candidates"] if candidate["index"] == known["incumbent"])
        if (known["incumbent"] != archived["incumbent"] or model["solved"] != archived["won"] or known["first"] != archived["first"]
                or known["first_peak_expansion"] != archived["first_peak_expansion"]):
            raise ValueError(f"the matched route controls disagree on {seed}")
        cases[seed] = {"seed": seed, "first": archived["first"], "peak_cards": archived["peak_cards"],
                       "peak_age": archived["first"]["expanded_nodes"] - archived["first_peak_expansion"],
                       "first_peak_expansion": archived["first_peak_expansion"],
                       "root": peak._rebase_trace(known["original_queue"], source, target),
                       "model": {peak.CURRENT: {"outcome": peak._rebase_trace(model, source, target)}}}
        if peak._decision(cases[seed], peak.BASELINE) != (peak.MODEL, archived["won"]):
            raise ValueError(f"seed {seed} did not originate on the actual model branch")
    return cases, runtime, reserved, {"verified_route_outcomes": reference}


def _capture(case, *, audit):
    seed = case["seed"]
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                           on_pause=pauses.append, pause_frontier_limit=None if audit else queue_features.COUNT)
    if (queue is None or len(pauses) != 1 or collection._head(first) != case["first"] or stats.peak_cards != case["peak_cards"]
            or stats.first_peak_expansion != case["first_peak_expansion"]):
        raise ValueError(f"the 3,750-node first pause or foundation peak changed on {seed}")
    if audit and solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True) != first:
        raise ValueError(f"the original route pause differs from independently capped search on {seed}")
    return queue_features._pause_record(seed, first, stats, pauses[0]), queue


def _replay(case, snapshot, target, *, audit):
    recovered, queue = _capture(case, audit=audit)
    if recovered != snapshot:
        raise ValueError(f"the switched route did not reuse the actual first-pause frontier on {case['seed']}")
    return _resume_verified(case, queue, target, audit=audit)


def _resume_verified(case, queue, target, *, audit):
    result = queue.resume(inventory.TOTAL, on_pause=None)
    reference = case["root"]
    if collection._head(result) != {key: value for key, value in reference.items() if key != "trace"}:
        raise ValueError(f"the switched route differs from the verified original-queue continuation on {case['seed']}")
    if audit and solve(FreeCellGame(seed=case["seed"]), inventory.TOTAL, INITIAL_DEPTH, collapse_symmetries=True) != result:
        raise ValueError(f"the live switch differs from an independent 5,000-node search on {case['seed']}")
    if result.solved:
        _, payload = read_file_reference(target, reference["trace"])
        if json.loads(payload)["moves"] != [move_to_dict(move) for move in result.moves]:
            raise ValueError(f"the switched queue changes the verified victory path on {case['seed']}")
    return reference


_to_root = partial(direction._allow, target=peak.CONTINUE)


def _fit(rows, features, torch, *, methods=FEATURES):
    fits, training = {}, {}
    for name in methods:
        head = queue_features._fit(rows, features[name], torch)
        scores = queue_features._scores(head, rows, features[name], torch)
        margin = queue_features._choose_margin(rows, scores, decide=_to_root)
        decisions = {row["seed"]: _to_root(row, scores[row["seed"]], margin) for row in rows}
        summary = peak._summary(rows, decisions)
        if summary["lost"] or margin is not None and not summary["added"]:
            raise ValueError("the chosen training gate does not preserve prior wins")
        fits[name] = head, margin
        training[name] = summary
    return fits, training


def _held_out(rows, fits, features, snapshots, target, torch, *, audit, replay=_replay):
    scores = {name: queue_features._scores(head, rows, features[name], torch) for name, (head, _) in fits.items()}
    records = []
    for row in rows:
        seed = row["seed"]
        values = {name: table[seed] for name, table in scores.items()}
        routes = {BASELINE: peak._decision(row, peak.BASELINE), **{name: _to_root(row, values[name], margin)
                                                                 for name, (_, margin) in fits.items()}}
        record = {"seed": seed, "exclusive_winner": queue_features._truth(row), "scores": values,
                  "decisions": {name: {"route": route, "solved": solved} for name, (route, solved) in routes.items()}}
        if any(route == peak.CONTINUE for route, _ in routes.values()):
            record["live_original_queue"] = replay(row, snapshots[seed], target, audit=audit)
        records.append(record)
    return records


def _summary(rows, records, *, methods=METHODS):
    return {name: peak._summary(rows, {row["seed"]: (row["decisions"][name]["route"], row["decisions"][name]["solved"])
                                     for row in records}) for name in methods}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    cases, runtime, reserved, refs = _inputs(proof, target)
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(123)
    frozen = {name: parameter.detach().clone() for name, parameter in value.model.state_dict().items()}
    snapshots = {seed: _capture(row, audit=audit)[0] for seed, row in cases.items()}
    dataset = output / DATASET
    write_jsonl(dataset, snapshots.values())
    refs["first_pause_snapshots"] = _reference(dataset, dataset.read_bytes(), target)
    features = queue_features._encode_snapshots(snapshots.values(), value.model, torch)
    blocks, fold_fits = [], []
    for block in backup.BLOCKS:
        training = [row for seed, row in cases.items() if seed not in block]
        held = [row for seed, row in cases.items() if seed in block]
        fits, training_summary = _fit(training, features, torch)
        fitted = {name: queue_features._export(item) for name, item in fits.items()}
        fold_fits.append({"first_seed": block[0], "last_seed": block[-1], "training_seeds": [row["seed"] for row in training],
                          "held_out_seeds": [row["seed"] for row in held], "fits": fitted, "calibration": training_summary})
        records = _held_out(held, fits, features, snapshots, target, torch, audit=audit)
        changes = sum("live_original_queue" in row for row in records)
        blocks.append({"first_seed": block[0], "last_seed": block[-1], "cases": records, "summary": _summary(held, records),
                       "distinct_live_switches": changes})
        print(f"verified {len(held)} held-out pauses and replayed {changes} switches for {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    records = [row for block in blocks for row in block["cases"]]
    if len(records) != len(cases) or {row["seed"] for row in records} != cases.keys():
        raise ValueError("every captured pause must have one outcome outside its fitting block")
    summary = _summary(list(cases.values()), records)
    eligible = [name for name in FEATURES if summary[name]["added"] and not summary[name]["lost"]]
    selected, final = BASELINE, None
    if eligible:
        full, calibration = _fit(list(cases.values()), features, torch)
        eligible = [name for name in eligible if full[name][1] is not None]
        selected = min(eligible, default=BASELINE, key=lambda name: (-len(summary[name]["added"]), len(summary[name]["route_changes"])))
        if selected != BASELINE:
            final = {"method": selected, "readout": queue_features._export(full[selected]), "calibration": calibration[selected]}
    if any(not torch.equal(parameter, frozen[name]) for name, parameter in value.model.state_dict().items()):
        raise ValueError("route fitting changed the frozen encoder")
    lock = output / READOUTS
    write_json(lock, {"folds": fold_fits, "locked_independent_candidate": final})
    refs["route_readouts"] = _reference(lock, lock.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": blocks,
            "summary": summary, "eligible_for_independent_evaluation": eligible, "selected": selected,
            "exclusive_outcomes": {route: [row["seed"] for row in records if row["exclusive_winner"] == route]
                                   for route in (peak.CONTINUE, peak.MODEL)}}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical one-way route comparisons")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_route_outcomes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / comparison.name, report)
        for name in (comparison.name, DATASET, READOUTS):
            main, copy = comparison.parent / name, duplicate if name == comparison.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the independent route snapshots, refit or live continuation changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "held_out_blocks_reproduced": len(report["blocks"]), "first_pauses_reproduced": sum(len(block["cases"]) for block in report["blocks"]),
            "distinct_live_switches_reproduced": sum(block["distinct_live_switches"] for block in report["blocks"]),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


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
            target.parent.mkdir(parents=True, exist_ok=False)
            data = _run(args.verification.resolve(), target.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"model-to-original route gate comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
