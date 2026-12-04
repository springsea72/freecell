"""Compare first-stage search progress with the verified final-pause route gates."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_model_to_root_gate_fits as previous
from benchmarks import measure_model_to_root_split_limits as limits
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from solver import FoundationStats, solve_with_continuation


backup, collection, queue_features = previous.backup, previous.collection, previous.queue_features
CAPS = (2500, 3000, FIRST_STAGE_NODES)
STATS_PROGRESS, QUEUE_PROGRESS = "stats_progress", "queue_progress"
PROGRESS = (STATS_PROGRESS, QUEUE_PROGRESS)
FEATURES = (*previous.FEATURES, *PROGRESS)
METHODS = (previous.BASELINE, *FEATURES)
DATASET, READOUTS = "first_stage_progress.jsonl", "route_readouts.json"
SETTINGS = {"source": previous.SETTINGS, "first_queue_stage_caps": list(CAPS),
            "progress_features": "final_pause_features_and_two_consecutive_changes",
            "model": "same_route_exclusive_balanced_readouts_and_training_only_margins",
            "qualification": "at_least_one_held_out_gain_and_no_held_out_loss", "observation_usage": "none"}


def _inputs(proof, target):
    source, budget, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    gate_path, gate, gate_ref = _linked_archive(source, budget["inputs"]["verified_route_gates"], target,
                                               summary_key="training_reservation_disjointness_verified")
    archive, _ = read_file_reference(gate_path, gate["inputs"]["verified_route_outcomes"]["verification"])
    cases, runtime, excluded, _ = previous._inputs(archive, target)
    _, raw = read_file_reference(gate_path, gate["inputs"]["first_pause_snapshots"])
    snapshots = {row["seed"]: row for row in map(json.loads, raw.splitlines())}
    held = {row["seed"]: row for block in gate["blocks"] for row in block["cases"]}
    if (budget["settings"] != limits.SETTINGS or gate["settings"] != previous.SETTINGS
            or receipt["exclusive_minima_reproduced"] != len(budget["cases"]) or receipt["observation_deals_used"] is not False
            or excluded != budget["excluded_observation_deals"] or excluded != gate["excluded_observation_deals"]
            or snapshots.keys() != cases.keys() or held.keys() != cases.keys() or set(cases) & set(excluded)
            or budget["summary"]["protected_reserves_with_gain"] or gate["eligible_for_independent_evaluation"]):
        raise ValueError("expected the verified final-pause comparison and unchanged four-block reservation")
    return cases, snapshots, held, runtime, excluded, {"verified_split_limits": reference, "verified_final_pause_gates": gate_ref}


def _capture(case, *, audit):
    seed = case["seed"]
    board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
    frontier_limit = None if audit else queue_features.COUNT
    result, queue = solve_with_continuation(board, CAPS[0], INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                            on_pause=pauses.append, pause_frontier_limit=frontier_limit)
    stages = {}
    for index, cap in enumerate(CAPS):
        if index:
            pauses.clear()
            result = queue.resume(cap)
        if queue is None or result.reason != "max_nodes_exceeded" or len(pauses) != 1:
            raise ValueError(f"the original queue did not pause at {seed}/{cap}")
        if audit:
            independent_stats, independent_pauses = FoundationStats(), []
            direct, _ = solve_with_continuation(board, cap, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=independent_stats,
                                                on_pause=independent_pauses.append)
            if direct != result or independent_stats != stats or independent_pauses != pauses:
                raise ValueError(f"staged search changed the full direct frontier on {seed}/{cap}")
        stages[str(cap)] = queue_features._pause_record(seed, result, stats, pauses[0])
    if (collection._head(result) != case["first"] or stats.peak_cards != case["peak_cards"]
            or stats.first_peak_expansion != case["first_peak_expansion"]):
        raise ValueError(f"the segmented queue changed its established first-stage outcome on {seed}")
    return stages, queue


def _encode_progress(snapshots, model, torch):
    early, middle, final = [queue_features._encode_snapshots([record[str(cap)] for record in snapshots.values()], model, torch) for cap in CAPS]
    for method, progress in zip(previous.FEATURES, PROGRESS, strict=True):
        extended = {}
        for seed, final_values in final[method].items():
            from_early = [b-a for a, b in zip(early[method][seed], middle[method][seed], strict=True)]
            from_middle = [c-b for b, c in zip(middle[method][seed], final_values, strict=True)]
            extended[seed] = [*final_values, *from_early, *from_middle]
        final[progress] = extended
    return final


def _replay(case, trajectory, target, *, audit):
    recovered, queue = _capture(case, audit=False)
    if recovered != trajectory:
        raise ValueError(f"the route choice did not resume the same three-stage queue on {case['seed']}")
    return previous._resume_verified(case, queue, target, audit=audit)


def _check_final_controls(records, original):
    for row in records:
        expected = original[row["seed"]]
        if (any(row["scores"][name] != expected["scores"][name] for name in previous.FEATURES)
                or any(row["decisions"][name] != expected["decisions"][name] for name in previous.METHODS)):
            raise ValueError(f"the final-only control scores or decisions changed on {row['seed']}")


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    cases, original_snapshots, original_held, runtime, excluded, refs = _inputs(proof, target)
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(123)
    frozen = {name: parameter.detach().clone() for name, parameter in value.model.state_dict().items()}
    snapshots = {}
    for seed, row in cases.items():
        stages, _ = _capture(row, audit=audit)
        if stages[str(CAPS[-1])] != original_snapshots[seed]:
            raise ValueError(f"the staged final pause differs from the verified direct pause on {seed}")
        snapshots[seed] = stages
    path = output / DATASET
    write_jsonl(path, ({"seed": seed, "stages": stages} for seed, stages in snapshots.items()))
    refs["first_stage_progress"] = _reference(path, path.read_bytes(), target)
    print(f"captured {len(snapshots)} three-stage original-queue trajectories", file=sys.stderr, flush=True)
    features = _encode_progress(snapshots, value.model, torch)
    blocks, fold_fits = [], []
    for block in backup.BLOCKS:
        training = [row for seed, row in cases.items() if seed not in block]
        held = [row for seed, row in cases.items() if seed in block]
        fits, calibration = previous._fit(training, features, torch, methods=FEATURES)
        fold_fits.append({"first_seed": block[0], "last_seed": block[-1], "training_seeds": [r["seed"] for r in training],
                          "held_out_seeds": [r["seed"] for r in held], "calibration": calibration,
                          "fits": {name: queue_features._export(item) for name, item in fits.items()}})
        records = previous._held_out(held, fits, features, snapshots, target, torch, audit=audit, replay=_replay)
        _check_final_controls(records, original_held)
        changes = sum("live_original_queue" in row for row in records)
        blocks.append({"first_seed": block[0], "last_seed": block[-1], "cases": records, "distinct_live_switches": changes,
                       "summary": previous._summary(held, records, methods=METHODS)})
        print(f"replayed {changes} distinct switches for held-out deals {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    records = [row for block in blocks for row in block["cases"]]
    if len(records) != len(cases) or {row["seed"] for row in records} != cases.keys():
        raise ValueError("each original queue requires one prediction outside its fitting block")
    summary = previous._summary(list(cases.values()), records, methods=METHODS)
    eligible = [name for name in PROGRESS if summary[name]["added"] and not summary[name]["lost"]]
    selected, locked = previous.BASELINE, None
    if eligible:
        full, calibration = previous._fit(list(cases.values()), features, torch, methods=eligible)
        eligible = [name for name in eligible if full[name][1] is not None]
        selected = min(eligible, default=previous.BASELINE, key=lambda name: (-len(summary[name]["added"]), len(summary[name]["route_changes"])))
        if selected != previous.BASELINE:
            locked = {"method": selected, "readout": queue_features._export(full[selected]), "calibration": calibration[selected]}
    if any(not torch.equal(parameter, frozen[name]) for name, parameter in value.model.state_dict().items()):
        raise ValueError("trajectory fitting changed the frozen state encoder")
    parameters = output / READOUTS
    write_json(parameters, {"folds": fold_fits, "locked_independent_candidate": locked})
    refs["route_readouts"] = _reference(parameters, parameters.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "blocks": blocks,
            "summary": summary, "selected": selected, "eligible_for_independent_evaluation": eligible}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical original-queue trajectory reports")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_split_limits"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / comparison.name, report)
        for name in (comparison.name, DATASET, READOUTS):
            main, copy = comparison.parent / name, duplicate if name == comparison.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent direct searches, fits or resumed routes changed {name}")
    trajectories = sum(len(block["cases"]) for block in report["blocks"])
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "held_out_blocks_reproduced": len(report["blocks"]), "direct_frontiers_matched": len(CAPS) * trajectories,
            "final_pause_controls_reproduced": trajectories,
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
        print(f"model-to-original trajectory comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
