"""Fit and replay route gates after the three promoted queues reach 40 nodes."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_first_probe_route_gates as first_gate
from benchmarks import verify_finalist_probe_route_choice as finalist_probe
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_probe_search import FIRST_PROBE_NODES


previous, peak, queue_features = first_gate.previous, first_gate.peak, first_gate.queue_features
BASELINE, CONTROL = first_gate.BASELINE, first_gate.GAPS
GAPS, PROGRESS = "finalist_probe_score_gaps", "finalist_probe_progress"
CANDIDATES = (GAPS, PROGRESS)
FEATURES = (CONTROL, *CANDIDATES)
METHODS = (BASELINE, *FEATURES)
READOUTS = first_gate.READOUTS
SETTINGS = {
    "source": finalist_probe.SETTINGS,
    "training": first_gate.SETTINGS["training"],
    "fit": queue_features.SETTINGS,
    "feature_sets": {
        CONTROL: first_gate.SETTINGS["feature_sets"][CONTROL],
        GAPS: [CONTROL, "frozen_finalist_top_two_score_gap", "current_finalist_top_two_score_gap"],
        PROGRESS: [GAPS, "mean_same_finalist_frozen_score_change", "mean_fraction_of_additional_nodes_expanded"],
    },
    "total_nodes": finalist_probe.limits.TOTAL,
    "root_cap": finalist_probe.ROOT_CAP,
    "qualification": first_gate.SETTINGS["qualification"],
    "observation_usage": "none",
}


def _inputs(proof, control_proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    control_source, control, control_ref = _archive(control_proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    control_receipt = json.loads(control_proof.read_bytes())
    _, _, first_ref = _linked_archive(source, report["inputs"]["verified_first_probe_routes"], target,
                                      summary_key="training_reservation_disjointness_verified")
    _, _, control_first_ref = _linked_archive(control_source, control["inputs"]["verified_first_probe_routes"], target,
                                              summary_key="training_reservation_disjointness_verified")
    if first_ref != control_first_ref:
        raise ValueError("the finalist and first-probe controls must originate from the same verified routes")
    first_proof, _ = read_file_reference(source, report["inputs"]["verified_first_probe_routes"]["verification"])
    cases, _, _, snapshots, _, early, runtime, reserved, _ = first_gate._inputs(first_proof, target)
    signal_path, raw = read_file_reference(source, report["inputs"]["finalist_probe_signals"])
    signal_rows = [json.loads(line) for line in raw.splitlines()]
    signals = {row["seed"]: row for row in signal_rows}
    observed = {row["seed"]: row for row in report["cases"]}
    old_rows = [row for block in control["blocks"] for row in block["cases"]]
    old = {row["seed"]: row for row in old_rows}
    if (report["settings"] != finalist_probe.SETTINGS or control["settings"] != first_gate.SETTINGS
            or reserved != report["excluded_observation_deals"] or reserved != control["excluded_observation_deals"]
            or list(cases) != [row["seed"] for row in signal_rows] or list(cases) != [row["seed"] for row in report["cases"]]
            or old.keys() != cases.keys() or len(old_rows) != len(cases) or set(cases) & set(reserved)
            or not receipt["byte_identical_reproduction"] or not control_receipt["byte_identical_reproduction"]
            or receipt["observation_deals_used"] is not False or control_receipt["observation_deals_used"] is not False
            or receipt["model_continuations_reproduced"] != len(cases)
            or receipt["charged_root_continuations_reproduced"] != len(cases)
            or receipt["independent_finalist_probes_reproduced"] != finalist_probe.FINALIST_COUNT * len(cases)
            or control_receipt["held_out_deals_reproduced"] != len(cases)
            or control_receipt["held_out_blocks_reproduced"] != len(first_gate.blocks)):
        raise ValueError("expected verified, disjoint finalist routes and four first-probe control folds")
    for seed, row in cases.items():
        current = observed[seed]
        model, root = current["continue_model"]["outcome"], current["switch_to_root"]["outcome"]
        if (current["first_stage"] != row["first"] or root["solved"] != row["root"]["solved"]
                or model["solved"] != row["model"][peak.CURRENT]["outcome"]["solved"]
                or current["switch_to_root"]["root_cap"] != finalist_probe.ROOT_CAP
                or current["finalist_checkpoint_allocated"] != finalist_probe.ALLOCATION
                or current["finalist_checkpoint_expanded"] != signals[seed]["expanded"]):
            raise ValueError(f"the capped finalist labels or measured budgets changed on {seed}")
        row["root"], row["model"] = root, {peak.CURRENT: {"outcome": model}}
    return cases, observed, snapshots, early, signals, old, runtime, reserved, source, {
        "verified_finalist_probe_routes": reference, "verified_first_probe_gates": control_ref,
        "finalist_probe_signals": _reference(signal_path, raw, target),
    }


def _features(root, early, signal):
    stats, first_gaps = first_gate._first_probe_gaps(root, early)
    control = [*stats, *first_gaps]
    finalists = signal["finalists"]
    if (signal["seed"] != root["seed"] or signal["allocated"] != finalist_probe.ALLOCATION
            or len(finalists) != finalist_probe.FINALIST_COUNT
            or len({row["position"] for row in finalists}) != len(finalists)):
        raise ValueError("route signals did not come from the original finalist checkpoint")
    gaps = [*control, *first_gate._score_gaps(finalists)]
    frozen_changes, extra_expansions = [], []
    cap_change = finalist_probe.FINALIST_CAP - FIRST_PROBE_NODES
    for row in finalists:
        before = early["openings"][row["position"] - 1]
        later_score = row["frozen_score"]
        if (before["index"] != row["index"] or before["frozen_score"] != row["earlier_frozen_score"]
                or later_score is None or not isfinite(later_score)
                or not 0 <= row["additional_expanded"] <= cap_change):
            raise ValueError("a finalist progress measurement does not match its first probe")
        frozen_changes.append(later_score - before["frozen_score"])
        extra_expansions.append(row["additional_expanded"] / cap_change)
    return {CONTROL: control, GAPS: gaps,
            PROGRESS: [*gaps, sum(frozen_changes) / len(finalists), sum(extra_expansions) / len(finalists)]}


def _run(proof, control_proof, output, *, audit=False):
    target = output / "comparison.json"
    cases, observed, snapshots, early, signals, control, runtime, reserved, source, refs = _inputs(proof, control_proof, target)
    _, (_, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(123)
    features = {name: {} for name in FEATURES}
    for seed in cases:
        for name, vector in _features(snapshots[seed], early[seed], signals[seed]).items():
            features[name][seed] = vector
    predictions, fold_fits, results = [], [], []
    for block in first_gate.blocks:
        training = [row for seed, row in cases.items() if seed not in block]
        held = [row for seed, row in cases.items() if seed in block]
        fits, calibration = first_gate._fit(training, features, torch, methods=FEATURES)
        bounds = {"first_seed": block[0], "last_seed": block[-1]}
        fold_fits.append({**bounds, "training_seeds": [row["seed"] for row in training], "held_out_seeds": [row["seed"] for row in held],
                          "calibration": calibration, "fits": {name: queue_features._export(fit) for name, fit in fits.items()}})
        records = []
        for row in held:
            seed = row["seed"]
            scores = {name: first_gate._score(head, row, features[name][seed], torch) for name, (head, _) in fits.items()}
            routes = {BASELINE: peak._decision(row, peak.BASELINE),
                      **{name: previous._to_root(row, scores[name], margin) for name, (_, margin) in fits.items()}}
            decisions = {name: {"route": route, "solved": won} for name, (route, won) in routes.items()}
            if (scores[CONTROL] != control[seed]["scores"][CONTROL]
                    or any(decisions[name] != control[seed]["decisions"][name] for name in (BASELINE, CONTROL))):
                raise ValueError(f"the first-probe score-gap control changed on {seed}")
            outcomes = first_gate._replay(row, observed[seed], snapshots[seed], early[seed], fits, scores, routes, runtime, source, target,
                                          audit=audit, finalist_signal=signals[seed], finalist_features=_features)
            records.append({"seed": seed, "exclusive_winner": queue_features._truth(row), "scores": scores,
                            "decisions": decisions, "live_routes": outcomes})
        count = sum(len(row["live_routes"]) for row in records)
        results.append({**bounds, "cases": records, "summary": previous._summary(held, records, methods=METHODS), "live_plans": count})
        predictions.extend(records)
        print(f"replayed {count} finalist route plans for {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    if len(predictions) != len(cases) or {row["seed"] for row in predictions} != cases.keys():
        raise ValueError("each deal must be scored once outside its own fitting block")
    summary = previous._summary(list(cases.values()), predictions, methods=METHODS)
    eligible = [name for name in CANDIDATES if summary[name]["added"] and not summary[name]["lost"]]
    selected, locked = BASELINE, None
    if eligible:
        fits, calibration = first_gate._fit(list(cases.values()), features, torch, methods=eligible)
        eligible = [name for name in eligible if fits[name][1] is not None]
        selected = min(eligible, default=BASELINE, key=lambda name: (-len(summary[name]["added"]), len(summary[name]["route_changes"])))
        if selected != BASELINE:
            locked = {"method": selected, "readout": queue_features._export(fits[selected]), "calibration": calibration[selected]}
    readouts = output / READOUTS
    write_json(readouts, {"folds": fold_fits, "locked_independent_candidate": locked})
    refs["route_readouts"] = _reference(readouts, readouts.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": results,
            "summary": summary, "selected": selected, "eligible_for_independent_evaluation": eligible}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate, byte-identical finalist gate comparisons")
    inputs = json.loads(raw)["inputs"]
    proof, _ = read_file_reference(primary, inputs["verified_finalist_probe_routes"]["verification"])
    control, _ = read_file_reference(primary, inputs["verified_first_probe_gates"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, control, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, READOUTS):
            main = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent finalist fitting or capped route replay changed {name}")
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "held_out_blocks_reproduced": len(report["blocks"]),
            "held_out_deals_reproduced": sum(len(block["cases"]) for block in report["blocks"]),
            "live_route_plans_reproduced": sum(block["live_plans"] for block in report["blocks"]),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--first-probe-gates", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.first_probe_gates is None):
        parser.error("--first-probe-gates is required with --verification")
    primary = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = primary
            target.parent.mkdir(parents=True, exist_ok=False)
            result = _run(args.verification.resolve(), args.first_probe_gates.resolve(), target.parent)
        else:
            target = primary.with_name("verification.json")
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"finalist probe route fitting failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
