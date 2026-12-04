"""Fit and replay route gates at the end of the first opening probes."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import verify_finalist_probe_route_choice as finalist_probe
from benchmarks import verify_first_probe_route_choice as first_probe
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from policy_features import state_to_features
from solver import solve


progress, limits = first_probe.progress, first_probe.limits
previous, blocks = progress.previous, first_probe.backup.BLOCKS
peak, queue_features, collection = previous.peak, previous.queue_features, previous.collection
BASELINE, STATS = previous.BASELINE, queue_features.STATS
GAPS, ENCODING = "first_probe_score_gaps", "first_probe_state_encoding"
FEATURES = (STATS, GAPS, ENCODING)
METHODS = (BASELINE, *FEATURES)
READOUTS = "route_readouts.json"
SETTINGS = {
    "source": first_probe.SETTINGS, "decision": "after_first_probes_before_promotion",
    "training": "four_deal_blocks_with_one_held_out_exclusive_labels_and_training_only_margins",
    "fit": queue_features.SETTINGS,
    "feature_sets": {
        STATS: ["root_peak_age", "root_peak_foundation_cards"],
        GAPS: [STATS, "frozen_top_two_score_gap", "current_top_two_score_gap"],
        ENCODING: [GAPS, "mean_frozen_encoding_of_pending_first_probe_states"],
    },
    "total_nodes": limits.TOTAL, "root_cap": first_probe.ROOT_CAP,
    "qualification": "at_least_one_held_out_gain_and_no_held_out_loss",
    "observation_usage": "none",
}


def _inputs(proof, target):
    source, report, ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    progress_path, progress_report, progress_ref = _linked_archive(
        source, report["inputs"]["verified_root_progress"], target, summary_key="training_reservation_disjointness_verified")
    budget_proof, _ = read_file_reference(progress_path, progress_report["inputs"]["verified_split_limits"]["verification"])
    root_cases, snapshots, prior, runtime, reserved, _ = progress._inputs(budget_proof, target)
    signal_path, raw = read_file_reference(source, report["inputs"]["first_probe_signals"])
    signal_rows = [json.loads(line) for line in raw.splitlines()]
    signals = {row["seed"]: row for row in signal_rows}
    cases = {}
    for row in report["cases"]:
        seed = row["seed"]
        model, root = row["continue_model"]["outcome"], row["switch_to_root"]["outcome"]
        if (seed in cases or root_cases[seed]["first"] != row["first_stage"]
                or root_cases[seed]["root"]["solved"] != root["solved"]
                or root_cases[seed]["model"][peak.CURRENT]["outcome"]["solved"] != model["solved"]):
            raise ValueError(f"the charged route labels changed on {seed}")
        cases[seed] = {**root_cases[seed], "root": root, "model": {peak.CURRENT: {"outcome": model}}}
    if (report["settings"] != first_probe.SETTINGS or reserved != report["excluded_observation_deals"]
            or cases.keys() != root_cases.keys() or list(cases) != [row["seed"] for row in signal_rows]
            or set(cases) & set(reserved) or not receipt["byte_identical_reproduction"]
            or receipt["observation_deals_used"] is not False
            or receipt["model_continuations_reproduced"] != len(cases)
            or receipt["charged_root_continuations_reproduced"] != len(cases)
            or receipt["independent_first_probes_reproduced"] != OPENING_CANDIDATE_LIMIT * len(cases)):
        raise ValueError("expected verified first probes and unchanged, disjoint route labels")
    references = {"verified_first_probe_routes": ref, "verified_root_progress": progress_ref,
                  "first_probe_signals": _reference(signal_path, raw, target)}
    return cases, report["cases"], source, snapshots, prior, signals, runtime, reserved, references


def _score_gaps(openings):
    gaps = []
    for field in ("frozen_score", "current_score"):
        ranked = sorted((row[field] for row in openings if row[field] is not None), reverse=True)
        if len(ranked) < 2 or not all(map(isfinite, ranked)):
            raise ValueError("too few valid opening scores for the top-two gap")
        gaps.append(ranked[0] - ranked[1])
    return gaps


def _first_probe_gaps(root, signal):
    openings = signal["openings"]
    if (root["seed"] != signal["seed"] or signal["allocated"] != first_probe.FIRST_PROBE_ALLOCATION
            or [row["position"] for row in openings] != list(range(1, OPENING_CANDIDATE_LIMIT + 1))):
        raise ValueError("route signals did not come from the fixed first-probe decision")
    stats = [root["peak_age"] / FIRST_STAGE_NODES, (root["peak_cards"] or 0) / 52]
    return stats, _score_gaps(openings)


def _features(root, signal, model, torch):
    stats, gaps = _first_probe_gaps(root, signal)
    openings = signal["openings"]
    pending = [state_to_features(row["snapshot"]["state"]) for row in openings if row["snapshot"] is not None]
    with torch.inference_mode():
        encodings = model.state_encoder(torch.tensor(pending, dtype=torch.float32)).mean(dim=0).tolist()
    return {STATS: stats, GAPS: [*stats, *gaps], ENCODING: [*stats, *gaps, *encodings]}


def _score(head, row, values, torch):
    seed = row["seed"]
    return queue_features._scores(head, [row], {seed: values}, torch)[seed]


def _route(score, margin):
    return peak.CONTINUE if margin is not None and score > 0 and score >= margin else peak.MODEL


def _fit(rows, features, torch, *, methods=FEATURES):
    fits, calibration = {}, {}
    for name in methods:
        head = queue_features._fit(rows, features[name], torch)
        scores = {row["seed"]: _score(head, row, features[name][row["seed"]], torch) for row in rows}
        margin = queue_features._choose_margin(rows, scores, decide=previous._to_root)
        calibration[name] = peak._summary(rows, {row["seed"]: previous._to_root(row, scores[row["seed"]], margin) for row in rows})
        if calibration[name]["lost"] or margin is not None and not calibration[name]["added"]:
            raise ValueError("a training fold did not preserve all known model wins")
        fits[name] = head, margin
    return fits, calibration


def _replay(row, expected, root_snapshot, signal, fits, scores, routes, runtime, source, target, *, audit,
            finalist_signal=None, finalist_features=None):
    seed = row["seed"]
    _, (value, torch, _), _ = runtime
    choices = collection.correction.promotion._choices(seed, runtime)
    outcomes = {}

    for route in dict.fromkeys(route for route, _ in routes.values()):
        actual_root, root_queue = previous._capture(row, audit=False)
        if actual_root != root_snapshot:
            raise ValueError(f"live root pause changed on {seed}")

        def choose(live_features):
            live_scores = {name: _score(head, row, live_features[name], torch) for name, (head, _) in fits.items()}
            if live_scores != scores:
                raise ValueError(f"route scores could not be regenerated at the decision on {seed}")
            members = [name for name, choice in routes.items() if choice[0] == route]
            live_routes = {peak.MODEL if name == BASELINE else _route(live_scores[name], fits[name][1]) for name in members}
            if live_routes != {route}:
                raise ValueError(f"live scores changed the held-out choice on {seed}")
            return route == peak.MODEL

        def first_signals(probes, allocated, expanded):
            observed = first_probe._signals(seed, choices, (probes, allocated, expanded), runtime, audit=False)
            if observed != signal:
                raise ValueError(f"live opening probes changed on {seed}")
            return observed

        if finalist_signal is None:
            def decide(probes, allocated, expanded):
                observed = first_signals(probes, allocated, expanded)
                return choose(_features(actual_root, observed, value.model, torch))

            result = first_probe._probe(choices, runtime, decide)
            stop_phase, charged_signal = "first_probe_stop", signal
        else:
            def decide_finalists(probes, finalists, allocated, expanded):
                observed = first_signals(probes, first_probe.FIRST_PROBE_ALLOCATION,
                                         sum(probe.result.expanded_nodes for probe in probes))
                sample = finalist_probe._signals(seed, choices, (probes, finalists, allocated, expanded), runtime)
                if sample != finalist_signal:
                    raise ValueError(f"live finalist probes changed on {seed}")
                return choose(finalist_features(actual_root, observed, sample))

            result = first_probe._probe(choices, runtime, finalist_decision=decide_finalists)
            stop_phase, charged_signal = "finalist_probe_stop", finalist_signal

        if route == peak.CONTINUE:
            recorded = expected["switch_to_root"]
            if result.phase != stop_phase or result.second or result.result is not None:
                raise ValueError(f"switching queues ran additional model work on {seed}")
            cap = limits.TOTAL - result.spent
            actual = root_queue.resume(cap, on_pause=None)
            board, depth, opening = FreeCellGame(seed=seed), INITIAL_DEPTH, None
            allocation, expanded = cap + result.spent, actual.expanded_nodes + result.expanded
            if cap != recorded["root_cap"] or (result.spent, result.expanded) != (charged_signal["allocated"], charged_signal["expanded"]):
                raise ValueError(f"the switched root charged the wrong probe budget on {seed}")
        else:
            recorded = expected["continue_model"]
            chosen = choices[result.chosen]
            if (result.phase != "continuation" or result.limit != recorded["terminal_cap"]
                    or chosen.index != recorded["selected"]
                    or [choices[p.position].index for p in result.second] != recorded["finalists"]):
                raise ValueError(f"continuing the existing model changed finalist selection on {seed}")
            actual, cap = result.result, result.limit
            board, depth, opening = chosen.board, PROBE_DEPTH, chosen.move
            allocation = FIRST_STAGE_NODES + result.spent
            expanded = actual_root["expanded_nodes"] + result.expanded
        if ((allocation, expanded) != (recorded["total_allocated"], recorded["total_expanded"])
                or not expanded <= allocation <= limits.TOTAL):
            raise ValueError(f"the live whole-deal budget changed on {seed}/{route}")
        if audit and solve(board, cap, depth, collapse_symmetries=True) != actual:
            raise ValueError(f"the live continuation differs from an independent capped solve on {seed}/{route}")
        trace = limits._compare_outcome(actual, recorded["outcome"], source, target, opening=opening)
        if any(actual.solved != solved for chosen_route, solved in routes.values() if chosen_route == route):
            raise ValueError(f"the paired label differs from the real held-out solve on {seed}/{route}")
        evidence = {"total_allocated": allocation, "total_expanded": expanded, "outcome": collection._head(actual)}
        if trace is not None:
            evidence["outcome"]["trace"] = trace
        outcomes[route] = evidence
    return outcomes


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    cases, observed, source, snapshots, prior, signals, runtime, reserved, refs = _inputs(proof, target)
    observed = {row["seed"]: row for row in observed}
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(123)
    frozen = {name: parameter.detach().clone() for name, parameter in value.model.state_dict().items()}
    features = {name: {} for name in FEATURES}
    for seed in cases:
        for name, vector in _features(snapshots[seed], signals[seed], value.model, torch).items():
            features[name][seed] = vector
    predictions, fold_fits, results = [], [], []
    for block in blocks:
        training = [row for seed, row in cases.items() if seed not in block]
        held = [row for seed, row in cases.items() if seed in block]
        fits, calibration = _fit(training, features, torch)
        bounds = {"first_seed": block[0], "last_seed": block[-1]}
        fold_fits.append({**bounds, "training_seeds": [row["seed"] for row in training], "held_out_seeds": [row["seed"] for row in held],
                          "calibration": calibration, "fits": {name: queue_features._export(fit) for name, fit in fits.items()}})
        records = []
        for row in held:
            seed = row["seed"]
            scores = {name: _score(head, row, features[name][seed], torch) for name, (head, _) in fits.items()}
            routes = {BASELINE: peak._decision(row, peak.BASELINE),
                      **{name: previous._to_root(row, scores[name], margin) for name, (_, margin) in fits.items()}}
            decisions = {name: {"route": route, "solved": won} for name, (route, won) in routes.items()}
            if any(decisions[name] != prior[seed]["decisions"][name] for name in (BASELINE, STATS)):
                raise ValueError(f"the root-only statistics control changed on {seed}")
            outcomes = _replay(row, observed[seed], snapshots[seed], signals[seed], fits, scores, routes, runtime, source, target, audit=audit)
            records.append({"seed": seed, "exclusive_winner": queue_features._truth(row), "scores": scores,
                            "decisions": decisions, "live_routes": outcomes})
        count = sum(len(row["live_routes"]) for row in records)
        results.append({**bounds, "cases": records, "summary": previous._summary(held, records, methods=METHODS), "live_plans": count})
        predictions.extend(records)
        print(f"replayed {count} first-probe route plans for {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    if len(predictions) != len(cases) or {row["seed"] for row in predictions} != cases.keys():
        raise ValueError("each deal must be scored once outside its own fitting block")
    summary = previous._summary(list(cases.values()), predictions, methods=METHODS)
    eligible = [name for name in FEATURES if summary[name]["added"] and not summary[name]["lost"]]
    selected, locked = BASELINE, None
    if eligible:
        fits, calibration = _fit(list(cases.values()), features, torch, methods=eligible)
        eligible = [name for name in eligible if fits[name][1] is not None]
        selected = min(eligible, default=BASELINE, key=lambda name: (-len(summary[name]["added"]), len(summary[name]["route_changes"])))
        if selected != BASELINE:
            locked = {"method": selected, "readout": queue_features._export(fits[selected]), "calibration": calibration[selected]}
    if any(not torch.equal(parameter, frozen[name]) for name, parameter in value.model.state_dict().items()):
        raise ValueError("route fitting changed the frozen state encoder")
    readouts = output / READOUTS
    write_json(readouts, {"folds": fold_fits, "locked_independent_candidate": locked})
    refs["route_readouts"] = _reference(readouts, readouts.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": results,
            "summary": summary, "selected": selected, "eligible_for_independent_evaluation": eligible}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected a separate, byte-identical first-probe gate comparison")
    proof, _ = read_file_reference(comparison, json.loads(raw)["inputs"]["verified_first_probe_routes"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / comparison.name, report)
        for name in (comparison.name, READOUTS):
            main, copy = comparison.parent / name, duplicate if name == comparison.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent refitting or capped routes changed {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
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
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            target.parent.mkdir(parents=True, exist_ok=False)
            result = _run(args.verification.resolve(), target.parent)
        else:
            target = comparison.with_name("verification.json")
            if same_file_path(target, args.compare_to) or same_file_path(target, comparison):
                raise ValueError("write verification to a separate file")
            result = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"first-probe route fitting failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
