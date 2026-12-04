"""Evaluate pre-probe model-branch overrides on nested deal-block holdouts."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_full_budget_model_openings as labels
from benchmarks import compare_root_first_single_opening_gates as earlier
from benchmarks import train_staged_finalist_budget_values as training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from solver import FoundationStats, solve_with_continuation


paired, holdout, reader = labels.paired, labels.transfer.holdout, earlier.reader
STATS, FRONTIER = reader.STATS, reader.QUEUE
PAIRWISE = "pairwise_value"
SELECTORS = (earlier.FUSED, earlier.VALUE, PAIRWISE)
METHODS = {f"{kind}_{selector}": (kind, selector) for kind in (STATS, FRONTIER) for selector in SELECTORS}
CHOICE_STAGE = "unprobed"
LIMIT = labels.CAPS[-1]
READOUTS = "readouts.json"
PROTECTED = 9
SETTINGS = {
    "budget": paired.TOTAL, "single_opening_cap": LIMIT, "first_stage_cap": FIRST_STAGE_NODES,
    "methods": {name: list(method) for name, method in METHODS.items()},
    "paired_readout": {key: training.SETTINGS[key] for key in ("loss", "initial_head", "optimizer", "epochs", "learning_rate",
                                                              "weight_decay", "training_seed", "pairwise_weighting")},
    "pair_target": "within_deal_1250_node_candidate_winners_over_losers",
    "switch_target": "actual_inner_held_out_single_opening_vs_incumbent_exclusive_wins",
    "switch_features": "root_stats_and_frozen_opening_scores_with_optional_root_frontier_encoding",
    "switch_fit": {key: reader.SETTINGS[key] for key in ("loss", "optimizer", "epochs", "learning_rate", "l2")},
    "selection": "preserve_all_incumbent_wins_then_add_wins_then_minimize_switches", "probe_charge_before_decision": 0,
}


def _inputs(proof, target):
    source, report, ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_full_budget_observation"]["verification"])
    old, runtime, excluded, refs = labels._inputs(previous, source)
    dataset, raw = read_file_reference(source, report["inputs"][labels.CASES])
    rows = [json.loads(line) for line in raw.splitlines()]
    seeds = [row["seed"] for row in rows]
    summary = labels._summary(rows)
    settings = tuple((block["first_seed"], block["last_seed"]) for block in report["blocks"])
    if (report["settings"] != labels.SETTINGS or settings != tuple(labels.BLOCKS) or report["excluded_observation_deals"] != excluded
            or report["reserved_validation_deals"] != labels.RESERVED or set(seeds).intersection(excluded + labels.RESERVED)
            or any(report["inputs"][key] != value for key, value in refs.items()) or report["summary"] != summary
            or seeds != [row["seed"] for row in old] or seeds != [seed for block in report["blocks"] for seed in block["training_deals"]]
            or len(summary["incumbent_wins"]) != PROTECTED or not receipt["byte_identical_reproduction"]
            or receipt["model_routes_reproduced"] != len(seeds) or receipt["candidate_labels_reproduced"] != len(seeds) * paired.OPENING_CANDIDATE_LIMIT
            or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected the verified six model-route blocks with all observations and reservations isolated")
    return rows, report["blocks"], runtime, dataset, excluded, {"verified_full_budget_labels": ref}


def _initial(row, *, audit):
    seed = row["seed"]
    board, stats, observed = FreeCellGame(seed=seed), FoundationStats(), []
    result, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                            on_pause=observed.append, pause_frontier_limit=reader.COUNT)
    if (queue is None or len(observed) != 1 or paired.collection._head(result) != row["first"]
            or tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, result.expanded_nodes, tail_expansions=paired.holdout.WINDOW)):
        raise ValueError("the pre-probe frontier no longer belongs to a verified incumbent model route")
    snapshot = reader._pause_record(seed, result, stats, observed[0])
    if audit:
        holdout._audit_root(board, seed, FIRST_STAGE_NODES, result, snapshot)
    return result, snapshot


def _prepare(rows, runtime):
    _, (value, torch, _), _ = runtime
    width = value.model.state_value.in_features
    data, vectors, snapshots = {}, {}, []
    for row in rows:
        seed, candidates = row["seed"], row["candidates"]
        _, snapshot = _initial(row, audit=False)
        snapshots.append(snapshot)
        for candidate in candidates:
            embedding = candidate["frozen_encoding"]
            if len(embedding) != width or not all(map(isfinite, embedding)):
                raise ValueError("a verified initial successor encoding is invalid")
            vectors[seed, candidate["index"]] = [candidate["frozen_value"], float(candidate["position"]),
                                                 float(candidate["frozen_value_rank"]), *embedding]
        x = torch.tensor([candidate["frozen_encoding"] for candidate in candidates], dtype=torch.float32)
        data[seed] = {"rows": [{"outcome": candidate["budgets"][str(LIMIT)]} for candidate in candidates], "features": {CHOICE_STAGE: x}}
    frontiers = reader._encode_snapshots(snapshots, value.model, torch)
    return data, vectors, frontiers


def _opening_head(train, data, runtime):
    _, (value, torch, _), _ = runtime
    return training._fit(value.model.state_value, data, train, CHOICE_STAGE, training.METHOD, torch)


def _picks(row, x, head, torch):
    candidates = row["candidates"]
    choices = {earlier.FUSED: candidates[0]["index"], earlier.VALUE: max(candidates, key=lambda item: item["frozen_value"])["index"]}
    with torch.inference_mode():
        scores = head(x).flatten().tolist()
    if len(scores) != len(candidates) or not all(map(isfinite, scores)):
        raise ValueError("the pairwise successor ranker returned invalid scores")
    choices[PAIRWISE] = candidates[max(range(len(scores)), key=scores.__getitem__)]["index"]
    return choices


def _labels(held, rows, data, head, torch):
    result = {}
    for seed in held:
        row = rows[seed]
        by_index = {candidate["index"]: candidate for candidate in row["candidates"]}
        picks = _picks(row, data[seed]["features"][CHOICE_STAGE], head, torch)
        result[seed] = {name: {"index": index, "won": by_index[index]["budgets"][str(LIMIT)]["solved"]} for name, index in picks.items()}
    return result


def _inner_labels(outer, groups, rows, data, runtime, cache):
    labels, provenance = {}, []
    _, (_, torch, _), _ = runtime
    for inner, group in enumerate(groups):
        if inner == outer:
            continue
        train = [seed for k, split in enumerate(groups) if k not in (outer, inner) for seed in split["training_deals"]]
        held = group["training_deals"]
        if set(held).intersection(train) or set(held).intersection(labels):
            raise ValueError("a selected inner-held-out opening depends on its own deal")
        pair = tuple(sorted((outer, inner)))
        if pair not in cache:
            cache[pair] = _opening_head(train, data, runtime)
        fixed = _labels(held, rows, data, cache[pair], torch)
        labels.update(fixed)
        provenance.append({"held_range": [group["first_seed"], group["last_seed"]], "training_deals": train,
                           "selected": [{"seed": seed, "selectors": fixed[seed]} for seed in held]})
    return labels, provenance


def _fit_gates(train, choices, rows, vectors, frontiers, torch, *, methods=METHODS):
    baseline = {seed: rows[seed]["incumbent"]["outcome"]["solved"] for seed in train}
    gates = {}
    for method in methods:
        kind, selector = METHODS[method]
        outcomes = {seed: choices[seed][selector]["won"] for seed in train}
        if not {(False, True), (True, False)}.issubset({(baseline[seed], outcomes[seed]) for seed in train}):
            gates[method] = None, None
            continue
        x = {seed: earlier._gate_features(frontiers[kind][seed], rows[seed], choices[seed][selector]["index"], vectors) for seed in train}
        targets = [earlier.preprobe.protection._readout_targets(seed, baseline[seed], outcomes[seed]) for seed in train]
        head = reader._fit(targets, x, torch)
        scores = {seed: earlier.prior.base._score_entry(head, seed, x[seed], torch) for seed in train}
        gates[method] = head, earlier.preprobe._threshold(train, baseline, outcomes, scores)
    return gates


def _decide(row, selection, fit, features, vectors, torch):
    head, cutoff = fit
    score = None if head is None else earlier.prior.base._score_entry(
        head, row["seed"], earlier._gate_features(features, row, selection["index"], vectors), torch)
    switched = cutoff is not None and score >= cutoff
    return {"route": earlier.OPENING if switched else paired.MODEL, "gate_score": score,
            "selected": selection["index"] if switched else row["incumbent"]["selected"],
            "won": selection["won"] if switched else row["incumbent"]["outcome"]["solved"]}


def _replay(row, selections, decisions, gates, head, runtime, dataset, scratch, target, *, audit):
    seed, incumbent = row["seed"], row["incumbent"]
    changed = [method for method, result in decisions.items() if result["route"] == earlier.OPENING]
    if not changed and not incumbent["outcome"]["solved"]:
        return []
    first, snapshot = _initial(row, audit=audit)
    _, (value, torch, _), _ = runtime
    frontier = reader._encode_snapshots([snapshot], value.model, torch)
    choices, vectors = earlier._candidate_features(row, runtime)
    features = torch.tensor([vectors[seed, candidate["index"]][3:] for candidate in row["candidates"]], dtype=torch.float32)
    if any(vectors[seed, candidate["index"]][3:] != candidate["frozen_encoding"] for candidate in row["candidates"]):
        raise ValueError("the live frozen successor encoding differs from the label archive")
    picks = _picks(row, features, head, torch)
    if picks != {name: record["index"] for name, record in selections.items()}:
        raise ValueError("the live unprobed scoring selected different candidates")
    by_plan = {}
    for method, (kind, selector) in METHODS.items():
        actual = _decide(row, selections[selector], gates[method], frontier[kind][seed], vectors, torch)
        if actual != decisions[method]:
            raise ValueError("the live entry gate changed the held-out route")
        by_plan.setdefault((actual["route"], actual["selected"]), []).append(method)

    control = holdout._trial(seed, holdout.INCUMBENT, runtime, None, scratch, audit=audit)
    outcome = earlier._trace(control["outcome"], incumbent["outcome"].get("trace"), dataset, scratch, target, minimum=True)
    head_only = {key: value for key, value in outcome.items() if key != "minimum_trace"}
    if (control["initial_route"] != paired.MODEL or any(control[key] != incumbent[key] for key in ("allocated", "expanded", "selected", "finalists"))
            or head_only != labels._head(incumbent["outcome"])):
        raise ValueError("the actual unmodified model arm changed its whole-game result")
    results = [{"route": paired.MODEL, "methods": by_plan.pop((paired.MODEL, control["selected"]), []),
                "index": control["selected"], "allocated": control["allocated"], "expanded": control["expanded"], "outcome": outcome}]
    by_index = {choice.index: choice for choice in choices}
    recorded = {candidate["index"]: candidate for candidate in row["candidates"]}
    checked = {}
    for (route, index), methods in by_plan.items():
        if route != earlier.OPENING:
            raise ValueError("the held-out route is not supported")
        candidate = recorded[index]
        actual = earlier.prior._candidate(seed, by_index[index], LIMIT, scratch, checked, audit=audit)
        expanded = first.expanded_nodes + actual["expanded_nodes"]
        if expanded > paired.TOTAL or labels._head(actual) != candidate["budgets"][str(LIMIT)]:
            raise ValueError("the live single-opening route changed its certified outcome or allocation")
        bound = earlier._trace(actual, candidate["minimum_trace"], dataset, scratch, target, minimum=True)
        results.append({"route": route, "methods": methods, "index": index, "allocated": FIRST_STAGE_NODES + LIMIT,
                        "opening_budget": LIMIT, "expanded": expanded, "outcome": bound})
    return results


def _summary(rows):
    return {name: {"added": [row["seed"] for row in rows if not row["incumbent"] and row["methods"][name]["won"]],
                   "lost": [row["seed"] for row in rows if row["incumbent"] and not row["methods"][name]["won"]],
                   "switches": [row["seed"] for row in rows if row["methods"][name]["route"] == earlier.OPENING],
                   "ungated_added": [row["seed"] for row in rows if not row["incumbent"] and row["selections"][selector]["won"]],
                   "ungated_lost": [row["seed"] for row in rows if row["incumbent"] and not row["selections"][selector]["won"]]}
            for name, (_, selector) in METHODS.items()}


def _serialized(head, gates):
    return {"opening": None if head is None else training._coefficients(head),
            "gates": {name: None if fit[0] is None else reader._export(fit) for name, fit in gates.items()}}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    loaded, groups, runtime, dataset, excluded, refs = _inputs(proof, target)
    rows = {row["seed"]: row for row in loaded}
    data, vectors, frontiers = _prepare(loaded, runtime)
    _, (_, torch, _), _ = runtime
    output.mkdir(parents=True, exist_ok=audit)
    blocks, serial, flat, oof, cache = [], [], [], {}, {}
    with TemporaryDirectory(dir=output.parent) as folder:
        scratch = Path(folder)
        for outer, block in enumerate(groups):
            held = block["training_deals"]
            train = [seed for seed in rows if seed not in held]
            inner, provenance = _inner_labels(outer, groups, rows, data, runtime, cache)
            if set(inner) != set(train) or set(held).intersection(inner):
                raise ValueError("switch fit used an outer held-out deal or omitted an inner prediction")
            head = _opening_head(train, data, runtime)
            gates = _fit_gates(train, inner, rows, vectors, frontiers, torch)
            selections = _labels(held, rows, data, head, torch)
            oof.update(selections)
            cases = []
            for seed in held:
                row, choices = rows[seed], selections[seed]
                decisions = {name: _decide(row, choices[selector], gates[name], frontiers[kind][seed], vectors, torch)
                             for name, (kind, selector) in METHODS.items()}
                plans = _replay(row, choices, decisions, gates, head, runtime, dataset, scratch, target, audit=audit)
                cases.append({"seed": seed, "incumbent": row["incumbent"]["outcome"]["solved"],
                              "selections": choices, "methods": decisions, "live_plans": plans})
            flat.extend(cases)
            bounds = {"first_seed": block["first_seed"], "last_seed": block["last_seed"]}
            blocks.append({**bounds, "cases": cases, "summary": _summary(cases)})
            serial.append({**bounds, "held_out_deals": held, "training_deals": train, "inner_folds": provenance, **_serialized(head, gates)})
            print(f"held out {len(held)} model routes in {bounds['first_seed']}–{bounds['last_seed']}; replayed {sum(len(row['live_plans']) for row in cases)} plans",
                  file=sys.stderr, flush=True)
    if list(oof) != list(rows) or [row["seed"] for row in flat] != list(rows):
        raise ValueError("outer held-out predictions did not uniquely cover every model route")
    summary = _summary(flat)
    qualified = sorted((name for name, method in summary.items() if method["added"] and not method["lost"]),
                       key=lambda name: (-len(summary[name]["added"]), len(summary[name]["switches"]), name))
    locked = None
    for method in qualified:
        fitted = _fit_gates(list(rows), oof, rows, vectors, frontiers, torch, methods=(method,))
        if fitted[method][1] is not None:
            head = _opening_head(list(rows), data, runtime) if METHODS[method][1] == PAIRWISE else None
            locked = {"method": method, "training_deals": list(rows), **_serialized(head, fitted)}
            break
    readouts = output / READOUTS
    write_json(readouts, {"folds": serial, "locked": locked})
    refs[READOUTS] = _reference(readouts, readouts.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "reserved_validation_deals": labels.RESERVED,
            "incumbent_wins": [row["seed"] for row in flat if row["incumbent"]], "summary": summary, "blocks": blocks,
            "qualified": qualified, "locked": None if locked is None else locked["method"]}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical model-route gate reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_full_budget_labels"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, READOUTS):
            original = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent refitting or live search changed {name}")
    blocks = report["blocks"]
    rows = [row for block in blocks for row in block["cases"]]
    plans = [plan for row in rows for plan in row["live_plans"]]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "outer_blocks_reproduced": len(blocks), "inner_blocks_reproduced": len(blocks) * (len(blocks) - 1),
            "held_out_model_routes_reproduced": len(rows), "live_plans_reproduced": len(plans),
            "switched_openings_reproduced": sum(plan["route"] == earlier.OPENING for plan in plans), "locked": report["locked"],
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
            target, report = primary, _run(args.verification.resolve(), output)
        else:
            duplicate = args.compare_to.resolve()
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, duplicate)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, duplicate, target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"full-budget model route comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
