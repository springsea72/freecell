"""Compare model-route gates that reuse all eight first-probe queues."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_full_budget_model_opening_gates as previous
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_fusion import score_pending_openings_with_readout, state_dict_from_key
from opening_probe_search import FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from policy_features import state_to_features
from solver import solve


paired, earlier, reader, training = previous.paired, previous.earlier, previous.reader, previous.training
FROZEN, PAIRED = "shared_frozen_value", "shared_pairwise_value"
CONSENSUS = "unprobed_frozen_consensus"
SHARED = (FROZEN, PAIRED)
METHODS = (CONSENSUS, *SHARED)
STAGE = str(FIRST_PROBE_NODES)
CHARGE = FIRST_PROBE_NODES * OPENING_CANDIDATE_LIMIT
CAP = FALLBACK_NODES - CHARGE + FIRST_PROBE_NODES
FOCUS = 12270
SETTINGS = {
    "whole_game_limit": paired.TOTAL, "first_stage_limit": FIRST_STAGE_NODES,
    "first_probe": FIRST_PROBE_NODES, "opening_count": OPENING_CANDIDATE_LIMIT, "shared_charge": CHARGE,
    "shared_opening_limit": CAP, "unprobed_opening_limit": FALLBACK_NODES,
    "methods": list(METHODS), "pair_target": "minimum_winning_limit_at_most_shared_opening_limit",
    "pair_fit": previous.SETTINGS["paired_readout"],
    "switch_target": "inner_held_selected_opening_vs_incumbent_exclusive_wins",
    "switch_inputs": ["root_foundation_age_and_peak", "selected_first_probe_frozen_value_position_and_rank",
                      "first_probe_frozen_value_min_max_mean"],
    "switch_fit": previous.SETTINGS["switch_fit"], "switch_selection": previous.SETTINGS["selection"],
    "unprobed_consensus": "exploratory_on_these_deals_then_fixed_as_a_reference_for_this_comparison",
    "lock_eligible": list(SHARED), "focus": FOCUS,
}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    labels_proof, _ = read_file_reference(source, report["inputs"]["verified_full_budget_labels"]["verification"])
    rows, groups, runtime, dataset, excluded, refs = previous._inputs(labels_proof, target)
    focus = next(row for row in rows if row["seed"] == FOCUS)
    if (report["settings"] != previous.SETTINGS or receipt["locked"] is not None or report["locked"] is not None
            or not receipt["byte_identical_reproduction"] or receipt["held_out_model_routes_reproduced"] != len(rows)
            or receipt["reserved_or_observed_deals_used_for_training"] is not False
            or report["summary"][f"{previous.STATS}_{earlier.VALUE}"]["lost"] != [FOCUS]
            or not focus["incumbent"]["outcome"]["solved"]):
        raise ValueError("expected the six verified pre-probe blocks without a locked gate")
    return rows, groups, runtime, dataset, excluded, {"verified_pre_probe_gates": reference, **refs}


def _observations(choices, probes, spent, expanded, runtime, *, audit=False):
    _, (value, torch, heads), _ = runtime
    if (len(probes) != OPENING_CANDIDATE_LIMIT or spent != CHARGE or expanded > spent
            or expanded != sum(probe.result.expanded_nodes for probe in probes)
            or [probe.position for probe in probes] != list(range(OPENING_CANDIDATE_LIMIT))
            or any(probe.pending is None or probe.result.reason != "max_nodes_exceeded" for probe in probes)):
        raise ValueError("the model route did not reach all eight shared first-probe pauses")
    if audit:
        for choice, probe in zip(choices, probes, strict=True):
            if solve(choice.board, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True) != probe.result:
                raise ValueError("a shared first probe differs from a cold search")
    nodes = [probe.pending for probe in probes]
    raw = torch.tensor([state_to_features(state_dict_from_key(node.state_key)) for node in nodes], dtype=torch.float32)
    with torch.no_grad():
        encoded = value.model.state_encoder(raw)
        reproduced = value.model.state_value(encoded).flatten().tolist()
    frozen = [probe.value for probe in probes]
    if not all(isclose(expected, actual, rel_tol=0, abs_tol=1e-6) for expected, actual in zip(frozen, reproduced, strict=True)):
        raise ValueError("the frozen encoder did not reproduce the shared probe scores")
    current = score_pending_openings_with_readout(nodes, value, torch, heads[STAGE])
    return {"features": {STAGE: encoded}, "frozen": frozen, "current": current, "expanded": expanded,
            "coordinates": [[choice.index, probe.source, node.node_id, node.depth]
                            for choice, probe, node in zip(choices, probes, nodes, strict=True)]}


def _winning(candidate, cap):
    minimum = candidate["minimum_nodes"]
    return minimum is not None and minimum <= cap


def _prepare(rows, runtime, *, audit):
    data = {}
    for index, row in enumerate(rows, 1):
        seed = row["seed"]
        first, root = previous._initial(row, audit=audit)
        choices, _ = earlier._candidate_features(row, runtime)
        captured = paired.first_probe._probe(choices, runtime, lambda *_args: False)
        if captured.phase != "first_probe_stop":
            raise ValueError(f"the shared first probe did not pause on {seed}")
        observations = _observations(choices, captured.first, captured.spent, captured.expanded, runtime, audit=audit)
        stats = [root["peak_age"] / FIRST_STAGE_NODES, (root["peak_cards"] or 0) / 52]
        data[seed] = {**observations, "first": first, "root_stats": stats,
                      "rows": [{"outcome": {"solved": _winning(candidate, CAP)}} for candidate in row["candidates"]]}
        if index % 50 == 0 or index == len(rows):
            print(f"captured {index}/{len(rows)} model routes at the shared first probe", file=sys.stderr, flush=True)
    return data


def _fit_opening(seeds, data, runtime):
    _, (value, torch, _), _ = runtime
    return training._fit(value.model.state_value, data, seeds, STAGE, training.METHOD, torch)


def _rank(scores):
    return sorted(range(len(scores)), key=lambda position: (-scores[position], position))


def _selections(row, deal, head, torch):
    candidates = row["candidates"]
    with torch.inference_mode():
        scores = head(deal["features"][STAGE]).flatten().tolist()
    if len(scores) != len(candidates) or not all(map(isfinite, scores)):
        raise ValueError("the shared pairwise head returned invalid scores")
    rankings = {FROZEN: _rank(deal["frozen"]), PAIRED: _rank(scores)}
    first_value = _rank([candidate["frozen_value"] for candidate in candidates])[0]
    result = {method: {"position": positions[0], "index": candidates[positions[0]]["index"],
                       "won": _winning(candidates[positions[0]], CAP),
                       "rank": [candidates[position]["index"] for position in positions]}
              for method, positions in rankings.items()}
    result[CONSENSUS] = {"position": 0 if first_value == 0 else None,
                         "index": candidates[0]["index"] if first_value == 0 else None,
                         "won": first_value == 0 and _winning(candidates[0], FALLBACK_NODES),
                         "fusion_index": candidates[0]["index"], "value_index": candidates[first_value]["index"]}
    return result


def _inner_predictions(outer, blocks, rows, data, runtime, cache):
    _, (_, torch, _), _ = runtime
    labels, provenance = {}, []
    for inner, block in enumerate(blocks):
        if inner == outer:
            continue
        held = block["training_deals"]
        train = [seed for index, other in enumerate(blocks) if index not in (inner, outer) for seed in other["training_deals"]]
        if set(held).intersection(train) or labels.keys() & set(held):
            raise ValueError("the held-out pick used a duplicated or training deal")
        pair = tuple(sorted((inner, outer)))
        if pair not in cache:
            cache[pair] = _fit_opening(train, data, runtime)
        selected = {seed: _selections(rows[seed], data[seed], cache[pair], torch) for seed in held}
        labels.update(selected)
        provenance.append({"held_range": [block["first_seed"], block["last_seed"]], "training_deals": train,
                           "selected": [{"seed": seed, "methods": {method: {key: selected[seed][method][key]
                                                                           for key in ("index", "won")} for method in SHARED}}
                                        for seed in held]})
    return labels, provenance


def _gate_features(deal, selection):
    position, scores = selection["position"], deal["frozen"]
    return [*deal["root_stats"], scores[position], position + 1, _rank(scores).index(position) + 1,
            min(scores), max(scores), sum(scores) / len(scores)]


def _fit_gates(seeds, selections, rows, data, torch, *, methods=SHARED):
    baseline = {seed: rows[seed]["incumbent"]["outcome"]["solved"] for seed in seeds}
    gates = {}
    for method in methods:
        won = {seed: selections[seed][method]["won"] for seed in seeds}
        exclusive = {(baseline[seed], won[seed]) for seed in seeds}
        if not {(False, True), (True, False)}.issubset(exclusive):
            gates[method] = None, None
            continue
        features = {seed: _gate_features(data[seed], selections[seed][method]) for seed in seeds}
        targets = [earlier.preprobe.protection._readout_targets(seed, baseline[seed], won[seed]) for seed in seeds]
        head = reader._fit(targets, features, torch)
        scores = {seed: earlier.prior.base._score_entry(head, seed, features[seed], torch) for seed in seeds}
        gates[method] = head, earlier.preprobe._threshold(seeds, baseline, won, scores)
    return gates


def _decisions(row, deal, selections, gates, torch):
    incumbent = row["incumbent"]
    decisions = {}
    for method, selected in selections.items():
        score = None
        if method == CONSENSUS:
            switched = selected["position"] is not None
        else:
            head, cutoff = gates[method]
            if head is not None:
                score = earlier.prior.base._score_entry(head, row["seed"], _gate_features(deal, selected), torch)
            switched = cutoff is not None and score >= cutoff
        decisions[method] = {"switched": switched, "gate_score": score,
                             "index": selected["index"] if switched else incumbent["selected"],
                             "won": selected["won"] if switched else incumbent["outcome"]["solved"]}
    return decisions


def _bound(outcome, reference, dataset, scratch, target):
    if ("trace" in outcome) != (reference is not None) or outcome["solved"] != (reference is not None):
        raise ValueError("the physical search disagrees with the archived minimum win")
    return earlier._trace(outcome, reference, dataset, scratch, target, minimum=True)


def _replay(row, deal, selections, decisions, head, gates, runtime, dataset, scratch, target, *, audit):
    seed, incumbent = row["seed"], row["incumbent"]
    changed = [method for method in METHODS if decisions[method]["switched"]]
    if not changed and not incumbent["outcome"]["solved"]:
        return []
    choices, _ = earlier._candidate_features(row, runtime)
    _, (_, torch, _), _ = runtime
    first = deal["first"]
    plans = {}
    for method in changed:
        cap = FALLBACK_NODES if method == CONSENSUS else CAP
        plans.setdefault((cap, selections[method]["position"]), []).append(method)

    def select(first_probes, allocated, expanded, *, methods=()):
        live = _observations(choices, first_probes, allocated, expanded, runtime)
        if (any(live[key] != deal[key] for key in ("frozen", "current", "coordinates", "expanded"))
                or not torch.equal(live["features"][STAGE], deal["features"][STAGE])):
            raise ValueError(f"the live shared prefix changed on {seed}")
        live["root_stats"] = deal["root_stats"]
        picked = _selections(row, live, head, torch)
        actual = _decisions(row, live, picked, gates, torch)
        if picked != selections or actual != decisions:
            raise ValueError(f"the live route decision changed on {seed}")
        return picked[methods[0]]["position"] if methods else None

    def run(arm):
        return paired._model_arm(seed, arm, choices, first, scratch, {}, audit=audit)

    normal = run(paired.first_probe._probe(choices, runtime, select_after_first_probe=select))
    control = _bound(normal["outcome"], incumbent["outcome"].get("trace"), dataset, scratch, target)
    if (normal["terminal_cap"] != previous.labels.CAPS[0]
            or any(normal[key] != incumbent[key] for key in ("selected", "finalists", "allocated", "expanded"))
            or {key: value for key, value in control.items() if key != "minimum_trace"} != previous.labels._head(incumbent["outcome"])):
        raise ValueError(f"the ordinary live continuation changed on {seed}")
    results = [{"route": paired.MODEL, **normal, "outcome": control, "methods": [method for method in METHODS if method not in changed]}]
    for (cap, position), methods in plans.items():
        candidate = row["candidates"][position]
        if cap == CAP:
            live = run(paired.first_probe._probe(choices, runtime,
                                               select_after_first_probe=lambda *args: select(*args, methods=methods)))
            if (live["phase"] != "first_probe_continuation" or live["finalists"] or live["selected"] != candidate["index"]
                    or live["terminal_cap"] != CAP):
                raise ValueError("the shared continuation did not resume the selected first-probe queue")
        else:
            actual = earlier.prior._candidate(seed, choices[position], cap, scratch, {}, audit=audit)
            if previous.labels._head(actual) != candidate["budgets"][str(cap)]:
                raise ValueError("the unprobed consensus search changed its certified result")
            live = {"selected": candidate["index"], "terminal_cap": cap, "allocated": FIRST_STAGE_NODES + cap,
                    "expanded": first.expanded_nodes + actual["expanded_nodes"], "outcome": actual}
        if live["allocated"] != paired.TOTAL or live["expanded"] > paired.TOTAL:
            raise ValueError("a selected model-route plan changed the whole-game budget")
        expected = candidate["minimum_trace"] if _winning(candidate, cap) else None
        results.append({"route": earlier.OPENING, **live, "outcome": _bound(live["outcome"], expected, dataset, scratch, target),
                        "probe_charge": CHARGE if cap == CAP else 0, "methods": methods})
    return results


def _summary(cases):
    return {method: {"added": [case["seed"] for case in cases if not case["incumbent"] and case["methods"][method]["won"]],
                     "lost": [case["seed"] for case in cases if case["incumbent"] and not case["methods"][method]["won"]],
                     "switches": [case["seed"] for case in cases if case["methods"][method]["switched"]],
                     "raw_added": [case["seed"] for case in cases if not case["incumbent"] and case["selections"][method]["won"]],
                     "raw_lost": [case["seed"] for case in cases if case["incumbent"]
                                  and case["selections"][method]["position"] is not None and not case["selections"][method]["won"]]}
            for method in METHODS}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    loaded, groups, runtime, dataset, excluded, references = _inputs(proof, target)
    rows = {row["seed"]: row for row in loaded}
    _, (_, torch, _), _ = runtime
    output.mkdir(parents=True, exist_ok=audit)
    data = _prepare(loaded, runtime, audit=audit)
    blocks, readouts, flat, oof, cache = [], [], [], {}, {}
    with TemporaryDirectory(dir=output.parent) as folder:
        scratch = Path(folder)
        for outer, group in enumerate(groups):
            held = group["training_deals"]
            train = [seed for seed in rows if seed not in held]
            inner, provenance = _inner_predictions(outer, groups, rows, data, runtime, cache)
            if set(train) != inner.keys() or set(held).intersection(oof):
                raise ValueError("inner and outer predictions do not cover their separate partitions")
            head = _fit_opening(train, data, runtime)
            gates = _fit_gates(train, inner, rows, data, torch)
            cases = []
            for seed in held:
                row, deal = rows[seed], data[seed]
                selections = _selections(row, deal, head, torch)
                decisions = _decisions(row, deal, selections, gates, torch)
                live = _replay(row, deal, selections, decisions, head, gates, runtime, dataset, scratch, target, audit=audit)
                cases.append({"seed": seed, "incumbent": row["incumbent"]["outcome"]["solved"],
                              "incumbent_index": row["incumbent"]["selected"], "selections": selections, "methods": decisions,
                              "shared_probe": {key: deal[key] for key in ("frozen", "current", "coordinates", "expanded")},
                              "live_plans": live})
                oof[seed] = selections
            flat.extend(cases)
            bounds = {"first_seed": group["first_seed"], "last_seed": group["last_seed"]}
            blocks.append({**bounds, "cases": cases, "summary": _summary(cases)})
            readouts.append({**bounds, "held_out_deals": held, "training_deals": train, "inner_folds": provenance,
                             **previous._serialized(head, gates)})
            print(f"held out {len(held)} routes and replayed {sum(len(case['live_plans']) for case in cases)} plans "
                  f"in {group['first_seed']}–{group['last_seed']}", file=sys.stderr, flush=True)
    if list(oof) != list(rows):
        raise ValueError("the outer holdouts did not cover the verified model routes in order")
    summary = _summary(flat)
    qualified = sorted((method for method in SHARED if summary[method]["added"] and not summary[method]["lost"]),
                       key=lambda method: (-len(summary[method]["added"]), len(summary[method]["switches"]), method))
    locked = None
    for method in qualified:
        gates = _fit_gates(list(rows), oof, rows, data, torch, methods=(method,))
        if gates[method][1] is not None:
            head = _fit_opening(list(rows), data, runtime) if method == PAIRED else None
            locked = {"method": method, "training_deals": list(rows), **previous._serialized(head, gates)}
            break
    weights = output / previous.READOUTS
    write_json(weights, {"folds": readouts, "locked": locked})
    references[previous.READOUTS] = _reference(weights, weights.read_bytes(), target)
    potential = [row["seed"] for row in loaded if not row["incumbent"]["outcome"]["solved"]
                 and any(_winning(candidate, CAP) for candidate in row["candidates"])]
    focus = next(case for case in flat if case["seed"] == FOCUS)
    focus_candidates = rows[FOCUS]["candidates"]
    current_position = _rank(data[FOCUS]["current"])[0]
    return {"settings": SETTINGS, "inputs": references, "excluded_observation_deals": excluded,
            "reserved_validation_deals": previous.labels.RESERVED, "blocks": blocks, "summary": summary,
            "incumbent_wins": [case["seed"] for case in flat if case["incumbent"]], "potential_added": potential,
            "focus": {"seed": FOCUS, "incumbent_index": focus["incumbent_index"],
                      "current_20_node_value_index": focus_candidates[current_position]["index"],
                      "minimum_nodes": {str(candidate["index"]): candidate["minimum_nodes"] for candidate in focus_candidates},
                      "selections": focus["selections"], "decisions": focus["methods"]},
            "qualified": qualified, "locked": locked["method"] if locked else None}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical shared first-probe comparisons")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_pre_probe_gates"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, previous.READOUTS):
            original, reproduced = primary.parent / name, duplicate.parent / name
            if (same_file_path(original, reproduced) or original.read_bytes() != reproduced.read_bytes()
                    or original.read_bytes() != (output / name).read_bytes()):
                raise ValueError(f"independent refitting or cold search changed {name}")
    blocks = report["blocks"]
    rows = [row for block in blocks for row in block["cases"]]
    plans = [plan for row in rows for plan in row["live_plans"]]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "outer_blocks_reproduced": len(blocks), "inner_blocks_reproduced": len(blocks) * (len(blocks) - 1),
            "held_out_model_routes_reproduced": len(rows), "first_probes_cold_checked": len(rows) * OPENING_CANDIDATE_LIMIT,
            "live_plans_reproduced": len(plans), "shared_continuations_cold_checked": sum(plan.get("probe_charge") == CHARGE for plan in plans),
            "unprobed_switches_cold_checked": sum(plan.get("probe_charge") == 0 for plan in plans),
            "locked": report["locked"], "training_reservation_disjointness_verified": True,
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
            target, report = primary, _run(args.verification.resolve(), output)
        else:
            duplicate = args.compare_to.resolve()
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, duplicate)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, duplicate, target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"shared first-probe comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
