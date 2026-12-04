"""Evaluate root-first single-opening policies on nested deal-block holdouts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks import collect_root_first_single_openings as collection
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_fusion import state_dict_from_key, successor_values
from policy_features import state_to_features
from trace_io import move_to_dict


prior, paired = collection.prior, collection.paired
preprobe, reader = prior.preprobe, prior.base.root_reader
FUSED, VALUE, LEARNED = "frozen_fusion", "frozen_value", "supervised_value"
SELECTORS = (FUSED, VALUE, LEARNED)
CAPS = collection.ROOT_CAPS
METHODS = {f"{cap}_{selector}": (cap, selector) for cap in CAPS for selector in SELECTORS}
EARLY, ROOT, OPENING = "early_root", "direct_root", "single_opening"
FOCUS = (9734, 9853, 9984, 10096, 10317, 10872, 11025, 11138, 11769, 12484)
READOUTS = "readouts.json"
SETTINGS = {
    "total_nodes": paired.TOTAL, "methods": {name: list(method) for name, method in METHODS.items()},
    "rank_features": ["frozen_value", "shortlist_position", "frozen_value_rank", "shared_frozen_successor_encoding"],
    "rank_target": "candidate_win_at_the_single_opening_cap_on_root_pauses",
    "gate_features": ["root_frontier_encoding_and_foundation_age", "selected_frozen_value_and_ranks", "frozen_value_range_and_mean"],
    "gate_target": "actual_inner_held_out_selected_candidate_vs_full_root_exclusive_wins",
    "optimizer": {key: reader.SETTINGS[key] for key in ("loss", "optimizer", "epochs", "learning_rate", "l2")},
    "selection": "preserve_every_incumbent_win_then_add_wins_then_minimize_switches",
}


def _inputs(proof, target):
    source, study, evidence = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, study["inputs"]["verified_root_first_budget"]["verification"])
    groups, ranges, signals, runtime, historical, excluded, refs = collection._inputs(previous, target)
    recent, _ = read_file_reference(target, refs["verified_bidirectional_training"]["report"])
    dataset, raw = read_file_reference(source, study["inputs"][collection.CASES])
    rows = [json.loads(line) for line in raw.splitlines()]
    original = {row["seed"]: row for group in groups for row in group}
    seeds = list(original)
    if (study["settings"] != collection.SETTINGS or study["excluded_observation_deals"] != excluded
            or study["reserved_validation_deals"] != paired.RESERVED or set(seeds).intersection(excluded + paired.RESERVED)
            or [row["seed"] for row in rows] != seeds or study["summary"] != collection._summary(rows)
            or [row["seed"] for row in rows if row["incumbent"]] != study["incumbent_wins"]
            or any(row["incumbent"] != original[row["seed"]]["won"] for row in rows)
            or [(block["first_seed"], block["last_seed"]) for block in study["blocks"]] != ranges
            or [seed for block in study["blocks"] for seed in block["deals"]] != seeds
            or not receipt["byte_identical_reproduction"] or receipt["deals_reproduced"] != len(rows)
            or receipt["opening_outcomes_reproduced"] != len(rows) * paired.OPENING_CANDIDATE_LIMIT * len(CAPS)
            or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected six verified root and single-opening blocks with disjoint reserved deals")
    archives = {"historical": historical, "recent": recent, "dataset": dataset}
    return rows, groups, ranges, original, signals, runtime, archives, excluded, {"verified_single_opening_labels": evidence, **refs}


def _unprobed_features(seed, runtime):
    choices = paired.promotion._choices(seed, runtime)
    _, (value, torch, _), _ = runtime
    boards = [choice.board for choice in choices]
    scores = successor_values(boards, value, torch)
    x = torch.tensor([state_to_features(state_dict_from_key(board.state_key())) for board in boards], dtype=torch.float32)
    with torch.inference_mode():
        encodings = value.model.state_encoder(x).tolist()
    vectors, candidates = {}, []
    for position, (choice, score, encoding) in enumerate(zip(choices, scores, encodings, strict=True), 1):
        candidates.append({"index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class,
                           "position": position, "frozen_value": score, "frozen_value_rank": choice.value_rank})
        vectors[seed, choice.index] = [score, float(position), float(choice.value_rank), *encoding]
    return choices, candidates, vectors


def _candidate_features(row, runtime):
    choices, candidates, vectors = _unprobed_features(row["seed"], runtime)
    if any(any(saved[key] != value for key, value in live.items()) for live, saved in zip(candidates, row["candidates"], strict=True)):
        raise ValueError("the unprobed opening, frozen score or coordinates changed")
    return choices, vectors


def _frontier(snapshots, runtime):
    _, (value, torch, _), _ = runtime
    return reader._encode_snapshots(snapshots, value.model, torch)[reader.QUEUE]


def _prepare(rows, runtime):
    vectors, candidates = {}, {}
    for row in rows:
        _, features = _candidate_features(row, runtime)
        vectors.update(features)
        candidates[row["seed"]] = {candidate["index"]: candidate for candidate in row["candidates"]}
    root = {cap: _frontier([row["root"][str(cap)]["snapshot"] for row in rows if row["root"][str(cap)]["snapshot"] is not None], runtime)
            for cap in CAPS}
    if any(set(root[cap]) != {row["seed"] for row in rows if not row["root"][str(cap)]["outcome"]["solved"]} for cap in CAPS):
        raise ValueError("every unresolved root needs a same-cap frontier")
    return vectors, candidates, root


def _fit_opening(train, candidates, vectors, root, torch):
    fits = {}
    for cap in CAPS:
        budget = str(paired.TOTAL - cap)
        labels = {(seed, index): candidate["wins"][budget] for seed in train if seed in root[cap]
                  for index, candidate in candidates[seed].items()}
        fits[cap] = (reader._fit([preprobe.protection._readout_targets(key, won, not won) for key, won in labels.items()], vectors, torch)
                     if set(labels.values()) == {False, True} else None)
    return fits


def _pick(seed, selector, candidates, vectors, head, torch):
    if selector == FUSED or selector == LEARNED and head is None:
        return next(iter(candidates))
    if selector == VALUE:
        return max(candidates, key=lambda index: candidates[index]["frozen_value"])
    scores = reader._scores(head, [{"seed": (seed, index)} for index in candidates], vectors, torch)
    return max(candidates, key=lambda index: scores[seed, index])


def _labels(seeds, candidates, vectors, root, heads, torch):
    result = {}
    for seed in seeds:
        result[seed] = {}
        for method, (cap, selector) in METHODS.items():
            if seed in root[cap]:
                picked = _pick(seed, selector, candidates[seed], vectors, heads[cap], torch)
                result[seed][method] = {"index": picked, "won": candidates[seed][picked]["wins"][str(paired.TOTAL - cap)]}
    return result


def _inner_labels(outer, groups, ranges, candidates, vectors, root, torch, cache):
    labels, provenance = {}, []
    for inner, group in enumerate(groups):
        if inner == outer:
            continue
        train = [row["seed"] for idx, other in enumerate(groups) if idx not in (outer, inner) for row in other]
        held = [row["seed"] for row in group]
        pair = tuple(sorted((outer, inner)))
        if pair not in cache:
            cache[pair] = _fit_opening(train, candidates, vectors, root, torch)
        if set(train).intersection(held) or labels.keys() & set(held):
            raise ValueError("the inner selected-candidate labels contain a training or duplicated deal")
        fixed = _labels(held, candidates, vectors, root, cache[pair], torch)
        labels.update(fixed)
        provenance.append({"held_range": list(ranges[inner]), "training_deals": train,
                           "selected": [{"seed": seed, "methods": fixed[seed]} for seed in held]})
    return labels, provenance


def _gate_features(frontier, row, selected, vectors):
    scores = [candidate["frozen_value"] for candidate in row["candidates"]]
    return [*frontier, *vectors[row["seed"], selected][:3], min(scores), max(scores), sum(scores) / len(scores)]


def _fit_gates(train, labels, rows, vectors, root, torch, *, methods=METHODS):
    gates = {}
    for name in methods:
        cap, _ = METHODS[name]
        seeds = [seed for seed in train if seed in root[cap]]
        baseline = {seed: rows[seed]["incumbent"] for seed in seeds}
        model = {seed: labels[seed][name]["won"] for seed in seeds}
        exclusive = {(baseline[seed], model[seed]) for seed in seeds}
        if not {(False, True), (True, False)}.issubset(exclusive):
            gates[name] = None, None
            continue
        x = {seed: _gate_features(root[cap][seed], rows[seed], labels[seed][name]["index"], vectors) for seed in seeds}
        y = [preprobe.protection._readout_targets(seed, baseline[seed], model[seed]) for seed in seeds]
        head = reader._fit(y, x, torch)
        scores = {seed: prior.base._score_entry(head, seed, x[seed], torch) for seed in seeds}
        gates[name] = head, preprobe._threshold(seeds, baseline, model, scores)
    return gates


def _decide(row, cap, selection, gate, vectors, frontier, torch):
    if frontier is None:
        return {"route": EARLY, "won": True, "gate_score": None}
    head, cutoff = gate
    picked = selection["index"]
    score = None if head is None else prior.base._score_entry(head, row["seed"], _gate_features(frontier, row, picked, vectors), torch)
    if cutoff is None or score < cutoff:
        return {"route": ROOT, "won": row["incumbent"], "gate_score": score}
    return {"route": OPENING, "won": selection["won"], "gate_score": score, "index": picked}


def _trace(outcome, expected, archive, scratch, target, *, minimum=False):
    actual = dict(outcome)
    ref = actual.pop("trace", None)
    if ref is None:
        return actual
    path, data = read_file_reference(archive, expected)
    _, replayed = read_file_reference(scratch / "comparison.json", ref)
    if minimum:
        first, second = json.loads(data), json.loads(replayed)
        second["max_nodes"] = first["max_nodes"]
        if first != second:
            raise ValueError("the selected winning continuation changed its verified minimum path")
    elif data != replayed:
        raise ValueError("the root replay changed its archived winning trace")
    actual["minimum_trace" if minimum else "trace"] = _reference(path, data, target)
    return actual


def _replay(row, old, signal, selections, records, heads, gates, runtime, archives, scratch, target, *, audit):
    seed, live = row["seed"], []
    _, (_, torch, _), _ = runtime
    for cap in CAPS:
        names = [name for name in METHODS if METHODS[name][0] == cap]
        switched = [name for name in names if records[name]["route"] == OPENING]
        if not switched and seed not in FOCUS:
            continue
        saved = row["root"][str(cap)]
        schedule = (cap, paired.TOTAL)
        terminal = saved["terminal_cap"]
        if terminal is not None and terminal < cap:
            schedule = (terminal, *schedule)
        checkpoints = prior._root_checkpoints(old, signal["root_pause"], scratch, caps=schedule, audit=audit)
        if len(schedule) == 3:
            next(checkpoints)
        _, current, snap = next(checkpoints)
        head = {key: value for key, value in current["outcome"].items() if key != "trace"}
        expected = {key: value for key, value in saved["outcome"].items() if key != "trace"}
        if snap != saved["snapshot"] or current["terminal_cap"] != saved["terminal_cap"] or head != expected:
            raise ValueError("the live late-root result differs from the training checkpoint")
        frontier = None if snap is None else _frontier([snap], runtime)[seed]
        choices, vectors = _candidate_features(row, runtime)
        candidates = {candidate["index"]: candidate for candidate in row["candidates"]}
        by_plan = {}
        for name in names:
            selection = selections.get(name)
            if selection is not None and _pick(seed, METHODS[name][1], candidates, vectors, heads[cap], torch) != selection["index"]:
                raise ValueError("live inference changed the opening selection")
            decision = _decide(row, cap, selection, gates[name], vectors, frontier, torch)
            if decision != records[name]:
                raise ValueError("the live gate changed the out-of-fold route")
            by_plan.setdefault((decision["route"], decision.get("index")), []).append(name)
        # Replay the full-root control at every changed deal as well as the selected opening(s).
        if frontier is not None:
            _, resumed, _ = next(checkpoints)
            direct = old["root"]["direct"]["outcome"]
            archive = archives["historical" if seed < paired.DEALS[0] else "recent"]
            root_outcome = _trace(resumed["outcome"], direct.get("trace"), archive, scratch, target)
            if {k: v for k, v in root_outcome.items() if k != "trace"} != {k: v for k, v in direct.items() if k != "trace"}:
                raise ValueError("the no-switch control changed the incumbent outcome")
        else:
            root_outcome = _trace(current["outcome"], saved["outcome"]["trace"], archives["dataset"], scratch, target)
        root_route = EARLY if frontier is None else ROOT
        live.append({"cap": cap, "route": root_route, "methods": by_plan.pop((root_route, None), []),
                     "allocated": saved["terminal_cap"] if root_route == EARLY else paired.TOTAL, "outcome": root_outcome})
        budget, checked = paired.TOTAL - cap, {}
        choices_by_index = {choice.index: choice for choice in choices}
        for (route, picked), names in by_plan.items():
            if route != OPENING:
                raise ValueError("unexpected runtime route")
            label = candidates[picked]
            outcome = prior._candidate(seed, choices_by_index[picked], budget, scratch, checked, audit=audit)
            bare = {key: value for key, value in outcome.items() if key != "trace"}
            measured = label["measurements"]
            expanded = current["outcome"]["expanded_nodes"] + outcome["expanded_nodes"]
            if (expanded > paired.TOTAL or outcome["solved"] != label["wins"][str(budget)]
                    or outcome["solved"] and outcome["generated_nodes"] + 1 != label["minimum_nodes"]
                    or measured is not None and bare != measured[str(budget)]):
                raise ValueError("the replayed opening changed its outcome, budget, or measured search")
            bound = _trace(outcome, label["minimum_trace"], archives["dataset"], scratch, target, minimum=True)
            live.append({"cap": cap, "route": OPENING, "methods": names, "index": picked, "opening_budget": budget,
                         "expanded": expanded, "allocated": cap + budget, "outcome": bound})
    return live


def _summary(rows):
    result = {}
    for name, (cap, _) in METHODS.items():
        eligible = [row for row in rows if name in row["selected"]]
        opportunities = [row for row in eligible if not row["incumbent"] and row["any_opening_win"][str(cap)]]
        result[name] = {
            "early_root_wins": len(rows) - len(eligible),
            "switches": [row["seed"] for row in eligible if row["methods"][name]["route"] == OPENING],
            "added": [row["seed"] for row in eligible if not row["incumbent"] and row["methods"][name]["won"]],
            "lost": [row["seed"] for row in eligible if row["incumbent"] and not row["methods"][name]["won"]],
            "ungated_added": [row["seed"] for row in eligible if not row["incumbent"] and row["selected"][name]["won"]],
            "ungated_retained": [row["seed"] for row in eligible if row["incumbent"] and row["selected"][name]["won"]],
            "opportunities": [row["seed"] for row in opportunities],
            "opportunities_switched": [row["seed"] for row in opportunities if row["methods"][name]["route"] == OPENING],
        }
    return result


def _export(heads, gates):
    return {"opening": {str(cap): None if head is None else reader._export((head, None)) for cap, head in heads.items()},
            "gates": {name: None if gate[0] is None else reader._export(gate) for name, gate in gates.items()}}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    data, groups, ranges, old, signals, runtime, archives, excluded, refs = _inputs(proof, target)
    rows = {row["seed"]: row for row in data}
    vectors, candidates, root = _prepare(data, runtime)
    _, (_, torch, _), _ = runtime
    output.mkdir(parents=True, exist_ok=audit)
    blocks, exported, flat, outer_labels, cache = [], [], [], {}, {}
    with TemporaryDirectory(dir=output.parent) as directory:
        scratch = Path(directory)
        for outer, ((low, high), group) in enumerate(zip(ranges, groups, strict=True)):
            held = [row["seed"] for row in group]
            training = [seed for seed in rows if not low <= seed <= high]
            inner, provenance = _inner_labels(outer, groups, ranges, candidates, vectors, root, torch, cache)
            if set(inner) != set(training) or set(held).intersection(training):
                raise ValueError("inner predictions or gate training crossed the outer holdout")
            heads = _fit_opening(training, candidates, vectors, root, torch)
            gates = _fit_gates(training, inner, rows, vectors, root, torch)
            selections = _labels(held, candidates, vectors, root, heads, torch)
            outer_labels.update(selections)
            cohort = []
            for seed in held:
                row, selected = rows[seed], selections[seed]
                decisions = {name: _decide(row, cap, selected.get(name), gates[name], vectors, root[cap].get(seed), torch)
                             for name, (cap, _) in METHODS.items()}
                replay = _replay(row, old[seed], signals[seed], selected, decisions, heads, gates, runtime, archives, scratch, target, audit=audit)
                possible = {str(cap): any(candidate["wins"][str(paired.TOTAL - cap)] for candidate in row["candidates"]) for cap in CAPS}
                cohort.append({"seed": seed, "incumbent": row["incumbent"], "any_opening_win": possible,
                               "selected": selected, "methods": decisions, "live_plans": replay})
            flat.extend(cohort)
            blocks.append({"first_seed": low, "last_seed": high, "cases": cohort, "summary": _summary(cohort)})
            exported.append({"held_out_deals": held, "training_deals": training, "inner_folds": provenance, **_export(heads, gates)})
            print(f"held out {len(held)} deals in {low}–{high}; replayed {sum(len(row['live_plans']) for row in cohort)} plans",
                  file=sys.stderr, flush=True)
    if list(outer_labels) != list(rows) or [row["seed"] for row in flat] != list(rows):
        raise ValueError("every deal must be evaluated once in its own outer holdout")
    summary = _summary(flat)
    qualified = sorted((name for name, stats in summary.items() if stats["added"] and not stats["lost"]),
                       key=lambda name: (-len(summary[name]["added"]), len(summary[name]["switches"]), name))
    locked = None
    for name in qualified:
        final_gates = _fit_gates(list(rows), outer_labels, rows, vectors, root, torch, methods=(name,))
        if final_gates[name][1] is None:
            continue
        cap, _ = METHODS[name]
        final_heads = _fit_opening(list(rows), candidates, vectors, root, torch)
        locked = {"method": name, "training_deals": list(rows), **_export({cap: final_heads[cap]}, final_gates)}
        break
    out = output / READOUTS
    write_json(out, {"folds": exported, "locked": locked})
    refs[READOUTS] = _reference(out, out.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "reserved_validation_deals": paired.RESERVED,
            "incumbent_wins": [seed for seed, row in rows.items() if row["incumbent"]], "summary": summary, "blocks": blocks,
            "focus": [row for row in flat if row["seed"] in FOCUS], "qualified": qualified, "locked": None if locked is None else locked["method"]}


def _verify(primary, target):
    raw = primary.read_bytes()
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_single_opening_labels"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, READOUTS):
            if (primary.parent / name).read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent readout fitting or fixed-budget replay changed {name}")
    rows = [row for block in report["blocks"] for row in block["cases"]]
    plans = [plan for row in rows for plan in row["live_plans"]]
    blocks = len(report["blocks"])
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True, "outer_blocks_reproduced": blocks,
            "inner_blocks_reproduced": blocks * (blocks - 1), "held_out_deals_reproduced": len(rows),
            "live_plans_reproduced": len(plans), "changed_opening_plans_reproduced": sum(p["route"] == OPENING for p in plans),
            "training_reservation_disjointness_verified": True, "reserved_or_observed_deals_used_for_training": False,
            "locked": report["locked"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verify:
            target = output / "verification.json"
            report = _verify(primary, target)
        else:
            target = primary
            report = _run(args.verification.resolve(), output)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"single-opening gate comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
