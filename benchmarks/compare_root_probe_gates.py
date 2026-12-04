"""Fit a root-to-model gate with a paid return and test it on six held-out deal blocks."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_historical_root_training as historical
from benchmarks import compare_finalist_panel_supervision as panels
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import score_joint_opening_finalists, score_opening_promotion, search_opening_probes
from policy_features import state_to_features
from solver import FoundationStats, solve, solve_with_continuation


paired = historical.paired
root_reader = paired.root_features
METHODS = {"stats_scalar": (root_reader.STATS, panels.SCALAR), "stats_encoded": (root_reader.STATS, panels.ENCODED),
           "queue_scalar": (root_reader.QUEUE, panels.SCALAR), "queue_encoded": (root_reader.QUEUE, panels.ENCODED)}
CONTROL, RETURN, MODEL, LOCK = "direct_root", "paid_root", "model", "readouts.json"
PREVIEW_RETURN = "preview_root"
SETTINGS = {"methods": {name: list(features) for name, features in METHODS.items()},
            "root_features": root_reader.SETTINGS, "opening_fit": panels.SETTINGS["optimizer"],
            "root_targets": "prefer_direct_root_on_incumbent_wins_else_probe_if_any_model_plan_solves",
            "opening_targets": "whole_game_gain_or_loss_vs_paid_root_return",
            "calibration": "maximum_training_gains_with_zero_losses_then_fewest_probes",
            "selection": "keep_all_held_out_incumbent_wins_and_add_at_least_one",
            "total_nodes": paired.TOTAL, "first_probe_nodes": paired.first_probe.FIRST_PROBE_NODES,
            "paid_root_cap": paired.TOTAL - paired.first_probe.FIRST_PROBE_ALLOCATION}


def _signals(source, report):
    _, raw = read_file_reference(source, report["inputs"]["route_signals"])
    rows = [json.loads(line) for line in raw.splitlines()]
    signals = {row["seed"]: row for row in rows}
    if len(signals) != len(rows):
        raise ValueError("duplicate deal in decision-point archive")
    return signals


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    new_proof, _ = read_file_reference(source, report["inputs"]["verified_bidirectional_training"]["verification"])
    recent_path, recent, recent_ref = _archive(new_proof, target, summary_key="training_reservation_disjointness_verified")
    old_root, runtime, excluded, refs = historical._inputs(new_proof, source)
    old = [row for block in report["blocks"] for row in block["cases"]]
    new = [row for row in recent["cases"] if row["route"] == paired.ROOT]
    signals = _signals(source, report)
    recent_signals = _signals(recent_path, recent)
    groups = [block["cases"] for block in report["blocks"]] + [new]
    ranges = [(block[0], block[-1]) for block in paired.fixed.BLOCKS] + [(paired.DEALS[0], paired.DEALS[-1])]
    rows = old + new
    seeds = [row["seed"] for row in rows]
    if (report["settings"] != historical.SETTINGS or report["excluded_observation_deals"] != excluded
            or report["reserved_validation_deals"] != paired.RESERVED or report["recent_training_deals"] != paired.DEALS
            or any(report["inputs"][key] != ref for key, ref in refs.items())
            or [(block["first_seed"], block["last_seed"]) for block in report["blocks"]] != ranges[:-1]
            or any(not lo <= row["seed"] <= hi for (lo, hi), group in zip(ranges, groups, strict=True) for row in group)
            or list(signals) != [row["seed"] for row in old] or list(signals) != [row["seed"] for row in old_root]
            or len(set(seeds)) != len(seeds) or set(seeds).intersection(excluded + paired.RESERVED)
            or len(seeds) != 546 or sum(row["won"] for row in rows) != 109
            or any(row["route"] != paired.ROOT for row in rows)
            or not receipt["byte_identical_reproduction"] or receipt["historical_root_deals_reproduced"] != len(old)
            or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected the six verified disjoint root cohorts with 109 incumbent wins")
    signals.update({row["seed"]: recent_signals[row["seed"]] for row in new})
    return groups, ranges, signals, runtime, excluded, {"verified_historical_root_training": reference, "verified_bidirectional_training": recent_ref}


def _post_features(signal, roster, root_stats, model, torch):
    candidates = [row for row in signal["openings"] if row["snapshot"] is not None]
    if (signal["allocated"] != paired.first_probe.FIRST_PROBE_ALLOCATION or len(candidates) != 8 or len(roster) != 3
            or [row["position"] for row in candidates] != list(range(1, 9))):
        raise ValueError("expected an eight-opening, three-finalist probe frontier")
    indices = [row["index"] for row in candidates]
    first = {row["index"]: (row["frozen_score"], row["current_score"]) for row in candidates}
    x = torch.tensor([state_to_features(row["snapshot"]["state"]) for row in candidates], dtype=torch.float32)
    with torch.inference_mode():
        encoded = dict(zip(indices, model.state_encoder(x), strict=True))
    leader, left, right = roster
    replacements = panels._panels(roster, indices)
    alternatives = [roster, *(panel for _, _, panel in replacements)]
    features = {name: [] for name in panels.FEATURES}
    ordinary = panels._change_features(1, left, left, right, leader, first, encoded)
    swaps = [panels._change_features(slot, incoming, roster[slot], roster[3 - slot], leader, first, encoded)
             for slot, incoming, _ in replacements]
    for index, vectors in enumerate([ordinary, *swaps]):
        for name, vector in zip(panels.FEATURES, vectors, strict=True):
            features[name].append([float(index == 0), *root_stats, *vector])
    return alternatives, features


def _prepare(rows, signals, model, torch):
    entry = root_reader._encode_snapshots([signal["root_pause"] for signal in signals.values()], model, torch)
    cases, oracle, post = {}, {}, {}
    for row in rows:
        seed = row["seed"]
        saved = signals[seed]
        paid = row["root"]["after_20"]["outcome"]["solved"]
        roster, features = _post_features(saved["first_probe"], row["nominated_finalists"], entry[root_reader.STATS][seed], model, torch)
        trials = [row["model"], *row["replacements"]]
        if roster != [arm.get("requested_finalists", row["nominated_finalists"]) for arm in trials]:
            raise ValueError("opening features and full-game labels have different promotion plans")
        cases[seed] = {"seed": seed, "row": row, "direct": row["won"], "paid": paid, "panels": roster,
                       "trials": [{**arm, "class": _category(arm["outcome"]["solved"], paid)} for arm in trials]}
        # The existing binary root reader treats the root as the positive class.
        # Give every incumbent win a protection label even when a model path can tie it.
        improves = not row["won"] and any(arm["outcome"]["solved"] for arm in trials)
        oracle[seed] = {"seed": seed, "root": {"solved": row["won"]},
                        "model": {root_reader.CURRENT: {"outcome": {"solved": improves}}}}
        post[seed] = features
    return cases, oracle, entry, post


def _category(won, paid):
    if won == paid:
        return panels.NEUTRAL
    return panels.GAIN if won else panels.LOSS


def _score_entry(head, seed, features, torch):
    return -root_reader._scores(head, [{"seed": seed}], {seed: features}, torch)[seed]


def _score_post(head, features, torch):
    scores = panels._scores(head, features, torch)
    index = max(range(len(scores)), key=scores.__getitem__)
    return scores[index], index


def _calibrate(seeds, cases, entrance, proposals):
    # Each distinct score is a complete threshold boundary, including ties.
    ordered = sorted(seeds, key=entrance.__getitem__, reverse=True)
    limits = sorted({proposals[seed][0] for seed in seeds}, reverse=True)
    best = None
    result = None, None
    for cutoff in limits:
        gains = losses = probed = 0
        for score, tied in groupby(ordered, key=entrance.__getitem__):
            for seed in tied:
                case = cases[seed]
                value, index = proposals[seed]
                won = case["trials"][index]["outcome"]["solved"] if value >= cutoff else case["paid"]
                gains += won and not case["direct"]
                losses += case["direct"] and not won
                probed += 1
            if losses:
                break
            rank = gains, -probed, score, cutoff
            if gains and (best is None or rank > best):
                best, result = rank, (score, cutoff)
    return result


def _fit(seeds, cases, oracle, entry, post, torch):
    stage_one = {kind: root_reader._fit([oracle[seed] for seed in seeds], values, torch) for kind, values in entry.items()}
    stage_two = {kind: panels._fit(seeds, cases, post, kind, torch) for kind in panels.FEATURES}
    scores = {kind: {seed: _score_entry(head, seed, entry[kind][seed], torch) for seed in seeds} for kind, head in stage_one.items()}
    proposals = {kind: {seed: _score_post(head, post[seed][kind], torch) for seed in seeds} for kind, head in stage_two.items()}
    return {name: (stage_one[early], stage_two[late], *_calibrate(seeds, cases, scores[early], proposals[late]))
            for name, (early, late) in METHODS.items()}


def _decision(case, score, proposal, fit):
    _, _, entry_cutoff, post_cutoff = fit
    value, index = proposal
    if entry_cutoff is None or score < entry_cutoff:
        return {"route": CONTROL, "solved": case["direct"], "entry_score": score}
    if value < post_cutoff:
        return {"route": RETURN, "solved": case["paid"], "entry_score": score, "post_score": value}
    return {"route": MODEL, "solved": case["trials"][index]["outcome"]["solved"], "entry_score": score,
            "post_score": value, "panel_index": index, "finalists": case["panels"][index]}


def _live_probe(seed, choices, runtime, observed, models, records, case, *, audit, evaluate_post=None,
                preview_depth=None, evaluate_preview=None):
    _, (value, torch, heads), readout = runtime
    chosen = None

    def select(probes, spent, expanded):
        nonlocal chosen
        live = paired.first_probe._signals(seed, choices, (probes, spent, expanded), runtime, audit=audit)
        if live != observed["first_probe"]:
            raise ValueError("the trial did not reach the recorded 20-node frontier")
        ranked = sorted((probe for probe in probes if probe.pending is not None), key=lambda probe: (-probe.value, probe.position))
        nominal, _ = score_opening_promotion(
            ranked, 3, lambda nodes: score_pending_openings_with_readout(nodes, value, torch, heads["20"]),
            preserve_frozen_leader=True,
        )
        roster = [choices[probe.position].index for probe in nominal]
        planned, vectors = _post_features(live, roster, observed["root_stats"], value.model, torch)
        if planned != case["panels"]:
            raise ValueError("the actual shortlist changed the legal partner replacements")
        for name, fit in models.items():
            record = records[name]
            if evaluate_post is None:
                value_20, index = _score_post(fit[1], vectors[METHODS[name][1]], torch)
                choice = _decision(case, record["entry_score"], (value_20, index), fit)
            else:
                choice = evaluate_post(name, case, fit, record, live, vectors)
            if choice != record:
                raise ValueError("live decision-point scores changed the recorded route or finalist choice")
            chosen = choice.get("finalists")
        return chosen is not None

    def promote(ranked, _width):
        indexed = {choices[probe.position].index: probe for probe in ranked}
        return [indexed[index] for index in chosen]

    def early(probes):
        return score_pending_openings_with_readout([probe.pending for probe in probes], value, torch, readout)

    def preview(limit, probes, spent, expanded):
        signal = paired.first_probe._signals(seed, choices, (probes, spent, expanded), runtime, audit=False)
        for name, fit in models.items():
            evaluate_preview(name, fit, records[name], {"nodes_per_opening": limit, **signal})
        return records[next(iter(models))]["route"] != PREVIEW_RETURN

    return search_opening_probes((choice.board for choice in choices), lambda _stage, nodes: score_pending_openings(nodes, value, torch),
                                 advance=3, second_probe_nodes=paired.diagnosis.LATE, finalist_score_at=paired.checkpoint.FINALIST_CAP,
                                 promote_finalists=promote, finalist_scorer=early, combine_finalist_scores=score_joint_opening_finalists,
                                 continue_after_first_probe=select, preview_nodes=(preview_depth,) if preview_depth is not None else (),
                                 continue_after_preview=preview if preview_depth is not None else None)


def _bind_outcome(actual, expected, source, scratch, target):
    outcome = actual["outcome"]
    if expected.get("bounded_by_candidate_cap"):
        if outcome["solved"] or actual["terminal_cap"] not in (None, paired.CAP) or actual["allocated"] > paired.TOTAL:
            raise ValueError("a selected bounded losing replacement disagreed with its live search")
    else:
        if ({key: value for key, value in outcome.items() if key != "trace"}
                != {key: value for key, value in expected["outcome"].items() if key != "trace"}
                or any(actual[key] != expected[key] for key in actual if key != "outcome")):
            raise ValueError("the actual paid root or model arm changed its measured result")
        if outcome["solved"]:
            path, evidence = read_file_reference(source, expected["outcome"]["trace"])
            _, replayed = read_file_reference(scratch / "comparison.json", outcome["trace"])
            if evidence != replayed:
                raise ValueError("the live winning path differs from the verified trace")
            outcome["trace"] = _reference(path, evidence, target)
    return actual


def _replay(case, archived, entry, fits, records, runtime, source, scratch, target, *, audit,
            validate_entry=None, evaluate_post=None, verify_controls=False, evaluate_preview=None, preview_source=None,
            prepare_entry=None):
    seed = case["seed"]
    signatures = {}
    for name, record in records.items():
        if record["route"] != CONTROL or verify_controls:
            signatures.setdefault((record["route"], record.get("panel_index"), record.get("preview_depth")), []).append(name)
    if not signatures:
        return []
    _, (value, torch, _), _ = runtime
    results = []
    for (route, index, preview_depth), names in signatures.items():
        board, stats, pauses = FreeCellGame(seed=seed), FoundationStats(), []
        first, queue = solve_with_continuation(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats,
                                               on_pause=pauses.append, pause_frontier_limit=root_reader.COUNT)
        if (queue is None or len(pauses) != 1 or paired.collection._head(first) != case["row"]["first_stage"]
                or not tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=paired.holdout.WINDOW)):
            raise ValueError("the live replay changed the first-stage root route")
        snapshot = root_reader._pause_record(seed, first, stats, pauses[0])
        live_entry = root_reader._encode_snapshots([snapshot], value.model, torch)
        if snapshot != archived["root_pause"] or any(values[seed] != entry[kind][seed] for kind, values in live_entry.items()):
            raise ValueError("the first-stage live features changed before the probe decision")
        choices = None
        if prepare_entry is not None:
            choices, additional = prepare_entry(seed, live_entry)
            live_entry.update(additional)
        for name in names:
            fit = fits[name]
            if validate_entry is None:
                score = _score_entry(fit[0], seed, live_entry[METHODS[name][0]][seed], torch)
                if score != records[name]["entry_score"] or fit[2] is None or score < fit[2]:
                    raise ValueError("the live root score no longer authorizes a probe")
            else:
                validate_entry(name, seed, live_entry, fit, records[name])
        if route != CONTROL:
            if choices is None:
                choices = paired.promotion._choices(seed, runtime)
            search = _live_probe(seed, choices, runtime, {**archived, "root_stats": live_entry[root_reader.STATS][seed]},
                                 {name: fits[name] for name in names}, records, case, audit=audit, evaluate_post=evaluate_post,
                                 preview_depth=preview_depth, evaluate_preview=evaluate_preview)
        if route in (CONTROL, RETURN, PREVIEW_RETURN):
            spent = expanded_probes = 0
            arm = "direct"
            if route == RETURN:
                if search.phase != "first_probe_stop" or search.spent != paired.first_probe.FIRST_PROBE_ALLOCATION:
                    raise ValueError("the root return did not pay exactly for its eight probes")
                spent, expanded_probes, arm = search.spent, search.expanded, "after_20"
            elif route == PREVIEW_RETURN:
                if (search.phase != "preview_probe_stop" or search.limit != preview_depth
                        or search.spent != preview_depth * paired.OPENING_CANDIDATE_LIMIT):
                    raise ValueError("the root return did not pay exactly for its eight preview probes")
                spent, expanded_probes, arm = search.spent, search.expanded, f"after_{preview_depth}"
            cap = paired.TOTAL - spent
            terminal = queue.resume(cap, on_pause=None)
            expanded = terminal.expanded_nodes + expanded_probes
            if not expanded <= cap + spent == paired.TOTAL or audit and terminal != solve(board, cap, INITIAL_DEPTH, collapse_symmetries=True):
                raise ValueError("the paid root continuation changed its budget or result")
            outcome = paired.collection._head(terminal)
            if terminal.solved:
                outcome["trace"] = paired._arm(seed, terminal, scratch, f"root_{arm}.json", cap, INITIAL_DEPTH)["trace"]
            actual = {"root_cap": cap, "probe_allocated": spent, "probe_expanded": expanded_probes,
                      "allocated": paired.TOTAL, "expanded": expanded, "outcome": outcome}
            expected = case["row"]["root"][arm]
        else:
            actual = paired._model_arm(seed, search, choices, first, scratch, {}, audit=audit)
            expected = case["row"]["model"] if index == 0 else case["row"]["replacements"][index-1]
            if actual["finalists"] != case["panels"][index][:len(actual["finalists"])]:
                raise ValueError("the physical model probes did not use the chosen panel")
        result = _bind_outcome(actual, expected, preview_source if route == PREVIEW_RETURN else source, scratch, target)
        if any(records[name]["solved"] != result["outcome"]["solved"] for name in names):
            raise ValueError("the archived plan label disagreed with the live 5,000-node result")
        item = {"methods": names, "route": route, "panel_index": index, "result": result}
        if preview_depth is not None:
            item["preview_depth"] = preview_depth
        results.append(item)
    return results


def _summarize(rows, methods=METHODS):
    summary = {}
    for name in methods:
        entry = {"added": [], "lost": [], "probed": 0, "paid_returns": 0, "ordinary_model": 0, "replacements": 0}
        for row in rows:
            record = row["methods"][name]
            route = record["route"]
            entry["probed"] += route != CONTROL
            entry["paid_returns"] += route == RETURN
            entry["ordinary_model"] += route == MODEL and record["panel_index"] == 0
            entry["replacements"] += route == MODEL and record["panel_index"] != 0
            if record["solved"] != row["direct_root"]:
                entry["added" if record["solved"] else "lost"].append(row["seed"])
        summary[name] = entry
    return summary


def _export(fit):
    early, late, entry_cutoff, post_cutoff = fit
    return {"entry": root_reader._export((early, entry_cutoff)), "opening": {**panels._export(late), "margin": post_cutoff}}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, ranges, signals, runtime, excluded, refs = _inputs(proof, target)
    history_path, _ = read_file_reference(target, refs["verified_historical_root_training"]["report"])
    recent_path, _ = read_file_reference(target, refs["verified_bidirectional_training"]["report"])
    rows = [row for group in groups for row in group]
    _, (value, torch, _), _ = runtime
    cases, oracle, entry, post = _prepare(rows, signals, value.model, torch)
    blocks, encoded_fits, scored = [], [], []
    output.mkdir(parents=True, exist_ok=audit)
    with TemporaryDirectory(dir=output.parent) as scratch_root:
        scratch = Path(scratch_root)
        for (lower, upper), held in zip(ranges, groups, strict=True):
            train = [seed for seed in cases if not lower <= seed <= upper]
            held_seeds = [row["seed"] for row in held]
            if set(train).intersection(held_seeds):
                raise ValueError("fit or calibration contains its own held-out deal")
            models = _fit(train, cases, oracle, entry, post, torch)
            encoded_fits.append({"first_seed": lower, "last_seed": upper, "training_deals": train, "held_out_deals": held_seeds,
                                 "methods": {name: _export(fit) for name, fit in models.items()}})
            cohort = []
            for seed in held_seeds:
                case = cases[seed]
                predictions = {}
                for name, (early, late) in METHODS.items():
                    fit = models[name]
                    predictions[name] = _decision(case, _score_entry(fit[0], seed, entry[early][seed], torch),
                                                  _score_post(fit[1], post[seed][late], torch), fit)
                source = history_path if seed < paired.DEALS[0] else recent_path
                replayed = _replay(case, signals[seed], entry, models, predictions, runtime, source, scratch, target, audit=audit)
                cohort.append({"seed": seed, "direct_root": case["direct"], "methods": predictions, "live_plans": replayed})
            scored.extend(cohort)
            blocks.append({"first_seed": lower, "last_seed": upper, "cases": cohort, "summary": _summarize(cohort)})
            print(f"held out {len(held_seeds)} root deals in {lower}–{upper}; replayed {sum(len(r['live_plans']) for r in cohort)} decisions",
                  file=sys.stderr, flush=True)
    if [row["seed"] for row in scored] != list(cases):
        raise ValueError("cross-block validation did not score every deal exactly once")
    summary = _summarize(scored)
    qualified = [name for name, result in summary.items() if result["added"] and not result["lost"]]
    selected = min(qualified, key=lambda name: (-len(summary[name]["added"]), summary[name]["probed"], name)) if qualified else None
    locked = None
    if selected is not None:
        fit = _fit(list(cases), cases, oracle, entry, post, torch)[selected]
        if fit[2] is not None:
            locked = {"method": selected, "training_deals": list(cases), "fit": _export(fit)}
    artifact = output / LOCK
    write_json(artifact, {"folds": encoded_fits, "locked": locked})
    refs["readouts"] = _reference(artifact, artifact.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "incumbent_wins": [seed for seed, row in cases.items() if row["direct"]],
            "excluded_observation_deals": excluded, "reserved_validation_deals": paired.RESERVED,
            "summary": summary, "blocks": blocks, "qualified": qualified, "selected": selected, "locked": locked is not None}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two separate byte-identical cross-block reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_historical_root_training"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, LOCK):
            original = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent fit, live replay or lock changed in {name}")
    rows = [row for block in report["blocks"] for row in block["cases"]]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True, "folds_reproduced": len(report["blocks"]),
            "held_out_deals_reproduced": len(rows), "live_changed_plans_reproduced": sum(len(row["live_plans"]) for row in rows),
            "training_reservation_disjointness_verified": True, "reserved_or_observed_deals_used_for_training": False,
            "independent_candidate_locked": report["locked"]}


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
        print(f"root probe comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
