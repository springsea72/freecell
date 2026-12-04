"""Compare fixed-panel terminal readouts trained on three finalists or all eight openings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_terminal_candidate_snapshots as snapshots
from benchmarks import train_staged_finalist_budget_values as training
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_fusion import (
    score_opening_states, score_opening_states_with_readout, score_pending_openings, score_pending_openings_with_readout,
)
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, score_joint_opening_finalists
from solver import solve


inventory, collection, limits = snapshots.inventory, snapshots.collection, snapshots.limits
CAP, EARLY, LATE = snapshots.CAP, snapshots.EARLY, snapshots.LATE
STAGES = (EARLY, LATE)
BLOCKS = snapshots.gates.BLOCKS
CONTROL = "current_joint"
PANELS = ("promoted", "all_openings")
CHALLENGERS = tuple(f"{panel}_{rule}" for panel in PANELS for rule in ("joint", "agreement"))
METHODS = (CONTROL, *CHALLENGERS)
READOUTS = "fold_readouts.json"
SETTINGS = {
    "source": snapshots.SETTINGS, "folds": [[block[0], block[-1]] for block in BLOCKS],
    "fit": training.SETTINGS, "training_label_cap": CAP, "training_pools": list(PANELS),
    "evaluation": "keep_the_incumbent_roster_and_use_the_same_terminal_cap",
    "scoring": list(METHODS), "agreement": "override_current_joint_only_when_both_heads_rank_the_same_opening_first",
    "qualification": "retain_all_incumbent_wins_and_add_one_on_held_out_deals",
    "observation_usage": "none",
}


def _inputs(proof, target):
    source, report, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, report["inputs"]["verified_replacement_gates"]["verification"])
    _, _, old, latest, old_panels, _, runtime, reserved, _ = snapshots._inputs(previous, target)
    held = [*old, *latest["cases"]]
    rosters = {seed: [item["index"] for item in row["finalists"]] for seed, row in old_panels.items()}
    rosters.update({row["seed"]: row["finalists"] for row in latest["cases"]})
    path, raw = read_file_reference(source, report["inputs"]["terminal_candidates"])
    records = defaultdict(list)
    for row in map(json.loads, raw.splitlines()):
        records[row["seed"]].append(row)
    if (report["settings"] != snapshots.SETTINGS or report["excluded_observation_deals"] != reserved
            or list(records) != [row["seed"] for row in held] or records.keys() != rosters.keys()
            or records.keys() & set(reserved) or not receipt["byte_identical_reproduction"]
            or receipt["observation_deals_used"] is not False or receipt["model_branches_reproduced"] != len(records)
            or receipt["candidate_limits_reproduced"] != OPENING_CANDIDATE_LIMIT * len(records)
            or receipt["independent_pauses_reproduced"] != len(STAGES) * receipt["candidate_limits_reproduced"]):
        raise ValueError("expected all five verified terminal training blocks and their disjoint reservation")
    for case in held:
        seed = case["seed"]
        for position, (row, prior) in enumerate(zip(records[seed], case["candidates"], strict=True), 1):
            outcome = row["outcomes"][str(CAP)]
            if (row["probe_order"] != position or row["probe_order"] != prior["position"]
                    or any(row[key] != prior[key] for key in ("index", "move", "symmetry_class", "promoted"))
                    or row["selected"] != (row["index"] == case["incumbent"])
                    or {key: value for key, value in outcome.items() if key != "trace"}
                    != {key: value for key, value in prior["outcome"].items() if key != "trace"}
                    or any(row["snapshots"][stage] is None for stage in STAGES)):
                raise ValueError(f"the verified terminal label or pending position changed on {seed}/{row['index']}")
        if len(records[seed]) != OPENING_CANDIDATE_LIMIT or set(rosters[seed]) != {row["index"] for row in records[seed] if row["promoted"]}:
            raise ValueError(f"the original three finalists do not match the complete candidate data on {seed}")
    return source, records, {row["seed"]: row for row in held}, rosters, runtime, reserved, report["terminal_misses"], {
        "verified_terminal_training": reference, "terminal_candidates": _reference(path, raw, target),
    }


def _fit(seeds, encoded, model, torch):
    weights, pairs = {}, {}
    for pool, by_stage in encoded.items():
        weights[pool] = {}
        for stage, data in by_stage.items():
            head = training._fit(model.state_value, data, seeds, stage, training.METHOD, torch)
            weights[pool][stage] = training._coefficients(head)
        rows = [by_stage[EARLY][seed]["rows"] for seed in seeds]
        wins = [sum(row["outcome"]["solved"] for row in group) for group in rows]
        pairs[pool] = sum(won * (len(group) - won) for group, won in zip(rows, wins, strict=True))
    return weights, pairs


def _scores(positions, control, fitted):
    baseline = score_joint_opening_finalists(positions, *control)
    result = {CONTROL: baseline}
    for pool, (early, late) in fitted.items():
        result[f"{pool}_joint"] = score_joint_opening_finalists(positions, early, late)
        winners = [max(range(len(positions)), key=lambda i: (stage[i], -positions[i])) for stage in (early, late)]
        result[f"{pool}_agreement"] = late if winners[0] == winners[1] else baseline
    return result


def _archived_scores(records, weights, runtime):
    _, (value, torch, _), readout = runtime
    states = [[row["snapshots"][stage]["state"] for row in records] for stage in STAGES]
    control = (score_opening_states_with_readout(states[0], value, torch, readout),
               score_opening_states(states[1], value, torch))
    fitted = {pool: [score_opening_states_with_readout(stage_states, value, torch, heads[stage])
                     for stage, stage_states in zip(STAGES, states, strict=True)] for pool, heads in weights.items()}
    return control, fitted


def _live(seed, records, roster, case, weights, runtime, source, target, *, audit):
    _, (value, torch, _), readout = runtime
    choices = collection.correction.promotion._choices(seed, runtime)
    readouts = {pool: {stage: (torch.tensor([row["weight"]], dtype=torch.float32), torch.tensor([row["bias"]], dtype=torch.float32))
                       for stage, row in by_stage.items()} for pool, by_stage in weights.items()}
    paused = inventory.first_probe._probe(choices, runtime, finalist_decision=lambda *_: True, pause_at_finalists=True)
    selected = choices[paused.chosen].index if paused.chosen is not None else None
    if (paused.phase != "finalist_pause" or paused.limit != int(LATE)
            or [choices[probe.position].index for probe in paused.second] != roster
            or [choices[probe.position].index for probe in paused.intermediate] != roster
            or [choice.index for choice in choices] != [row["index"] for row in records]
            or set(paused.finalist_continuations) != {item.position for item in paused.second}
            or selected != case["incumbent"]):
        raise ValueError(f"the real shortlist, promotion or original terminal selection changed on {seed}")

    row_by_index = {row["index"]: row for row in records}
    promoted = [row_by_index[index] for index in roster]
    for stage, probes in zip(STAGES, (paused.intermediate, paused.second), strict=True):
        for probe, row in zip(probes, promoted, strict=True):
            saved = collection.snapshots._pending_record(probe.pending, probe.source)
            actual = collection.snapshots._snapshot(saved, probe.pending, probe.result)
            expected = {key: item for key, item in row["snapshots"][stage].items() if key not in ("frozen_value", "learned_value")}
            if actual != expected:
                raise ValueError(f"the real retained queue changed its {stage}-node snapshot on {seed}/{row['index']}")

    positions = [probe.position + 1 for probe in paused.second]
    nodes = [[probe.pending for probe in group] for group in (paused.intermediate, paused.second)]
    control = (score_pending_openings_with_readout(nodes[0], value, torch, readout), score_pending_openings(nodes[1], value, torch))
    fitted = {pool: [score_pending_openings_with_readout(pending, value, torch, heads[stage])
                     for stage, pending in zip(STAGES, nodes, strict=True)] for pool, heads in readouts.items()}
    if (control, fitted) != _archived_scores(promoted, readouts, runtime):
        raise ValueError(f"the live terminal scores differ from the archived boards on {seed}")
    scores = _scores(positions, control, fitted)
    decisions = {name: max(range(len(roster)), key=lambda i: (values[i], -positions[i])) for name, values in scores.items()}
    if roster[decisions[CONTROL]] != selected:
        raise ValueError(f"the live comparison did not choose the current finalist on {seed}")

    results = {}
    for index in dict.fromkeys(decisions.values()):
        probe, label = paused.second[index], promoted[index]["outcomes"][str(CAP)]
        choice = choices[probe.position]
        result = paused.finalist_continuations[probe.position].resume(CAP, on_pause=None)
        if audit and solve(choice.board, CAP, PROBE_DEPTH, collapse_symmetries=True) != result:
            raise ValueError(f"the retained terminal continuation differs from independent search on {seed}/{choice.index}")
        outcome = collection._head(result)
        trace = limits._compare_outcome(result, label, source, target, opening=choice.move)
        if trace is not None:
            outcome["trace"] = trace
        allocated = FIRST_STAGE_NODES + paused.spent + CAP - int(LATE)
        expanded = case["first"]["expanded_nodes"] + paused.expanded + result.expanded_nodes - probe.result.expanded_nodes
        if not expanded <= allocated == FIRST_STAGE_NODES + FALLBACK_NODES:
            raise ValueError(f"the terminal policy changed the full-deal budget on {seed}")
        results[index] = {"selected": choice.index, "allocation": allocated, "expanded": expanded, "outcome": outcome}
    methods = {name: results[index] for name, index in decisions.items()}
    if methods[CONTROL]["outcome"]["solved"] != case["incumbent_won"]:
        raise ValueError(f"the incumbent whole-game label changed on {seed}")
    return {"seed": seed, "finalists": roster, "winning_finalists": [row["index"] for row in promoted if row["outcomes"][str(CAP)]["solved"]],
            "score_vectors": scores, "methods": methods, "unique_continuations": len(results)}


def _summary(rows):
    solved = {name: {row["seed"] for row in rows if row["methods"][name]["outcome"]["solved"]} for name in METHODS}
    baseline = solved[CONTROL]
    return {name: {"wins": sorted(seeds), "added": sorted(seeds - baseline), "lost": sorted(baseline - seeds),
                   "changed": [row["seed"] for row in rows if row["methods"][name]["selected"] != row["methods"][CONTROL]["selected"]]}
            for name, seeds in solved.items()}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    source, records, cases, rosters, runtime, reserved, misses, refs = _inputs(proof, target)
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(training.TRAINING_SEED)
    model = value.model
    initial = {name: parameter.detach().clone() for name, parameter in model.state_dict().items()}
    finalists = {seed: [row for row in rows if row["promoted"]] for seed, rows in records.items()}
    encoded = {pool: {stage: training._fit_inputs(groups, model, stage, torch, cap=CAP) for stage in STAGES}
               for pool, groups in zip(PANELS, (finalists, records), strict=True)}
    sections, fits = [], []
    for block in BLOCKS:
        train = [seed for seed in records if seed not in block]
        held = [seed for seed in records if seed in block]
        if set(train) & set(held):
            raise ValueError("the fitted terminal readout would see a held-out deal")
        weights, pairs = _fit(train, encoded, model, torch)
        bounds = {"first_seed": block[0], "last_seed": block[-1]}
        fits.append({**bounds, "training_seeds": train, "held_out_seeds": held, "within_deal_pairs": pairs, "weights": weights})
        rows = [_live(seed, records[seed], rosters[seed], cases[seed], weights, runtime, source, target, audit=audit) for seed in held]
        count = sum(row["unique_continuations"] for row in rows)
        sections.append({**bounds, "cases": rows, "summary": _summary(rows), "unique_live_continuations": count})
        print(f"checked {count} live fixed-panel continuations in {block[0]}–{block[-1]}", file=sys.stderr, flush=True)

    rows = [row for block in sections for row in block["cases"]]
    if len(rows) != len(records) or {row["seed"] for row in rows} != records.keys():
        raise ValueError("each model-routed deal must have one held-out prediction")
    summary = _summary(rows)
    eligible = [name for name in CHALLENGERS if summary[name]["added"] and not summary[name]["lost"]]
    selected = min(eligible, default=CONTROL, key=lambda name: (-len(summary[name]["added"]), len(summary[name]["changed"])))
    locked = None
    if eligible:
        weights, _ = _fit(list(records), encoded, model, torch)
        pool = next(pool for pool in PANELS if selected.startswith(pool + "_"))
        locked = {"method": selected, "training_seeds": list(records), "weights": weights[pool]}
    if any(not torch.equal(parameter, initial[name]) for name, parameter in model.state_dict().items()):
        raise ValueError("fitting changed the frozen model")
    parameters = output / READOUTS
    write_json(parameters, {"folds": fits, "locked_independent_candidate": locked})
    refs["readouts"] = _reference(parameters, parameters.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": sections, "summary": summary,
            "original_terminal_miss_seeds": [row["seed"] for row in misses],
            "eligible_for_independent_evaluation": eligible, "selected": selected, "locked_candidate": locked is not None}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical terminal comparisons")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_terminal_training"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        for name in (primary.name, READOUTS):
            main = primary.parent / name
            copy = duplicate if name == primary.name else duplicate.parent / name
            if same_file_path(main, copy) or main.read_bytes() != copy.read_bytes() or main.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent refitting or capped terminal outcomes changed {name}")
    blocks = report["blocks"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "held_out_blocks_reproduced": len(blocks), "held_out_deals_reproduced": sum(len(block["cases"]) for block in blocks),
            "live_continuations_reproduced": sum(block["unique_live_continuations"] for block in blocks),
            "training_reservation_disjointness_verified": True, "observation_deals_used": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    primary = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = primary
            target.parent.mkdir(parents=True, exist_ok=False)
            data = _run(args.verification.resolve(), target.parent)
        else:
            target = primary.with_name("verification.json")
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"fixed-panel terminal comparison failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
