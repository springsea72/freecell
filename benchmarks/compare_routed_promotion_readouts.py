"""Fit 20-node promotion partners on verified shortlist outcomes, leaving whole blocks out."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_augmented_promotion_partners as promotion
from benchmarks import measure_routed_opening_opportunities as inventory
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import PROBE_DEPTH
from solver import solve
from trace_io import move_to_dict


backup, collection, limits = inventory.backup, inventory.collection, inventory.limits
training, STAGE = promotion.training, promotion.STAGE
METHODS = promotion.METHODS
DATASET, READOUTS = "promotion_pauses.jsonl", "readouts.json"
SETTINGS = {"search": inventory.SETTINGS, "promotion": promotion.SETTINGS,
            "folds": "hold_out_one_of_four_existing_500_deal_blocks", "held_out_scope": "actual_incumbent_model_routes",
            "qualification": "preserve_every_incumbent_model_win_and_add_at_least_one", "observation_usage": "none"}


def _inputs(proof, target):
    source, opportunity, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    prior, _ = read_file_reference(source, opportunity["inputs"]["verified_backup_scores"]["verification"])
    routed, runtime, reserved, _ = inventory._inputs(prior, target)
    cases = {row["seed"]: row for _, row in routed}
    measured = {row["seed"]: row for row in opportunity["cases"]}
    if (opportunity["settings"] != inventory.SETTINGS or opportunity["excluded_observation_deals"] != reserved
            or receipt["observation_deals_used"] is not False or set(cases) & set(reserved)
            or len(measured) != len(cases) or measured.keys() != cases.keys() or len(cases) != receipt["original_queues_reproduced"]
            or receipt["finalists_reproduced"] != 3 * len(cases) or receipt["unpromoted_reproduced"] != 5 * len(cases)
            or [(block["first_seed"], block["last_seed"]) for block in opportunity["blocks"]]
            != [(block[0], block[-1]) for block in backup.BLOCKS]):
        raise ValueError("expected the verified eight-candidate outcomes for the original four disjoint training blocks")
    return source, cases, measured, runtime, reserved, {"verified_opening_opportunities": reference}


def _capture(source, archived, measured, choices, runtime, target, *, audit, paused=None):
    seed = archived["seed"]
    if paused is None:
        paused = backup._prepare(choices, runtime, archived)
    records = promotion._capture(seed, choices, runtime, audit=audit)
    labels = measured["candidates"]
    if (measured["first"] != archived["first"] or measured["incumbent"] != archived["incumbent"]
            or measured["incumbent_won"] != archived["won"]
            or {label["index"] for label in labels if label["promoted"]} != {item["index"] for item in archived["finalists"]}):
        raise ValueError(f"the verified labels changed the baseline branch on {seed}")
    for position, (row, probe, label) in enumerate(zip(records, paused.first, labels, strict=True)):
        snap = row["snapshots"][STAGE]
        pending = probe.pending
        stored = collection.snapshots._pending_record(pending, probe.source)
        observed = collection.snapshots._snapshot(stored, pending, probe.result)
        if (position != probe.position or row["probe_order"] != label["position"] or row["probes"][STAGE] != _result_fields(probe.result)
                or any(row[key] != label[key] for key in ("index", "move", "symmetry_class"))
                or (snap is None) != (pending is None)
                or snap is not None and (any(snap[key] != value for key, value in observed.items())
                                         or not isclose(snap["frozen_value"], probe.value, rel_tol=0, abs_tol=1e-6))):
            raise ValueError(f"the 20-node state, score, or shortlist coordinate changed on {seed}/{row['index']}")
        outcome = dict(label["outcome"])
        if outcome["solved"]:
            outcome["trace"] = _reference(*read_file_reference(source, outcome["trace"]), target)
        row["outcomes"] = {str(limits.CAP): outcome}
    lead = choices[paused.second[0].position].index
    eligible = [row for row in records if row["index"] != lead and row["snapshots"][STAGE] is not None]
    return records, eligible, lead


def _live(seed, choices, runtime, method, weights, outcomes, lead, records, target, *, audit, finalists=None):
    result = promotion._trial_search(choices, runtime, method, weights, finalists=finalists)
    finalists = [choices[probe.position].index for probe in result.second]
    if (len(result.first) != len(records)
            or any(choices[probe.position].index != row["index"] or _result_fields(probe.result) != row["probes"][STAGE]
                   for probe, row in zip(result.first, records, strict=True))
            or not finalists or finalists[0] != lead
            or result.phase == "continuation" and (result.limit != limits.CAP or result.spent != FALLBACK_NODES or len(finalists) != 3)):
        raise ValueError(f"the live learned policy changed the fixed shortlist, leader or budget on {seed}/{method}")
    costs = {probe.position: probe.result.expanded_nodes for probe in (*result.first, *result.second)}
    selected, outcome = None, None
    if result.chosen is not None:
        choice = choices[result.chosen]
        selected = choice.index
        costs[result.chosen] = result.result.expanded_nodes
        outcome = collection._head(result.result)
        known = outcomes[selected]
        if result.phase == "continuation" or result.result.solved:
            if outcome != {key: value for key, value in known.items() if key != "trace"}:
                raise ValueError(f"the live terminal continuation differs from the verified cap on {seed}/{method}/{selected}")
        if audit and solve(choice.board, result.limit, PROBE_DEPTH, collapse_symmetries=True) != result.result:
            raise ValueError(f"independent terminal search differs from the retained queue on {seed}/{method}/{selected}")
        if result.result.solved:
            _, payload = read_file_reference(target, known["trace"])
            if json.loads(payload)["moves"] != [move_to_dict(move) for move in (choice.move, *result.result.moves)]:
                raise ValueError(f"the live policy changed the verified winning trace on {seed}/{method}/{selected}")
            outcome["trace"] = known["trace"]
    if sum(costs.values()) != result.expanded or result.expanded > result.spent or result.spent > FALLBACK_NODES:
        raise ValueError(f"the reported search exceeds the branch budget on {seed}/{method}")
    return {"finalists": finalists, "covered": sorted(index for index in finalists if outcomes[index]["solved"]),
            "selected": selected, "phase": result.phase, "limit": result.limit, "allocated": result.spent,
            "expanded": result.expanded, "outcome": outcome}


def _pair_count(rows):
    wins = sum(row["outcomes"][str(limits.CAP)]["solved"] for row in rows)
    return wins * (len(rows) - wins)


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    source, cases, measured, runtime, reserved, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    _, (value, torch, _), _ = runtime
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(training.SETTINGS["training_seed"])
    model = value.model
    before = {name: parameter.detach().clone() for name, parameter in model.state_dict().items()}
    records, partner_groups, leaders = {}, {}, {}
    for seed, archived in cases.items():
        choices = promotion._choices(seed, runtime)
        records[seed], partner_groups[seed], leaders[seed] = _capture(source, archived, measured[seed], choices, runtime, target, audit=audit)
    dataset = output / DATASET
    write_jsonl(dataset, (row for group in records.values() for row in group))
    refs["promotion_pauses"] = _reference(dataset, dataset.read_bytes(), target)
    encoded = training._fit_inputs(partner_groups, model, STAGE, torch, cap=limits.CAP)
    print(f"reproduced the 20-node samples for {len(records)} actual model branches", file=sys.stderr, flush=True)

    def fit(deal_seeds):
        return training._coefficients(training._fit(model.state_value, encoded, deal_seeds, STAGE, training.METHOD, torch))

    fits, sections = [], []
    for block in backup.BLOCKS:
        train = [seed for seed in records if seed not in block]
        held = [seed for seed in records if seed in block]
        weights = fit(train)
        fits.append({"first_seed": block[0], "last_seed": block[-1], "training_seeds": train, "held_out_seeds": held,
                     "coefficients": weights, "training_pairs": sum(_pair_count(partner_groups[seed]) for seed in train)})
        rows = []
        for seed in held:
            choices = promotion._choices(seed, runtime)
            archived = cases[seed]
            outcomes = {row["index"]: row["outcomes"][str(limits.CAP)] for row in records[seed]}
            methods = {name: _live(seed, choices, runtime, name, weights, outcomes, leaders[seed], records[seed], target, audit=audit)
                       for name in METHODS}
            base = methods[promotion.CONTROL]
            if (base["finalists"] != [row["index"] for row in archived["finalists"]] or base["selected"] != archived["incumbent"]
                    or (base["outcome"] or {}).get("solved", False) != archived["won"]):
                raise ValueError(f"the current promotion and terminal comparator changed on {seed}")
            rows.append({"seed": seed, "route": collection.peak.MODEL, "continued_root_solved": measured[seed]["original_queue"]["solved"],
                         "frozen_leader": leaders[seed], "first_stage_expanded": archived["first"]["expanded_nodes"], "methods": methods})
        sections.append({"first_seed": block[0], "last_seed": block[-1], "cases": rows, "summary": promotion._summary(rows)})
        print(f"replayed {len(held) * len(METHODS)} promotion and terminal schedules in {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    all_rows = [row for group in sections for row in group["cases"]]
    if len(all_rows) != len(records) or {row["seed"] for row in all_rows} != records.keys():
        raise ValueError("each verified model-routed deal must be held out exactly once")
    summary = promotion._summary(all_rows)
    eligible = [name for name in (promotion.FITTED, promotion.JOINT) if summary[name]["added_wins"] and not summary[name]["lost_wins"]]
    selected = min(eligible, default=promotion.CONTROL, key=lambda name: (-len(summary[name]["wins"]), -len(summary[name]["covered"])))
    model_unchanged = all(torch.equal(parameter, before[name]) for name, parameter in model.state_dict().items())
    if not model_unchanged:
        raise ValueError("fitting changed the frozen scoring checkpoint")
    path = output / READOUTS
    write_json(path, {"folds": fits, "full_training_candidate": None if not eligible else fit(list(records)), "selected": selected})
    refs["readouts"] = _reference(path, path.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved, "blocks": sections,
            "summary": summary, "eligible_for_independent_evaluation": eligible, "selected": selected,
            "candidate_snapshots": sum(map(len, records.values())), "training_pairs": sum(map(_pair_count, partner_groups.values()))}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical routed promotion reports")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["verified_opening_opportunities"]["verification"])
    with TemporaryDirectory(dir=comparison.parent.parent) as directory:
        output = Path(directory)
        rebuilt = _run(proof, output, audit=True)
        write_json(output / comparison.name, rebuilt)
        for name in (comparison.name, DATASET, READOUTS):
            primary, copy = comparison.parent / name, duplicate if name == comparison.name else duplicate.parent / name
            if same_file_path(primary, copy) or primary.read_bytes() != copy.read_bytes() or primary.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"independent promotion reconstruction differs for {name}")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "held_out_blocks_reproduced": len(report["blocks"]), "candidate_probes_reproduced": report["candidate_snapshots"],
            "live_promotion_and_terminal_trials_reproduced": sum(len(group["cases"]) for group in report["blocks"]) * len(METHODS),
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
            data = _run(args.verification.resolve(), comparison.parent)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"routed promotion readout comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
