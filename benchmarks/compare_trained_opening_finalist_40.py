"""Run the frozen 40-node readout on already observed three-finalist branches."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_opening_finalist_40_labels as labels
from benchmarks import compare_opening_finalist_40_readout as prior
from benchmarks import compare_opening_finalist_equal_cap as equal
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_later_finalist_pauses as pauses
from benchmarks import compare_routed_preserved_leader_heads as heads
from benchmarks import train_opening_finalist_40_readout as fit
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.train_four_finalist_readout import _load_head
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import PROBE_DEPTH
from solver import solve


CONTROL, TRAINED = equal.CONTROL, fit.LEARNED
METHODS = (CONTROL, *prior.METHODS, TRAINED)
SETTINGS = {**prior.SETTINGS, "terminal_scoring": list(METHODS),
            "control": equal.SETTINGS["arms"][CONTROL], "followup_gate": "add_a_win_and_keep_all_released_schedule_wins"}


def _inputs(verification, fit_proof, target):
    old_path, old, old_ref = _archive(verification, target, summary_key="summary_independently_recounted")
    prior_receipt = json.loads(verification.read_bytes())
    equal_proof = read_file_reference(old_path, old["inputs"]["equal_cap_comparison"]["verification"])[0]
    source, routing, model, cases, scanned, equal_rows, released, refs = prior._inputs(equal_proof, old_path)
    rows = old["cases"]
    expected = [case["seed"] for case in cases]
    if (old["inputs"] != refs or old["settings"] != prior.SETTINGS or [row["seed"] for row in rows] != expected
            or old["source_deals"] != labels.LATER_OBSERVED or old["reserved_validation_deals"] != labels.RESERVED
            or old["summary"] != prior._summary(rows, released) or prior_receipt["reservation_disjointness_verified"] is not True
            or prior_receipt["model_branches_reproduced"] != len(rows)
            or prior_receipt["terminal_trials_reproduced"] != len(rows) * len(prior.METHODS)):
        raise ValueError("expected the verified 14-branch comparison with the same reservation")
    equal_path, _ = read_file_reference(old_path, refs["equal_cap_comparison"]["report"])
    control_sources = {CONTROL: equal_path, **dict.fromkeys(prior.METHODS, old_path)}

    fit_path, training, fit_ref = _archive(fit_proof, target, summary_key="summary_independently_recounted")
    fit_receipt = json.loads(fit_proof.read_bytes())
    data_path, data, _ = _linked_archive(fit_path, training["inputs"]["labels"], target, summary_key="summary_independently_recounted")
    boundary, _ = read_file_reference(data_path, data["inputs"]["later_reserved_boundaries"]["verification"])
    weight_path, weight_bytes = read_file_reference(fit_path, training["readout"])
    weight = json.loads(weight_bytes)
    parts = data["partitions"]
    fit_seeds = [row["seed"] for row in parts["fit"]["cases"]]
    review_seeds = [row["seed"] for row in parts["review"]["cases"]]
    cohorts = [set(seeds) for seeds in (*labels.PARTITIONS.values(), labels.LATER_OBSERVED, labels.RESERVED)]
    encoder, _ = read_file_reference(fit_path, training["inputs"]["encoder_checkpoint"])
    if (not same_file_path(boundary, verification) or not same_file_path(encoder, routing.value_checkpoint)
            or training["settings"] != fit.SETTINGS or training["fit_source_deals"] != labels.PARTITIONS["fit"]
            or training["review_source_deals"] != labels.PARTITIONS["review"]
            or training["later_observed_deals"] != labels.LATER_OBSERVED or training["reserved_validation_deals"] != labels.RESERVED
            or sum(map(len, cohorts)) != len(set.union(*cohorts)) or not set(fit_seeds) <= cohorts[0]
            or not set(review_seeds) <= cohorts[1] or not set(expected) <= cohorts[2]
            or weight["version"] != 1 or weight["method"] != fit.METHOD or weight["epochs"] != fit.SETTINGS["epochs"]
            or weight["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"] or set(weight["stages"]) != {fit.STAGE}
            or weight["training_seeds"] != fit_seeds or weight["training_pair_seeds"] != parts["fit"]["seeds_with_usable_pairs"]
            or weight["training_pairs"] != parts["fit"]["usable_pairs"]
            or fit_receipt["training_review_and_reservation_disjointness_verified"] is not True
            or fit_receipt["frozen_encoder_verified"] is not True or fit_receipt["readout_reproduced_before_review"] is not True
            or fit_receipt["fit_deals_reproduced"] != len(fit_seeds) or fit_receipt["review_deals_reproduced"] != len(review_seeds)):
        raise ValueError("the readout provenance, historical comparison or reserved deals differ")
    value, torch, _ = model
    head = _load_head(value.model.state_value, weight["stages"][fit.STAGE], torch)
    evidence = {"prior_finalist_comparison": old_ref, "fitted_readout": fit_ref,
                "weights": _reference(weight_path, weight_bytes, target)}
    return source, control_sources, routing, model, (head.weight, head.bias), zip(cases, scanned, equal_rows, rows, strict=True), evidence


def _coordinates(source, board, scanned, trials, coverage):
    indices = {trial["probes"]["selected_index"] for trial in trials.values()} - {None}
    indices.update(coverage["promoted_winning_indices"])
    results = []
    for index, (child, move) in pauses._children(board, sorted(indices)).items():
        fixed = solve(child, equal.CAP, PROBE_DEPTH, collapse_symmetries=True)
        known = scanned["successors"][index - 1]["outcomes"][str(equal.CAP)]
        if {key: val for key, val in known.items() if key != "trace"} != splits._result_fields(fixed):
            raise ValueError(f"coordinate {index} differs from the archived fixed-cap outcome")
        if fixed.solved and json.loads(read_file_reference(source, known["trace"])[1])["moves"] != splits._path_moves(fixed, move):
            raise ValueError(f"coordinate {index} changed its independently searched winning path")
        results.append({"opening_index": index, "solved": fixed.solved, "expanded_nodes": fixed.expanded_nodes})
    return results


def _case(source, control_sources, target, routing, model, readout, archived, scanned, equal_row, old, *, existing=None, duplicate=None):
    seed = archived["seed"]
    board = FreeCellGame(seed=seed)
    control, baseline = (equal_row["methods"][method] for method in (CONTROL, equal.LEARNED_THREE))
    if baseline != old["methods"][prior.FROZEN] or control != scanned["methods"][CONTROL]:
        raise ValueError("a previously verified control trial changed")
    indices = [attempt["opening_index"] for attempt in baseline["probes"]["second_attempts"]]
    observations = pauses._pauses(pauses._children(board, indices), indices, model, independent=existing is not None,
                                 probe_limits=(prior.PROBE,), finalist_readout=readout)[str(prior.PROBE)]
    if [{key: val for key, val in row.items() if key != "learned"} for row in observations] != old["finalist_observations"]:
        raise ValueError("the common finalist states or archived scores changed")
    trials = {CONTROL: control, **old["methods"]}
    measured = {}
    search = partial(heads._search(model, heads.LEARNED_FINAL, measured, finalist_readout=readout),
                     advance=prior.COUNT, second_probe_nodes=prior.PROBE)
    if existing is None:
        learned, terminal, move = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=search)
    else:
        learned = existing["methods"][TRAINED]
        promoted = equal._promoted(control, archived["updated_20"], equal.LEARNED_THREE)
        terminal, move = splits._audit_trial(board, learned, routing, FIRST_STAGE_NODES, run_probes=search,
                                            advance=prior.COUNT, second_probe_nodes=prior.PROBE, promoted_opening_indices=promoted)
    coverage = equal._check_trial(source, target, archived, scanned, equal.LEARNED_THREE, learned, terminal, move, measured)
    phase = learned["outcome"]["opening_probe_phase"]
    expected = [{"score": row.get("learned") if phase == "continuation" else None,
                 **{key: row[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")}} for row in observations]
    if learned["probes"]["second_attempts"] != expected:
        raise ValueError("learned finalist scores did not reproduce from the common pauses")
    if terminal.solved:
        if existing is None:
            splits._record_path(target.parent, seed, TRAINED, learned, terminal, move, [])
        else:
            name = Path("traces") / f"seed_{seed:06d}" / f"{TRAINED}.json"
            _, raw = _reproduction_file(target, duplicate, learned["winning_path"], name)
            if json.loads(raw)["moves"] != splits._path_moves(terminal, move):
                raise ValueError("the saved candidate trace differs from the independently solved moves")
    elif "winning_path" in learned:
        raise ValueError("an unsuccessful branch published a winning path")
    trials[TRAINED] = learned
    coverages = {CONTROL: equal_row["coverage"][CONTROL], **old["coverage"]}
    for method, entry in coverages.items():
        if "fixed_budget_winning_path" in entry:
            coverages[method] = {**entry, "fixed_budget_winning_path": _reference(
                *read_file_reference(control_sources[method], entry["fixed_budget_winning_path"]), target)}
    coverages[TRAINED] = coverage
    return {"seed": seed, "methods": trials, "coverage": coverages, "finalist_observations": observations,
            "fixed_limit_coordinates": _coordinates(source, board, scanned, trials, coverage)}


def _summary(rows):
    arms = {method: {"winning_seeds": [row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]],
                     "opening_expanded_nodes": sum(row["methods"][method]["outcome"]["total_expanded_nodes"]
                                                   - row["methods"][method]["first_stage_expanded_nodes"] for row in rows)}
            for method in METHODS}
    candidate = arms[TRAINED]
    pairs = {}
    for method in METHODS[:-1]:
        before, after = set(arms[method]["winning_seeds"]), set(candidate["winning_seeds"])
        pairs[method] = {"added_wins": sorted(after - before), "lost_wins": sorted(before - after),
                         "opening_expanded_nodes_delta": candidate["opening_expanded_nodes"] - arms[method]["opening_expanded_nodes"],
                         "changed_opening_seeds": [row["seed"] for row in rows if row["methods"][method]["probes"]["selected_index"]
                                                   != row["methods"][TRAINED]["probes"]["selected_index"]]}
    return {"model_branches": len(rows), "methods": arms, "trained_vs_controls": pairs,
            "qualifies_for_followup": bool(pairs[CONTROL]["added_wins"]) and not pairs[CONTROL]["lost_wins"]}


def _report(refs, rows):
    return {"inputs": refs, "settings": SETTINGS, "source_deals": labels.LATER_OBSERVED,
            "reserved_validation_deals": labels.RESERVED, "cases": rows, "summary": _summary(rows)}


def run(verification, fit_proof, output):
    target = output / "comparison.json"
    source, control_sources, routing, model, readout, cases, refs = _inputs(verification, fit_proof, target)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        rows.append(_case(source, control_sources, target, routing, model, readout, *case))
        print(f"compared the trained 40-node readout on deal {rows[-1]['seed']}", file=sys.stderr, flush=True)
    return _report(refs, rows)


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical trained-finalist reports")
    report = json.loads(raw)
    verification, fit_proof = (read_file_reference(comparison, report["inputs"][key]["verification"])[0]
                               for key in ("prior_finalist_comparison", "fitted_readout"))
    source, control_sources, routing, model, readout, cases, refs = _inputs(verification, fit_proof, comparison)
    rows = [_case(source, control_sources, comparison, routing, model, readout, *case, existing=row, duplicate=reproduction)
            for case, row in zip(cases, report["cases"], strict=True)]
    if _report(refs, rows) != report:
        raise ValueError("the rescored finalist report or arm summary differs")
    traces = {Path(row["methods"][TRAINED]["winning_path"]["path"]) for row in rows if row["methods"][TRAINED]["outcome"]["solved"]}
    for root in (comparison.parent, reproduction.parent):
        if {path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces:
            raise ValueError("the winning trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "reservation_disjointness_verified": True, "summary_independently_recounted": True, "readout_provenance_verified": True,
            "model_branches_reproduced": len(rows), "terminal_trials_reproduced": len(rows),
            "fixed_limit_finalist_observations_reproduced": sum(len(row["finalist_observations"]) for row in rows),
            "fixed_limit_coordinates_reproduced": sum(len(row["fixed_limit_coordinates"]) for row in rows),
            "winning_paths_matched_to_verified_coordinates": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified frozen and transferred 40-node finalist comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--fit-verification", type=Path, help="verified 40-node trained readout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.verification is None) != (args.fit_verification is None):
        parser.error("supply --verification and --fit-verification together")
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, result = comparison, run(args.verification.resolve(), args.fit_verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"trained finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
