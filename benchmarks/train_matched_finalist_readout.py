"""Fit a 50-node finalist readout with grouped cross-validation on 92 branch deals."""

import argparse
from collections import defaultdict
import json
from math import isclose, isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.analyze_fusion_two_stage_successors import _check_cli_outcome
from benchmarks.build_matched_finalist_pause_labels import RESERVED, SETTINGS as LABEL_SETTINGS, _inputs as _label_inputs, _summary as _label_summary
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_holdout import _capture_candidate, _probes
from benchmarks.compare_matched_opening_value_holdout import _scorer
from benchmarks.compare_opening_finalist_counts import BASELINE, CAPS
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, MATCHED, METHODS, _references
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.train_opening_finalist_readouts import CONTROL, PAIRED, STAGE, _inputs as _legacy_inputs, _search as _legacy_search
from benchmarks.train_opening_pause_budget_values import SETTINGS as FIT_SETTINGS, TRAINING_SEED, _fit
from benchmarks.validate_selected_opening_continuation import _check_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import iter_jsonl, write_json
from fusion_routing import CHECKPOINT_DIGESTS, MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import opening_probe_candidates, state_dict_from_key
from opening_probe_search import ADVANCE, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes
from policy_features import state_to_features
from solver import solve
from trace_io import move_to_dict


SUMMARY_KEY = "summary_independently_recounted"
CAP = CAPS[BASELINE]
SETTINGS = {**{key: FIT_SETTINGS[key] for key in ("epochs", "learning_rate", "weight_decay", "training_seed", "optimizer",
                                                 "initial_head", "pairwise_weighting", "folds")},
            "feature_stage": SECOND_PROBE_NODES, "label_cap": CAP, "finalist_slots": ADVANCE, "branch_nodes": FALLBACK_NODES,
            "first_scores": list(METHODS), "first_score_readout_sha256": MATCHED_OPENING_READOUT_SHA256,
            "final_scores": [CONTROL, PAIRED], "tie_break": "original_shortlist_order",
            "stratification": "seed_groups_by_mixed_outcomes_and_source"}


def _receipts(new_proof, old_proof, target):
    new_source, new, new_ref = _archive(new_proof, target, summary_key=SUMMARY_KEY)
    old_source, old, old_ref = _archive(old_proof, target, summary_key=SUMMARY_KEY)
    new_receipt, old_receipt = (json.loads(path.read_bytes()) for path in (new_proof, old_proof))
    label_path, raw = read_file_reference(new_source, new["labels"])
    previous_weights, payload = read_file_reference(old_source, old["readouts"])
    old_weights = json.loads(payload)
    seeds = old["deals"] + new["deals"]
    if (new["settings"] != LABEL_SETTINGS or new["reserved_validation_deals"] != RESERVED
            or new_receipt["pause_labels_exact_reconstructed"] != 142 or new_receipt["archived_selected_outcomes_checked"] != 84
            or new_receipt["grouped_folds_verified"] is not True or new_receipt["reservation_disjointness_verified"] is not True
            or old["settings"]["feature_stage"] != SECOND_PROBE_NODES or old_weights["final_caps"][BASELINE] != CAP
            or old_weights["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"] or old_weights["training_seeds"] != old["deals"]
            or old_receipt["frozen_encoder_and_heads_verified"] is not True or old_receipt["fold_seed_disjointness_verified"] is not True
            or any(receipt["byte_identical_reproduction"] is not True for receipt in (new_receipt, old_receipt))
            or len(old["deals"]) != 50 or len(new["deals"]) != 42 or seeds != sorted(set(seeds))
            or set(seeds).intersection(RESERVED)):
        raise ValueError("the two accepted archives do not share the 50-node feature and fixed target budget")
    return (new_source, new), (old_source, old), label_path, {"recent_labels": new_ref, "legacy_readouts": old_ref,
        "labels": _reference(label_path, raw, target), "legacy_weights": _reference(previous_weights, payload, target)}


def _datasets(new_proof, old_proof, target, torch):
    (new_source, new), (old_source, old), label_path, refs = _receipts(new_proof, old_proof, target)
    terminal, _ = read_file_reference(new_source, new["inputs"]["latest_holdout"]["verification"])
    newer, routing, upstream = _label_inputs(terminal, new_source)
    if new["inputs"] != upstream or [row["seed"] for _, row in newer] != new["deals"]:
        raise ValueError("the recent label cohorts changed")
    old_score_proof, _ = read_file_reference(old_source, old["inputs"]["finalist_scores"]["verification"])
    scores_source, older, scores, old_value, old_scorer, old_refs = _legacy_inputs(old_score_proof, target, torch)
    if [row["seed"] for row in older] != old["deals"] or _references(old_source, old["inputs"], target) != old_refs:
        raise ValueError("the legacy two-finalist labels do not match their verified provenance")
    value, _, _ = routing[FROZEN]._opening_models()
    current, original = value.model.state_dict(), old_value.model.state_dict()
    if current.keys() != original.keys() or any(not torch.equal(tensor, original[key]) for key, tensor in current.items()):
        raise ValueError("the two archives use different frozen state encoders or value heads")

    training, legacy = {}, {}
    for case, scored in zip(older, scores, strict=True):
        seed = case["seed"]
        choices = _shortlist(FreeCellGame(seed=seed), old_value, old_scorer, torch)
        if [choice[0] for choice in choices] != case["shortlist"]:
            raise ValueError("the legacy frozen shortlist changed")
        trial, result, _, features, _ = _legacy_search(choices, case, BASELINE, old_value, torch)
        expected = scored["advances"][BASELINE]["methods"][CONTROL]
        if trial["selected_index"] != expected["selected_index"] or trial["branch_expanded_nodes"] != expected["branch_expanded_nodes"]:
            raise ValueError("the legacy frozen decision changed")
        _check_result(result, expected["outcome"])
        labels = [{"index": probe["index"], "outcome": case["fixed_cap_searches"][BASELINE][str(probe["index"])]}
                  for probe in trial["second_attempts"]]
        training[seed] = {"rows": labels, "features": {STAGE: features.clone()}, "source": "legacy"}
        legacy[seed] = (scores_source, case, expected)

    grouped = defaultdict(list)
    labels = list(iter_jsonl(label_path, expected_sha256=new["labels"]["sha256"]))
    if _label_summary(labels) != new["summary"]:
        raise ValueError("the recent labels do not reproduce their merged counts")
    for row in labels:
        grouped[row["seed"]].append(row)
    for seed, entries in grouped.items():
        features = torch.tensor([state_to_features(row["snapshot"]["state"]) for row in entries], dtype=torch.float32)
        with torch.no_grad():
            encoded = value.model.state_encoder(features)
            baseline = value.model.state_value(encoded).flatten().tolist()
        for score, row in zip(baseline, entries, strict=True):
            if not all(isclose(score, member["frozen_value"], abs_tol=1e-6) for member in row["nominations"].values()):
                raise ValueError(f"seed {seed} does not reproduce its archived frozen pause values")
        training[seed] = {"rows": entries, "features": {STAGE: encoded}, "source": "recent"}
    if list(training) != old["deals"] + new["deals"]:
        raise ValueError("unexpected fitting seed order")
    return training, legacy, {row["seed"]: (src, row) for src, row in newer}, routing, value, refs


def _manifest(training):
    rows = []
    for seed, deal in training.items():
        wins = sum(row["outcome"]["solved"] for row in deal["rows"])
        size = len(deal["rows"])
        rows.append({"seed": seed, "source": deal["source"], "labels": size, "wins": wins, "pairs": wins * (size - wins)})
    return rows


def _folds(manifest):
    strata = defaultdict(list)
    for row in manifest:
        strata[(bool(row["pairs"]), row["source"])].append(row["seed"])
    ordered = [seed for stratum in sorted(strata, reverse=True) for seed in strata[stratum]]
    all_seeds = set(ordered)
    return [{"fold": index + 1, "validation_seeds": sorted(ordered[index::SETTINGS["folds"]]),
             "training_seeds": sorted(all_seeds.difference(ordered[index::SETTINGS["folds"]]))} for index in range(SETTINGS["folds"])]


def _search_with_final_head(boards, raw_score, *, head, encoder, torch, max_frozen_gap=None, **options):
    def score(stage, nodes):
        if stage != SECOND_PROBE_NODES or head is None:
            return raw_score(stage, nodes)
        if max_frozen_gap is not None:
            frozen = raw_score(stage, nodes)
            if len(frozen) != 2 or max(frozen) - min(frozen) > max_frozen_gap:
                return frozen
        features = torch.tensor([state_to_features(state_dict_from_key(node.state_key)) for node in nodes], dtype=torch.float32)
        with torch.inference_mode():
            scores = head(encoder(features)).flatten().tolist()
        if not all(map(isfinite, scores)):
            raise ValueError("the learned final scorer produced nonfinite scores")
        return scores

    return search_opening_probes(boards, score, **options)


def _probe(board, routing, head, encoder, torch, *, should_continue=None, max_frozen_gap=None):
    def run(boards, raw_score, **options):
        return _search_with_final_head(boards, raw_score, head=head, encoder=encoder, torch=torch,
                                       max_frozen_gap=max_frozen_gap, **options)

    live, (choices, probe) = _capture_candidate(board, routing, run, should_continue=should_continue)
    if (live.route != "model_branch" or probe.phase != "continuation" or probe.spent != FALLBACK_NODES
            or probe.limit != CAP or len(probe.second) != ADVANCE or not all(entry.pending is not None for entry in probe.second)):
        raise ValueError("an evaluated branch changed its two-finalist budget or pause inventory")
    return live, choices, probe


def _evaluate(seed, head, routing, value, torch, training, legacy, newer, output):
    board = FreeCellGame(seed=seed)
    results, paths = {}, {}
    for promotion, context in routing.items():
        base, choices, probe = _probe(board, context, None, value.model.state_encoder, torch)
        learned, learned_choices, predicted = _probe(board, context, head, value.model.state_encoder, torch)
        indices = [choice.index for choice in choices]
        promoted = [choices[attempt.position].index for attempt in probe.second]
        first, second = _probes(choices, probe.first), _probes(choices, probe.second)
        learned_second = _probes(learned_choices, predicted.second)
        if ([choice.index for choice in learned_choices] != indices or base.first != learned.first
                or _probes(learned_choices, predicted.first) != first
                or [{**entry, "score": original["score"]} for entry, original in zip(learned_second, second, strict=True)] != second
                or any(a.pending != b.pending for a, b in zip(probe.second, predicted.second, strict=True))):
            raise ValueError("the learned final readout changed the first probes or actual finalist queues")
        source_row = newer.get(seed)
        if source_row is not None:
            archive, source = source_row
            _check_primary(base, source["route"], source["first_stage"], source["methods"][promotion])
            saved = {label["index"]: label for label in training[seed]["rows"] if promotion in label["nominations"]}
            if set(saved) != set(promoted) or any(saved[index]["snapshot"]["state"] != state_dict_from_key(attempt.pending.state_key)
                                                for index, attempt in zip(promoted, probe.second, strict=True)):
                raise ValueError("live final scoring used different state inputs from the recent dataset")
        elif promotion == FROZEN:
            archive, original, expected = legacy[seed]
            if (promoted != [attempt["index"] for attempt in original["methods"][BASELINE]["second_attempts"]]
                    or choices[probe.chosen].index != expected["selected_index"] or probe.expanded != expected["branch_expanded_nodes"]):
                raise ValueError("live scoring did not reproduce the legacy frozen final selection")
            _check_result(probe.result, expected["outcome"])
        outcomes = {}
        for method, trial in ((CONTROL, probe), (PAIRED, predicted)):
            pre = choices[trial.chosen]
            if pre.index not in paths:
                result = solve(pre.board, CAP, PROBE_DEPTH, collapse_symmetries=True)
                file = output / "traces" / f"seed_{seed:06d}" / f"move_{pre.index:03d}.json"
                paths[pre.index] = (result, _result(result, file, output, seed, CAP, PROBE_DEPTH, prefix=(pre.move,)))
            fresh, outcome = paths[pre.index]
            if fresh != trial.result:
                raise ValueError("a selected finalist differs from its fresh fixed-cap search")
            eligible = {choices[attempt.position].index: attempt.value for attempt in trial.second}
            if pre.index != min(eligible, key=lambda index: (-eligible[index], indices.index(index))):
                raise ValueError("the selected finalist does not match its final score ranking")
            if method == CONTROL and source_row is not None:
                _check_cli_outcome(archive, output, source["methods"][promotion], {"move": move_to_dict(pre.move), "outcome": outcome},
                                   base.first.expanded_nodes, total_expanded=trial.expanded)
            elif method == CONTROL and promotion == FROZEN and outcome["solved"]:
                if read_file_reference(output / "comparison.json", outcome["trace"])[1] != read_file_reference(archive, expected["outcome"]["trace"])[1]:
                    raise ValueError("the legacy frozen victory trace changed")
            outcomes[method] = {"selected_index": pre.index, "final_scores": {str(i): score for i, score in eligible.items()},
                                "branch_expanded_nodes": trial.expanded, "outcome": outcome}
        results[promotion] = {"shortlist": indices, "promoted_indices": promoted, "methods": outcomes}
    return results


def _summary(rows):
    summary = {}
    for promotion in METHODS:
        configs = {}
        for name in (CONTROL, PAIRED):
            cases = [(row["seed"], row["promotions"][promotion]["methods"][name]) for row in rows]
            configs[name] = {"winning_seeds": [seed for seed, case in cases if case["outcome"]["solved"]],
                             "branch_expanded_nodes": sum(case["branch_expanded_nodes"] for _, case in cases)}
        base, learned = (configs[name] for name in (CONTROL, PAIRED))
        wins, prior = set(learned["winning_seeds"]), set(base["winning_seeds"])
        summary[promotion] = {"methods": configs, "added_wins": sorted(wins - prior), "lost_wins": sorted(prior - wins),
                              "expanded_nodes_delta": learned["branch_expanded_nodes"] - base["branch_expanded_nodes"]}
    return summary


def _coefficients(head):
    return {"weight": head.weight.detach().flatten().tolist(), "bias": head.bias.detach().item()}


def run(new_proof, old_proof, output):
    output = output.resolve()
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    target = output / "comparison.json"
    training, legacy, newer, routing, value, refs = _datasets(new_proof, old_proof, target, torch)
    manifest = _manifest(training)
    if (len(manifest), sum(item["labels"] for item in manifest), sum(item["pairs"] for item in manifest)) != (92, 242, 30):
        raise ValueError("the merged supervised inventory changed")
    frozen = {key: tensor.detach().clone() for key, tensor in value.model.state_dict().items()}
    folds, evaluated, heads = _folds(manifest), {}, []
    output.mkdir(parents=True, exist_ok=False)
    for fold in folds:
        head = _fit(value.model.state_value, training, fold["training_seeds"], STAGE, PAIRED, torch)
        heads.append({"fold": fold["fold"], **_coefficients(head)})
        for seed in fold["validation_seeds"]:
            try:
                promotions = _evaluate(seed, head, routing, value, torch, training, legacy, newer, output)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            evaluated[seed] = {"seed": seed, "fold": fold["fold"], "promotions": promotions}
        print(f"evaluated fold {fold['fold']}/{len(folds)} on real finalist queues", file=sys.stderr, flush=True)
    all_seeds = list(training)
    final = _fit(value.model.state_value, training, all_seeds, STAGE, PAIRED, torch)
    if any(not torch.equal(tensor, frozen[key]) for key, tensor in value.model.state_dict().items()):
        raise ValueError("fitting changed the frozen state encoder or original heads")
    path = output / "readout.json"
    write_json(path, {"version": 1, "encoder_sha256": CHECKPOINT_DIGESTS["shared_encoder"], "stage": SECOND_PROBE_NODES,
                      "label_cap": CAP, "method": PAIRED, "training_seeds": all_seeds, "fold_heads": heads, "final": _coefficients(final)})
    rows = [evaluated[seed] for seed in all_seeds]
    return {"inputs": refs, "settings": {**SETTINGS, "torch_version": str(torch.__version__)}, "training": manifest,
            "folds": folds, "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows),
            "readout": _reference(path, path.read_bytes(), target)}


def _audit_choice(board, promotion, group, context, first_heads, value, head, torch):
    routed_value, action, _ = context._opening_models()
    choices = opening_probe_candidates(board, routed_value, action, torch)
    score = _scorer(promotion, routed_value, torch, first_heads)
    probe = search_opening_probes((choice.board for choice in choices), score)
    indices = [choice.index for choice in choices]
    promoted = [choices[attempt.position].index for attempt in probe.second]
    if ((group["shortlist"], group["promoted_indices"]) != (indices, promoted) or probe.phase != "continuation"
            or probe.spent != FALLBACK_NODES or probe.limit != CAP):
        raise ValueError("the recorded choices changed the production shortlist, finalists, or allocation")
    features = torch.tensor([state_to_features(state_dict_from_key(attempt.pending.state_key)) for attempt in probe.second],
                            dtype=torch.float32)
    with torch.inference_mode():
        learned = head(value.model.state_encoder(features)).flatten().tolist()
    stage_expanded = probe.expanded - probe.result.expanded_nodes + next(
        item.result.expanded_nodes for item in probe.second if item.position == probe.chosen)
    before = {choices[item.position].index: item.result.expanded_nodes for item in probe.second}
    by_index = {choice.index: choice for choice in choices}
    for name, scores in ((CONTROL, [item.value for item in probe.second]), (PAIRED, learned)):
        scores = dict(zip(promoted, scores, strict=True))
        index = min(promoted, key=lambda key: (-scores[key], indices.index(key)))
        result = probe.result if name == CONTROL else solve(by_index[index].board, CAP, PROBE_DEPTH, collapse_symmetries=True)
        arm = group["methods"][name]
        if (arm["selected_index"] != index or arm["final_scores"] != {str(key): score for key, score in scores.items()}
                or arm["branch_expanded_nodes"] != stage_expanded + result.expanded_nodes - before[index]
                or _result_fields(result) != {key: field for key, field in arm["outcome"].items() if key != "trace"}):
            raise ValueError(f"independently computed {promotion} / {name} final outcome differs")


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical finalist-readout reports")
    report = json.loads(raw)
    new_proof, _ = read_file_reference(comparison, report["inputs"]["recent_labels"]["verification"])
    old_proof, _ = read_file_reference(comparison, report["inputs"]["legacy_readouts"]["verification"])
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAINING_SEED)
    training, _, _, routing, value, refs = _datasets(new_proof, old_proof, comparison, torch)
    manifest = _manifest(training)
    rows = report["cases"]
    if (report["inputs"] != refs or report["training"] != manifest or report["folds"] != _folds(manifest)
            or report["settings"] != {**SETTINGS, "torch_version": str(torch.__version__)}
            or report["reserved_validation_deals"] != RESERVED or list(training) != [row["seed"] for row in rows]):
        raise ValueError("the report does not preserve the declared fitting and evaluation cohorts")
    path, payload = read_file_reference(comparison, report["readout"])
    copied, copy_payload = read_file_reference(reproduction, report["readout"])
    if same_file_path(path, copied) or payload != copy_payload:
        raise ValueError("the independently fitted readout differs")
    exported = json.loads(payload)
    if (exported["version"], exported["encoder_sha256"], exported["stage"], exported["label_cap"], exported["method"], exported["training_seeds"]) != (
            1, CHECKPOINT_DIGESTS["shared_encoder"], SECOND_PROBE_NODES, CAP, PAIRED, list(training)):
        raise ValueError("the exported final readout has different training evidence")
    heads, fold_by_seed = {}, {}
    original = {key: tensor.detach().clone() for key, tensor in value.model.state_dict().items()}
    for fold, recorded in zip(report["folds"], exported["fold_heads"], strict=True):
        train, valid = set(fold["training_seeds"]), set(fold["validation_seeds"])
        if train & valid or train | valid != set(training) or (train | valid).intersection(RESERVED) or valid.intersection(fold_by_seed):
            raise ValueError("the grouped evaluation crosses a deal seed boundary")
        head = _fit(value.model.state_value, training, fold["training_seeds"], STAGE, PAIRED, torch)
        if {"fold": fold["fold"], **_coefficients(head)} != recorded:
            raise ValueError("a fold's weights did not independently refit")
        heads[fold["fold"]] = head
        fold_by_seed.update(dict.fromkeys(valid, fold["fold"]))
    if set(fold_by_seed) != set(training) or _coefficients(_fit(value.model.state_value, training, list(training), STAGE, PAIRED, torch)) != exported["final"]:
        raise ValueError("the fold inventory or final coefficients differ")
    if any(not torch.equal(tensor, original[key]) for key, tensor in value.model.state_dict().items()):
        raise ValueError("the verification fit changed frozen model parameters")

    weight, bias = routing[MATCHED].first_probe_readout
    first_heads = {MATCHED: (torch.tensor([weight], dtype=torch.float32), torch.tensor([bias], dtype=torch.float32))}
    traces = set()
    for row in rows:
        seed = row["seed"]
        if row["fold"] != fold_by_seed[seed] or set(row["promotions"]) != set(METHODS):
            raise ValueError("an evaluated deal used the wrong fold or promotion method")
        board = FreeCellGame(seed=seed)
        legal = board.generate_legal_moves()
        for promotion in METHODS:
            group = row["promotions"][promotion]
            _audit_choice(board, promotion, group, routing[promotion], first_heads, value, heads[row["fold"]], torch)
            for arm in group["methods"].values():
                outcome = arm["outcome"]
                if not outcome["solved"]:
                    if "trace" in outcome or outcome["moves"]:
                        raise ValueError("a failed outcome contains a winning path")
                    continue
                move = move_to_dict(legal[arm["selected_index"] - 1])
                trace, data = read_file_reference(comparison, outcome["trace"])
                relative = trace.resolve().relative_to(comparison.parent.resolve())
                copy = reproduction.parent / relative
                if (same_file_path(trace, copy) or copy.read_bytes() != data
                        or json.loads(data)["moves"] != [move, *outcome["moves"]]):
                    raise ValueError("a winning trace differs from its archived or reproduced moves")
                if relative not in traces:
                    _replay_winner(trace, seed, CAP, 1, {**outcome, "opening": move, "path_length": len(outcome["moves"]) + 1})
                    traces.add(relative)
    if (report["summary"] != _summary(rows)
            or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the final comparison summary or retained trace inventory changed")
    return {"report": _reference(comparison, raw, target), "readout": _reference(path, payload, target), SUMMARY_KEY: True,
            "reservation_disjointness_verified": True, "fold_seed_disjointness_verified": True, "frozen_model_verified": True,
            "byte_identical_reproduction": True, "byte_identical_files": 2 + len(traces), "fitted_heads_independently_matched": len(heads) + 1,
            "out_of_fold_choices_checked": len(rows) * len(METHODS) * 2, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified recent finalist pause labels")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--legacy-verification", type=Path, help="verified historical finalist readouts for fitting")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            if args.legacy_verification is None:
                raise ValueError("--verification requires --legacy-verification")
            target = comparison
            result = run(args.verification, args.legacy_verification, args.output_dir)
        else:
            if args.legacy_verification is not None:
                raise ValueError("the verified comparison already declares its training sources")
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, source) for source in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched finalist readout training failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
