"""Compare the four frozen/learned scoring combinations on deals 5601–5650."""

import argparse
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.build_opening_pause_budget_labels import RESERVED, SETTINGS as LABEL_SETTINGS
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_opening_retry_holdout import _record_primary
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_shortlist_probe_holdout import DEPTH, _shortlist
from benchmarks.compare_opening_tail_window_holdout import CANDIDATE_WINDOW, _routed
from benchmarks.compare_opening_two_stage_probe_holdout import (
    ADVANCE, DEALS as PRIOR_DEALS, FIRST, SECOND, SETTINGS as PRIOR_SETTINGS,
    _load_inputs as _load_prior_models, _run_two_stage, _summary as _prior_summary,
)
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.train_opening_pause_budget_values import EPOCHS, SETTINGS as FIT_SETTINGS
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import first_fused_opening, score_pending_openings, state_dict_from_key
from policy_features import state_to_features
from solver import solve


DEALS = list(range(5601, 5651))
ARMS = {
    "frozen_both": {FIRST: "frozen", SECOND: "frozen"},
    "learned_20": {FIRST: "learned", SECOND: "frozen"},
    "learned_50": {FIRST: "frozen", SECOND: "learned"},
    "learned_both": {FIRST: "learned", SECOND: "learned"},
}
METHODS = ("fusion_first", *ARMS)
SETTINGS = {
    **{key: PRIOR_SETTINGS[key] for key in ("branch_nodes", "candidate_limit", "branch_depth", "tail_expansions",
                                            "collapse_symmetries", "search_priority", "shortlist_order",
                                            "pending_state", "pending_value_tie", "two_stage")},
    "methods": list(METHODS), "scores": {name: {str(k): v for k, v in stages.items()} for name, stages in ARMS.items()},
}


def _load_inputs(verification, target, torch):
    fitted_path, fit, fitted_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    readout_path, readout_raw = read_file_reference(fitted_path, fit["readouts"])
    exported_path, exported_raw = read_file_reference(verification, proof["readouts"])
    exported = json.loads(readout_raw)
    training, review = fit["training_seeds"], fit["review_seeds"]
    evaluation, reserved = set(DEALS), set(range(RESERVED[0], RESERVED[1] + 1))
    if (len(evaluation) != len(DEALS) or len(DEALS) != 50 or evaluation & (set(training) | set(review))):
        raise ValueError("the new deals overlap training or review or have incomplete coverage")
    if (exported_path.resolve() != readout_path.resolve() or exported_raw != readout_raw or exported["version"] != 1
            or exported["epochs"] != EPOCHS or exported["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"]
            or exported["training_seeds"] != training or fit["reserved_seed_range"] != list(RESERVED)
            or {k: v for k, v in fit["settings"].items() if k != "torch_version"} != FIT_SETTINGS
            or set(training) & set(review) or (len(set(training)), len(set(review))) != (38, 71)
            or proof["review_live_searches_verified"] != {"frozen": 71, "learned": 71}
            or not proof["readout_written_before_review_file_read"] or not proof["partition_seed_disjointness_verified"]
            or not (exported["method"] == fit["selected_method"] == "within_deal_pairwise")):
        raise ValueError("the weights are not the verified frozen pause readouts")
    label_path, label_raw = read_file_reference(fitted_path, fit["inputs"]["labels"])
    label_proof_path, label_proof_raw = read_file_reference(fitted_path, fit["inputs"]["label_verification"])
    manifest = json.loads(label_raw)
    verified_label, verified_raw = read_file_reference(label_proof_path, json.loads(label_proof_raw)["manifest"])
    if (verified_label.resolve() != label_path.resolve() or label_raw != verified_raw
            or manifest["settings"] != LABEL_SETTINGS or manifest["reserved_seed_range"] != list(RESERVED)
            or manifest["partitions"]["training"]["seeds"] != training or manifest["partitions"]["review"]["seeds"] != review):
        raise ValueError("the weight archive does not use the verified label partition")
    prior_path, prior, prior_refs = _linked_archive(label_path, manifest["inputs"]["staged_holdout"], target, summary_key=SUMMARY_KEY)
    earlier = prior["prior_archived_deals_verified"]
    historical = set(range(3751, 3751 + earlier)) | set(PRIOR_DEALS)
    if (prior["settings"] != PRIOR_SETTINGS or prior["deals"] != PRIOR_DEALS
            or [row["seed"] for row in prior["cases"]] != PRIOR_DEALS or prior["summary"] != _prior_summary(prior["cases"])
            or historical != set(range(3751, 5601)) or historical & evaluation):
        raise ValueError("the new deals overlap previous evaluations or the archive is incomplete")

    frozen, frozen_raw = read_file_reference(fitted_path, fit["inputs"]["frozen_manifest"])
    if any(read_file_reference(source, ref)[1] != frozen_raw for source, ref in (
        (label_path, manifest["inputs"]["frozen_manifest"]), (prior_path, prior["inputs"]["frozen_manifest"]),
    )):
        raise ValueError("the live run and learned readout do not share the frozen model manifest")
    _check_model_splits(frozen, frozen_raw, evaluation)
    if evaluation != reserved or DEALS != sorted(reserved):
        raise ValueError("expected the reserved 5601–5650 deals in increasing order")

    previous, _ = read_file_reference(prior_path, prior["inputs"]["pooled_baselines"]["verification"])
    value, scorer, _, checked, refs = _load_prior_models(previous, target, torch)
    if checked != earlier or _reference(frozen, frozen_raw, target) != refs["frozen_manifest"]:
        raise ValueError("the live model differs from the frozen fit")
    checkpoint, checkpoint_raw = read_file_reference(fitted_path, fit["inputs"]["encoder_checkpoint"])
    source_checkpoint, source_raw = read_file_reference(frozen, json.loads(frozen_raw)["checkpoints"]["shared_encoder"])
    if checkpoint.resolve() != source_checkpoint.resolve() or checkpoint_raw != source_raw:
        raise ValueError("the fitted encoder reference differs from the live encoder")

    if set(exported["stages"]) != {str(FIRST), str(SECOND)}:
        raise ValueError("the frozen readout is missing a scoring stage")
    heads = {}
    for stage, data in exported["stages"].items():
        weight, bias = data["weight"], data["bias"]
        if (len(weight) != value.model.state_value.in_features
                or any(type(x) not in (float, int) or not isfinite(x) for x in [*weight, bias])):
            raise ValueError(f"invalid readout shape or weights for {stage} nodes")
        heads[int(stage)] = (torch.tensor([weight], dtype=torch.float32), torch.tensor([bias], dtype=torch.float32))
    return value, scorer, heads, len(historical), {
        **refs, "fit": fitted_refs, "label_manifest": _reference(label_path, label_raw, target),
        "readouts": _reference(readout_path, readout_raw, target), "staged_holdout": prior_refs,
    }


def _score_nodes(mode, stage, nodes, value, heads, torch):
    if mode == "frozen" or not nodes:
        return score_pending_openings(nodes, value, torch)
    features = torch.tensor([state_to_features(state_dict_from_key(node.state_key)) for node in nodes], dtype=torch.float32)
    with torch.inference_mode():
        encoded = value.model.state_encoder(features)
        weights, bias = heads[stage]
        scores = torch.nn.functional.linear(encoded, weights, bias).flatten().tolist()
    if len(scores) != len(nodes) or not all(map(isfinite, scores)):
        raise ValueError("the learned readout did not return a finite value per paused state")
    return scores


def _measure(seed, value, scorer, heads, torch, output, *, arms=ARMS, probe_schedules=None):
    board = FreeCellGame(seed=seed)
    first, calls = _routed(board, lambda game: first_fused_opening(game, value, scorer, torch), CANDIDATE_WINDOW)
    row = _record_primary(seed, first, calls, output)
    methods = {"fusion_first": {"solved": first.result.solved, "total_expanded_nodes": row["primary"]["total_expanded_nodes"]}}
    coverage = None
    if first.route == "model_branch":
        choices = _shortlist(board, value, scorer, torch)
        if choices[0][1] != first.opening_move:
            raise ValueError("the shortlist did not start with the frozen fusion representative")
        coverage = {"by_budget": {}}
        schedules = {} if probe_schedules is None else probe_schedules
        for name, stages in arms.items():
            def score_nodes(stage, nodes):
                return _score_nodes(stages[stage], stage, nodes, value, heads, torch)

            first_probe, second_probe = schedules.get(name, (FIRST, SECOND))
            nominal = (FALLBACK_NODES - first_probe * (len(choices) - 1)
                       - (second_probe - first_probe) * (min(ADVANCE, len(choices)) - 1))
            trial = _run_two_stage(seed, choices, value, torch, output, score_nodes=score_nodes, trace_name=name,
                                   first_probe_nodes=first_probe, second_probe_nodes=second_probe)
            cap = trial["selected_limit"] if trial["phase"] == "continuation" else nominal
            if str(cap) not in coverage["by_budget"]:
                candidates = []
                for spec, move, child in choices:
                    result = solve(child, cap, DEPTH, collapse_symmetries=True)
                    trace = output / "traces" / f"seed_{seed:06d}" / f"coverage_{cap}_move_{spec['index']:03d}.json"
                    candidates.append({**spec, "outcome": _result(result, trace, output, seed, cap, DEPTH, prefix=(move,))})
                coverage["by_budget"][str(cap)] = candidates
            outcomes = {item["index"]: item["outcome"] for item in coverage["by_budget"][str(cap)]}
            if trial["selected_index"] is not None:
                _check_branch(trial["outcome"], outcomes[trial["selected_index"]])
            winners = [index for index, outcome in outcomes.items() if outcome["solved"]]
            advanced = {item["index"] for item in trial["second_attempts"]}
            if (trial["selected_index"] in winners) != trial["solved"]:
                raise ValueError("the live selection and its independent coverage search disagree")
            methods[name] = {**trial, "total_expanded_nodes": first.first.expanded_nodes + trial["branch_expanded_nodes"],
                             "coverage_limit": cap, "winning_indices": winners,
                             "advanced_winning_indices": [index for index in winners if index in advanced]}
    else:
        methods.update(dict.fromkeys(arms, methods["fusion_first"]))
    return {**row, "methods": methods, "coverage": coverage}


def _summary(rows, *, arms=ARMS):
    methods = ("fusion_first", *arms)
    triggered = [row for row in rows if row["coverage"] is not None]
    wins = {m: {row["seed"] for row in rows if row["methods"][m]["solved"]} for m in methods}
    return {"triggered_seeds": [row["seed"] for row in triggered],
            "methods": {m: {"winning_seeds": sorted(wins[m]),
                            "branch_wins": [row["seed"] for row in triggered if row["seed"] in wins[m]],
                            "expanded_nodes": sum(row["methods"][m]["total_expanded_nodes"] for row in rows),
                            "branch_expanded_nodes": sum(row["methods"][m]["total_expanded_nodes"] -
                                                         row["first_stage"]["expanded_nodes"] for row in triggered)}
                        for m in methods},
            "coverage": {m: {"shortlist_covered_seeds": [row["seed"] for row in triggered if row["methods"][m]["winning_indices"]],
                             "top_two_covered_seeds": [row["seed"] for row in triggered if row["methods"][m]["advanced_winning_indices"]]}
                         for m in arms},
            "pairs": {f"{a}_vs_{b}": {"first_only": sorted(wins[a] - wins[b]), "second_only": sorted(wins[b] - wins[a])}
                      for a, b in combinations(methods, 2)}}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    value, scorer, heads, earlier, refs = _load_inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_measure(seed, value, scorer, heads, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "prior_archived_deals_verified": earlier,
            "summary": _summary(rows), "cases": rows}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening pause-value holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
