"""Test the locked 92-deal finalist readout on independent reserved deals."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.build_matched_finalist_pause_labels import RESERVED, _inputs as _label_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_final_rank_holdout import (
    _branch_details, _candidate, _check_trial as _check_rank_trial, _inputs as _rank_inputs,
)
from benchmarks.compare_matched_opening_final_scores import RESERVED as PREVIOUS_DEALS
from benchmarks.compare_matched_opening_finalist_holdout import _audit_cohort, _outcome, _summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, MATCHED, _case, _diagnose_branch, _references
from benchmarks.train_matched_finalist_readout import CAP, PAIRED, SETTINGS as FIT_SETTINGS, SUMMARY_KEY, _folds, _receipts
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import CHECKPOINT_DIGESTS, MATCHED_OPENING_READOUT_SHA256, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_fusion import state_dict_from_key
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES, paused_opening_node
from policy_features import state_to_features
from solver import solve_with_continuation


FINAL_READOUT = "pairwise_74_20_final_readout_92"
METHODS = (FROZEN, MATCHED, FINAL_READOUT)
REPLICATION = list(range(7651, 7701))
READOUT_SHA256 = "f774467efb4ab1fa901ae558dbdf50d98dc0c35f16b9e1feca6bbccd475f7194"
SETTINGS = {"terminal_methods": [FROZEN, MATCHED], "candidate": FINAL_READOUT, "candidate_first_score": MATCHED,
            "first_score_readout_sha256": MATCHED_OPENING_READOUT_SHA256, "final_readout_sha256": READOUT_SHA256,
            "probe_limits": [FIRST_PROBE_NODES, SECOND_PROBE_NODES], "finalists": ADVANCE,
            "final_cap": CAP, "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES,
            "tie_break": "original_shortlist_order", "retry_options": []}


def _inputs(verification, target):
    source, training, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    recent, _ = read_file_reference(source, training["inputs"]["recent_labels"]["verification"])
    legacy, _ = read_file_reference(source, training["inputs"]["legacy_readouts"]["verification"])
    (recent_source, labels), (_, older), _, training_refs = _receipts(recent, legacy, target)
    seeds = older["deals"] + labels["deals"]
    readout, raw = read_file_reference(verification, proof["readout"])
    reported, reported_raw = read_file_reference(source, training["readout"])
    manifest = training["training"]
    weights = json.loads(raw)
    settings = {key: value for key, value in training["settings"].items() if key != "torch_version"}
    if (readout.resolve() != reported.resolve() or raw != reported_raw or proof["readout"]["sha256"] != READOUT_SHA256
            or settings != FIT_SETTINGS or _references(source, training["inputs"], target) != training_refs
            or training["reserved_validation_deals"] != RESERVED or [row["seed"] for row in manifest] != seeds
            or training["folds"] != _folds(manifest) or [row["seed"] for row in training["cases"]] != seeds
            or (len(seeds), sum(row["labels"] for row in manifest), sum(row["pairs"] for row in manifest)) != (92, 242, 30)
            or (weights["version"], weights["stage"], weights["label_cap"], weights["method"]) != (1, SECOND_PROBE_NODES, CAP, PAIRED)
            or weights["encoder_sha256"] != CHECKPOINT_DIGESTS["shared_encoder"] or weights["training_seeds"] != seeds
            or weights["final"]["weight"] == [] or not all(map(isfinite, (*weights["final"]["weight"], weights["final"]["bias"])))
            or any(proof[key] is not True for key in ("reservation_disjointness_verified", "fold_seed_disjointness_verified",
                                                      "frozen_model_verified", "byte_identical_reproduction"))
            or proof["fitted_heads_independently_matched"] != 5 or proof["out_of_fold_choices_checked"] != 368
            or set(seeds).intersection(RESERVED)):
        raise ValueError("expected the already locked and independently verified 92-deal readout")
    earlier, _ = read_file_reference(recent_source, labels["inputs"]["latest_holdout"]["verification"])
    _, control_routing, upstream = _label_inputs(earlier, target)
    latest, latest_raw = read_file_reference(target, upstream["latest_holdout"]["report"])
    earlier_report = json.loads(latest_raw)
    history, _ = read_file_reference(latest, earlier_report["inputs"]["historical_final_scores"]["verification"])
    window, fit, routing, count, splits, refs = _rank_inputs(history, target)
    count, splits = _replication_plan(target, refs, splits, count, PREVIOUS_DEALS, RESERVED)
    if count != 3850 or routing.input_paths != control_routing[MATCHED].input_paths:
        raise ValueError("the reserved seeds or control checkpoints differ from the documented comparison")
    return window, fit, control_routing, weights["final"], count, splits, {"training": evidence,
        "locked_readout": _reference(readout, raw, target), "previous_holdout": upstream["latest_holdout"],
        "window": refs["window"], "fit": refs["fit"], "first_readout": refs["readout"], "frozen_manifest": refs["frozen_manifest"]}


def _score_states(routing, coefficients):
    value, _, torch = routing._opening_models()
    weight, bias = torch.tensor([coefficients["weight"]], dtype=torch.float32), torch.tensor([coefficients["bias"]], dtype=torch.float32)
    if weight.shape != value.model.state_value.weight.shape:
        raise ValueError("the locked weight width differs from the shared state encoder")

    def score(states):
        features = torch.tensor([state_to_features(state) for state in states], dtype=torch.float32)
        with torch.inference_mode():
            scores = torch.nn.functional.linear(value.model.state_encoder(features), weight, bias).flatten().tolist()
        if len(scores) != len(states) or not all(map(isfinite, scores)):
            raise ValueError("the locked readout did not return one finite score per finalist")
        return scores

    return score


def _states_from_trial(captured):
    choices, search = captured
    return {str(choices[probe.position].index): state_dict_from_key(probe.pending.state_key)
            for probe in search.second if probe.value is not None}


def _check_trial(row, score_states, *, reconstruct=False):
    trial = row["model_diagnostics"]["methods"][FINAL_READOUT]
    states = trial["scoring_states"]
    second = [entry for entry in trial["second_attempts"] if entry["score"] is not None]
    keys = [str(entry["opening_index"]) for entry in second]
    if set(states) != set(keys):
        raise ValueError("the learned scorer changed the set of finalist pause states")
    if reconstruct:
        board = FreeCellGame(seed=row["seed"])
        legal = board.generate_legal_moves()
        for entry in second:
            index = entry["opening_index"]
            child = board.clone()
            if not 1 <= index <= len(legal) or not child.apply_move(legal[index - 1]):
                raise ValueError("a recorded finalist does not name a legal opening")
            pauses = []
            result, _ = solve_with_continuation(child, SECOND_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True,
                                                on_pause=pauses.append, pause_frontier_limit=1)
            node, source = paused_opening_node(result, pauses)
            if (node is None or state_dict_from_key(node.state_key) != states[str(index)]
                    or (source, result.reason, result.expanded_nodes) != (entry["pause_source"], entry["reason"], entry["expanded_nodes"])):
                raise ValueError("a finalist state differs from its independently replayed 50-node pause")
    scores = score_states([states[key] for key in keys]) if keys else []
    return _check_rank_trial(row, candidate=FINAL_READOUT, expected_scores=scores)


def _plan(verification, target, previous_holdout):
    window, fit, routing, coefficients, count, splits, refs = _inputs(verification, target)
    if previous_holdout is None:
        return window, fit, routing, coefficients, count, splits, refs, RESERVED, None
    source, earlier, evidence = _archive(previous_holdout, target, summary_key=SUMMARY_KEY)
    proof = json.loads(previous_holdout.read_bytes())
    rows = earlier["cases"]
    traces = {result["trace"]["path"] for row in rows for result in row["methods"].values() if result["solved"]}
    if (earlier["settings"] != SETTINGS or _references(source, earlier["inputs"], target) != refs
            or earlier["deals"] != RESERVED or [row["seed"] for row in rows] != RESERVED
            or earlier["splits"] != splits or earlier["historical_deals_isolated"] != count
            or earlier["summary"] != _summary(rows, candidate=FINAL_READOUT)
            or proof["locked_readout_sha256"] != READOUT_SHA256 or proof["reservation_disjointness_verified"] is not True
            or proof["byte_identical_reproduction"] is not True or proof["byte_identical_files"] != 1 + len(traces)
            or proof["winning_traces_exact_replayed"] != len(traces)
            or earlier["terminal_trials_checked"] != 100 or proof["terminal_trials_reproduced"] != 100
            or earlier["candidate_trials_checked"] != 50 or proof["candidate_trials_reproduced"] != 50
            or earlier["failed_outputs_preserved"] != proof["failed_outputs_preserved"]):
        raise ValueError("expected a verified first cohort with the same locked readout and budgets")
    count, splits = _replication_plan(target, refs, splits, count, RESERVED, REPLICATION)
    return window, fit, routing, coefficients, count, splits, {**refs, "first_holdout": evidence}, REPLICATION, (source, earlier, proof)


def run(verification, output, *, previous_holdout=None):
    output = output.resolve()
    target = output / "comparison.json"
    window, fit, routing, coefficients, count, splits, refs, deals, previous = _plan(verification, target, previous_holdout)
    score_states = _score_states(routing[MATCHED], coefficients)

    def score_nodes(nodes):
        return score_states([state_dict_from_key(node.state_key) for node in nodes]) if nodes else []

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in deals:
            try:
                row = _case(seed, window, fit, output, scratch)
                live, captured, observed = _candidate(FreeCellGame(seed=seed), routing[MATCHED], final_scores=score_nodes)
                row["methods"][FINAL_READOUT] = _outcome(row, live, output, scratch, method=FINAL_READOUT)
                if captured is not None:
                    controls = _diagnose_branch(row, routing, target)
                    trial = {**_branch_details(captured, observed), "scoring_states": _states_from_trial(captured)}
                    row["model_diagnostics"] = {**controls, "methods": {**controls["methods"], FINAL_READOUT: trial}}
                    _check_trial(row, score_states)
                rows.append(row)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared locked finalist readout on {len(rows)}/{len(deals)} independent deals", file=sys.stderr, flush=True)
    report = {"inputs": refs, "settings": SETTINGS, "deals": deals, "splits": splits, "historical_deals_isolated": count,
              "cases": rows, "summary": _summary(rows, candidate=FINAL_READOUT), "terminal_trials_checked": 2 * len(rows),
              "candidate_trials_checked": len(rows),
              "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}
    if previous is not None:
        pooled = previous[1]["cases"] + rows
        report.update(pooled_deals=[row["seed"] for row in pooled], pooled_summary=_summary(pooled, candidate=FINAL_READOUT))
    return report


def _audit_readout_cohort(comparison, report, score, reproduction=None):
    pauses = 0

    def check(row):
        nonlocal pauses
        result = _check_trial(row, score, reconstruct=True)
        pauses += len(row["model_diagnostics"]["methods"][FINAL_READOUT]["scoring_states"])
        return result

    changed, searches, traces = _audit_cohort(comparison, report, reproduction, candidate=FINAL_READOUT, check_trial=check)
    return changed, pauses, searches, traces


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical finalist-readout reports")
    report = json.loads(raw)
    source, _ = read_file_reference(comparison, report["inputs"]["training"]["verification"])
    first_holdout = None
    if "first_holdout" in report["inputs"]:
        first_holdout, _ = read_file_reference(comparison, report["inputs"]["first_holdout"]["verification"])
    _, _, routing, coefficients, count, splits, refs, deals, previous = _plan(source, comparison, first_holdout)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != deals
            or [row["seed"] for row in rows] != deals or report["historical_deals_isolated"] != count
            or report["splits"] != splits or report["terminal_trials_checked"] != 100 or report["candidate_trials_checked"] != 50):
        raise ValueError("the finalist-readout holdout changed its reserved deals, settings or source evidence")
    score = _score_states(routing[MATCHED], coefficients)
    changed, pauses, searches, traces = _audit_readout_cohort(comparison, report, score, reproduction)
    pooled = {}
    if previous is not None:
        first_path, earlier, earlier_proof = previous
        old_changed, old_pauses, old_searches, old_traces = _audit_readout_cohort(first_path, earlier, score)
        old_counts = {"changed_continuations_vs_pairwise": old_changed, "scored_pauses_independently_replayed": old_pauses,
                      "fixed_finalist_searches_reproduced": old_searches, "winning_traces_exact_replayed": old_traces}
        if any(earlier_proof[key] != count for key, count in old_counts.items()):
            raise ValueError("the first verification differs from its independently replayed queues or traces")
        joined = earlier["cases"] + rows
        summary = _summary(joined, candidate=FINAL_READOUT)
        for method in METHODS:
            first, second = (batch["summary"]["methods"][method] for batch in (earlier, report))
            if summary["methods"][method] != {key: value + second[key] for key, value in first.items()}:
                raise ValueError("the independently recounted cohort outcomes do not add up")
        if summary != report["pooled_summary"] or [row["seed"] for row in joined] != report["pooled_deals"]:
            raise ValueError("the reproduced independent cohorts do not match the reported pooled comparison")
        pooled = {"pooled_policy_outcomes_recounted": len(joined) * len(METHODS),
                  "pooled_scored_pauses_independently_replayed": old_pauses + pauses,
                  "pooled_fixed_finalist_searches_recounted": old_searches + searches,
                  "pooled_winning_traces_exact_replayed": old_traces + traces,
                  "pooled_changed_continuations_vs_pairwise": old_changed + changed}
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True, SUMMARY_KEY: True,
            "reservation_disjointness_verified": True, "locked_readout_sha256": READOUT_SHA256,
            "byte_identical_files": 1 + traces, "terminal_trials_reproduced": 100, "candidate_trials_reproduced": 50,
            "scored_pauses_independently_replayed": pauses, "fixed_finalist_searches_reproduced": searches,
            "winning_traces_exact_replayed": traces, "changed_continuations_vs_pairwise": changed,
            "failed_outputs_preserved": report["failed_outputs_preserved"], **pooled}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 92-deal finalist readout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--previous-holdout", type=Path, help="verified 7601–7650 comparison for the 7651–7700 replication")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir, previous_holdout=args.previous_holdout)
        else:
            if args.previous_holdout is not None:
                raise ValueError("the independent comparison already declares its previous holdout")
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, source) for source in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"matched finalist readout holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
