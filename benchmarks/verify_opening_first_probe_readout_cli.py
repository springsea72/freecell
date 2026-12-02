"""Verify the trial first-probe CLI against all three frozen cohorts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.calibrate_selected_retry_budget import _stage_record
from benchmarks.compare_matched_opening_value_holdout import (
    CONFIRMATION_DEALS, DEALS, FROZEN, MATCHED, METHODS, REPLICATION_DEALS, SETTINGS,
    _check_holdout, _inputs as _fit_inputs, _replication_plan,
)
from benchmarks.validate_selected_retry_budget import _opening_outcome
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import FLAG as SPLIT, SENTINEL, _invoke
from benchmarks.verify_original_queue_extension_cli import EXTEND, EXTENSION_FIELD, _check_case
from benchmarks.verify_original_queue_progress_cli import PROGRESS, _expected_progress
from benchmarks.verify_selected_opening_700_cli import FLAG as SHORT
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import OpeningBranchResult
from opening_probe_search import PROBE_DEPTH
from opening_retry import resume_selected_opening_retry, split_opening_retry
from solver import solve_with_continuation
from trace_io import move_from_dict


FLAG = "--opening-first-probe-readout"
METADATA = {"opening_first_probe_score": "matched_pairwise_74", "opening_first_probe_readout_sha256": MATCHED_OPENING_READOUT_SHA256}


def _inputs(verification, target):
    source, final, archive = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    proof, _ = read_file_reference(source, final["inputs"]["fit_74"]["verification"])
    routing, window, _, splits, count, refs = _fit_inputs(proof, target)
    first_proof, _ = read_file_reference(source, final["inputs"]["first_holdout"]["verification"])
    first, refs["first_holdout"] = _check_holdout(first_proof, target, refs, splits, count, DEALS)
    count, splits = _replication_plan(target, refs, splits, count, DEALS, REPLICATION_DEALS)
    second_proof, _ = read_file_reference(source, final["inputs"]["second_holdout"]["verification"])
    second, refs["second_holdout"] = _check_holdout(second_proof, target, refs, splits, count, REPLICATION_DEALS, first=first)
    count, splits = _replication_plan(target, refs, splits, count, REPLICATION_DEALS, CONFIRMATION_DEALS)
    first_path, _ = read_file_reference(target, refs["first_holdout"]["report"])
    second_path, _ = read_file_reference(target, refs["second_holdout"]["report"])
    rows = [(path, row) for path, group in ((first_path, first), (second_path, second), (source, final)) for row in group["cases"]]
    actual = {name: (_reference(*read_file_reference(source, ref), target) if "path" in ref else
                     {key: _reference(*read_file_reference(source, link), target) for key, link in ref.items()})
              for name, ref in final["inputs"].items()}
    if (actual != refs or final["settings"] != SETTINGS or final["splits"] != splits or final["historical_deals_isolated"] != count
            or final["deals"] != CONFIRMATION_DEALS or [row["seed"] for _, row in rows] != final["pooled_deals"]
            or final["pooled_deals"] != list(range(7201, 7351)) or final["first_summary"] != first["summary"]
            or final["second_summary"] != second["summary"] or final["first_two_summary"] != second["pooled_summary"]
            or receipt["pooled_summary_independently_recounted"] is not True or receipt["pooled_policy_outcomes_recounted"] != len(rows) * len(METHODS)
            or receipt["pooled_terminal_baselines_verified"] != len(rows) or refs["readout_74"]["sha256"] != MATCHED_OPENING_READOUT_SHA256):
        raise ValueError("expected the verified 150-deal comparison and released readout")
    return routing, window, proof, rows, final["pooled_summary"], {"confirmation": archive, **refs}


def _trial(row, method):
    return {"seed": row["seed"], "route": row["route"], "first_stage": row["first_stage"], "primary": row["methods"][method]}


def _opening_retries(row, routing, output):
    board = FreeCellGame(seed=row["seed"])
    primary = row["primary"]
    move = move_from_dict(primary["opening"])
    child = board.clone()
    if not child.apply_move(move):
        raise ValueError("the archived selected opening is illegal")
    fused = routing.select_opening(board)
    trials = {}
    traces = {}
    for flag, method in ((SHORT, resume_selected_opening_retry), (SPLIT, split_opening_retry)):
        at_limit, queue = solve_with_continuation(child, primary["node_limit"], PROBE_DEPTH, collapse_symmetries=True)
        if queue is None or any(getattr(at_limit, key) != primary[key] for key in
                                ("reason", "expanded_nodes", "explored_nodes", "generated_nodes", "max_frontier")):
            raise ValueError("the archived pause does not match a fresh branch")
        branch = OpeningBranchResult(at_limit, move, primary["opening_probe_phase"], primary["opening_nodes_allocated"],
                                     primary["node_limit"], 0, continuation=queue)
        stages = method(branch, fused)
        if not stages:
            raise ValueError("the selected model branch did not trigger its released retry")
        trials[flag] = _opening_outcome(primary, stages[-1], [_stage_record(board, stage, row["seed"], output, traces) for stage in stages])
    return trials


def _combinations(window, proof, routing, rows, target, scratch, earlier_holdout):
    found = {row["seed"]: (source, row) for source, row in rows}
    source, archived = found[7297]
    winner = _trial(archived, MATCHED)
    special = []
    for flag, policy in ((SHORT, "selected_700"), (SPLIT, "split_700_550")):
        row = {**winner, "original_queue_extension": None, "stages": [], "combined": winner["primary"]}
        checked = _check_case(window, source, row, "combined", scratch, target,
                              flags=(FLAG, str(proof), flag, EXTEND), extra_fields=METADATA, opening_policy=policy)
        special.append({**checked, "opening_retry": policy})

    _, archived = found[7257]
    retry = _trial(archived, MATCHED)
    for flag, result in _opening_retries(retry, routing, target.parent).items():
        policy = "selected_700" if flag == SHORT else "split_700_550"
        trial = {**retry, **result, "original_queue_extension": None, "combined": result["outcome"]}
        checked = _check_case(window, target, trial, "combined", scratch, target, flags=(FLAG, str(proof), flag),
                              extra_fields=METADATA, opening_policy=policy)
        special.append({**checked, "opening_retry": policy})

    older = json.loads(earlier_holdout.read_bytes())
    first, data = read_file_reference(earlier_holdout, older["inputs"]["first_holdout"]["report"])
    root = next(row for row in json.loads(data)["cases"] if row["seed"] == 7114)
    if not root["gate_passed"] or not root["original_queue_extension"]["outcome"]["solved"]:
        raise ValueError("expected the known original-queue win")
    trial = {**root, "stages": [], "combined": root["original_queue_extension"]["outcome"]}
    progress = {EXTENSION_FIELD + key: value for key, value in _expected_progress(root).items()}
    extension = _check_case(window, first, trial, "combined", scratch, target,
                            flags=(FLAG, str(proof), SHORT, PROGRESS), extra_fields={**METADATA, **progress}, opening_policy="selected_700")
    return {"opening": special, "original_queue": extension,
            "original_queue_source": _reference(first, data, target)}


def _copy_fit(proof, scratch):
    proof_doc = json.loads(proof.read_bytes())
    path, payload = read_file_reference(proof, proof_doc["report"])
    fit = json.loads(payload)
    _, raw = read_file_reference(proof, proof_doc["readouts"])
    manifest, data = read_file_reference(path, fit["inputs"]["frozen_manifest"])
    copied_proof, copied_fit, copied_weight = (scratch / name for name in ("fit_proof.json", "fit_report.json", "readout.json"))
    copied_weight.write_bytes(raw)
    fit["inputs"]["frozen_manifest"] = _reference(manifest, data, copied_fit)
    fit["readouts"] = _reference(copied_weight, raw, copied_fit)
    write_json(copied_fit, fit)
    proof_doc["report"] = _reference(copied_fit, copied_fit.read_bytes(), copied_proof)
    proof_doc["readouts"] = _reference(copied_weight, raw, copied_proof)
    write_json(copied_proof, proof_doc)
    return copied_proof, copied_fit, copied_weight


def _reject(window, proof, folder):
    path = folder / "protected.json"
    path.write_bytes(SENTINEL)
    routed = ("--seed", "7297", "--fusion-two-stage", window)
    copied_proof, copied_fit, weights = _copy_fit(proof, folder)
    malformed = folder / "malformed.json"
    malformed.write_bytes(b"not json")
    cases = [
        ("missing_two_stage", ("--seed", "7297", FLAG, proof), "requires --fusion-two-stage"),
        ("wrong_strategy", ("--seed", "7297", "--fusion-tail-routed", window, FLAG, proof), "requires --fusion-two-stage"),
        ("unsupported_budget", (*routed, FLAG, proof, "--max-nodes", "4999"), "requires an initial deal"),
        ("resume", ("--resume", malformed, "--fusion-two-stage", window, FLAG, proof), "requires an initial deal"),
        ("missing_receipt", (*routed, FLAG, folder / "missing.json"), "failed to load"),
        ("malformed_receipt", (*routed, FLAG, malformed), "failed to load"),
        ("raw_weights", (*routed, FLAG, weights), "failed to load"),
    ]
    checked = []

    def reject(name, flags, reason, output, before):
        process = _invoke(*flags, "--save-trace", output)
        if process.returncode != 1 or process.stdout or reason not in process.stderr or output.read_bytes() != before:
            raise ValueError(f"invalid input did not preserve the output: {name}")
        checked.append(name)

    for name, flags, reason in cases:
        reject(name, flags, reason, path, SENTINEL)
    for source in (copied_proof, copied_fit, weights):
        alias = source.with_suffix(".hardlink")
        alias.hardlink_to(source)
        reject(f"same_{source.stem}", (*routed, FLAG, copied_proof), "different path", source, source.read_bytes())
        reject(f"hardlink_{source.stem}", (*routed, FLAG, copied_proof), "different path", alias, source.read_bytes())
        if not alias.samefile(source):
            raise ValueError("the protected hard link was replaced")
    raw = weights.read_bytes()
    readout = json.loads(raw)
    readout["stages"]["20"]["bias"] += 1
    write_json(weights, readout)
    reject("modified_weights", (*routed, FLAG, copied_proof), "archive fingerprint", path, SENTINEL)
    fit_doc, checked_proof = json.loads(copied_fit.read_bytes()), json.loads(copied_proof.read_bytes())
    fit_doc["readouts"] = _reference(weights, weights.read_bytes(), copied_fit)
    write_json(copied_fit, fit_doc)
    checked_proof.update(readouts=_reference(weights, weights.read_bytes(), copied_proof),
                         report=_reference(copied_fit, copied_fit.read_bytes(), copied_proof))
    write_json(copied_proof, checked_proof)
    reject("refingerprinted_weights", (*routed, FLAG, copied_proof), "SHA-256", path, SENTINEL)
    weights.write_bytes(raw)
    fit_doc["readouts"] = _reference(weights, raw, copied_fit)
    fit_doc["inputs"]["frozen_manifest"] = _reference(malformed, malformed.read_bytes(), copied_fit)
    write_json(copied_fit, fit_doc)
    checked_proof.update(readouts=_reference(weights, raw, copied_proof), report=_reference(copied_fit, copied_fit.read_bytes(), copied_proof))
    write_json(copied_proof, checked_proof)
    reject("incompatible_encoder_manifest", (*routed, FLAG, copied_proof), "shared encoder", path, SENTINEL)
    return checked


def run(verification, target):
    routing, window, proof, rows, expected, refs = _inputs(verification, target)
    earlier, _ = read_file_reference(target, refs["previous_holdout"])
    target.parent.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=target.parent) as folder:
        scratch = Path(folder) / "trace.json"
        cases, defaults, routes = [], [], set()
        for source, row in rows:
            trial = _trial(row, MATCHED)
            cases.append(_check_case(window, source, trial, "primary", scratch, target, flags=(FLAG, str(proof)), extra_fields=METADATA))
            if row["route"] == "model_branch" or row["route"] not in routes:
                defaults.append(_check_case(window, source, _trial(row, FROZEN), "primary", scratch, target,
                                            extra_fields=dict.fromkeys(METADATA)))
            routes.add(row["route"])
            if len(cases) % 25 == 0:
                print(f"verified terminal readout on {len(cases)}/{len(rows)} deals", file=sys.stderr, flush=True)
        combinations = _combinations(window, proof, routing, rows, target, scratch, earlier)
        rejections = _reject(window, proof, Path(folder))
    winners = [case["seed"] for case in cases if case["solved"]]
    total = sum(case["total_expanded_nodes"] for case in cases)
    final = expected["methods"][MATCHED]
    if winners != final["winning_seeds"] or total != final["total_expanded_nodes"]:
        raise ValueError("the terminal results differ from the frozen experimental summary")
    return {"inputs": refs, "cases": cases, "deals_checked": len(cases), "winning_seeds": winners, "total_expanded_nodes": total,
            "trace_replays": len(winners), "failed_outputs_preserved": len(cases) - len(winners), "default_controls": defaults,
            "retry_combinations": combinations, "invalid_inputs_rejected": rejections, "readout_sha256": MATCHED_OPENING_READOUT_SHA256}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 150-deal score comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, target))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening readout CLI verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
