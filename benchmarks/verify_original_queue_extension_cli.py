"""Verify the released original-queue option against both routed retry holdouts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_opening_retry_split_cli import PROBE_FIELDS
from benchmarks.validate_routed_opening_retry import (
    DEALS, REPLICATION_DEALS, SETTINGS, _check_pooled, _load_first_holdout, _summary, _winning_traces,
)
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import FLAG as SPLIT, SENTINEL, _fields, _invoke
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from replay import SEARCH_COUNT_FIELDS
from trace_io import move_from_dict


EXTEND = "--extend-original-queue"
EXTENSION_FIELD = "original_queue_extension_"
MODES = {"primary": (), "extension_only": (EXTEND,), "combined": (EXTEND, SPLIT)}


def _inputs(verification, target):
    raw = verification.read_bytes()
    latest = json.loads(raw)
    calibration, _ = read_file_reference(verification, latest["inputs"]["calibration"])
    first, _ = read_file_reference(verification, latest["inputs"]["first_holdout"])
    earlier, first_ref, earlier_window = _load_first_holdout(first, calibration, target)
    window, window_raw = read_file_reference(verification, latest["inputs"]["frozen_window"])
    rows = latest["cases"]
    window_ref = _reference(window, window_raw, target)
    if (latest["settings"] != SETTINGS or window_ref != earlier_window
            or latest["deals"] != REPLICATION_DEALS or [row["seed"] for row in rows] != REPLICATION_DEALS
            or latest["pooled_deals"] != DEALS + REPLICATION_DEALS or latest["historical_deals_verified"] != 2750
            or latest["summary"] != _summary(rows) or latest["first_summary"] != _summary(earlier)
            or latest["pooled_summary"] != _summary(earlier + rows)
            or latest["exact_replayed_winning_traces"] != len({ref["path"] for ref in _winning_traces(rows)})):
        raise ValueError("expected the two independently verified cohorts")
    _check_pooled(latest["first_summary"], latest["summary"], latest["pooled_summary"])
    return window, [(first, row) for row in earlier] + [(verification, row) for row in rows], {
        "first_holdout": first_ref, "second_holdout": _reference(verification, raw, target), "window": window_ref,
    }


def _check_case(window, source, row, mode, path, target, *, flags=None, extra_fields=None, opening_policy=None):
    seed, primary = row["seed"], row["primary"]
    extension = row["original_queue_extension"] if mode != "primary" else None
    stages = row["stages"] if mode == "combined" else []
    outcome = row["combined"] if mode == "combined" else extension["outcome"] if extension else primary
    path.write_bytes(SENTINEL)
    options = MODES[mode] if flags is None else flags
    run = _invoke("--seed", seed, SETTINGS["command"], window, *options, "--save-trace", path)
    if run.returncode or run.stderr:
        raise ValueError(f"seed {seed} {mode}: CLI failed: {run.stderr.strip()}")
    fields = _fields(run.stdout)
    expected = {"search_strategy": "fusion_two_stage", "first_stage_nodes": SETTINGS["first_stage_nodes"],
                "tail_expansions": SETTINGS["tail_expansions"], "route": row["route"], **row["first_stage"]}
    expected.update({key: primary.get(key) for key in PROBE_FIELDS})
    if extra_fields is not None:
        expected.update(extra_fields)
    expected.update({key: outcome[key] for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "total_expanded_nodes",
                                                   "solved", "reason", "path_length", "search_start_step")})
    expected["fallback_move"] = str(move_from_dict(outcome["opening"])) if outcome["opening"] is not None else None
    if any(option.startswith(EXTEND) for option in options):
        expected[EXTENSION_FIELD + "attempted"] = extension is not None
    if extension is not None:
        expected.update({EXTENSION_FIELD + "node_limit": outcome["node_limit"],
                         EXTENSION_FIELD + "nodes_allocated": extension["nodes_allocated"],
                         EXTENSION_FIELD + "expanded_nodes": extension["extra_expanded_nodes"]})
    if SPLIT in options:
        opening_policy = "split_700_550"
    if opening_policy is not None:
        expected.update(opening_retry=opening_policy, opening_retry_attempted=bool(stages))
    if stages:
        for stage in stages:
            key = f"retry_{stage['method']}_"
            expected[key + "move"] = str(move_from_dict(stage["opening"]))
            expected.update({key + name: stage[name] for name in ("node_limit", "nodes_allocated", "expanded_nodes", "reason")})
        expected.update(retry_final_stage=stages[-1]["method"], retry_total_nodes_allocated=row["additional_nodes_allocated"],
                        retry_extra_expanded_nodes=row["extra_expanded_nodes"])
    prefixes = (EXTENSION_FIELD, "opening_retry", "retry_")
    if (any(fields.get(key) != (str(value) if value is not None else None) for key, value in expected.items())
            or {key for key in fields if key.startswith(prefixes)} != {key for key in expected if key.startswith(prefixes)}):
        raise ValueError(f"seed {seed} {mode}: CLI trial metadata and counts differ from the archive")

    record = {"seed": seed, "route": row["route"], "solved": outcome["solved"], "node_limit": outcome["node_limit"],
              "search_start_step": outcome["search_start_step"], "original_queue_extended": extension is not None,
              "split_stages": [stage["method"] for stage in stages], "total_expanded_nodes": outcome["total_expanded_nodes"],
              "extra_expanded_nodes": outcome["total_expanded_nodes"] - primary["total_expanded_nodes"]}
    if not outcome["solved"]:
        if path.read_bytes() != SENTINEL or "verified_won" in fields:
            raise ValueError(f"seed {seed} {mode}: failure changed the existing trace")
        return record
    archived, raw = read_file_reference(source, outcome["trace"])
    if path.read_bytes() != raw or fields.get("verified_won") != "True":
        raise ValueError(f"seed {seed} {mode}: saved output differs from the exact winning trace")
    _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
    return {**record, "trace": _reference(archived, raw, target)}


def _check_rejections(window, scratch, *, flag=EXTEND):
    seeded = ("--seed", 6530)
    routed = (*seeded, SETTINGS["command"], window)
    cases = {"missing_two_stage": seeded, "wrong_strategy": (*seeded, "--fusion-tail-routed", window),
             "session": ("--resume", scratch / "missing.json", SETTINGS["command"], window),
             "node_limit": (*routed, "--max-nodes", 6250), "depth": (*routed, "--max-depth", 199),
             "priority": (*routed, "--search-priority", "buried-first")}
    path = scratch / "protected.json"
    path.write_bytes(SENTINEL)
    for name, args in cases.items():
        result = _invoke(*args, flag, "--save-trace", path)
        if result.returncode != 1 or not result.stderr or result.stdout or path.read_bytes() != SENTINEL:
            raise ValueError(f"invalid extension option changed the output: {name}")
    with TemporaryDirectory(dir=window.parent) as folder:
        proof_path = Path(folder) / "routing.json"
        proof = json.loads(window.read_bytes())
        report, raw = read_file_reference(window, proof["report"])
        proof["report"] = _reference(report, raw, proof_path)
        write_json(proof_path, proof)
        before = proof_path.read_bytes()
        alias = scratch / "routing-hardlink.json"
        alias.hardlink_to(proof_path)
        for output in (proof_path, alias):
            run = _invoke(*seeded, SETTINGS["command"], proof_path, flag, "--save-trace", output)
            if (run.returncode != 1 or run.stdout or "different path" not in run.stderr
                    or output.read_bytes() != before or not alias.samefile(proof_path)):
                raise ValueError("the extension CLI failed to protect the routing input or its hard link")
    return [*cases, "routing_input", "routing_input_hard_link"]


def run(verification, target):
    window, rows, refs = _inputs(verification, target)
    combined, single, default = [], [], []
    sample = {6451, 6471, 6503, 6530, 6541}
    with TemporaryDirectory(dir=target.parent.parent) as folder:
        scratch = Path(folder)
        trace = scratch / "trace.json"
        for source, row in rows:
            combined.append(_check_case(window, source, row, "combined", trace, target))
            if row["seed"] in sample:
                single.append(_check_case(window, source, row, "extension_only", trace, target))
                default.append(_check_case(window, source, row, "primary", trace, target))
            if len(combined) % 20 == 0:
                print(f"checked {len(combined)}/{len(rows)} combined CLI runs", file=sys.stderr, flush=True)
        rejected = _check_rejections(window, scratch)
    return {"inputs": refs, "combined_deals_checked": len(combined),
            "combined_total_expanded_nodes": sum(row["total_expanded_nodes"] for row in combined),
            "combined_exact_replayed_traces": sum(row["solved"] for row in combined),
            "combined_failed_outputs_preserved": sum(not row["solved"] for row in combined),
            "combined_retry_cases": [row for row in combined if row["original_queue_extended"] or row["split_stages"]],
            "extension_only_cases": single, "default_cases": default, "rejected_without_output_changes": rejected}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6501–6550 routed retry cohort")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.verification, args.output))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"original queue extension CLI verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
