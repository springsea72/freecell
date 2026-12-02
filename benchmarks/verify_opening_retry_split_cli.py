"""Exercise the opt-in split and replay the unchanged default on both holdouts."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.analyze_opening_shorter_probe_successors import _rebase_inputs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import AUTOPLAY, CANDIDATE, _measure, _replay_winner
from benchmarks.replicate_opening_retry_split import DEALS, FIRST_DEALS, SETTINGS, _inputs as _holdout_inputs, _summary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from replay import SEARCH_COUNT_FIELDS
from trace_io import move_from_dict


SENTINEL = b"existing trace output\n"
FLAG = "--split-opening-retry"


def _inputs(verification, target):
    source, report, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    earlier, _ = read_file_reference(source, report["inputs"]["first_split_holdout"]["verification"])
    window, count, first_path, first, frozen = _holdout_inputs(earlier, target)
    second = report["cases"]
    if (report["settings"] != SETTINGS or report["deals"] != DEALS or [row["seed"] for row in second] != DEALS
            or report["pooled_deals"] != FIRST_DEALS + DEALS or report["pooled_summary"] != _summary(first + second)
            or report["summary"] != _summary(second) or report["prior_archived_deals_verified"] != count
            or proof["pooled_summary_independently_recounted"] is not True or proof["pooled_deal_count"] != len(first + second)
            or proof["independently_checked_fusion_fallback_seeds"] != [6399]
            or _rebase_inputs(source, report["inputs"], target) != frozen):
        raise ValueError("expected the verified two-cohort 700/550 comparison")
    return window, [(first_path, row) for row in first] + [(source, row) for row in second], refs


def _invoke(*args):
    return subprocess.run([sys.executable, "-B", str(AUTOPLAY), *map(str, args)], capture_output=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def _fields(text):
    return dict(line.split(": ", 1) for line in text.splitlines()
                if ": " in line and not line.split(": ", 1)[0].isdigit())


def _check_default(window, source, row, path):
    route, progress, outcome = _measure(row["seed"], CANDIDATE, window, path)
    expected = {key: value for key, value in row["primary"].items() if key != "trace"}
    if (route, progress, outcome) != (row["route"], row["first_stage"], expected):
        raise ValueError(f"seed {row['seed']}: the default search differs from the archived result")
    if outcome["solved"]:
        _, raw = read_file_reference(source, row["primary"]["trace"])
        if path.read_bytes() != raw:
            raise ValueError(f"seed {row['seed']}: the default trace changed")
        path.unlink()
    return outcome["solved"]


def _check_opt_in(window, source, row, path, target):
    seed = row["seed"]
    path.write_bytes(SENTINEL)
    result = _invoke("--seed", seed, "--fusion-two-stage", window, FLAG, "--save-trace", path)
    if result.returncode or result.stderr:
        raise ValueError(f"seed {seed}: split CLI failed: {result.stderr.strip()}")
    fields = _fields(result.stdout)
    trial, primary = row["split"], row["primary"]
    expected = {"opening_retry": "split_700_550", "opening_retry_attempted": str(trial is not None),
                "route": row["route"], **row["first_stage"]}
    stages = []
    outcome, limit, opening = primary, primary["node_limit"], primary["opening"]
    total = primary["total_expanded_nodes"]
    if trial is not None:
        ordered = [name for name in ("resume_selected", "restart_fusion") if name in trial["stages"]]
        for method in ordered:
            entry = trial["stages"][method]
            cap = entry["limit"]
            allocated = cap - primary["node_limit"] if method == "resume_selected" else cap
            extra = entry["extra_expanded_nodes"]
            move = str(move_from_dict(entry["opening"]))
            values = {"move": move, "node_limit": cap, "nodes_allocated": allocated, "expanded_nodes": extra,
                      "reason": entry["outcome"]["reason"]}
            expected.update({f"retry_{method}_{key}": str(value) for key, value in values.items()})
            stages.append({"method": method, **values})
        final = trial["stages"][ordered[-1]]
        outcome, limit, opening = final["outcome"], final["limit"], final["opening"]
        total += trial["extra_expanded_nodes"]
        expected.update(retry_final_stage=ordered[-1], retry_total_nodes_allocated=str(trial["additional_nodes_allocated"]),
                        retry_extra_expanded_nodes=str(trial["extra_expanded_nodes"]))
    offset = int(opening is not None)
    expected.update({key: str(outcome[key]) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved")})
    expected.update(search_start_step=str(offset), total_expanded_nodes=str(total))
    if opening is not None:
        expected["fallback_move"] = str(move_from_dict(opening))
    if (any(fields[key] != value for key, value in expected.items())
            or {key for key in fields if key.startswith("retry_")} != {key for key in expected if key.startswith("retry_")}):
        raise ValueError(f"seed {seed}: the CLI stages, counts or final opening disagree with the holdout")
    evidence = {"seed": seed, "route": row["route"], "stages": stages, "solved": outcome["solved"],
                "search_start_step": offset, "total_expanded_nodes": total}
    if not outcome["solved"]:
        if path.read_bytes() != SENTINEL or fields["path_length"] != "0":
            raise ValueError(f"seed {seed}: failed search overwrote its existing trace or emitted a path")
        return {**evidence, "existing_trace_preserved": True}
    archived, raw = read_file_reference(source, outcome["trace"])
    if path.read_bytes() != raw or fields.get("verified_won") != "True":
        raise ValueError(f"seed {seed}: the exported path differs from the verified holdout")
    _replay_winner(path, seed, limit, offset, {**outcome, "opening": opening, "path_length": int(fields["path_length"])})
    return {**evidence, "trace": _reference(archived, raw, target), "trace_replayed": True}


def _check_rejections(window, scratch):
    bad = scratch / "invalid.json"
    bad.write_bytes(SENTINEL)
    verified = ("--fusion-two-stage", window)
    cases = {"missing_two_stage": ("--seed", 6347), "wrong_strategy": ("--seed", 6347, "--fusion-tail-routed", window),
             "session": ("--resume", scratch / "missing.json", *verified), "node_limit": ("--seed", 6347, *verified, "--max-nodes", 6000),
             "depth": ("--seed", 6347, *verified, "--max-depth", 199),
             "priority": ("--seed", 6347, *verified, "--search-priority", "buried-first")}
    for name, args in cases.items():
        result = _invoke(*args, FLAG, "--save-trace", bad)
        if result.returncode != 1 or not result.stderr or result.stdout or bad.read_bytes() != SENTINEL:
            raise ValueError(f"invalid split argument accepted or output modified: {name}")
    alias = scratch / "window-link.json"
    alias.hardlink_to(window)
    before = window.read_bytes()
    for path in (window, alias):
        result = _invoke("--seed", 6347, *verified, FLAG, "--save-trace", path)
        if result.returncode != 1 or "different path" not in result.stderr or result.stdout or path.read_bytes() != before:
            raise ValueError("the split CLI did not protect a routing input or its hard link")
    if not alias.samefile(window):
        raise ValueError("the protected trace destination's file identity changed")
    return [*cases, "routing_input", "routing_input_hard_link"]


def run(verification, target):
    window, cases, refs = _inputs(verification, target)
    defaults, opt_in = 0, []
    with TemporaryDirectory(dir=target.parent.parent) as folder:
        scratch = Path(folder)
        path = scratch / "trace.json"
        for source, row in cases:
            defaults += int(_check_default(window, source, row, path))
            if row["seed"] in (6301, 6316, 6324, 6347, 6365, 6382, 6399):
                opt_in.append(_check_opt_in(window, source, row, path, target))
                path.unlink()
        protected = _check_rejections(window, scratch)
    return {"holdout": refs, "default_deals_checked": len(cases), "default_traces_byte_identical": defaults,
            "opt_in_cases": opt_in, "rejected_without_output_changes": protected}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        write_json(args.output, run(args.verification, args.output))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"split retry CLI verification failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
