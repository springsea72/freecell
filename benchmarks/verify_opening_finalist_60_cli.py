"""Verify the trial finalist option against the two independent cohorts."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import file_fingerprint, read_file_reference
from benchmarks import compare_routed_later_finalist_replication as replication
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_later_finalist_holdout import CANDIDATE, CONTROL, SETTINGS
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_first_probe_readout_cli import _opening_retries
from benchmarks.verify_opening_retry_split_cli import FLAG as SPLIT, SENTINEL, _invoke
from benchmarks.verify_original_queue_extension_cli import EXTEND, _check_case
from benchmarks.verify_original_queue_progress_cli import PROGRESS
from benchmarks.verify_selected_opening_700_cli import FLAG as SHORT
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import OPENING_FINALIST_60_NODES, OPENING_FINALIST_60_READOUT_SHA256, load_fusion_routing, load_opening_finalist_60
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, INITIAL_DEPTH
from opening_retry import EXTENDED_INITIAL_QUEUE_NODES
from replay import SEARCH_COUNT_FIELDS
from solver import solve


FLAG = "--opening-finalist-60"
METADATA = {"opening_first_probe_score": "frozen_leader_plus_updated_partner",
            "opening_first_probe_readout_sha256": OPENING_FINALIST_60_READOUT_SHA256,
            "opening_second_probe_nodes": OPENING_FINALIST_60_NODES}
BRANCH_FIELDS = ("opening_promoted_indices", "opening_selected_index")


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="pooled_summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    prior, _ = read_file_reference(source, report["inputs"]["first_holdout"]["verification"])
    _, window, _, count, data_splits, earlier, refs = replication._inputs(prior, source)
    rows = report["cases"]
    if (report != replication._report(refs, count, data_splits, earlier, rows)
            or report["pooled_summary"]["qualifies_for_followup"] is not True
            or receipt["first_holdout_deals_verified"] != len(earlier) or receipt["pooled_deals_recounted"] != len(earlier) + len(rows)
            or receipt["cli_controls_recorded"] != len(rows)
            or receipt["model_branches_reprobed"] != len(report["summary"]["model_branch_seeds"]) * 2):
        raise ValueError("expected the accepted independently verified hundred-deal finalist comparison")
    first_report, _ = read_file_reference(source, report["inputs"]["first_holdout"]["report"])
    routing = load_opening_finalist_60(load_fusion_routing(window), verification)
    return routing, window, [(first_report, row) for row in earlier] + [(source, row) for row in rows], report["pooled_summary"], {
        "independent_comparisons": evidence, "window": _reference(window, window.read_bytes(), target),
    }


def _trial(row, method):
    trial = row["methods"][method]
    primary = dict(trial["outcome"])
    if primary["solved"]:
        primary["trace"] = trial["winning_path"]
    return {"seed": row["seed"], "route": trial["route"], "first_stage": trial["first_stage"], "primary": primary}


def _metadata(row, method):
    if method == CONTROL:
        return dict.fromkeys((*METADATA, *BRANCH_FIELDS))
    probes = row["methods"][method].get("probes")
    if probes is None:
        return {**METADATA, **dict.fromkeys(BRANCH_FIELDS)}
    return {**METADATA, "opening_promoted_indices": [probe["opening_index"] for probe in probes["second_attempts"]],
            "opening_selected_index": probes["selected_index"]}


def _combinations(window, flags, routing, rows, target, scratch):
    by_seed = {row["seed"]: (source, row) for source, row in rows}
    tests = {}
    source, row = by_seed[8494]
    winner = _trial(row, CANDIDATE)
    winner.update(original_queue_extension=None, stages=[], combined=winner["primary"])
    for flag, extension, policy in ((SHORT, PROGRESS, "selected_700"), (SPLIT, EXTEND, "split_700_550")):
        fields = _metadata(row, CANDIDATE)
        if extension == PROGRESS:
            fields["original_queue_extension_policy"] = "progress"
        tests[f"winning_model_{policy}"] = _check_case(window, source, winner, "combined", scratch, target,
                                                       flags=(*flags, flag, extension), extra_fields=fields,
                                                       opening_policy=policy)

    _, row = by_seed[8512]
    retry = _trial(row, CANDIDATE)
    for flag, result in _opening_retries(retry, routing, target.parent).items():
        policy = "selected_700" if flag == SHORT else "split_700_550"
        tested = {**retry, **result, "original_queue_extension": None, "combined": result["outcome"]}
        checked = _check_case(window, target, tested, "combined", scratch, target, flags=(*flags, flag),
                              extra_fields=_metadata(row, CANDIDATE), opening_policy=policy)
        tests[f"failed_model_{policy}"] = {**checked, "stages": result["stages"]}

    source, row = by_seed[8453]
    root = _trial(row, CANDIDATE)
    result = solve(FreeCellGame(seed=row["seed"]), EXTENDED_INITIAL_QUEUE_NODES, INITIAL_DEPTH, collapse_symmetries=True)
    if root["route"] != "continuation" or root["primary"]["solved"] or result.solved:
        raise ValueError("expected the known unsuccessful original-queue extension case")
    outcome = {**root["primary"], **{key: getattr(result, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "solved", "reason")},
               "node_limit": EXTENDED_INITIAL_QUEUE_NODES, "total_expanded_nodes": result.expanded_nodes}
    extension = {"outcome": outcome, "nodes_allocated": FALLBACK_NODES,
                 "extra_expanded_nodes": result.expanded_nodes - root["primary"]["total_expanded_nodes"]}
    root.update(original_queue_extension=extension)
    tests["original_queue_extension"] = _check_case(window, source, root, "extension_only", scratch, target,
                                                    flags=(*flags, EXTEND, SHORT), extra_fields=_metadata(row, CANDIDATE),
                                                    opening_policy="selected_700")
    return tests


def _rejections(window, verification, routing, folder, target):
    output = folder / "protected.json"
    output.write_bytes(SENTINEL)
    receipt = json.loads(verification.read_bytes())
    _, comparison_bytes = read_file_reference(verification, receipt["report"])
    copied_proof, copied_report = folder / "verification.json", folder / "comparison.json"
    copied_report.write_bytes(comparison_bytes)
    copied_proof.write_bytes(verification.read_bytes())
    malformed = folder / "malformed.json"
    malformed.write_bytes(b"invalid JSON")
    base = ("--seed", "8494", SETTINGS["control"], window)
    flags = (*base, FLAG, verification)
    invalid = []

    def reject(name, options, message, code=1):
        run = _invoke(*options, "--save-trace", output)
        if run.returncode != code or run.stdout or message not in run.stderr or output.read_bytes() != SENTINEL:
            raise ValueError(f"invalid terminal options changed the result or trace: {name}")
        invalid.append(name)

    reject("missing_two_stage", ("--seed", "8494", FLAG, verification), "requires --fusion-two-stage")
    reject("wrong_strategy", ("--seed", "8494", "--fusion-tail-routed", window, FLAG, verification), "requires --fusion-two-stage")
    reject("resume", ("--resume", malformed, SETTINGS["control"], window, FLAG, verification), "requires an initial deal")
    reject("different_budget", (*flags, "--max-nodes", "4999"), "requires an initial deal")
    reject("different_priority", (*flags, "--search-priority", "buried-first"), "requires an initial deal")
    reject("competing_readout", (*flags, "--opening-first-probe-readout", malformed), "not allowed with argument", code=2)
    reject("missing_receipt", (*base, FLAG, folder / "missing.json"), "failed to load")
    reject("malformed_receipt", (*base, FLAG, malformed), "failed to load")
    first_holdout_proof, _, readout = routing.input_paths[-3:]
    reject("one_cohort_receipt", (*base, FLAG, first_holdout_proof), "accepted SHA-256")
    reject("raw_readout", (*base, FLAG, readout), "failed to load")

    protected = []
    for index, artifact in enumerate(routing.input_paths):
        alias = folder / f"input_{index}.hardlink"
        alias.hardlink_to(artifact)
        initial = file_fingerprint(artifact)
        run = _invoke(*flags, "--save-trace", alias)
        if (run.returncode != 1 or run.stdout or "different path" not in run.stderr
                or not alias.samefile(artifact) or file_fingerprint(artifact) != initial):
            raise ValueError(f"the finalist option failed to protect an input hard link: {artifact}")
        protected.append(_reference(artifact, artifact.read_bytes(), target))

    for artifact in (copied_proof, copied_report):
        before = artifact.read_bytes()
        run = _invoke(*base, FLAG, copied_proof, "--save-trace", artifact)
        if run.returncode != 1 or run.stdout or "different path" not in run.stderr or artifact.read_bytes() != before:
            raise ValueError(f"the finalist option failed to protect its direct input path: {artifact.name}")

    draft = json.loads(comparison_bytes)
    draft["pooled_summary"]["qualifies_for_followup"] = False
    write_json(copied_report, draft)
    reject("changed_comparison", (*base, FLAG, copied_proof), "archive fingerprint")
    receipt["report"] = _reference(copied_report, copied_report.read_bytes(), copied_proof)
    write_json(copied_proof, receipt)
    reject("refingerprinted_comparison", (*base, FLAG, copied_proof), "accepted SHA-256")
    return {"invalid_inputs_rejected": invalid, "hardlink_inputs_protected": protected,
            "same_path_inputs_protected": ("replication_verification", "replication_comparison")}


def run(verification, target):
    routing, window, rows, expected, refs = _inputs(verification, target)
    target.parent.mkdir(parents=True, exist_ok=False)
    flags = (FLAG, str(verification))
    cases = {CONTROL: [], CANDIDATE: []}
    promotions = []
    with TemporaryDirectory(dir=target.parent.parent) as folder:
        folder = Path(folder)
        scratch = folder / "trace.json"
        combinations = _combinations(window, flags, routing, rows, target, scratch)
        rejections = _rejections(window, verification, routing, folder, target)
        for source, row in rows:
            for method, options in ((CONTROL, ()), (CANDIDATE, flags)):
                cases[method].append(_check_case(window, source, _trial(row, method), "primary", scratch, target,
                                                 flags=options, extra_fields=_metadata(row, method)))
            candidate = row["methods"][CANDIDATE]
            if candidate["route"] == "model_branch":
                promotions.append({"seed": row["seed"], **_metadata(row, CANDIDATE), "node_limit": candidate["outcome"]["node_limit"]})
            if len(cases[CANDIDATE]) % 25 == 0:
                print(f"verified both terminal commands on {len(cases[CANDIDATE])}/{len(rows)} deals", file=sys.stderr, flush=True)
    summaries = {}
    for method, results in cases.items():
        winners = [case["seed"] for case in results if case["solved"]]
        expanded = sum(case["total_expanded_nodes"] for case in results)
        archived = expected["methods"][method]
        if winners != archived["winning_seeds"] or expanded != archived["total_expanded_nodes"]:
            raise ValueError("a terminal command differs from the pooled experimental summary")
        summaries[method] = {"winning_seeds": winners, "total_expanded_nodes": expanded,
                             "trace_replays": len(winners), "failed_outputs_preserved": len(results) - len(winners)}
    return {"inputs": refs, "deals_checked": len(rows), "cli_configurations_verified": len(rows) * len(cases), "methods": summaries,
            "cases": cases, "candidate_model_branches_verified": promotions, "combinations": combinations, **rejections}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 100-deal finalist comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir.resolve() / "verification.json"
    try:
        write_json(target, run(args.verification.resolve(), target))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening finalist CLI verification failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
