"""Label both pause stages for the 43 opening-branch deals archived through seed 5900."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.build_opening_pause_budget_labels import SETTINGS, TARGET_NODES, VERSION, _measure_shortlist, _summary
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, SETTINGS as CLI_SETTINGS, _summary as _cli_summary
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.replicate_fusion_two_stage_cli_holdout import DEALS as CLI_DEALS, _inputs as _replication_inputs
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from replay import SEARCH_COUNT_FIELDS


RANGES = {"training": (5601, 5800), "review": (5801, 5900)}
RESERVED = (5901, 5950)


def _inputs(verification, target):
    path, terminal, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    budget_proof, _ = read_file_reference(path, terminal["inputs"]["finalist_budget_comparison"]["verification"])
    window, previous, history, checked = _replication_inputs(budget_proof, target)
    cli_cases = terminal["cases"]
    pooled = previous + cli_cases
    deals = [row["seed"] for row in pooled]
    if (terminal["settings"] != CLI_SETTINGS or terminal["deals"] != CLI_DEALS
            or [row["seed"] for row in cli_cases] != CLI_DEALS or deals != list(range(5601, 5901))
            or terminal["pooled_deals"] != deals or terminal["summary"] != _cli_summary(cli_cases)
            or terminal["pooled_summary"] != _cli_summary(pooled) or proof["confirmed_cli_runs"] != 100
            or proof["pooled_summary_independently_recounted"] is not True or proof["pooled_deals"] != len(deals)
            or terminal["prior_archived_deals_verified"] != history or proof["prior_archived_deals_verified"] != history):
        raise ValueError("the terminal archive does not match the verified 300-deal comparison")
    if terminal["inputs"].keys() != checked.keys():
        raise ValueError("different input archives for the new pause labels")
    for name, ref in terminal["inputs"].items():
        actual = (_reference(*read_file_reference(path, ref), target) if "path" in ref else
                  {k: _reference(*read_file_reference(path, link), target) for k, link in ref.items()})
        if actual != checked[name]:
            raise ValueError(f"the terminal comparison used different input evidence: {name}")

    scan_path, scan, scan_refs = _linked_archive(path, terminal["inputs"]["scan"], target, summary_key=SUMMARY_KEY)
    holdout_path, holdout, holdout_refs = _linked_archive(path, terminal["inputs"]["holdout"], target, summary_key=SUMMARY_KEY)
    partitions = {
        "training": [(scan_path, row) for row in scan["cases"]],
        "review": [(holdout_path, row) for row in holdout["cases"] if row["primary"]["route"] == "model_branch"]
        + [(path, row) for row in cli_cases if row["route"] == "model_branch"],
    }
    training, review = ([row["seed"] for _, row in partitions[name]] for name in RANGES)
    reserved = set(range(RESERVED[0], RESERVED[1] + 1))
    labeled = set(training) | set(review)
    if (training + review != terminal["pooled_summary"]["triggered_seeds"] or (len(training), len(review)) != (23, 20)
            or len(labeled) != 43 or (set(deals) | labeled) & reserved
            or any(not (RANGES[name][0] <= row["seed"] <= RANGES[name][1]) for name in RANGES for _, row in partitions[name])):
        raise ValueError("the trigger partitions do not match the archived seed ranges")
    frozen, raw = read_file_reference(path, terminal["inputs"]["frozen_manifest"])
    _check_model_splits(frozen, raw, labeled | reserved)
    fit_path, fit_raw = read_file_reference(holdout_path, holdout["inputs"]["fit"]["report"])
    fit = json.loads(fit_raw)
    if (labeled | reserved).intersection(fit["training_seeds"] + fit["review_seeds"]):
        raise ValueError("the new splits overlap the original pause-value fit or review")
    routing = load_fusion_routing(window)
    return routing, partitions, {
        "terminal_holdout": refs, "all_opening_scan": scan_refs, "first_probe_holdout": holdout_refs,
        "original_pause_fit": _reference(fit_path, fit_raw, target),
        "window_verification": checked["window_verification"], "frozen_manifest": checked["frozen_manifest"],
    }


def _measure(source, case, value, scorer, torch, output):
    seed = case["seed"]
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    identities = [identity for identity, _, _ in choices]
    if len(choices) != SETTINGS["candidate_limit"]:
        raise ValueError("the deal does not have eight opening classes")
    expected = {}
    cli = None
    if "budgets" in case:
        expected = {item["index"]: item for item in case["budgets"][str(TARGET_NODES)]["successors"]}
        if identities != case["shortlist"]:
            raise ValueError("the full opening scan has a different shortlist")
    elif "coverage" in case:
        entries = case["coverage"]["by_budget"][str(TARGET_NODES)]
        expected = {item["index"]: item for item in entries}
        if identities != [{key: value for key, value in item.items() if key != "outcome"} for item in entries]:
            raise ValueError("the first-probe holdout has a different shortlist")
    else:
        cli = case["methods"][CANDIDATE]
        if cli["selected_opening_nodes"] != TARGET_NODES or sum(i["move"] == cli["opening"] for i in identities) != 1:
            raise ValueError("the CLI selected a different coordinate or budget")

    def check_outcome(identity, result):
        if cli is None:
            entry = expected[identity["index"]]
            if any(identity[key] != entry[key] for key in ("index", "symmetry_class", "move")):
                raise ValueError("a matched archived coordinate changed")
            _check_result(result, entry["outcome"])
        elif identity["move"] == cli["opening"]:
            if (any(getattr(result, key) != cli[key] for key in (*SEARCH_COUNT_FIELDS, "solved", "reason", "expanded_nodes"))
                    or (len(result.moves) + 1 if result.solved else 0) != cli["path_length"]):
                raise ValueError("the labeled outcome differs from the CLI-selected search")

    rows = _measure_shortlist(seed, choices, value, torch, output, check_outcome)
    for row in rows:
        outcome = row["outcome"]
        if cli is None:
            archived = expected[row["index"]]["outcome"]
        else:
            archived = cli if row["move"] == cli["opening"] else None
        if outcome["solved"] and archived is not None:
            _, expected_bytes = read_file_reference(source, archived["trace"])
            if (output / outcome["trace"]["path"]).read_bytes() != expected_bytes:
                raise ValueError("the winning trace differs from the archive")
    return rows


def _partition_summary(rows):
    summary = _summary(rows)
    counts = Counter(row["seed"] for row in rows if row["outcome"]["solved"])
    return {**summary, "within_deal_pairs": sum(wins * (SETTINGS["candidate_limit"] - wins) for wins in counts.values())}


def run(verification, output):
    target = output / "manifest.json"
    routing, partitions, refs = _inputs(verification, target)
    value, scorer, torch = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, deals in partitions.items():
        rows = []
        for source, case in deals:
            try:
                rows.extend(_measure(source, case, value, scorer, torch, output))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"{name}, seed {case['seed']}: {exc}") from exc
        path = output / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest[name] = {"file": _reference(path, path.read_bytes(), target), **_partition_summary(rows)}
    return {"version": VERSION, "settings": SETTINGS, "partition_seed_ranges": {k: list(v) for k, v in RANGES.items()},
            "reserved_seed_range": list(RESERVED), "inputs": refs, "partitions": manifest}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5851–5900 CLI holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    target = args.output_dir / "manifest.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"pause budget label extension failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
