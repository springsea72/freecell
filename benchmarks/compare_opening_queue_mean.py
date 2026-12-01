"""Compare frozen probe scores over one, three, and five pending positions."""

import argparse
from itertools import chain
import json
from pathlib import Path
from statistics import fmean
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import (
    REDUCED, SETTINGS as SCAN_SETTINGS, _inputs as _scan_inputs, _summary as _scan_summary,
)
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_probe_queue_selectors import _pending_record
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.confirm_opening_pause_value_holdout import ARMS, SETTINGS as HOLDOUT_SETTINGS, _summary as _holdout_summary
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.validate_opening_first_probe_holdout import DEALS as HOLDOUT_DEALS
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, SECOND_PROBE_NODES


METHODS = {"single": 1, "mean_3": 3, "mean_5": 5}
RESERVED = list(range(5851, 5901))
SETTINGS = {
    **SCAN_SETTINGS["opening"], "methods": list(METHODS),
    "scores": {name: {"20": {"frozen_mean": limit}, "50": "frozen"} for name, limit in METHODS.items()},
    "sample_order": "active_before_expansion_else_heap_order_or_active_remainder",
    "unique_by": "exact_state_key",
}
SECOND_STAGE_SETTINGS = {
    **SETTINGS, "scores": {name: {"20": "frozen", "50": {"frozen_mean": limit}} for name, limit in METHODS.items()},
}


def _inputs(verification, target):
    holdout_path, holdout, holdout_refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    rows = holdout["cases"]
    if (holdout["settings"] != HOLDOUT_SETTINGS or holdout["deals"] != HOLDOUT_DEALS
            or [row["seed"] for row in rows] != HOLDOUT_DEALS or holdout["summary"] != _holdout_summary(rows, arms=ARMS)
            or proof["independent_primary_deals"] != len(rows) or holdout["prior_archived_deals_verified"] != 2050):
        raise ValueError("the last holdout does not match the verified comparison")
    scan_path, scan, scan_refs = _linked_archive(holdout_path, holdout["inputs"]["scan"], target, summary_key=SUMMARY_KEY)
    cli_proof, _ = read_file_reference(scan_path, scan["inputs"]["cli_holdout"]["verification"])
    routing, earlier, model_refs = _scan_inputs(cli_proof, target)
    prior = scan["cases"]
    if (scan["settings"] != SCAN_SETTINGS or scan["summary"] != _scan_summary(prior)
            or scan["deals"] != [row["seed"] for _, row in earlier] or scan["deals"] != [row["seed"] for row in prior]):
        raise ValueError("the all-opening scan differs from the original branch cases")
    manifests = (_reference(*read_file_reference(path, record["inputs"]["frozen_manifest"]), target)
                 for path, record in ((holdout_path, holdout), (scan_path, scan)))
    if any(ref != model_refs["frozen_manifest"] for ref in manifests):
        raise ValueError("the holdouts use different frozen weights")

    newest = [row for row in rows if row["primary"]["route"] == "model_branch"]
    if ([row["seed"] for row in newest] != holdout["summary"]["triggered_seeds"]
            or len(newest) != 12 or len(newest) != proof["counts"]["actual_branches"]
            or len(prior) != 23 or set(RESERVED).intersection(range(5601, 5851))):
        raise ValueError("the archived trigger or reserved deal set changed")
    return routing, [(scan_path, row) for row in prior] + [(holdout_path, row) for row in newest], {
        "holdout": holdout_refs, "scan": scan_refs, "frozen_manifest": model_refs["frozen_manifest"],
    }


def pending_sample(pause, limit):
    if pause.during_expansion:
        ordered = ((node, "heap") for node in pause.frontier) if pause.frontier else ((pause.active, "active_remainder"),)
    else:
        ordered = chain(((pause.active, "active"),), ((node, "heap") for node in pause.frontier))
    distinct = []
    seen = set()
    for node, source in ordered:
        if node.state_key not in seen:
            seen.add(node.state_key)
            distinct.append((node, source))
            if len(distinct) == limit:
                break
    return distinct


def _score_samples(pauses, limit, value, torch):
    groups = [pending_sample(pause, limit) for pause in pauses]
    nodes = [node for group in groups for node, _ in group]
    scores = iter(score_pending_openings(nodes, value, torch))
    samples = [[{**_pending_record(node, source), "value": next(scores)} for node, source in group] for group in groups]
    return [fmean(record["value"] for record in sample) for sample in samples], samples


def _measure(source, row, value, scorer, torch, target, *, stage):
    seed = row["seed"]
    choices = _shortlist(FreeCellGame(seed=seed), value, scorer, torch)
    if "budgets" in row:
        frozen = row["two_stage"]
        grid = row["budgets"][str(REDUCED)]["successors"]
        shortlist = row["shortlist"]
    else:
        frozen = row["methods"]["frozen_both"]
        grid = row["coverage"]["by_budget"][str(REDUCED)]
        shortlist = [{key: item[key] for key in ("index", "move", "symmetry_class", "value_rank")} for item in grid]
    if [item for item, _, _ in choices] != shortlist:
        raise ValueError("the eight-candidate list differs from the archive")
    covered = {item["index"]: item["outcome"] for item in grid}
    shortlist_indices = {item["index"] for item in shortlist}
    winners = sorted(i for i, outcome in covered.items() if outcome["solved"] and i in shortlist_indices)
    methods = {}
    sample_key = "first_samples" if stage == FIRST_PROBE_NODES else "second_samples"
    for method, limit in METHODS.items():
        scored_nodes = {str(stage): 0 for stage in (FIRST_PROBE_NODES, SECOND_PROBE_NODES)}
        samples = []

        def score(budget, nodes):
            scored_nodes[str(budget)] += len(nodes)
            return score_pending_openings(nodes, value, torch)

        def score_pauses(pauses):
            means, records = _score_samples(pauses, limit, value, torch)
            samples.extend(records)
            scored_nodes[str(stage)] += sum(map(len, records))
            return means

        trial, result, _ = _search_two_stage(choices, value, torch, score_nodes=score, pause_scorers={stage: score_pauses})
        if (trial["phase"], trial["selected_limit"], trial["total_node_limit"]) != ("continuation", REDUCED, FALLBACK_NODES):
            raise ValueError("the archived continuation budget changed")
        if method == "single" and any(frozen[key] != current for key, current in trial.items()):
            raise ValueError("sampling one pending position changed the frozen baseline")
        if stage == SECOND_PROBE_NODES and (trial["first_attempts"] != frozen["first_attempts"]
                or [item["index"] for item in trial["second_attempts"]] != [item["index"] for item in frozen["second_attempts"]]):
            raise ValueError("scoring the 50-node snapshots changed the frozen promotions")
        outcome = covered[trial["selected_index"]]
        _check_result(result, outcome)
        if outcome["solved"]:
            outcome = {**outcome, "trace": _reference(*read_file_reference(source, outcome["trace"]), target)}
        advanced = {item["index"] for item in trial["second_attempts"]}
        methods[method] = {**trial, "outcome": outcome, sample_key: samples, "scored_nodes": scored_nodes,
                           "advanced_winning_indices": sorted(advanced.intersection(winners))}
    return {"seed": seed, "shortlist": shortlist, "shortlisted_winning_indices": winners, "methods": methods}


def _summary(rows):
    baseline = {row["seed"] for row in rows if row["methods"]["single"]["solved"]}
    results = {}
    for method in METHODS:
        arms = [row["methods"][method] for row in rows]
        won = {row["seed"] for row, arm in zip(rows, arms, strict=True) if arm["solved"]}
        results[method] = {
            "winning_seeds": sorted(won), "added_wins": sorted(won - baseline), "lost_wins": sorted(baseline - won),
            "advanced_winning_seeds": [row["seed"] for row, arm in zip(rows, arms, strict=True)
                                       if arm["advanced_winning_indices"]],
            "advanced_winning_coordinates": sum(len(arm["advanced_winning_indices"]) for arm in arms),
            "branch_expanded_nodes": sum(arm["branch_expanded_nodes"] for arm in arms),
            "scored_nodes": {str(stage): sum(arm["scored_nodes"][str(stage)] for arm in arms)
                             for stage in (FIRST_PROBE_NODES, SECOND_PROBE_NODES)},
        }
    return {"deals": len(rows), "shortlist_winning_seeds": [row["seed"] for row in rows if row["shortlisted_winning_indices"]],
            "methods": results}


def run(verification, output, *, stage=FIRST_PROBE_NODES):
    if stage not in (FIRST_PROBE_NODES, SECOND_PROBE_NODES):
        raise ValueError("queue averaging requires the 20- or 50-node stage")
    target = output / "comparison.json"
    routing, cases, refs = _inputs(verification, target)
    value, scorer, torch = routing._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in cases:
        try:
            rows.append(_measure(source, row, value, scorer, torch, target, stage=stage))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
    settings = SETTINGS if stage == FIRST_PROBE_NODES else SECOND_STAGE_SETTINGS
    return {"inputs": refs, "settings": settings, "cases": rows, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", type=Path, required=True, help="verification of the 5801–5850 holdout")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(FIRST_PROBE_NODES, SECOND_PROBE_NODES), default=FIRST_PROBE_NODES,
                        help="Probe stage at which to average queue values (default: 20).")
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir, stage=args.stage))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening queue-mean comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
