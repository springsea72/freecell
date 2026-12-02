"""Compare the two released terminal modes on 7351–7400 and pool 200 deal pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure
from benchmarks.compare_matched_opening_value_holdout import CONFIRMATION_DEALS, FROZEN, MATCHED, _replication_plan
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_first_probe_readout_cli import FLAG, METADATA, _inputs as _released_inputs
from benchmarks.verify_opening_retry_split_cli import SENTINEL
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import MATCHED_OPENING_READOUT_SHA256
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES


DEALS = list(range(7351, 7401))
METHODS = (FROZEN, MATCHED)
SETTINGS = {"command": "--fusion-two-stage", "trial_option": FLAG, "readout_sha256": MATCHED_OPENING_READOUT_SHA256,
            "first_stage_nodes": FIRST_STAGE_NODES, "branch_nodes": FALLBACK_NODES, "final_score": "frozen", "retry_options": []}


def _inputs(verification, target):
    raw = verification.read_bytes()
    released = json.loads(raw)
    confirmation, _ = read_file_reference(verification, released["inputs"]["confirmation"]["verification"])
    _, window, fit, history, expected, refs = _released_inputs(confirmation, target)
    actual = {name: (_reference(*read_file_reference(verification, ref), target) if "path" in ref else
                     {key: _reference(*read_file_reference(verification, link), target) for key, link in ref.items()})
              for name, ref in released["inputs"].items()}
    prior = [row for _, row in history]
    cases = released["cases"]
    summary = _summary(prior)
    _, comparison_raw = read_file_reference(target, refs["confirmation"]["report"])
    comparison = json.loads(comparison_raw)
    if (actual != refs or [row["seed"] for row in cases] != [row["seed"] for row in prior]
            or released["deals_checked"] != len(prior) or len(prior) != 150
            or released["readout_sha256"] != MATCHED_OPENING_READOUT_SHA256
            or released["winning_seeds"] != expected["methods"][MATCHED]["winning_seeds"]
            or released["total_expanded_nodes"] != expected["methods"][MATCHED]["total_expanded_nodes"]
            or released["trace_replays"] != expected["methods"][MATCHED]["solved"]
            or released["failed_outputs_preserved"] != len(cases) - released["trace_replays"]
            or any(summary["methods"][method]["winning_seeds"] != expected["methods"][method]["winning_seeds"]
                   or summary["methods"][method]["total_expanded_nodes"] != expected["methods"][method]["total_expanded_nodes"]
                   for method in METHODS)):
        raise ValueError("expected the verified 150-deal terminal release and archived baseline")
    for (source, row), record in zip(history, cases, strict=True):
        trial = row["methods"][MATCHED]
        if (record["route"] != row["route"] or any(record[key] != trial[key] for key in
                ("solved", "node_limit", "search_start_step", "total_expanded_nodes"))):
            raise ValueError("an archived terminal trial differs from its independent result")
        if record["solved"]:
            if read_file_reference(verification, record["trace"])[1] != read_file_reference(source, trial["trace"])[1]:
                raise ValueError("an archived terminal trace differs from its verified result")

    count, splits = _replication_plan(target, refs, comparison["splits"], comparison["historical_deals_isolated"],
                                      CONFIRMATION_DEALS, DEALS)
    if count != 3600 or set(DEALS) & set(comparison["pooled_deals"]):
        raise ValueError("the new cohort intersects the archived 150 deals")
    return window, fit, prior, summary, count, splits, {**refs, "terminal_release": _reference(verification, raw, target)}


def _case(seed, window, fit, output, scratch):
    route_and_progress, outcomes, saved = [], {}, {}
    for method in METHODS:
        options = () if method == FROZEN else (FLAG, fit)
        metadata = dict.fromkeys(METADATA) if method == FROZEN else METADATA
        scratch.write_bytes(SENTINEL)
        route, progress, outcome = _measure(seed, CANDIDATE, window, scratch, existing_output=SENTINEL,
                                            options=options, extra_fields=metadata)
        route_and_progress.append((route, progress))
        if outcome["solved"]:
            raw = scratch.read_bytes()
            if raw not in saved:
                trace = output / "traces" / f"seed_{seed:06d}" / f"{method}.json"
                trace.parent.mkdir(parents=True, exist_ok=True)
                trace.write_bytes(raw)
                saved[raw] = _reference(trace, raw, output / "comparison.json")
            outcome["trace"] = saved[raw]
        outcomes[method] = outcome

    route, progress = route_and_progress[0]
    if route_and_progress[1] != (route, progress) or (route != "model_branch" and outcomes[FROZEN] != outcomes[MATCHED]):
        raise ValueError("the two terminal commands differ outside the staged model branch")
    return {"seed": seed, "route": route, "first_stage": progress, "methods": outcomes}


def _summary(rows):
    baseline = {row["seed"] for row in rows if row["methods"][FROZEN]["solved"]}
    methods = {}
    for method in METHODS:
        wins = {row["seed"] for row in rows if row["methods"][method]["solved"]}
        methods[method] = {"solved": len(wins), "winning_seeds": sorted(wins), "paired_vs_frozen": _paired(wins, baseline),
                           "total_expanded_nodes": sum(row["methods"][method]["total_expanded_nodes"] for row in rows)}
    new, base = methods[MATCHED], methods[FROZEN]
    delta = new["total_expanded_nodes"] - base["total_expanded_nodes"]
    by_route = Counter()
    for row in rows:
        by_route[row["route"]] += row["methods"][MATCHED]["total_expanded_nodes"] - row["methods"][FROZEN]["total_expanded_nodes"]
    if sum(by_route.values()) != delta or any(cost != 0 for route, cost in by_route.items() if route != "model_branch"):
        raise ValueError("opening readout costs differ outside the model branch")
    return {"methods": methods, "routes": dict(Counter(row["route"] for row in rows)), "expanded_nodes_delta": delta,
            "expanded_nodes_delta_by_route": dict(by_route),
            "model_branch_seeds": [row["seed"] for row in rows if row["route"] == "model_branch"],
            "changed_opening_seeds": [row["seed"] for row in rows if row["methods"][FROZEN]["opening"] != row["methods"][MATCHED]["opening"]]}


def run(verification, output):
    window, fit, prior, earlier, count, splits, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        for seed in DEALS:
            try:
                rows.append(_case(seed, window, fit, output, Path(folder) / "trace.json"))
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"checked both terminal options on {len(rows)}/{len(DEALS)} independent deals", file=sys.stderr, flush=True)
    summary = _summary(rows)
    combined = _summary(prior + rows)
    if (combined["expanded_nodes_delta"] != earlier["expanded_nodes_delta"] + summary["expanded_nodes_delta"]
            or combined["changed_opening_seeds"] != earlier["changed_opening_seeds"] + summary["changed_opening_seeds"]):
        raise ValueError("pooled totals do not reproduce the separate cohorts")
    return {"inputs": refs, "settings": SETTINGS, "splits": splits, "historical_deals_isolated": count,
            "deals": DEALS, "cases": rows, "summary": summary, "earlier_summary": earlier,
            "pooled_deals": [row["seed"] for row in prior + rows], "pooled_summary": combined,
            "terminal_trials_checked": len(rows) * len(METHODS),
            "failed_outputs_preserved": {method: len(rows) - summary["methods"][method]["solved"] for method in METHODS}}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified first-probe terminal release")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"terminal first-probe holdout failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
