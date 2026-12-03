"""Compare the two shipping fusion commands on reserved deals 5751–5800."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_opening_pause_value_holdout import _summary as _archive_summary
from benchmarks.confirm_opening_pause_value_holdout import (
    ARMS, DEALS as CONFIRMATION_DEALS, ORIGINAL_SETTINGS, SETTINGS as CONFIRMATION_SETTINGS,
)
from benchmarks.replicate_opening_pause_value_holdout import _check_evaluation
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_probe_search import FIRST_PROBE_NODES, SECOND_PROBE_NODES
from replay import SEARCH_COUNT_FIELDS, reproduce_search
from trace_io import load_trace, move_to_dict, moves_from_trace, verify_trace


DEALS = list(range(5751, 5801))
BASELINE = "fusion_first"
CANDIDATE = "frozen_both"
COMMANDS = {
    BASELINE: ("--fusion-tail-routed", "fusion_tail_routed"),
    CANDIDATE: ("--fusion-two-stage", "fusion_two_stage"),
}
TOTAL_NODES = FIRST_STAGE_NODES + FALLBACK_NODES
AUTOPLAY = Path(__file__).resolve().parents[1] / "autoplay.py"
SETTINGS = {
    "initial_nodes": FIRST_STAGE_NODES, "total_nodes": TOTAL_NODES, "depth": INITIAL_DEPTH,
    "commands": {name: flag for name, (flag, _) in COMMANDS.items()},
    "opening": {**CONFIRMATION_SETTINGS, "methods": list(COMMANDS),
                "scores": {CANDIDATE: CONFIRMATION_SETTINGS["scores"][CANDIDATE]}},
}


def _confirmation_batches(verification, target):
    path, latest, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    second_path, second, _ = _linked_archive(path, latest["inputs"]["replication"], target, summary_key=SUMMARY_KEY)
    first_path, first, _ = _linked_archive(second_path, second["inputs"]["first_holdout"], target, summary_key=SUMMARY_KEY)
    rows = first["cases"] + second["cases"] + latest["cases"]
    previous = [row["seed"] for row in rows]
    proof = json.loads(verification.read_bytes())
    if (previous != list(range(5601, 5751)) or latest["pooled_deals"] != previous
            or latest["deals"] != CONFIRMATION_DEALS or latest["settings"] != CONFIRMATION_SETTINGS
            or first["settings"] != ORIGINAL_SETTINGS or second["settings"] != ORIGINAL_SETTINGS
            or latest["summary"] != _archive_summary(latest["cases"], arms=ARMS)
            or latest["pooled_summary"] != _archive_summary(rows, arms=ARMS)
            or proof["pooled_summary_independently_recounted"] is not True or proof["pooled_deals"] != len(rows)
            or latest["prior_archived_deals_verified"] != proof["prior_archived_deals_verified"]
            or latest["prior_archived_deals_verified"] != 1950):
        raise ValueError("confirmation does not match the verified 150-deal comparison")

    return ((first_path, first), (second_path, second), (path, latest)), refs


def _load_inputs(verification, window, target):
    batches, refs = _confirmation_batches(verification, target)
    path, latest = batches[-1]
    historical = set(range(3751, 5751))
    _check_evaluation(path, latest, target, DEALS, historical)
    if DEALS != list(range(5751, 5801)):
        raise ValueError("expected the reserved 5751–5800 deals in increasing order")

    routing = load_fusion_routing(window)
    _, window_report, _, _, manifest, *_ = routing.input_paths
    for source, cohort in batches:
        frozen, data = read_file_reference(source, cohort["inputs"]["frozen_manifest"])
        if frozen.resolve() != manifest.resolve() or data != manifest.read_bytes():
            raise ValueError("the CLI and archived cohorts use different frozen models")
    return [_archived_case(row) for _, cohort in batches for row in cohort["cases"]], len(historical), {
        "confirmation": refs, "window_verification": _reference(window, window.read_bytes(), target),
        "window_report": _reference(window_report, window_report.read_bytes(), target),
        "frozen_manifest": _reference(manifest, manifest.read_bytes(), target),
    }


def _archived_case(row):
    return {"seed": row["seed"], "route": row["primary"]["route"], "methods": {
        method: {key: row["methods"][method][key] for key in ("solved", "total_expanded_nodes")}
        for method in COMMANDS
    }}


def _summary(rows):
    triggered = [row for row in rows if row["route"] == "model_branch"]
    methods = {}
    for method in COMMANDS:
        outcomes = [row["methods"][method] for row in rows]
        methods[method] = {
            "winning_seeds": [row["seed"] for row, outcome in zip(rows, outcomes, strict=True) if outcome["solved"]],
            "expanded_nodes": sum(outcome["total_expanded_nodes"] for outcome in outcomes),
            "branch_wins": [row["seed"] for row in triggered if row["methods"][method]["solved"]],
        }
    first, second = (set(methods[method]["winning_seeds"]) for method in COMMANDS)
    return {"methods": methods, "triggered_seeds": [row["seed"] for row in triggered],
            "both_solved": sorted(first & second), "baseline_only": sorted(first - second),
            "candidate_only": sorted(second - first),
            "expanded_nodes_delta": methods[CANDIDATE]["expanded_nodes"] - methods[BASELINE]["expanded_nodes"]}


def _replay_winner(path, seed, budget, offset, outcome):
    trace = load_trace(path)
    counts = (*SEARCH_COUNT_FIELDS, "expanded_nodes")
    if ((trace["seed"], trace["max_nodes"], trace["max_depth"], trace["search_start_step"])
            != (seed, budget, INITIAL_DEPTH - offset, offset)
            or trace["collapse_symmetries"] is not True or trace["reason"] != outcome["reason"]
            or len(trace["moves"]) != outcome["path_length"] or not verify_trace(trace)):
        raise ValueError("CLI emitted an invalid winning trace")
    result = reproduce_search(trace)
    if (not result.solved or result.moves != moves_from_trace(trace)
            or any(getattr(result, name) != outcome[name] for name in counts)):
        raise ValueError("the CLI winning path or search counts did not reproduce")
    if offset and trace["moves"][0] != outcome["opening"]:
        raise ValueError("the CLI opening and saved first move disagree")


def _measure(seed, method, window, path, *, existing_output=None, options=(), extra_fields=None, second_probe_nodes=SECOND_PROBE_NODES):
    flag, strategy = COMMANDS[method]
    process = subprocess.run(
        [sys.executable, "-B", str(AUTOPLAY), "--seed", str(seed), flag, str(window), *map(str, options), "--save-trace", str(path)],
        capture_output=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if process.returncode != 0 or process.stderr:
        raise ValueError(f"{flag} exited with {process.returncode}: {process.stderr.strip()}")
    fields = dict(line.split(": ", 1) for line in process.stdout.splitlines()
                  if ": " in line and not line.split(": ", 1)[0].isdigit())
    if extra_fields is not None and any(fields.get(key) != value for key, value in extra_fields.items()):
        raise ValueError("CLI returned different option metadata than expected")
    route = fields["route"]
    if (fields["search_strategy"] != strategy or int(fields["first_stage_nodes"]) != FIRST_STAGE_NODES
            or int(fields["tail_expansions"]) != FUSION_TAIL_EXPANSIONS or fields["solved"] not in ("True", "False")):
        raise ValueError("CLI returned an unexpected search configuration or status")

    offset = int(fields["search_start_step"])
    opening = None
    if "fallback_move" in fields:
        matches = [m for m in FreeCellGame(seed=seed).generate_legal_moves() if str(m) == fields["fallback_move"]]
        if len(matches) != 1:
            raise ValueError("CLI did not identify a unique legal opening")
        opening = move_to_dict(matches[0])
    if offset != int(opening is not None) or (opening is not None and route != "model_branch"):
        raise ValueError("CLI reported a conflicting opening or search offset")

    budget = {"first_stage": FIRST_STAGE_NODES, "continuation": TOTAL_NODES, "model_branch": FALLBACK_NODES}[route]
    outcome = {key: int(fields[key]) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "total_expanded_nodes", "path_length")}
    outcome.update(solved=fields["solved"] == "True", reason=fields["reason"], opening=opening,
                   search_start_step=offset)
    if method == CANDIDATE and route == "model_branch":
        allocated = int(fields["opening_nodes_allocated"])
        phase = fields["opening_probe_phase"]
        selected = int(fields["selected_opening_nodes"]) if opening is not None else None
        if (not 0 < allocated <= FALLBACK_NODES
                or (selected is None and phase != "exhausted")
                or (selected is not None and not 0 < selected <= allocated)
                or (phase == "continuation" and (selected is None or selected <= second_probe_nodes or allocated != FALLBACK_NODES))
                or (phase == "first_probe_win" and (selected != FIRST_PROBE_NODES or not outcome["solved"]))
                or (phase == "second_probe_win" and (selected != second_probe_nodes or not outcome["solved"]))):
            raise ValueError("CLI reported inconsistent staged budgets")
        outcome.update(opening_probe_phase=phase, opening_nodes_allocated=allocated, selected_opening_nodes=selected)
        budget = selected if selected is not None else allocated
    elif "opening_nodes_allocated" in fields:
        raise ValueError("CLI allocated probes outside the staged opening")
    outcome["node_limit"] = budget
    if not 0 <= outcome["generated_nodes"] < budget or outcome["total_expanded_nodes"] < outcome["expanded_nodes"]:
        raise ValueError("CLI result exceeded its budget or reported inconsistent counts")
    if outcome["solved"]:
        if not path.is_file() or fields.get("verified_won") != "True":
            raise ValueError("CLI did not save and verify its winning path")
        _replay_winner(path, seed, budget, offset, outcome)
    else:
        preserved = not path.is_file() if existing_output is None else path.read_bytes() == existing_output
        if not preserved or outcome["path_length"] != 0 or "verified_won" in fields:
            raise ValueError("a failed CLI search produced a path or changed its output")
    progress = {key: fields[key] for key in ("first_stage_reason", "peak_foundation_cards", "first_peak_expansion")}
    return route, progress, outcome


def _compare(seed, window, output):
    target = output / "comparison.json"
    directory = output / "traces" / f"seed_{seed:06d}"
    baseline_path, candidate_path = (directory / f"{method}.json" for method in COMMANDS)
    route, progress, baseline = _measure(seed, BASELINE, window, baseline_path)
    candidate_route, candidate_progress, candidate = _measure(seed, CANDIDATE, window, candidate_path)
    if (route, progress) != (candidate_route, candidate_progress) or (route != "model_branch" and baseline != candidate):
        raise ValueError("the two entry points disagree outside opening search")
    if route == "model_branch":
        first_expanded = baseline["total_expanded_nodes"] - baseline["expanded_nodes"]
        if not 0 <= first_expanded <= FIRST_STAGE_NODES or (
            candidate["total_expanded_nodes"] - first_expanded < candidate["expanded_nodes"]
        ):
            raise ValueError("CLI branch expansion totals do not account for the initial search")

    if baseline["solved"] and candidate["solved"] and baseline_path.read_bytes() == candidate_path.read_bytes():
        candidate_path.unlink()
        candidate_path = baseline_path
    for outcome, path in ((baseline, baseline_path), (candidate, candidate_path)):
        if outcome["solved"]:
            outcome["trace"] = _reference(path, path.read_bytes(), target)
    return {"seed": seed, "route": route, "first_stage": progress, "methods": {BASELINE: baseline, CANDIDATE: candidate}}


def _measure_deals(deals, window, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in deals:
        try:
            rows.append(_compare(seed, window, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(deals)} deals", file=sys.stderr, flush=True)
    return rows


def run(verification, window, output):
    previous, earlier, refs = _load_inputs(verification, window, output / "comparison.json")
    rows = _measure_deals(DEALS, window, output)
    pooled = previous + rows
    return {
        "inputs": refs, "deals": DEALS, "prior_archived_deals_verified": earlier,
        "settings": SETTINGS,
        "cases": rows, "summary": _summary(rows), "pooled_deals": [row["seed"] for row in pooled],
        "pooled_summary": _summary(pooled),
    }


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 5701–5750 confirmation")
    parser.add_argument("--window-verification", required=True, type=Path, help="verified fusion window used by autoplay")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.window_verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"fusion CLI holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
