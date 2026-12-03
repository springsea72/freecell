"""Compare two and three frozen finalists on the observed deals 8101–8350."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_paused_route_window_holdout as windows
from benchmarks import compare_routed_budget_split_holdout as recent_budget
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_two_finalist_score_gate_holdout as latest
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import ADVANCE, PROBE_DEPTH, search_opening_probes
from solver import solve


CONTROL, CANDIDATE = "two_finalists", "three_finalists"
BUDGETS = dict.fromkeys((CONTROL, CANDIDATE), FIRST_STAGE_NODES)
DEALS = splits.DEALS + recent_budget.DEALS + windows.DEALS + latest.DEALS
RESERVED = latest.RESERVED
THREE = partial(search_opening_probes, advance=ADVANCE + 1)
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "advance": {CONTROL: ADVANCE, CANDIDATE: ADVANCE + 1},
            "full_probe_caps": {CONTROL: 1080, CANDIDATE: 1050}, "candidate_finalist_check": "fixed_search_at_candidate_cap"}


def _inputs(verification, target):
    summary_key = "summary_independently_recounted"
    source, newest, newest_refs = _archive(verification, target, summary_key=summary_key)
    previous, observed, recent = ("previous_holdout", "observed_budget_splits", "recent_budget_holdout")
    earlier = _linked_archive(source, newest["inputs"][previous], target, summary_key=summary_key)
    gate_proof = read_file_reference(source, newest["inputs"]["gate_calibration"]["verification"])[0]
    earlier_proof = read_file_reference(source, newest["inputs"][previous]["verification"])[0]
    routing, _, _, latest_refs, count, data_splits = latest._inputs(gate_proof, earlier_proof, source)
    if (newest["inputs"] != latest_refs or newest["historical_deals_isolated"] != count or newest["splits"] != data_splits):
        raise ValueError("the most recent cohort differs from its verified model inputs and splits")
    cohorts = [(name, _linked_archive(earlier[0], earlier[1]["inputs"][name], target, summary_key=summary_key))
               for name in (observed, recent)]
    cohorts.extend(((previous, earlier), ("gate_holdout", (source, newest, newest_refs))))
    rules = ((splits.DEALS, recent_budget.DEALS, splits.SETTINGS, splits.CONTROL),
             (recent_budget.DEALS, windows.DEALS, recent_budget.SETTINGS, recent_budget.CONTROL),
             (windows.DEALS, latest.DEALS, windows.SETTINGS, windows.CONTROL),
             (latest.DEALS, RESERVED, latest.SETTINGS, latest.CONTROL))
    refs, cases = {}, []
    for (name, (archive, report, evidence)), (deals, reserved, settings, method) in zip(cohorts, rules, strict=True):
        proof = json.loads(read_file_reference(target, evidence["verification"])[1])
        rows = report["cases"]
        if (report["settings"] != settings or report["deals"] != deals or [row["seed"] for row in rows] != deals
                or report["reserved_validation_deals"] != reserved or proof["byte_identical_reproduction"] is not True
                or proof["reservation_disjointness_verified"] is not True
                or proof["terminal_configurations_reproduced"] != len(deals) * (3 if name == observed else 2)):
            raise ValueError("an observed cohort differs from its verified current-window controls")
        refs[name] = evidence
        cases.extend((archive, row["seed"], row["methods"][method]) for row in rows)
    if [seed for _, seed, _ in cases] != DEALS or set(DEALS).intersection(RESERVED):
        raise ValueError("the observed cohorts are incomplete or overlap the reservation")
    return routing, cases, refs


def _candidate_finalists(board, trial):
    outcome = trial["outcome"]
    if outcome["opening_probe_phase"] != "continuation":
        return []
    cap = outcome["selected_opening_nodes"]
    legal = board.generate_legal_moves()
    results = []
    for probe in trial["probes"]["second_attempts"]:
        index = probe["opening_index"]
        child = board.clone()
        if not child.apply_move(legal[index - 1]):
            raise ValueError("a promoted coordinate no longer denotes a legal opening")
        result = solve(child, cap, PROBE_DEPTH, collapse_symmetries=True)
        results.append({"opening_index": index, "cap": cap, "solved": result.solved,
                        "expanded_nodes": result.expanded_nodes, "reason": result.reason})
    chosen = next(row for row in results if row["opening_index"] == trial["probes"]["selected_index"])
    if any(chosen[key] != outcome[key] for key in ("solved", "expanded_nodes", "reason")):
        raise ValueError("the selected queue differs from its independent fixed-budget result")
    return results


def _case(source, seed, archived, routing, output):
    control, paths = dict(archived), []
    if archived["outcome"]["solved"]:
        path, data = read_file_reference(source, archived["winning_path"])
        control["winning_path"] = _reference(path, data, output / "comparison.json")
        paths.append((json.loads(data)["moves"], control["winning_path"]))
    candidate, finalists = control, []
    if control["route"] == "model_branch":
        board = FreeCellGame(seed=seed)
        candidate, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=THREE)
        if candidate["route"] != "model_branch":
            raise ValueError("changing the number of finalists changed the archived route")
        finalists = _candidate_finalists(board, candidate)
        if result.solved:
            splits._record_path(output, seed, CANDIDATE, candidate, result, opening, paths)
    return {"seed": seed, "methods": {CONTROL: control, CANDIDATE: candidate}, "candidate_finalists": finalists}


def _summary(rows):
    model, changed, missed = [], [], []
    for row in rows:
        control, candidate = (row["methods"][key] for key in BUDGETS)
        if any(control[key] != candidate[key] for key in ("route", "first_stage", "first_stage_expanded_nodes")):
            raise ValueError("changing the finalist count changed the route or first stage")
        if control["route"] != "model_branch":
            if control != candidate or row["candidate_finalists"]:
                raise ValueError("finalist allocation changed a deal outside the model branch")
            continue
        model.append(row["seed"])
        base, extra = (trial["probes"] for trial in (control, candidate))
        shared_second = [{k: v for k, v in probe.items() if k != "score"} for probe in base["second_attempts"]]
        if (base["shortlist"] != extra["shortlist"] or base["first_attempts"] != extra["first_attempts"]
                or shared_second != [{k: v for k, v in probe.items() if k != "score"}
                                     for probe in extra["second_attempts"][:len(shared_second)]]):
            raise ValueError("the shortlisted queues or shared probes changed")
        for method, trial in ((CONTROL, control), (CANDIDATE, candidate)):
            outcome = trial["outcome"]
            if (outcome["opening_probe_phase"] == "continuation" and len(trial["probes"]["second_attempts"]) == SETTINGS["advance"][method]
                    and outcome["selected_opening_nodes"] != SETTINGS["full_probe_caps"][method]):
                raise ValueError("the selected queue received a different continuation cap")
        if base["selected_index"] != extra["selected_index"]:
            changed.append(row["seed"])
        if not candidate["outcome"]["solved"] and any(entry["solved"] for entry in row["candidate_finalists"]):
            missed.append(row["seed"])
    return {**splits._summary(rows, splits=BUDGETS, control=CONTROL), "model_branch_seeds": model,
            "changed_opening_seeds": changed, "reachable_unselected_candidate_seeds": missed}


def run(verification, output):
    output = output.resolve()
    routing, cases, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, seed, control in cases:
        rows.append(_case(source, seed, control, routing, output))
        if len(rows) % 50 == 0:
            print(f"compared {len(rows)}/{len(cases)} observed deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical finalist-count comparisons")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["gate_holdout"]["verification"])[0]
    routing, cases, refs = _inputs(proof, comparison)
    rows = report["cases"]
    summary = _summary(rows)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != summary):
        raise ValueError("the archived inputs, reservation or paired summary changed")
    local_traces = set()
    for (source, seed, archived), row in zip(cases, rows, strict=True):
        if row["seed"] != seed or set(row["methods"]) != set(BUDGETS):
            raise ValueError("the comparison changed the archived cohort")
        board = FreeCellGame(seed=seed)
        control = row["methods"][CONTROL]
        expected = dict(archived)
        if archived["outcome"]["solved"]:
            expected["winning_path"] = _reference(*read_file_reference(source, archived["winning_path"]), comparison)
        if control != expected:
            raise ValueError("the baseline differs from the observed CLI control")
        methods = (CONTROL, CANDIDATE) if control["route"] == "model_branch" else (CONTROL,)
        for method in methods:
            trial = row["methods"][method]
            run_probes = THREE if method == CANDIDATE else search_opening_probes
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=run_probes,
                                                  advance=SETTINGS["advance"][method])
            if method == CANDIDATE and row["candidate_finalists"] != _candidate_finalists(board, trial):
                raise ValueError("the other promoted queues did not reproduce")
            if not result.solved:
                if "winning_path" in trial:
                    raise ValueError("an unsuccessful trial published a winning path")
                continue
            path, data = read_file_reference(comparison, trial["winning_path"])
            if json.loads(data)["moves"] != splits._path_moves(result, opening):
                raise ValueError("the winning move list did not reproduce")
            if trial["winning_path"] == control.get("winning_path"):
                continue
            relative = Path("traces") / f"seed_{seed:06d}" / f"{method}.json"
            duplicate = reproduction.parent / relative
            if path.resolve() != (comparison.parent / relative).resolve() or same_file_path(path, duplicate) or data != duplicate.read_bytes():
                raise ValueError("an independently produced candidate trace differs")
            outcome = trial["outcome"]
            _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
            local_traces.add(relative)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != local_traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the candidate trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "observed_controls_reproduced": len(DEALS), "three_finalist_trials_reproduced": len(summary["model_branch_seeds"]),
            "candidate_fixed_searches_reproduced": sum(len(row["candidate_finalists"]) for row in rows),
            "new_winning_traces_exact_replayed": len(local_traces), "byte_identical_files": len(local_traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 8301–8350 terminal holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"routed three-finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
