"""Keep two finalists and test substituting the original shortlist leader."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_three_finalists as observed
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES
from opening_probe_search import ADVANCE, search_opening_probes


CONTROL, SUBSTITUTE, PREFER = observed.CONTROL, "substitute_original_leader", "prefer_substituted_original_leader"
METHODS = (CONTROL, SUBSTITUTE, PREFER)
BUDGETS = dict.fromkeys(METHODS, FIRST_STAGE_NODES)
DEALS, RESERVED = observed.DEALS, observed.RESERVED
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "finalist_cap": 1080,
            "substitute_if_original_leader_rank": 3, "replace_first_probe_rank": 2,
            "final_choice": {CONTROL: "frozen", SUBSTITUTE: "frozen", PREFER: "substituted_if_pending_else_frozen"},
            "advance_to_followup": "at_least_one_added_win_and_no_lost_wins"}


def _search(boards, raw_score, *, prefer_inserted, **options):
    inserted = None

    def promote(ranked, advance):
        nonlocal inserted
        if advance == ADVANCE and len(ranked) > ADVANCE and ranked[ADVANCE].position == 0:
            inserted = ranked[ADVANCE].position
            return ranked[0], ranked[ADVANCE]
        return ranked[:advance]

    def prefer(_first):
        return inserted

    return search_opening_probes(boards, raw_score, promote_finalists=promote,
                                 preferred_finalist=prefer if prefer_inserted else None, **options)


SEARCHES = {SUBSTITUTE: partial(_search, prefer_inserted=False), PREFER: partial(_search, prefer_inserted=True)}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    prior = read_file_reference(source, report["inputs"]["gate_holdout"]["verification"])[0]
    routing, cases, refs = observed._inputs(prior, source)
    summary = observed._summary(report["cases"])
    if (report["inputs"] != refs or report["settings"] != observed.SETTINGS or report["deals"] != DEALS
            or [row["seed"] for row in report["cases"]] != DEALS or report["reserved_validation_deals"] != RESERVED
            or report["summary"] != summary or receipt["byte_identical_reproduction"] is not True
            or receipt["reservation_disjointness_verified"] is not True or receipt["observed_controls_reproduced"] != len(cases)
            or receipt["three_finalist_trials_reproduced"] != len(summary["model_branch_seeds"])):
        raise ValueError("expected the verified comparison of two and three finalists and its reserved cohort")
    return source, routing, report["cases"], {"finalist_count_comparison": evidence}


def _substitution(control):
    if control["route"] != "model_branch":
        return None
    probes = control["probes"]
    if control["outcome"]["opening_probe_phase"] == "first_probe_win":
        return None
    order = {index: rank for rank, index in enumerate(probes["shortlist"])}
    pending = sorted((probe for probe in probes["first_attempts"] if probe["score"] is not None),
                     key=lambda probe: (-probe["score"], order[probe["opening_index"]]))
    if len(pending) <= ADVANCE or pending[ADVANCE]["opening_index"] != probes["shortlist"][0]:
        return None
    first, replaced, original = (probe["opening_index"] for probe in pending[:ADVANCE + 1])
    return {"promoted": [first, original], "replaced": replaced, "inserted": original}


def _control(source, archived, target):
    arm = dict(archived["methods"][observed.CONTROL])
    if arm["outcome"]["solved"]:
        arm["winning_path"] = _reference(*read_file_reference(source, arm["winning_path"]), target)
    return arm


def _case(source, archived, routing, output):
    seed = archived["seed"]
    target = output / "comparison.json"
    control = _control(source, archived, target)
    substitution = _substitution(control)
    methods = dict.fromkeys(METHODS, control)
    if substitution is not None:
        paths = []
        if control["outcome"]["solved"]:
            _, data = read_file_reference(target, control["winning_path"])
            paths.append((json.loads(data)["moves"], control["winning_path"]))
        board = FreeCellGame(seed=seed)
        for method, search in SEARCHES.items():
            trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=search)
            if result.solved:
                splits._record_path(output, seed, method, trial, result, opening, paths)
            methods[method] = trial
    return {"seed": seed, "swap": substitution, "methods": methods}


def _check_substitution(control, trial, swap):
    probes, base = trial["probes"], control["probes"]
    promoted = [probe["opening_index"] for probe in probes["second_attempts"]]
    phase = trial["outcome"]["opening_probe_phase"]
    expected = swap["promoted"][:len(promoted)] if phase == "second_probe_win" else swap["promoted"]
    if (any(trial[key] != control[key] for key in ("route", "first_stage", "first_stage_expanded_nodes"))
            or probes["shortlist"] != base["shortlist"] or probes["first_attempts"] != base["first_attempts"]
            or expected != promoted or (phase == "continuation" and trial["outcome"]["node_limit"] != SETTINGS["finalist_cap"])):
        raise ValueError("the swap changed the shortlist, first probes, route or budget")


def _summary(rows):
    substitutions = []
    selections = {name: [] for name in SEARCHES}
    for row in rows:
        control, substitute, prefer = (row["methods"][method] for method in METHODS)
        swap = _substitution(control)
        if row["swap"] != swap:
            raise ValueError("the trial does not match the rule for a pending third-ranked original leader")
        if swap is None:
            if control != substitute or control != prefer:
                raise ValueError("a candidate changed the outcome of a deal with no replacement")
            continue
        substitutions.append(row["seed"])
        for method, trial in ((SUBSTITUTE, substitute), (PREFER, prefer)):
            _check_substitution(control, trial, swap)
            if trial["probes"]["selected_index"] != control["probes"]["selected_index"]:
                selections[method].append(row["seed"])
        if substitute["probes"]["second_attempts"] != prefer["probes"]["second_attempts"]:
            raise ValueError("the final preference changed which queues were probed")
    summary = splits._summary(rows, splits=BUDGETS, control=CONTROL)
    pair = summary["pairs_vs_control"]
    wins = summary["methods"]
    preference = _paired(set(wins[PREFER]["winning_seeds"]), set(wins[SUBSTITUTE]["winning_seeds"]))
    return {**summary, "substitution_seeds": substitutions, "changed_opening_seeds": selections,
            "preference_vs_substitution": preference,
            "followup_candidates": [method for method in SEARCHES if pair[method]["candidate_only"] and not pair[method]["control_only"]]}


def run(verification, output):
    output = output.resolve()
    source, routing, archived, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = [_case(source, row, routing, output) for row in archived]
    return {"inputs": refs, "settings": SETTINGS, "deals": DEALS, "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical original-leader comparisons")
    report = json.loads(raw)
    proof = read_file_reference(comparison, report["inputs"]["finalist_count_comparison"]["verification"])[0]
    source, routing, archived, refs = _inputs(proof, comparison)
    summary = _summary(report["cases"])
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["summary"] != summary):
        raise ValueError("the original-leader range, references or summary changed")
    traces, replayed, branches = set(), 0, 0
    for previous, row in zip(archived, report["cases"], strict=True):
        seed, control = previous["seed"], row["methods"][CONTROL]
        if row["seed"] != seed or set(row["methods"]) != set(METHODS) or control != _control(source, previous, comparison):
            raise ValueError("a baseline differs from the verified result")
        if control["route"] != "model_branch":
            continue
        board = FreeCellGame(seed=seed)
        splits._audit_trial(board, control, routing, FIRST_STAGE_NODES)
        branches += 1
        swap = row["swap"]
        for method, search in SEARCHES.items():
            trial = row["methods"][method]
            preference = swap["inserted"] if swap is not None and method == PREFER else None
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=search,
                                                  promoted_opening_indices=swap["promoted"] if swap is not None else None,
                                                  preferred_opening_index=preference)
            replayed += 1
            if not result.solved:
                if "winning_path" in trial:
                    raise ValueError("an unsuccessful configuration published a winning path")
                continue
            path, data = read_file_reference(comparison, trial["winning_path"])
            if json.loads(data)["moves"] != splits._path_moves(result, opening):
                raise ValueError("the winning path changed in the independent search")
            if trial["winning_path"] == control.get("winning_path"):
                continue
            relative = path.resolve().relative_to(comparison.parent.resolve())
            allowed = {Path("traces") / f"seed_{seed:06d}" / f"{name}.json" for name in SEARCHES}
            copy = reproduction.parent / relative
            if relative not in allowed or same_file_path(path, copy) or data != copy.read_bytes():
                raise ValueError("the reproduced trace path or original bytes differ")
            if relative not in traces:
                outcome = trial["outcome"]
                _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
                traces.add(relative)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the exact-replay trace inventory differs")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "archived_controls_matched": len(DEALS), "model_controls_reproduced": branches, "candidate_trials_reproduced": replayed,
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified two- and three-finalist comparison")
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
        print(f"routed original-leader comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
