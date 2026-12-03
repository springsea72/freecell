"""Test later pauses for the retained pair of opening finalists at equal total budget."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_initial_budget_splits as splits
from benchmarks import compare_routed_preserved_leader_heads as promotion
from benchmarks import compare_routed_refreshed_opening_heads as prior
from benchmarks import compare_routed_updated_head_rules as pairs
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_routed_head_agreement import _winning_references
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FIRST_STAGE_NODES, FALLBACK_NODES
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES, paused_opening_node
from solver import solve, solve_with_continuation


CONTROL = prior.CONTROL
PROBES = (60, 65)
OBSERVATIONS = (SECOND_PROBE_NODES, *PROBES)
CAPS = {probe: FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - ADVANCE) * FIRST_PROBE_NODES - (ADVANCE - 1) * probe for probe in PROBES}
METHODS = {f"{head}_{probe}": (head, probe) for probe in PROBES for head in ("frozen", "updated")}
BUDGETS = dict.fromkeys((CONTROL, *METHODS), FIRST_STAGE_NODES)
SETTINGS = {**splits.SETTINGS, "first_stage_nodes": BUDGETS, "observed_pause_limits": list(OBSERVATIONS),
            "promotion": "frozen_leader_plus_updated_partner", "probe_nodes": {name: [FIRST_PROBE_NODES, probe] for name, (_, probe) in METHODS.items()},
            "finalist_caps": {name: CAPS[probe] for name, (_, probe) in METHODS.items()}, "updated_final_coefficients_from_probe": SECOND_PROBE_NODES,
            "qualify": pairs.SETTINGS["qualify"]}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key=prior.SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    proof, _ = read_file_reference(source, report["inputs"]["observed_comparison"]["verification"])
    original, routing, model, earlier, unchanged, overlap, refs = pairs._inputs(proof, source)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != pairs.SETTINGS or report["source_deals"] != prior.DEALS
            or report["deals"] != [row["seed"] for row in earlier] or report["deals"] != [row["seed"] for row in rows]
            or report["later_observed_deals"] != prior.REVIEW or report["reserved_validation_deals"] != prior.RESERVED
            or report["updated_fit_overlap"] != overlap or report["summary"] != pairs._summarize(rows, unchanged)
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["frozen_model_controls_reproduced"] != len(rows) or receipt["archived_top_two_trials_matched"] != len(rows)
            or receipt["updated_rule_configurations_reproduced"] != len(rows) * len(pairs.RULES)
            or receipt["observed_updated_fit_overlap_verified"] != len(overlap)):
        raise ValueError("expected the verified cross comparison on the observed model branches")
    for prev, row in zip(earlier, rows, strict=True):
        if (row["used_in_updated_fit"] is not (row["seed"] in overlap)
                or row["methods"][CONTROL] != promotion._reference_control(original, prev["methods"][CONTROL], source)):
            raise ValueError("an observed baseline or fitting label changed")
        pairs._check_archived_update(prev, row)
    return source, routing, model, rows, unchanged, overlap, {"promotion_comparison": evidence}


def _search(model, method, measured):
    head, probe = METHODS[method]
    final = promotion.LEARNED_FINAL if head == "updated" else promotion.FROZEN_FINAL
    return partial(promotion._search(model, final, measured), second_probe_nodes=probe)


def _children(board, indices):
    legal = board.generate_legal_moves()
    children = {}
    for index in indices:
        child, move = board.clone(), legal[index - 1]
        if not child.apply_move(move):
            raise ValueError("the archived opening is no longer legal")
        children[index] = child, move
    return children


def _known_wins(source, previous):
    paths = {}
    for trial in previous["methods"].values():
        if trial["outcome"]["solved"]:
            index = trial["probes"]["selected_index"]
            _, data = read_file_reference(source, trial["winning_path"])
            moves = json.loads(data)["moves"]
            if paths.setdefault(index, moves) != moves:
                raise ValueError("the prior configurations disagree on an opening's winning path")
    return paths


def _pauses(children, indices, model, *, independent, probe_limits=OBSERVATIONS, finalist_readout=None):
    value, torch, heads = model
    observations = {str(probe): [] for probe in probe_limits}
    pending = {probe: [] for probe in probe_limits}
    for index in indices:
        child, _ = children[index]
        snapshots = []
        options = {"on_pause": snapshots.append, "pause_frontier_limit": 1}
        result, queue = solve_with_continuation(child, FIRST_PROBE_NODES, PROBE_DEPTH, collapse_symmetries=True, **options)
        for probe in probe_limits:
            snapshots.clear()
            if independent:
                result, _ = solve_with_continuation(child, probe, PROBE_DEPTH, collapse_symmetries=True, **options)
            elif queue is not None:
                result = queue.resume(probe, **options)
                if not snapshots:
                    queue = None
            state, source = paused_opening_node(result, snapshots)
            record = {"opening_index": index, "reason": result.reason, "pause_source": source, "expanded_nodes": result.expanded_nodes,
                      "generated_nodes": result.generated_nodes, "frozen": None, "updated": None}
            observations[str(probe)].append(record)
            if state is not None:
                pending[probe].append((record, state))
    for batch in pending.values():
        states = [state for _, state in batch]
        frozen = score_pending_openings(states, value, torch)
        updated = score_pending_openings_with_readout(states, value, torch, heads[str(SECOND_PROBE_NODES)])
        for (record, _), first, second in zip(batch, frozen, updated, strict=True):
            record["frozen"], record["updated"] = first, second
        if finalist_readout is not None:
            scores = score_pending_openings_with_readout(states, value, torch, finalist_readout)
            for (record, _), score in zip(batch, scores, strict=True):
                record["learned"] = score
    return observations


def _outcomes(children, known):
    rows = {}
    for probe, cap in CAPS.items():
        outcomes = {}
        for index, (child, move) in children.items():
            result = solve(child, cap, PROBE_DEPTH, collapse_symmetries=True)
            outcomes[str(index)] = {"solved": result.solved, "reason": result.reason, "expanded_nodes": result.expanded_nodes,
                                    "generated_nodes": result.generated_nodes,
                                    "archived_path_matched": None if index not in known else known[index] == splits._path_moves(result, move)}
        rows[str(probe)] = outcomes
    return rows


def _diagnostics(source, previous, board, model, *, independent=False):
    paired = previous["methods"][pairs.KEEP_LEADER]["probes"]["second_attempts"]
    indices = [entry["opening_index"] for entry in paired]
    known = _known_wins(source, previous)
    children = _children(board, sorted(set(indices) | set(known)))
    observations = _pauses(children, indices, model, independent=independent)
    for pause, old in zip(observations[str(SECOND_PROBE_NODES)], paired, strict=True):
        if any(pause[key] != old[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")) or pause["updated"] != old["score"]:
            raise ValueError(f"deal {previous['seed']}: the intermediate 50-node pause differs from the verified branch")
    return {"pauses": observations, "fixed_cap_outcomes": _outcomes(children, known), "known_winning_indices": sorted(known)}


def _case(source, previous, routing, model, output):
    seed = previous["seed"]
    target = output / "comparison.json"
    control = promotion._reference_control(source, previous["methods"][CONTROL], target)
    board = FreeCellGame(seed=seed)
    diagnostics = _diagnostics(source, previous, board, model)
    methods = {CONTROL: control}
    paths = _winning_references(source, previous, target)
    for method in METHODS:
        measured = {}
        trial, result, opening = splits._trial(board, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured))
        if pairs._opening_scores(trial, measured) != previous["updated_20"]:
            raise ValueError(f"deal {seed}: the longer second probe changed its first-stage scoring")
        if result.solved:
            splits._record_path(output, seed, method, trial, result, opening, paths)
        methods[method] = trial
    return {"seed": seed, "used_in_updated_fit": previous["used_in_updated_fit"], "methods": methods, **diagnostics}


def _check_trial(control, trial, observations, fixed, head, probe):
    probes, outcome = trial["probes"], trial["outcome"]
    check_fields = ("route", "first_stage", "first_stage_expanded_nodes")
    final_fields = ("solved", "reason", "expanded_nodes", "generated_nodes")
    phase = outcome["opening_probe_phase"]
    score_used = phase not in ("first_probe_win", "second_probe_win")
    expected = [{"score": item[head] if score_used else None,
                 **{key: item[key] for key in ("opening_index", "reason", "pause_source", "expanded_nodes")}} for item in observations]
    if phase == "second_probe_win":
        expected = expected[:len(probes["second_attempts"])]
    if (any(control[key] != trial[key] for key in check_fields)
            or any(probes[key] != control["probes"][key] for key in ("shortlist", "first_attempts")) or probes["second_attempts"] != expected):
        raise ValueError("the extended trial changed routing, candidates or probe observations")
    if phase == "continuation":
        order = {index: position for position, index in enumerate(probes["shortlist"])}
        leader = min((item for item in expected if item["score"] is not None),
                     key=lambda item: (-item["score"], order[item["opening_index"]]))["opening_index"]
        if (probes["selected_index"] != leader or outcome["node_limit"] != CAPS[probe]
                or any(outcome[key] != fixed[str(leader)][key] for key in final_fields)):
            raise ValueError("the terminal choice or outcome differs from the expected fixed-cap search")


def _summarize(rows, unchanged):
    coverage = {str(probe): {"known_wins_matched": [], "known_wins_changed": [], "deals_with_a_winning_finalist": []} for probe in PROBES}
    for row in rows:
        seed, methods = row["seed"], row["methods"]
        if set(methods) != set(BUDGETS):
            raise ValueError("the later-pause comparison is missing a method")
        for method, (head, probe) in METHODS.items():
            key = str(probe)
            _check_trial(methods[CONTROL], methods[method], row["pauses"][key], row["fixed_cap_outcomes"][key], head, probe)
        for key, stats in coverage.items():
            fixed = row["fixed_cap_outcomes"][key]
            for index in row["known_winning_indices"]:
                field = "known_wins_matched" if fixed[str(index)]["archived_path_matched"] else "known_wins_changed"
                stats[field].append([seed, index])
            if any(fixed[str(pause["opening_index"])]["solved"] for pause in row["pauses"][key]):
                stats["deals_with_a_winning_finalist"].append(seed)
    cohort = sorted([*rows, *({**row, "methods": dict.fromkeys(BUDGETS, row["methods"][CONTROL])} for row in unchanged)],
                    key=lambda row: row["seed"])
    whole = splits._summary(cohort, splits=BUDGETS, control=CONTROL)
    outside = splits._summary([row for row in cohort if not row["used_in_updated_fit"]], splits=BUDGETS, control=CONTROL)
    fitted = splits._summary([row for row in rows if row["used_in_updated_fit"]], splits=BUDGETS, control=CONTROL)
    later = splits._summary([row for row in cohort if row["seed"] in prior.REVIEW], splits=BUDGETS, control=CONTROL)
    eligible = [method for method in METHODS if not whole["pairs_vs_control"][method]["control_only"]
                and outside["pairs_vs_control"][method]["candidate_only"]]
    return {"coverage": coverage, "whole_observed_cohort": whole, "observed_outside_updated_fit": outside,
            "updated_fit_subset": fitted, "later_observed_review": later, "qualifies_for_followup": eligible}


def run(verification, output):
    source, routing, model, cases, unchanged, overlap, refs = _inputs(verification, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for previous in cases:
        rows.append(_case(source, previous, routing, model, output))
        if len(rows) % 10 == 0:
            print(f"compared later finalist pauses on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": prior.DEALS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": prior.RESERVED, "updated_fit_overlap": overlap, "cases": rows, "summary": _summarize(rows, unchanged)}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected two byte-identical independent later-pause comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["promotion_comparison"]["verification"])
    source, routing, model, cases, unchanged, overlap, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["source_deals"] != prior.DEALS
            or report["deals"] != [row["seed"] for row in cases] or report["reserved_validation_deals"] != prior.RESERVED
            or report["updated_fit_overlap"] != overlap or report["summary"] != _summarize(rows, unchanged)):
        raise ValueError("the later-pause settings, cohort or summary differ")
    traces, observed_pauses, fixed_outcomes = set(), 0, 0
    for position, (previous, row) in enumerate(zip(cases, rows, strict=True), 1):
        seed, methods = row["seed"], row["methods"]
        control = methods[CONTROL]
        if (seed != previous["seed"] or row["used_in_updated_fit"] is not (seed in overlap)
                or control != promotion._reference_control(source, previous["methods"][CONTROL], comparison)):
            raise ValueError(f"deal {seed}: the control or fitting membership differs from the verified source")
        board = FreeCellGame(seed=seed)
        diagnostics = _diagnostics(source, previous, board, model, independent=True)
        if any(row[key] != value for key, value in diagnostics.items()):
            raise ValueError(f"deal {seed}: independent probe or cap outcomes differ from the reported results")
        observed_pauses += sum(map(len, diagnostics["pauses"].values()))
        fixed_outcomes += sum(map(len, diagnostics["fixed_cap_outcomes"].values()))
        promoted = [pause["opening_index"] for pause in row["pauses"][str(SECOND_PROBE_NODES)]]
        for method, (_, probe) in METHODS.items():
            trial, measured = methods[method], {}
            result, opening = splits._audit_trial(board, trial, routing, FIRST_STAGE_NODES, run_probes=_search(model, method, measured),
                                                   promoted_opening_indices=promoted, second_probe_nodes=probe)
            if pairs._opening_scores(trial, measured) != previous["updated_20"]:
                raise ValueError(f"deal {seed}: updated promotion scores did not reproduce")
            prior._audit_winner(comparison, reproduction, seed, trial, result, opening, traces, methods=METHODS)
        if position % 10 == 0:
            print(f"independently audited {position}/{len(cases)} later-pause branches", file=sys.stderr, flush=True)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the independent winning-trace inventories differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "live_configurations_reproduced": len(rows) * len(METHODS), "archived_model_controls_matched": len(rows),
            "independent_probe_observations_matched": observed_pauses, "fixed_cap_outcomes_reproduced": fixed_outcomes,
            "new_winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified promotion and terminal cross comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    comparison = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, run(args.verification, output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"later finalist pause comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
