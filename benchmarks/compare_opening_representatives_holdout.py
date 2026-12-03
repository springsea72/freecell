"""Pair two opening representatives and two first scores on reserved deals."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_opening_class_representatives as history
from benchmarks.analyze_matched_finalist_readout_successors import RESERVED as DEALS
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import SEARCH_COUNT_FIELDS, _replay_winner
from benchmarks.compare_matched_opening_finalist_holdout import _capture_candidate, _outcome, _probes
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, METHODS, _case, _diagnose_branch, _references
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_fusion import opening_class_ranks, opening_probe_candidates
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, search_opening_probes
from solver import FoundationStats, solve
from trace_io import move_to_dict


CANDIDATES = {method: f"legal_{method}" for method in METHODS}
ARMS = (*METHODS, *CANDIDATES.values())
NEXT_DEALS = list(range(7751, 7801))
RESERVED_DEALS = list(range(7801, 7851))
SUMMARY_KEY = "summary_independently_recounted"
SETTINGS = {**history.SETTINGS, "representatives": ["current", "legal_order"], "first_stage_nodes": FIRST_STAGE_NODES,
            "tail_expansions": FUSION_TAIL_EXPANSIONS, "retry_options": []}


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    receipt = json.loads(verification.read_bytes())
    proofs = {name: read_file_reference(source, report["inputs"][name]["verification"])[0] for name in history.SOURCES}
    cases, routing, refs = history._inputs(proofs, source)
    seeds = [row["seed"] for _, row in cases]
    if (report["inputs"] != refs or report["settings"] != history.SETTINGS or report["deals"] != seeds
            or [row["seed"] for row in report["cases"]] != seeds or report["reserved_validation_deals"] != DEALS
            or report["summary"] != history._summarize(report["cases"], cases)
            or receipt["case_count"] != len(cases) or receipt["setting_arms_checked"] != len(seeds) * len(METHODS) * len(history.POLICIES)
            or receipt["terminal_baselines_checked"] != len(seeds) * len(METHODS) or receipt["reservation_disjointness_verified"] is not True):
        raise ValueError("expected the verified historical representative comparison and its reserved deals")
    scan, payload = read_file_reference(source, refs["finalist_scan"]["report"])
    scan_links = json.loads(payload)["inputs"]
    terminal, payload = read_file_reference(scan, scan_links["readout_replication"]["report"])
    latest = json.loads(payload)
    model_refs = {key: _references(scan, scan_links[key], target)
                  for key in ("window", "fit", "frozen_manifest")}
    count, splits = _replication_plan(target, model_refs, latest["splits"], latest["historical_deals_isolated"], latest["deals"], DEALS)
    _replication_plan(target, model_refs, splits, count, DEALS, NEXT_DEALS)
    if set(seeds).intersection(DEALS + NEXT_DEALS) or count != 3950:
        raise ValueError("the holdout or next reservation overlaps historical evidence")
    window, _ = read_file_reference(target, model_refs["window"])
    fit, _ = read_file_reference(target, model_refs["fit"])
    return window, fit, dict(zip(METHODS, routing, strict=True)), count, splits, {
        "historical_representatives": evidence, "previous_holdout": _reference(terminal, payload, target), **model_refs,
    }


def _picks(board, models):
    legal = board.generate_legal_moves()
    children, groups, _, action, _ = opening_class_ranks(board, legal, *models)
    current = opening_probe_candidates(board, *models)
    classes = [choice.symmetry_class for choice in current]
    if len(classes) != OPENING_CANDIDATE_LIMIT or len(set(classes)) != len(classes):
        raise ValueError("expected eight distinct production candidates")
    early = [groups.index(group) for group in classes]
    choices = [replace(choice, index=index + 1, move=legal[index], board=children[index])
               for choice, index in zip(current, early, strict=True)]
    return choices, {"classes": classes, "current": [choice.index for choice in current],
                     "legal_order": [choice.index for choice in choices], "frozen_action": [action[group][1] for group in classes]}


def _case_with_representatives(seed, window, fit, routing, output, scratch):
    row = _case(seed, window, fit, output, scratch)
    for method, candidate in CANDIDATES.items():
        picked = []

        def choose(board, *models):
            choices, identities = _picks(board, models)
            picked.append(identities)
            return choices

        live, captured = _capture_candidate(FreeCellGame(seed=seed), routing[method], search_opening_probes, get_choices=choose)
        row["methods"][candidate] = _outcome(row, live, output, scratch, method=candidate)
        if captured is None:
            continue
        choices, search = captured
        identities, = picked
        trial = {"first_attempts": _probes(choices, search.first), "second_attempts": _probes(choices, search.second),
                 "selected_index": None if search.chosen is None else choices[search.chosen].index}
        if "diagnostics" not in row:
            controls = _diagnose_branch(row, routing, output / "comparison.json")
            if controls["shortlist"] != identities["current"]:
                raise ValueError("the candidate changed the underlying production shortlist")
            row["diagnostics"] = {**identities, "first_stage_expanded_nodes": live.first.expanded_nodes, "trials": controls["methods"]}
        details = row["diagnostics"]
        if (any(details[key] != value for key, value in identities.items()) or
                details["first_stage_expanded_nodes"] != live.first.expanded_nodes):
            raise ValueError("the first scorer changed the candidate list or the initial stage")
        details["trials"][candidate] = trial
    return row


def _summary(rows):
    methods, pairs = {}, {}
    branches = [row for row in rows if row["route"] == "model_branch"]
    for arm in ARMS:
        wins = [row["seed"] for row in rows if row["methods"][arm]["solved"]]
        methods[arm] = {"solved": len(wins), "winning_seeds": wins,
                        "total_expanded_nodes": sum(row["methods"][arm]["total_expanded_nodes"] for row in rows)}
    for control, candidate in CANDIDATES.items():
        a, b = (methods[name] for name in (candidate, control))
        changed_coords, changed_classes, changed_selections = [], [], []
        for row in branches:
            details = row["diagnostics"]
            trials = details["trials"]
            old, new = ([p["opening_index"] for p in trials[arm]["second_attempts"]] for arm in (control, candidate))
            old_classes = {index: group for index, group in zip(details["current"], details["classes"], strict=True)}
            new_classes = {index: group for index, group in zip(details["legal_order"], details["classes"], strict=True)}
            if old != new:
                changed_coords.append(row["seed"])
            if [old_classes[i] for i in old] != [new_classes[i] for i in new]:
                changed_classes.append(row["seed"])
            if trials[control]["selected_index"] != trials[candidate]["selected_index"]:
                changed_selections.append(row["seed"])
        pairs[candidate] = {**_paired(set(a["winning_seeds"]), set(b["winning_seeds"])),
                            "added_wins": sorted(set(a["winning_seeds"]) - set(b["winning_seeds"])),
                            "lost_wins": sorted(set(b["winning_seeds"]) - set(a["winning_seeds"])),
                            "expanded_nodes_delta": a["total_expanded_nodes"] - b["total_expanded_nodes"],
                            "changed_promoted_coordinates": changed_coords, "changed_promoted_classes": changed_classes,
                            "changed_selected_coordinates": changed_selections}
    return {"methods": methods, "pairs": pairs, "routes": dict(Counter(row["route"] for row in rows)),
            "model_branch_seeds": [row["seed"] for row in branches],
            "action_and_legal_disagreement_seeds": [row["seed"] for row in branches
                                                    if row["diagnostics"]["legal_order"] != row["diagnostics"]["frozen_action"]]}


def _cohort_matches(report, refs, count, splits, deals, reserved):
    return (report["inputs"] == refs and report["settings"] == SETTINGS and report["historical_deals_isolated"] == count
            and report["splits"] == splits and report["deals"] == deals and [row["seed"] for row in report["cases"]] == deals
            and report["reserved_validation_deals"] == reserved and report["terminal_trials_checked"] == len(deals) * len(METHODS)
            and report["candidate_trials_checked"] == len(deals) * len(CANDIDATES))


def _plan(verification, target, previous_holdout):
    window, fit, routing, count, splits, refs = _inputs(verification, target)
    if previous_holdout is None:
        return window, fit, routing, count, splits, refs, DEALS, NEXT_DEALS, None

    source, earlier, evidence = _archive(previous_holdout, target, summary_key=SUMMARY_KEY)
    proof = json.loads(previous_holdout.read_bytes())
    relative_refs = _references(source, earlier["inputs"], target)
    if (not _cohort_matches({**earlier, "inputs": relative_refs}, refs, count, splits, DEALS, NEXT_DEALS)
            or earlier["summary"] != _summary(earlier["cases"]) or proof["reservation_disjointness_verified"] is not True
            or proof["terminal_trials_reproduced"] != earlier["terminal_trials_checked"]
            or proof["candidate_trials_reproduced"] != earlier["candidate_trials_checked"]):
        raise ValueError("expected the verified first representative holdout with identical settings")
    count, splits = _replication_plan(target, refs, splits, count, DEALS, NEXT_DEALS)
    _replication_plan(target, refs, splits, count, NEXT_DEALS, RESERVED_DEALS)
    return (window, fit, routing, count, splits, {**refs, "first_representative_holdout": evidence},
            NEXT_DEALS, RESERVED_DEALS, (source, earlier, proof))


def _pooled_summary(earlier, recent):
    rows = earlier["cases"] + recent["cases"]
    deals = [row["seed"] for row in rows]
    if deals != DEALS + NEXT_DEALS:
        raise ValueError("the pooled comparison must contain the two independent cohorts in seed order")
    pooled = _summary(rows)
    first, second = (report["summary"] for report in (earlier, recent))
    if pooled["routes"] != dict(Counter(first["routes"]) + Counter(second["routes"])):
        raise ValueError("the pooled route counts do not match the separate cohorts")
    for arm, result in pooled["methods"].items():
        a, b = first["methods"][arm], second["methods"][arm]
        if result != {field: value + b[field] for field, value in a.items()}:
            raise ValueError("the pooled arm totals do not match the separate cohorts")
    for arm, result in pooled["pairs"].items():
        a, b = first["pairs"][arm], second["pairs"][arm]
        if result != {field: value + b[field] for field, value in a.items()}:
            raise ValueError("the pooled pair differences do not match the separate cohorts")
    for field in ("model_branch_seeds", "action_and_legal_disagreement_seeds"):
        if pooled[field] != first[field] + second[field]:
            raise ValueError("the pooled branch seeds do not match the separate cohorts")
    return deals, pooled


def run(verification, output, *, previous_holdout=None):
    output = output.resolve()
    target = output / "comparison.json"
    window, fit, routing, count, splits, refs, deals, reserved, previous = _plan(verification, target, previous_holdout)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in deals:
            try:
                rows.append(_case_with_representatives(seed, window, fit, routing, output, scratch))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared both representative rules on {len(rows)}/{len(deals)} reserved deals", file=sys.stderr, flush=True)
    report = {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": splits, "deals": deals,
              "reserved_validation_deals": reserved, "cases": rows, "summary": _summary(rows),
              "terminal_trials_checked": len(rows) * len(METHODS), "candidate_trials_checked": len(rows) * len(CANDIDATES)}
    if previous is not None:
        report["pooled_deals"], report["pooled_summary"] = _pooled_summary(previous[1], report)
    return report


def _audit_branch(row, models):
    board = FreeCellGame(seed=row["seed"])
    _, identities = _picks(board, models)
    details = row["diagnostics"]
    if any(details[key] != value for key, value in identities.items()) or details["trials"].keys() != set(ARMS):
        raise ValueError("the holdout changed the class order or its recorded coordinates")
    shortlists = {arm: identities["current" if arm in METHODS else "legal_order"] for arm in ARMS}
    return _audit_branch_queues(row, board, details["first_stage_expanded_nodes"], shortlists, details["trials"])


def _audit_branch_queues(row, board, first_stage_expanded, shortlists, trials, *, probe_options=None):
    probe_options = {} if probe_options is None else probe_options
    stats = FoundationStats()
    first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
    if (row["first_stage"] != {"first_stage_reason": first.reason, "peak_foundation_cards": str(stats.peak_cards),
                               "first_peak_expansion": str(stats.first_peak_expansion)} or
            first_stage_expanded != first.expanded_nodes or first.solved):
        raise ValueError("the shared root search differs from the terminal report")
    legal = board.generate_legal_moves()
    searches = {}
    for arm, trial in trials.items():
        shortlist = shortlists[arm]
        chosen = trial["selected_index"]
        outcome = row["methods"][arm]
        limit = outcome["selected_opening_nodes"]
        fixed, result = None, None
        if chosen is not None:
            if (chosen not in shortlist or type(limit) is not int or not 0 < limit <= FALLBACK_NODES or
                    outcome["opening"] != move_to_dict(legal[chosen - 1])):
                raise ValueError("a chosen coordinate or its budget differs from its terminal outcome")
            key = chosen, limit
            if key not in searches:
                child = board.clone()
                if not child.apply_move(legal[chosen - 1]):
                    raise ValueError("a chosen coordinate is illegal")
                searches[key] = _result_fields(solve(child, limit, PROBE_DEPTH, collapse_symmetries=True))
            fixed = searches[key]
            result = {field: outcome[field] for field in fixed if field != "moves"}
            if outcome["path_length"] != (len(fixed["moves"]) + 1 if fixed["solved"] else 0):
                raise ValueError("the selected queue's exact search returned a different path length")
        elif (outcome["opening"] is not None or outcome["solved"] or
              outcome["expanded_nodes"] != outcome["total_expanded_nodes"] - first.expanded_nodes):
            raise ValueError("an exhausted staged search has inconsistent totals or an opening")
        if (outcome["search_start_step"] != int(chosen is not None) or
                outcome["node_limit"] != (limit or outcome["opening_nodes_allocated"])):
            raise ValueError("the search offset or effective cap differs from the selected queue")
        history._verify_arm({**trial, "phase": outcome["opening_probe_phase"], "selected_limit": limit,
                             "allocated_nodes": outcome["opening_nodes_allocated"], "outcome": result,
                             "branch_expanded_nodes": outcome["total_expanded_nodes"] - first.expanded_nodes}, shortlist, fixed,
                            **probe_options.get(arm, {}))
    return len(searches)


def _audit_cohort(comparison, report, models, reproduction=None):
    rows = report["cases"]
    paths, searches, branch_arms = {}, 0, 0
    for row in rows:
        methods = row["methods"]
        if methods.keys() != set(ARMS):
            raise ValueError("a reserved deal omitted a configuration")
        if row["route"] == "model_branch":
            searches += _audit_branch(row, models)
            branch_arms += len(ARMS)
        else:
            control = methods[FROZEN]
            budget = FIRST_STAGE_NODES + (FALLBACK_NODES if row["route"] == "continuation" else 0)
            if (row["route"] not in {"first_stage", "continuation"} or "diagnostics" in row or
                    any(outcome != control for outcome in methods.values()) or control["node_limit"] != budget or
                    control["opening"] is not None or control["search_start_step"] != 0 or
                    control["expanded_nodes"] != control["total_expanded_nodes"]):
                raise ValueError("the intervention changed behavior outside the model branch")
        for outcome in methods.values():
            if not outcome["solved"]:
                if "trace" in outcome or outcome["path_length"]:
                    raise ValueError("a losing trial recorded a winning path")
                continue
            trace, payload = read_file_reference(comparison, outcome["trace"])
            relative = trace.resolve().relative_to(comparison.parent.resolve())
            fields = {key: outcome[key] for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "path_length", "opening")}
            parameters = (row["seed"], outcome["node_limit"], outcome["search_start_step"], fields)
            if relative not in paths:
                if reproduction is not None:
                    copy = reproduction.parent / relative
                    if same_file_path(trace, copy) or copy.read_bytes() != payload:
                        raise ValueError("a winning trace differs from its independently produced copy")
                _replay_winner(trace, *parameters)
                paths[relative] = parameters
            elif paths[relative] != parameters:
                raise ValueError("a shared trace refers to different parameters or search counts")
    roots = (comparison.parent,) if reproduction is None else (comparison.parent, reproduction.parent)
    if (_summary(rows) != report["summary"] or
            any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != paths.keys() for root in roots)):
        raise ValueError("the paired summary or trace inventory does not match the reproduced outcomes")
    return {"winning_traces_exact_replayed": len(paths), "model_branch_arms_checked": branch_arms,
            "selected_queues_reproduced": searches}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical representative holdout reports")
    report = json.loads(raw)
    source, _ = read_file_reference(comparison, report["inputs"]["historical_representatives"]["verification"])
    previous_holdout = None
    if "first_representative_holdout" in report["inputs"]:
        previous_holdout, _ = read_file_reference(comparison, report["inputs"]["first_representative_holdout"]["verification"])
    _, _, routing, count, splits, refs, deals, reserved, previous = _plan(source, comparison, previous_holdout)
    if not _cohort_matches(report, refs, count, splits, deals, reserved):
        raise ValueError("holdout settings, fitted seeds or terminal source evidence changed")
    models = routing[FROZEN]._opening_models()
    audit = _audit_cohort(comparison, report, models, reproduction)
    pooled = {}
    if previous is not None:
        old_path, earlier, proof = previous
        old = _audit_cohort(old_path, earlier, models)
        pooled_deals, pooled_summary = _pooled_summary(earlier, report)
        if (any(proof[key] != value for key, value in old.items()) or
                proof["byte_identical_files"] != 1 + old["winning_traces_exact_replayed"] or
                report["pooled_deals"] != pooled_deals or report["pooled_summary"] != pooled_summary):
            raise ValueError("the independently verified cohorts do not match the pooled results")
        pooled = {f"pooled_{key}": value + old[key] for key, value in audit.items()}
        pooled["pooled_policy_outcomes_recounted"] = len(pooled_deals) * len(ARMS)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            SUMMARY_KEY: True, "reservation_disjointness_verified": True,
            "byte_identical_files": 1 + audit["winning_traces_exact_replayed"],
            "terminal_trials_reproduced": report["terminal_trials_checked"], "candidate_trials_reproduced": report["candidate_trials_checked"],
            **audit, **pooled}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified 27-deal historical class representative comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--previous-holdout", type=Path, help="verified first representative holdout, to run the next cohort")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir, previous_holdout=args.previous_holdout)
        else:
            if args.previous_holdout is not None:
                raise ValueError("verification obtains the first cohort from the comparison")
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"opening representative holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
