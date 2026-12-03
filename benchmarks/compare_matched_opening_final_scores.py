"""Compare final ranking rules on 35 archived branches with fixed pairwise promotion."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_matched_opening_finalist_counts import ADVANCES, BASELINE, CANDIDATE, CAPS, SUMMARY_KEY, _compact_probe
from benchmarks.compare_matched_opening_finalist_holdout import (
    REPLICATION, SETTINGS as HOLDOUT_SETTINGS, THREE, _plan, _summary as _holdout_summary,
)
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import MATCHED, _references
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import MATCHED_OPENING_READOUT_SHA256
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH, SECOND_PROBE_NODES
from solver import solve
from trace_io import move_to_dict


CONTROL, FIRST, COMBINED = RULES = ("frozen_50", "pairwise_20_rank", "equal_rank_sum")
RESERVED = list(range(7551, 7601))
SETTINGS = {"first_score": MATCHED, "readout_sha256": MATCHED_OPENING_READOUT_SHA256,
            "probe_limits": [FIRST_PROBE_NODES, SECOND_PROBE_NODES], "finalists": ADVANCES, "final_caps": CAPS,
            "branch_nodes": FALLBACK_NODES, "branch_depth": PROBE_DEPTH, "final_rules": list(RULES),
            "tie_break": "original_shortlist_order"}


def _inputs(verification, target):
    latest, report, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    historical_proof, _ = read_file_reference(latest, report["inputs"]["historical_comparison"]["verification"])
    first_proof, _ = read_file_reference(latest, report["inputs"]["first_holdout"]["verification"])
    _, _, routing, count, splits, refs, deals, (first_source, first) = _plan(historical_proof, target, first_proof)
    joined = first["cases"] + report["cases"]
    if (report["settings"] != HOLDOUT_SETTINGS or _references(latest, report["inputs"], target) != refs
            or report["splits"] != splits or report["deals"] != deals or [row["seed"] for row in report["cases"]] != REPLICATION
            or report["historical_deals_isolated"] != count or report["summary"] != _holdout_summary(report["cases"])
            or report["pooled_deals"] != [row["seed"] for row in joined] or report["pooled_summary"] != _holdout_summary(joined)
            or proof["pooled_policy_outcomes_recounted"] != 300 or proof["reservation_disjointness_verified"] is not True
            or proof["byte_identical_reproduction"] is not True or proof["terminal_trials_reproduced"] != 100
            or proof["candidate_trials_reproduced"] != 50):
        raise ValueError("expected the independently verified hundred-deal finalist holdout")
    count, _ = _replication_plan(target, refs, splits, count, REPLICATION, RESERVED)
    historical, older = read_file_reference(target, refs["historical_comparison"]["report"])
    branches = [(historical, row) for row in json.loads(older)["cases"]]
    branches += [(source, row) for source, rows in ((first_source, first["cases"]), (latest, report["cases"]))
                 for row in rows if row["route"] == "model_branch"]
    seeds = [row["seed"] for _, row in branches]
    if count != 3800 or len(seeds) != 35 or seeds != sorted(set(seeds)) or set(seeds).intersection(RESERVED):
        raise ValueError("expected all 35 ordered historical model branches and 50 unused deals")
    return branches, routing[MATCHED], {"historical_comparison": refs["historical_comparison"], "first_holdout": refs["first_holdout"],
                                         "replication": evidence, "readout": refs["readout"], "frozen_manifest": refs["frozen_manifest"]}


def _archived_group(row, name):
    if "fixed_cap_searches" in row:
        arm = row["methods"][MATCHED][name]
        probes = {stage: list(map(_compact_probe, arm[stage])) for stage in ("first_attempts", "second_attempts")}
        probes["selected_index"] = arm["selected_index"]
        return [choice["index"] for choice in row["shortlist"]], probes, row["fixed_cap_searches"][name], arm["outcome"], arm["branch_expanded_nodes"]
    method = MATCHED if name == BASELINE else THREE
    diagnostics = row["model_diagnostics"]
    probes = diagnostics["methods"][method]
    fixed = diagnostics["methods"][THREE]["fixed_cap_searches"][str(CAPS[name])]
    outcome = row["methods"][method]
    expanded = {item["opening_index"]: item["expanded_nodes"] for item in (*probes["first_attempts"], *probes["second_attempts"])}
    expanded[probes["selected_index"]] = outcome["expanded_nodes"]
    return diagnostics["shortlist"], probes, fixed, outcome, sum(expanded.values())


def _ranks(scores, positions):
    return {index: rank for rank, index in enumerate(sorted(scores, key=lambda i: (-scores[i], positions[i])), 1)}


def _final_scores(rule, first, second, positions):
    if rule == CONTROL:
        return second
    first_rank = _ranks(first, positions)
    if rule == FIRST:
        return {index: -rank for index, rank in first_rank.items()}
    second_rank = _ranks(second, positions)
    return {index: -(first_rank[index] + second_rank[index]) for index in second}


def _replay(source, row, name, choices, value, torch, readout, output):
    seed = row["seed"]
    indices, control, fixed, archived, branch_nodes = _archived_group(row, name)
    positions = {identity["index"]: position for position, (identity, _, _) in enumerate(choices)}
    if indices != list(positions):
        raise ValueError("the production shortlist differs from the archived coordinates")
    promoted = [entry["opening_index"] for entry in control["second_attempts"]]
    if len(promoted) != ADVANCES[name]:
        raise ValueError("the historical arm has a different number of finalists")
    cap = CAPS[name]
    winners = [index for index in promoted if fixed[str(index)]["solved"]]

    methods, measured, recorded_scores = {}, {}, None
    for rule in RULES:
        first, late = {}, {}

        def score(stage, nodes):
            if stage == FIRST_PROBE_NODES:
                early = score_pending_openings_with_readout(nodes, value, torch, readout)
                first.update(zip(indices, early, strict=True))
                return early
            late.update(zip(promoted, score_pending_openings(nodes, value, torch), strict=True))
            scores = _final_scores(rule, {index: first[index] for index in promoted}, late, positions)
            return [scores[index] for index in promoted]

        trial, result, position = _search_two_stage(choices, value, torch, score_nodes=score, advance=ADVANCES[name])
        actual_first = list(map(_compact_probe, trial["first_attempts"]))
        actual_second = list(map(_compact_probe, trial["second_attempts"]))
        restored_second = [{**entry, "score": late[entry["opening_index"]]} for entry in actual_second]
        if (actual_first != control["first_attempts"] or restored_second != control["second_attempts"]
                or trial["phase"] != "continuation" or trial["selected_limit"] != cap or trial["total_node_limit"] != FALLBACK_NODES):
            raise ValueError("the final ranking changed the underlying searches or allocation")
        if recorded_scores is None:
            recorded_scores = [{"index": index, "score_20": first[index], "score_50": late[index]} for index in promoted]
        selection = {entry["opening_index"]: entry["score"] for entry in actual_second}
        order = list(_ranks(selection, positions))
        chosen = trial["selected_index"]
        if chosen != order[0] or result.solved != (chosen in winners):
            raise ValueError("the final ranking or selected victory disagrees with its measured queue")
        _check_result(result, fixed[str(chosen)])
        if chosen not in measured:
            _, move, child = choices[position]
            if solve(child, cap, PROBE_DEPTH, collapse_symmetries=True) != result:
                raise ValueError("a resumed finalist differs from the fresh fixed-budget search")
            target = output / "traces" / f"seed_{seed:06d}" / f"move_{chosen:03d}_nodes_{cap}.json"
            measured[chosen] = _result(result, target, output, seed, cap, PROBE_DEPTH, prefix=(move,))
        outcome = measured[chosen]
        if rule == CONTROL:
            if (chosen, result.solved, trial["branch_expanded_nodes"]) != (control["selected_index"], archived["solved"], branch_nodes):
                raise ValueError("the frozen final rule did not reproduce the control")
            if result.solved and read_file_reference(output / "comparison.json", outcome["trace"])[1] != read_file_reference(source, archived["trace"])[1]:
                raise ValueError("the control victory trace differs from its accepted source")
        methods[rule] = {"selected_index": chosen, "selection_order": order, "final_scores": {str(i): score for i, score in selection.items()},
                         "branch_expanded_nodes": trial["branch_expanded_nodes"], "outcome": outcome}
    return {"finalist_scores": recorded_scores, "winning_finalists": winners, "methods": methods}


def _summary(rows):
    groups = {}
    for name, cap in CAPS.items():
        branches = [(row["seed"], row["advances"][name]) for row in rows]
        control = {seed for seed, group in branches if group["methods"][CONTROL]["outcome"]["solved"]}
        methods = {}
        for rule in RULES:
            won = {seed for seed, group in branches if group["methods"][rule]["outcome"]["solved"]}
            methods[rule] = {"winning_seeds": sorted(won), "added_wins": sorted(won - control), "lost_wins": sorted(control - won),
                             "changed_selections": [seed for seed, group in branches if group["methods"][rule]["selected_index"]
                                                    != group["methods"][CONTROL]["selected_index"]],
                             "branch_expanded_nodes": sum(group["methods"][rule]["branch_expanded_nodes"] for _, group in branches)}
        groups[name] = {"final_cap": cap, "covered_seeds": [seed for seed, group in branches if group["winning_finalists"]], "methods": methods}
    return {"deals": len(rows), "advances": groups}


def run(verification, output):
    cases, routing, refs = _inputs(verification, output / "comparison.json")
    value, scorer, torch = routing._opening_models()
    weight, bias = routing.first_probe_readout
    readout = (torch.tensor([weight], dtype=torch.float32, device=value.device), torch.tensor([bias], dtype=torch.float32, device=value.device))
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in cases:
        try:
            choices = _shortlist(FreeCellGame(seed=row["seed"]), value, scorer, torch)
            arms = {name: _replay(source, row, name, choices, value, torch, readout, output) for name in ADVANCES}
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        rows.append({"seed": row["seed"], "advances": arms})
        if len(rows) % 10 == 0:
            print(f"compared final rules on {len(rows)}/{len(cases)} model branches", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows], "reserved_validation_deals": RESERVED,
            "cases": rows, "summary": _summary(rows)}


def _audit_group(case, name, group):
    indices, archived, fixed, _, _ = _archived_group(case, name)
    promoted = [entry["opening_index"] for entry in archived["second_attempts"]]
    early = {entry["opening_index"]: entry["score"] for entry in archived["first_attempts"]}
    late = {entry["opening_index"]: entry["score"] for entry in archived["second_attempts"]}
    ranks = {index: rank for rank, index in enumerate(indices)}
    first_order = sorted(promoted, key=lambda index: (-early[index], ranks[index]))
    last_order = sorted(promoted, key=lambda index: (-late[index], ranks[index]))
    joint = {index: -(first_order.index(index) + last_order.index(index) + 2) for index in promoted}
    winners = [index for index in promoted if fixed[str(index)]["solved"]]
    if (group["winning_finalists"] != winners or group["finalist_scores"] != [
            {"index": index, "score_20": early[index], "score_50": late[index]} for index in promoted]):
        raise ValueError("archived finalist scores or fixed-cap coverage disagree")
    ranking_scores = {CONTROL: late, FIRST: {index: -1 - first_order.index(index) for index in promoted}, COMBINED: joint}
    expansions = {entry["opening_index"]: entry["expanded_nodes"] for entry in (*archived["first_attempts"], *archived["second_attempts"])}
    for rule in RULES:
        scores = ranking_scores[rule]
        order = sorted(promoted, key=lambda index: (-scores[index], ranks[index]))
        chosen = order[0]
        trial = group["methods"][rule]
        result = trial["outcome"]
        cost = sum(expansions.values()) - expansions[chosen] + result["expanded_nodes"]
        if ((trial["selected_index"], trial["selection_order"], trial["branch_expanded_nodes"]) != (chosen, order, cost)
                or trial["final_scores"] != {str(index): score for index, score in scores.items()}
                or {key: value for key, value in result.items() if key != "trace"} != fixed[str(chosen)]
                or (rule == CONTROL and chosen != archived["selected_index"])):
            raise ValueError("independently computed rank, search result or expansion total differs")


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical final-score reports")
    report = json.loads(raw)
    verification, _ = read_file_reference(comparison, report["inputs"]["replication"]["verification"])
    archived, _, refs = _inputs(verification, comparison)
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["reserved_validation_deals"] != RESERVED
            or report["deals"] != [row["seed"] for _, row in archived]):
        raise ValueError("the final-score report altered its verified inputs or deal lists")
    traces, choices = set(), 0
    for (source, case), row in zip(archived, report["cases"], strict=True):
        seed = row["seed"]
        if case["seed"] != seed:
            raise ValueError("the archived and measured seed order differs")
        legal = list(map(move_to_dict, FreeCellGame(seed=seed).generate_legal_moves()))
        for name, cap in CAPS.items():
            group = row["advances"][name]
            _audit_group(case, name, group)
            choices += len({entry["selected_index"] for entry in group["methods"].values()})
            for rule, trial in group["methods"].items():
                outcome = trial["outcome"]
                if not outcome["solved"]:
                    if "trace" in outcome or outcome["moves"]:
                        raise ValueError("an unsuccessful trial published a winning path")
                    continue
                move = legal[trial["selected_index"] - 1]
                path, payload = read_file_reference(comparison, outcome["trace"])
                relative = path.resolve().relative_to(comparison.parent.resolve())
                copy = reproduction.parent / relative
                if (same_file_path(path, copy) or copy.read_bytes() != payload
                        or json.loads(payload)["moves"] != [move, *outcome["moves"]]):
                    raise ValueError("a winning trace differs from its reproduction or recorded moves")
                if rule == CONTROL:
                    original = _archived_group(case, name)[3]
                    if read_file_reference(source, original["trace"])[1] != payload:
                        raise ValueError("a control victory differs from its verified trace")
                if relative not in traces:
                    _replay_winner(path, seed, cap, 1, {**outcome, "opening": move, "path_length": len(outcome["moves"]) + 1})
                    traces.add(relative)
    if (report["summary"] != _summary(report["cases"])
            or any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
                   for root in (comparison.parent, reproduction.parent))):
        raise ValueError("the independently recounted summary or victory trace inventories differ")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True, SUMMARY_KEY: True,
            "reservation_disjointness_verified": True, "byte_identical_files": 1 + len(traces),
            "final_choices_checked": len(archived) * len(CAPS) * len(RULES), "archived_controls_checked": len(archived) * len(CAPS),
            "fresh_search_choices_checked": choices, "winning_traces_exact_replayed": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified hundred-deal finalist holdout")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.compare_to is None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, source) for source in (comparison, args.compare_to)):
                raise ValueError("write the verification record to a separate path")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"pairwise final-score comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
