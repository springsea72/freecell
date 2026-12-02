"""Compare current and 300/950 split retries on the 21 archived model failures."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.analyze_fusion_two_stage_successors import REDUCED, _check_cli_outcome
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.calibrate_selected_retry_budget import _stage_record
from benchmarks.compare_other_finalist_retry import (
    OTHER, RESERVED, SELECTED, SETTINGS as EQUAL_SETTINGS, _inputs as _equal_inputs, _other_queue,
    _summary as _equal_summary,
)
from benchmarks.search_all_divergent_successors import _check_branch
from benchmarks.time_initial_branch_search import _check_result, _result_fields
from benchmarks.validate_opening_retry_split import _paired
from benchmarks.validate_selected_opening_700_cli_holdout import SHORT, SPLIT
from benchmarks.validate_selected_opening_continuation import _reproduce_primary
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from opening_probe_search import PROBE_DEPTH, SECOND_PROBE_NODES
from opening_retry import RESTART_FUSION, SPLIT_RETRY_SHARES, OpeningRetryStage, split_opening_retry


CANDIDATE = "other_finalist_300_950"
METHODS = (SHORT, SPLIT, CANDIDATE)
SHARES = (300, 950)
SETTINGS = {
    "retry_budget": FALLBACK_NODES, "published_shares": list(SPLIT_RETRY_SHARES), "candidate_shares": list(SHARES),
    "same_opening": "resume_selected_with_full_budget", "selected_pause": REDUCED, "other_pause": SECOND_PROBE_NODES,
    "depth": PROBE_DEPTH, "collapse_symmetries": True, "stop_after_win": True,
}
BUDGET_FIELDS = ("additional_nodes_allocated", "additional_nodes_used", "unallocated_nodes", "allocated_but_unused_nodes")


def _inputs(verification, target):
    path, past, ref = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    holdout, _ = read_file_reference(path, past["inputs"]["holdout"]["verification"])
    cases, window, _, expected = _equal_inputs(holdout, target)
    actual = {name: (_reference(*read_file_reference(path, link), target) if "path" in link else
                     {key: _reference(*read_file_reference(path, sublink), target) for key, sublink in link.items()})
              for name, link in past["inputs"].items()}
    deals = [row["seed"] for _, row, _, _ in cases]
    rows = past["cases"]
    if (actual != expected or past["settings"] != EQUAL_SETTINGS or past["deals"] != deals
            or [row["seed"] for row in rows] != deals or past["summary"] != _equal_summary(rows)
            or past["reserved_validation_deals"] != RESERVED or proof["reserved_validation_deals_used"] is not False
            or proof["equal_budget_retries_reproduced"] != 2 * len(rows) or proof["rechecked_50_node_pauses"] != len(rows)):
        raise ValueError("expected the verified equal-budget comparison")
    pilot = next(row for row in rows if row["seed"] == 6932)["historical_other_control"]
    limit = pilot["minimum_additional_nodes"]
    if limit != 949 or SHARES[1] != limit + 1 or sum(SHARES) != FALLBACK_NODES:
        raise ValueError("the candidate allocation does not match the verified historical boundary")
    for row in rows:
        for record in (*row["methods"].values(), row["historical_other_control"]):
            if record is not None and record["outcome"]["solved"]:
                read_file_reference(path, record["outcome"]["trace"])
    return path, window, list(zip(cases, rows, strict=True)), {**actual, "equal_retry": ref}


def _continue(method, move, queue, before, start, blocks):
    limit = start + blocks
    result = queue.resume(limit, on_pause=None)
    return OpeningRetryStage(method, move, limit, blocks, result.expanded_nodes - before.expanded_nodes, result)


def _candidate(branch, board, other_move, archived):
    first = _continue(SELECTED, branch.opening_move, branch.continuation, branch.result, branch.selected_limit, SHARES[0])
    if first.result.solved:
        return (first,), None
    child = board.clone()
    if not child.apply_move(other_move):
        raise ValueError("the alternate finalist opening is illegal")
    queue, before, pause = _other_queue(child, archived["other_first_probe"], archived["other_second_probe"])
    if pause != archived["reproduced_other_pause"]:
        raise ValueError("the alternate finalist queue differs from the equal-budget trace")
    second = _continue(OTHER, other_move, queue, before, SECOND_PROBE_NODES, SHARES[1])
    return (first, second), before


def _counts(stages):
    allocated = sum(stage["nodes_allocated"] for stage in stages)
    used = sum(stage["nodes_used"] for stage in stages)
    return {"additional_nodes_allocated": allocated, "additional_nodes_used": used,
            "unallocated_nodes": FALLBACK_NODES - allocated, "allocated_but_unused_nodes": allocated - used}


def _record(board, row, stages, selected_before, other_before, output, traces):
    recorded = []
    previous = {SELECTED: selected_before, OTHER: other_before, RESTART_FUSION: None}
    for stage in stages:
        result = stage.result
        before = previous[stage.method]
        retained = 0 if before is None else before.generated_nodes + 1
        expanded = 0 if before is None else before.expanded_nodes
        if ((stage.node_limit, stage.expanded_nodes) != (retained + stage.additional_nodes, result.expanded_nodes - expanded)
                or not 0 <= result.generated_nodes + 1 - retained <= stage.additional_nodes):
            raise ValueError("the retry did not account for carried nodes and new allocation")
        detail = _stage_record(board, stage, row["seed"], output, traces)
        outcome = _result_fields(result)
        if result.solved:
            outcome["trace"] = detail["trace"]
        recorded.append({**detail, "start_limit": retained, "nodes_used": result.generated_nodes + 1 - retained, "outcome": outcome})
    extras = sum(stage["expanded_nodes"] for stage in recorded)
    return {**_counts(recorded), "extra_expanded_nodes": extras, "total_expanded_nodes": row["primary"]["total_expanded_nodes"] + extras,
            "solved": recorded[-1]["outcome"]["solved"], "stages": recorded}


def _check_archives(source, earlier, row, archived, methods, output):
    short = methods[SHORT]
    original = archived["methods"][SELECTED]
    stage, = short["stages"]
    _check_branch(original["outcome"], stage["outcome"])
    if ((stage["opening"], stage["start_limit"], stage["node_limit"], stage["nodes_allocated"], stage["expanded_nodes"])
            != (original["move"], original["start_limit"], original["node_limit"], original["additional_nodes"], original["extra_expanded_nodes"])):
        raise ValueError("the published first retry differs from the equal-budget comparison")
    if stage["outcome"]["solved"] and read_file_reference(earlier, original["outcome"]["trace"])[1] != (output / stage["trace"]["path"]).read_bytes():
        raise ValueError("the published first retry changed its archived winning trace")
    if "opening_trials" in row:
        expected = row["opening_trials"][SPLIT]
        split = methods[SPLIT]
        if (expected["additional_nodes_allocated"] != split["additional_nodes_allocated"]
                or len(expected["stages"]) != len(split["stages"])
                or any(any(item[key] != value for key, value in old.items() if key != "trace")
                       for item, old in zip(split["stages"], expected["stages"], strict=True))):
            raise ValueError("the published split differs from its archived terminal stages")
        final = split["stages"][-1]
        _check_cli_outcome(source, output, expected["outcome"], {"move": final["opening"], "outcome": final["outcome"]},
                           row["primary"]["total_expanded_nodes"], total_expanded=split["extra_expanded_nodes"])


def _measure(earlier, case, archived, routing, output):
    source, row, trial, shortlist = case
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    branch = _reproduce_primary(board, routing, row["first_stage"], row["primary"])
    fused = routing.select_opening(board)
    if (branch.continuation is None or branch.selected_limit != REDUCED or fused is None
            or board.generate_legal_moves()[shortlist[0]["index"] - 1] != fused[0]):
        raise ValueError("the frozen selected queue or fusion opening changed")
    _check_result(branch.result, archived["selected_pause_result"])
    same = fused[0] == branch.opening_move
    if same != archived["selected_matches_fusion"]:
        raise ValueError("the same-opening full-budget exception changed")
    selected_before = branch.result
    published = split_opening_retry(branch, fused)
    traces = {}
    split = _record(board, row, published, selected_before, None, output, traces)
    short = _record(board, row, published[:1], selected_before, None, output, traces)
    other = None
    if same:
        candidate = short
    else:
        other_index = archived["other_second_probe"]["index"]
        if {entry["index"] for entry in trial["second_attempts"]} != {other_index, trial["selected_index"]}:
            raise ValueError("the alternate opening is not the other finalist")
        other = board.generate_legal_moves()[other_index - 1]
        branch = _reproduce_primary(board, routing, row["first_stage"], row["primary"])
        stages, other_before = _candidate(branch, board, other, archived)
        candidate = _record(board, row, stages, selected_before, other_before, output, traces)
    methods = {SHORT: short, SPLIT: split, CANDIDATE: candidate}
    _check_archives(source, earlier, row, archived, methods, output)
    if seed == 6932:
        _check_branch(archived["historical_other_control"]["outcome"], candidate["stages"][-1]["outcome"])
    return {"seed": seed, "selected_matches_fusion": same, "baseline_expanded_nodes": row["primary"]["total_expanded_nodes"],
            "selected_pause": archived["selected_pause_result"],
            "other_pause": archived["other_second_probe"]["probe"],
            "archived_terminal_split_checked": "opening_trials" in row, "methods": methods}


def _summary(rows):
    winners = {method: {row["seed"] for row in rows if row["methods"][method]["solved"]} for method in METHODS}
    stats = {}
    for method in METHODS:
        outcomes = [row["methods"][method] for row in rows]
        stats[method] = {
            "winning_seeds": sorted(winners[method]), "outcomes": len(outcomes),
            "extra_expanded_nodes": sum(outcome["extra_expanded_nodes"] for outcome in outcomes),
            "second_stage_seeds": [row["seed"] for row in rows if len(row["methods"][method]["stages"]) == 2],
            **{key: sum(outcome[key] for outcome in outcomes) for key in BUDGET_FIELDS},
        }
    pairs = {f"{candidate}_vs_{control}": _paired(winners[candidate], winners[control])
             for index, candidate in enumerate(METHODS) for control in METHODS[:index]}
    return {"deals": len(rows), "methods": stats, "pairs": pairs,
            "same_opening_seeds": [row["seed"] for row in rows if row["selected_matches_fusion"]],
            "archived_terminal_splits_checked": sum(row["archived_terminal_split_checked"] for row in rows)}


def run(verification, output):
    earlier, window, inputs, refs = _inputs(verification, output / "comparison.json")
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for case, archived in inputs:
        try:
            cases.append(_measure(earlier, case, archived, routing, output))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {archived['seed']}: {exc}") from exc
        print(f"checked {len(cases)}/{len(inputs)} split retry comparisons", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "source_deals": list(range(6901, 7101)),
            "reserved_validation_deals": RESERVED, "deals": [row["seed"] for row in cases], "cases": cases,
            "summary": _summary(cases)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified equal-budget retry comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"other finalist split comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
