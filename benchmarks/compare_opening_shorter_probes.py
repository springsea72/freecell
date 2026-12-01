"""Compare shorter two-stage probes at a fixed budget on 57 verified branch deals."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive, _linked_archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_fusion_two_stage_cli_holdout import BASELINE as FUSION, CANDIDATE as FROZEN, SETTINGS as CLI_SETTINGS, _summary as _cli_summary
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_finalist_counts import BASELINE as TWO, SETTINGS as COUNT_SETTINGS
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.confirm_fusion_two_stage_cli_holdout import DEALS as CLI_DEALS, _inputs as _cli_inputs
from benchmarks.measure_winning_node_limits import _first_winning_limit
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, tail_peak_improved
from opening_probe_search import ADVANCE, FIRST_PROBE_NODES, OPENING_CANDIDATE_LIMIT, PROBE_DEPTH, SECOND_PROBE_NODES
from replay import SEARCH_COUNT_FIELDS
from solver import FoundationStats, solve
from trace_io import move_to_dict


CONTROL = "20_50"
SCHEDULES = {CONTROL: (FIRST_PROBE_NODES, SECOND_PROBE_NODES), "15_35": (15, 35), "10_30": (10, 30)}
CAPS = {name: FALLBACK_NODES - (OPENING_CANDIDATE_LIMIT - ADVANCE) * first - (ADVANCE - 1) * second
        for name, (first, second) in SCHEDULES.items()}
RESERVED = list(range(6001, 6051))
THRESHOLD_SEED = 5976
SETTINGS = {"opening": CLI_SETTINGS["opening"], "schedules": {name: list(probes) for name, probes in SCHEDULES.items()},
            "final_caps": CAPS, "threshold_seed": THRESHOLD_SEED}


def _inputs(verification, target):
    source, archive, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    fitted, _ = read_file_reference(source, archive["inputs"]["finalist_readouts"]["verification"])
    window, prior, historical, expected = _cli_inputs(fitted, target)
    actual = {name: (_reference(*read_file_reference(source, ref), target) if "path" in ref else
                     {key: _reference(*read_file_reference(source, link), target) for key, link in ref.items()})
              for name, ref in archive["inputs"].items()}
    rows = archive["cases"]
    pooled = prior + rows
    if (actual != expected or archive["settings"] != CLI_SETTINGS or archive["deals"] != CLI_DEALS
            or [row["seed"] for row in rows] != CLI_DEALS or archive["prior_archived_deals_verified"] != historical
            or archive["pooled_deals"] != list(range(5601, 6001)) or [row["seed"] for row in pooled] != archive["pooled_deals"]
            or archive["pooled_summary"] != _cli_summary(pooled) or archive["summary"] != _cli_summary(rows)
            or proof["confirmed_cli_runs"] != 2 * len(rows) or proof["pooled_deals"] != len(pooled)
            or proof["pooled_summary_independently_recounted"] is not True or proof["byte_identical_reproduction"] is not True
            or set(RESERVED).intersection(archive["pooled_deals"])):
        raise ValueError("the source does not match the verified 400-deal CLI comparison")

    count_path, counts, count_refs = _linked_archive(source, archive["inputs"]["finalist_counts"], target, summary_key=SUMMARY_KEY)
    late = [row for row in rows if row["route"] == "model_branch"]
    if (counts["settings"] != COUNT_SETTINGS or counts["deals"] != [row["seed"] for row in counts["cases"]]
            or counts["deals"] + [row["seed"] for row in late] != archive["pooled_summary"]["triggered_seeds"]
            or len(counts["deals"]) != 50 or len(late) != 7 or THRESHOLD_SEED not in archive["summary"]["baseline_only"]):
        raise ValueError("the source does not include all 57 model-branch deals")
    cases = [(count_path, row) for row in counts["cases"]] + [(source, row) for row in late]
    return window, cases, archive["pooled_summary"], {"cli_comparison": refs, "finalist_counts": count_refs, **expected}


def _check_cli_outcome(outcome, move, cap, total, archived):
    expected = {key: getattr(outcome, key) for key in (*SEARCH_COUNT_FIELDS, "expanded_nodes", "reason", "solved")}
    expected.update(opening=move_to_dict(move), node_limit=cap, search_start_step=1, total_expanded_nodes=total,
                    path_length=len(outcome.moves) + 1 if outcome.solved else 0)
    if any(archived[key] != field for key, field in expected.items()):
        raise ValueError("the live search differs from the CLI counts or selected opening")


def _threshold(seed, source, row, move, child, first_expanded, output):
    fusion, staged = (row["methods"][name] for name in (FUSION, FROZEN))
    if fusion["opening"] != staged["opening"] or not fusion["solved"] or staged["solved"]:
        raise ValueError("the threshold case does not hold the opening fixed")
    limit, below, winner = _first_winning_limit(child, PROBE_DEPTH, 1, FALLBACK_NODES, None)
    if (below.solved or winner.generated_nodes + 1 != limit or not CAPS[CONTROL] < limit <= FALLBACK_NODES
            or solve(child, limit - 1, PROBE_DEPTH, collapse_symmetries=True) != below
            or solve(child, limit, PROBE_DEPTH, collapse_symmetries=True) != winner
            or solve(child, FALLBACK_NODES, PROBE_DEPTH, collapse_symmetries=True) != winner):
        raise ValueError("independent searches did not reproduce the exact winning boundary")
    _check_cli_outcome(winner, move, FALLBACK_NODES, first_expanded + winner.expanded_nodes, fusion)
    archived_path, raw = read_file_reference(source, fusion["trace"])
    if json.loads(raw)["moves"] != [move_to_dict(move), *map(move_to_dict, winner.moves)]:
        raise ValueError("the threshold solved a different path from the archived CLI trace")
    target = output / "comparison.json"
    trace = output / "traces" / f"seed_{seed:06d}" / "minimum_winning_limit.json"
    return {"seed": seed, "move": move_to_dict(move), "lowest_winning_limit": limit, "limits_scanned": limit,
            "below_limit": _result_fields(below), "outcome": _result(winner, trace, output, seed, limit, PROBE_DEPTH, prefix=(move,)),
            "archived_fusion_trace": _reference(archived_path, raw, target)}


def _measure(source, row, value, scorer, torch, output):
    seed = row["seed"]
    board = FreeCellGame(seed=seed)
    choices = _shortlist(board, value, scorer, torch)
    shortlist = [identity for identity, _, _ in choices]
    is_cli = "route" in row
    if len(choices) != OPENING_CANDIDATE_LIMIT or (not is_cli and shortlist != row["shortlist"]):
        raise ValueError("the verified eight-candidate shortlist changed")
    if is_cli:
        stats = FoundationStats()
        first = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
        if (first.reason != "max_nodes_exceeded"
                or tail_peak_improved(stats.peak_cards, stats.first_peak_expansion, first.expanded_nodes, tail_expansions=FUSION_TAIL_EXPANSIONS)
                or row["first_stage"] != {"first_stage_reason": first.reason, "peak_foundation_cards": str(stats.peak_cards),
                                           "first_peak_expansion": str(stats.first_peak_expansion)}
                or shortlist[0]["move"] != row["methods"][FUSION]["opening"]):
            raise ValueError("the CLI's archived route or fusion opening changed")

    positions = {identity["index"]: (move, child) for identity, move, child in choices}
    methods = {}
    for name, (from_nodes, to_nodes) in SCHEDULES.items():
        trial, result, selected = _search_two_stage(choices, value, torch, first_probe_nodes=from_nodes, second_probe_nodes=to_nodes)
        if (trial["phase"] != "continuation" or trial["selected_limit"] != CAPS[name] or trial["total_node_limit"] != FALLBACK_NODES
                or len(trial["first_attempts"]) != OPENING_CANDIDATE_LIMIT or len(trial["second_attempts"]) != ADVANCE):
            raise ValueError("the branch did not use the expected fixed allocation")
        archived = row["methods"][FROZEN if is_cli else TWO]
        if name == CONTROL:
            if is_cli:
                _check_cli_outcome(result, choices[selected][1], CAPS[name], first.expanded_nodes + trial["branch_expanded_nodes"], archived)
                if (archived["opening_probe_phase"], archived["opening_nodes_allocated"]) != (trial["phase"], FALLBACK_NODES):
                    raise ValueError("the CLI allocated a different probe budget")
            elif trial["first_attempts"] != row["first_attempts"] or any(archived[key] != field for key, field in trial.items() if key != "first_attempts"):
                raise ValueError("the baseline differs from the verified probe and finalist results")
        finalists = [item["index"] for item in trial["second_attempts"]]
        coverage = {index: solve(positions[index][1], CAPS[name], PROBE_DEPTH, collapse_symmetries=True) for index in finalists}
        if coverage[trial["selected_index"]] != result:
            raise ValueError("the chosen resumed queue differs from its fresh bounded search")
        if name == CONTROL and not is_cli and any(_result_fields(value) != row["fixed_cap_searches"][TWO][str(index)]
                                                  for index, value in coverage.items()):
            raise ValueError("the baseline finalist labels changed")
        trace = output / "traces" / f"seed_{seed:06d}" / f"probe_{name}.json"
        outcome = _result(result, trace, output, seed, CAPS[name], PROBE_DEPTH, prefix=(choices[selected][1],))
        if name == CONTROL and result.solved:
            accepted = archived if is_cli else archived["outcome"]
            if trace.read_bytes() != read_file_reference(source, accepted["trace"])[1]:
                raise ValueError("the baseline chose a different winning path from the archive")
        methods[name] = {**trial, "outcome": outcome, "winning_finalists": [i for i, value in coverage.items() if value.solved],
                         "finalist_coverage": {index: _result_fields(value) for index, value in coverage.items()}}
    threshold = _threshold(seed, source, row, choices[0][1], choices[0][2], first.expanded_nodes, output) if seed == THRESHOLD_SEED else None
    return {"seed": seed, "shortlist": shortlist, "methods": methods, "threshold": threshold}


def _summary(rows, paired):
    baseline = set(paired["methods"][FROZEN]["branch_wins"])
    frozen_only = set(paired["candidate_only"])
    fusion_only = set(paired["baseline_only"])
    methods = {}
    for name in SCHEDULES:
        trials = [(row["seed"], row["methods"][name]) for row in rows]
        wins = {seed for seed, row in trials if row["solved"]}
        methods[name] = {"winning_seeds": sorted(wins), "added_wins": sorted(wins - baseline), "lost_wins": sorted(baseline - wins),
                         "covered_seeds": [seed for seed, row in trials if row["winning_finalists"]],
                         "frozen_only_retained": sorted(wins & frozen_only), "fusion_only_recovered": sorted(wins & fusion_only),
                         "branch_expanded_nodes": sum(row["branch_expanded_nodes"] for _, row in trials)}
    if methods[CONTROL]["winning_seeds"] != sorted(baseline):
        raise ValueError("baseline winners differ from the 400-deal pooled report")
    return {"deals": len(rows), "methods": methods, "threshold": next(row["threshold"]["lowest_winning_limit"] for row in rows if row["threshold"])}


def run(verification, output):
    window, cases, paired, refs = _inputs(verification, output / "comparison.json")
    value, scorer, torch = load_fusion_routing(window)._opening_models()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for source, row in cases:
        try:
            rows.append(_measure(source, row, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {row['seed']}: {exc}") from exc
        if len(rows) % 10 == 0 or len(rows) == len(cases):
            print(f"compared {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows, paired)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the 400-deal pooled CLI comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    path = args.output_dir / "comparison.json"
    try:
        write_json(path, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"shorter opening probe comparison failed: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
