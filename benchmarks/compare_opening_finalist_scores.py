"""Compare frozen 20-node, 50-node, and averaged scores for the same finalists."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.calibrate_opening_tail_peak_floor import SUMMARY_KEY
from benchmarks.compare_initial_fallback_budget import _result
from benchmarks.compare_opening_finalist_counts import (
    ADVANCES, BASELINE, CAPS, RESERVED, SETTINGS as COUNT_SETTINGS, _inputs as _count_inputs, _summary as _count_summary,
)
from benchmarks.compare_opening_shortlist_probe_holdout import _shortlist
from benchmarks.compare_opening_two_stage_probe_holdout import _search_two_stage
from benchmarks.time_initial_branch_search import _check_result
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES
from learned_policy import _import_torch
from opening_fusion import score_pending_openings
from opening_probe_search import FIRST_PROBE_NODES, PROBE_DEPTH


CONTROL, FIRST, MEAN = RULES = ("frozen_50", "frozen_20", "mean_20_50")
SETTINGS = {"opening": COUNT_SETTINGS, "final_scores": list(RULES), "tie_break": "original_shortlist_order"}


def _inputs(verification, target, torch):
    source, prior, refs = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    scan, _ = read_file_reference(source, prior["inputs"]["opening_scan"]["verification"])
    cases, winners, value, scorer, upstream = _count_inputs(scan, target, torch)
    rows = prior["cases"]
    deals = [row["seed"] for row in rows]
    if (prior["settings"] != COUNT_SETTINGS or prior["deals"] != deals or deals != [case[0] for case in cases]
            or prior["summary"] != _count_summary(rows) or prior["summary"]["methods"][BASELINE]["winning_seeds"] != winners
            or prior["reserved_validation_deals"] != RESERVED or set(RESERVED).intersection(deals)
            or proof["byte_identical_reproduction"] is not True or proof["reserved_validation_deals_used"] is not False
            or proof["counts"]["selected_branches_checked"] != len(deals) * len(ADVANCES)):
        raise ValueError("the source is not the verified finalist count comparison")
    actual = {name: {key: _reference(*read_file_reference(source, ref), target) for key, ref in links.items()}
              for name, links in prior["inputs"].items()}
    if actual != upstream:
        raise ValueError("the live searches use different evidence from the archived comparison")
    return source, rows, value, scorer, {"finalist_counts": refs}


def _without_value(attempt):
    return {**attempt, "pending": {key: field for key, field in attempt["pending"].items() if key != "value"}}


def _final_scores(rule, early, late):
    if rule == CONTROL:
        return late
    if rule == FIRST:
        return early
    return [(first + second) / 2 for first, second in zip(early, late, strict=True)]


def _replay(source, row, name, choices, value, torch, output):
    archived = row["methods"][name]
    promoted = [entry["index"] for entry in archived["second_attempts"]]
    shortlist = {identity["index"]: (position, move) for position, (identity, move, _) in enumerate(choices)}
    first_indices = list(shortlist)
    cap = CAPS[name]
    fixed = row["fixed_cap_searches"][name]
    winning = [index for index in promoted if fixed[str(index)]["solved"]]
    if winning != archived["advanced_winning_indices"]:
        raise ValueError("the archived coverage and promoted winners differ")

    methods = {}
    finalist_scores = None
    for rule in RULES:
        def score(stage, nodes):
            raw = score_pending_openings(nodes, value, torch)
            if stage == FIRST_PROBE_NODES:
                first.update(zip(first_indices, raw, strict=True))
                return raw
            second.update(zip(promoted, raw, strict=True))
            return _final_scores(rule, [first[index] for index in promoted], raw)

        first, second = {}, {}
        trial, result, _ = _search_two_stage(choices, value, torch, score_nodes=score, advance=ADVANCES[name])
        if (trial["phase"] != "continuation" or trial["selected_limit"] != cap or trial["total_node_limit"] != FALLBACK_NODES
                or trial["first_attempts"] != row["first_attempts"]
                or list(map(_without_value, trial["second_attempts"])) != list(map(_without_value, archived["second_attempts"]))):
            raise ValueError("changing the final score changed the probes or the allocation")

        raw_scores = [{"index": index, "score_20": first[index], "score_50": second[index]} for index in promoted]
        if finalist_scores is None:
            finalist_scores = raw_scores
        if raw_scores != finalist_scores or not all(isfinite(score) for score in (*first.values(), *second.values())):
            raise ValueError("the frozen input scores changed between rules")
        if rule == CONTROL and (trial["second_attempts"] != archived["second_attempts"]
                                or any(trial[key] != archived[key] for key in ("selected_index", "solved", "branch_expanded_nodes"))):
            raise ValueError("the 50-node final score did not reproduce its baseline")

        scores = {entry["index"]: entry["pending"]["value"] for entry in trial["second_attempts"]}
        ordered = sorted(scores, key=lambda index: (-scores[index], shortlist[index][0]))
        chosen = trial["selected_index"]
        if chosen != ordered[0] or result.solved != (chosen in winning):
            raise ValueError("the final score or winning branch did not match the selection")
        _check_result(result, fixed[str(chosen)])
        trace_path = output / "traces" / f"seed_{row['seed']:06d}" / f"{name}_{rule}.json"
        outcome = _result(result, trace_path, output, row["seed"], cap, PROBE_DEPTH, prefix=(shortlist[chosen][1],))
        if rule == CONTROL and result.solved and trace_path.read_bytes() != read_file_reference(source, archived["outcome"]["trace"])[1]:
            raise ValueError("the 50-node baseline trace differs from its archive")
        methods[rule] = {"selected_index": chosen, "selection_order": ordered, "final_scores": scores,
                         "branch_expanded_nodes": trial["branch_expanded_nodes"], "outcome": outcome}
    return {"finalist_scores": finalist_scores, "winning_finalists": winning, "methods": methods}


def _measure(source, row, value, scorer, torch, output):
    choices = _shortlist(FreeCellGame(seed=row["seed"]), value, scorer, torch)
    if [identity for identity, _, _ in choices] != row["shortlist"]:
        raise ValueError("the opening shortlist changed")
    return {"seed": row["seed"], "advances": {name: _replay(source, row, name, choices, value, torch, output) for name in ADVANCES}}


def _summary(rows):
    groups = {}
    for name in ADVANCES:
        trials = [(row["seed"], row["advances"][name]) for row in rows]
        control_wins = {seed for seed, row in trials if row["methods"][CONTROL]["outcome"]["solved"]}
        groups[name] = {"final_cap": CAPS[name], "covered_seeds": [seed for seed, row in trials if row["winning_finalists"]], "methods": {}}
        for rule in RULES:
            won = {seed for seed, row in trials if row["methods"][rule]["outcome"]["solved"]}
            groups[name]["methods"][rule] = {
                "winning_seeds": sorted(won), "added_wins": sorted(won - control_wins), "lost_wins": sorted(control_wins - won),
                "changed_selections": [seed for seed, row in trials
                    if row["methods"][rule]["selected_index"] != row["methods"][CONTROL]["selected_index"]],
                "branch_expanded_nodes": sum(row["methods"][rule]["branch_expanded_nodes"] for _, row in trials),
            }
    return {"deals": len(rows), "advances": groups}


def run(verification, output):
    torch = _import_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source, cases, value, scorer, refs = _inputs(verification, output / "comparison.json", torch)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        try:
            rows.append(_measure(source, case, value, scorer, torch, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {case['seed']}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(cases)} branch deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": [row["seed"] for row in rows],
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": _summary(rows)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verification of the two versus three finalist comparison")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "comparison.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, ModuleNotFoundError) as exc:
        print(f"opening finalist score comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
