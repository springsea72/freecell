"""Compare both readouts and joint ranking on the same 40-node finalist pauses."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_short_probe_representatives as short
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH, OpeningBranchResult
from opening_fusion import score_pending_openings, score_pending_openings_with_readout
from opening_probe_search import PROBE_DEPTH, score_joint_opening_finalists, score_opening_promotion, search_opening_probes
from solver import FoundationStats, solve


BASELINE = short.BASELINE
LEARNED, FROZEN, JOINT = CHALLENGERS = ("learned_40", "frozen_40", "joint_40")
PROBE, CAP = 40, short.CAPS["right_40"]
GROUPS = ("historical", "review_8701_8800", "observed_8801_8900")
SETTINGS = {
    **{key: short.SETTINGS[key] for key in ("first_stage_nodes", "total_nodes", "first_probe_nodes", "shortlist_width", "finalists")},
    "representative": "rightmost_free_cell", "baseline": BASELINE, "methods": list(CHALLENGERS),
    "terminal_probe": PROBE, "terminal_cap": CAP, "joint_order": "worst_rank_then_learned_rank_then_shortlist_order",
    "history_gate": "retain_every_baseline_model_win_and_add_one",
    "observation_gate": "retain_every_routed_win_and_add_one_in_8801_8900",
}


def _inputs(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="summary_independently_recounted")
    receipt = json.loads(proof.read_bytes())
    if (report["settings"] != short.SETTINGS or report["reserved_validation_deals"] != short.failed.paired.pooled.RESERVED
            or receipt["selection_reproduced_before_observation"] is not True
            or receipt["reservation_disjointness_verified"] is not True
            or receipt["schedule_trials_reproduced"] != len(short.METHODS) * sum(len(report[name]["cases"]) for name in GROUPS)):
        raise ValueError("expected the verified rightmost-representative baseline and short probes")
    historical, review, observed = (read_file_reference(source, report["inputs"][key]["verification"])[0]
                                    for key in ("promotion_comparison", "review_120", "all_openings"))
    return historical, review, observed, report, evidence


def _scorers(name, model, readout, scores):
    value, torch, heads = model

    def promote(ranked, advance):
        selected, _ = score_opening_promotion(
            ranked, advance, lambda nodes: score_pending_openings_with_readout(nodes, value, torch, heads["20"]),
            preserve_frozen_leader=True,
        )
        return selected

    def terminal(attempts):
        positions = [attempt.position for attempt in attempts]
        nodes = [attempt.pending for attempt in attempts]
        learned = score_pending_openings_with_readout(nodes, value, torch, readout)
        frozen = score_pending_openings(nodes, value, torch)
        joint = score_joint_opening_finalists(positions, learned, frozen)
        for position, a, b, c in zip(positions, learned, frozen, joint, strict=True):
            scores[position] = {LEARNED: a, FROZEN: b, JOINT: c}
        return {LEARNED: learned, FROZEN: frozen, JOINT: joint}[name]

    return promote, terminal


def _search(name, model, readout, scores):
    promote, terminal = _scorers(name, model, readout, scores)

    def run(boards, score_nodes, **options):
        return search_opening_probes(boards, score_nodes, advance=short.COUNT, second_probe_nodes=PROBE,
                                     promote_finalists=promote, finalist_scorer=terminal, **options)

    return run


def _indexed_scores(shortlist, scores):
    return {str(shortlist[position]): values for position, values in scores.items()}


def _trial(name, choices, model, readout, root_expanded, *, audit):
    value, torch, _ = model
    scores = {}
    search = _search(name, model, readout, scores)((choice.board for choice in choices),
                                                  lambda _stage, nodes: score_pending_openings(nodes, value, torch))
    if search.chosen is None:
        raise ValueError("the verified 40-node shortlist no longer supplies a terminal queue")
    chosen, result = choices[search.chosen], search.result
    if search.phase == "continuation" and (search.limit, search.spent) != (CAP, FALLBACK_NODES):
        raise ValueError("the terminal scorer changed the shared 1,070-node continuation budget")
    expanded = {item.position: item.result.expanded_nodes for item in (*search.first, *search.second)}
    expanded[search.chosen] = result.expanded_nodes
    if sum(expanded.values()) != search.expanded or search.expanded > search.spent or search.spent > FALLBACK_NODES:
        raise ValueError("the budget did not cover all probe and continuation work")
    if audit and solve(chosen.board, search.limit, PROBE_DEPTH, collapse_symmetries=True) != result:
        raise ValueError("the selected queue disagrees with its independent fixed-cap search")
    branch = OpeningBranchResult(result, chosen.move, search.phase, search.spent, search.limit, search.expanded)
    probes = short.splits._describe_probes(choices, search)
    return {"probes": probes, "outcome": short.splits._opening_outcome(branch, root_expanded)
            }, _indexed_scores(probes["shortlist"], scores), result, chosen.move


def _shared_probes(probes):
    return {**probes, "selected_index": None,
            "second_attempts": [{key: val for key, val in row.items() if key != "score"} for row in probes["second_attempts"]]}


def _case(runtime, data, previous, target, *, saved, duplicate, traces):
    seed, baseline, route, continued = data
    if (previous["seed"], previous["route"], previous["continued_root_solved"]) != (seed, route, continued):
        raise ValueError("the shortlist scores changed the archived deal or pre-model route")
    if any(previous["methods"][BASELINE][key] != baseline[key] for key in ("probes", "outcome")):
        raise ValueError("the released schedule differs from the verified short-probe comparator")
    board = FreeCellGame(seed=seed)
    routing, model, readout = runtime
    root_expanded = baseline["first_stage_expanded_nodes"]
    if saved is not None:
        stats = FoundationStats()
        root = solve(board, FIRST_STAGE_NODES, INITIAL_DEPTH, collapse_symmetries=True, foundation_stats=stats)
        first = short.splits._first_stage(root, stats.peak_cards, stats.first_peak_expansion)
        if (root.expanded_nodes, first) != (root_expanded, baseline["first_stage"]):
            raise ValueError("the same-score evaluation no longer starts with the original root pause")
    choices = short.reps._rightmost_choices(board, *routing._opening_models())
    arms = {BASELINE: {"probes": baseline["probes"], "outcome": baseline["outcome"]}}
    previous_40 = previous["methods"]["right_40"]
    common_probes = _shared_probes(previous_40["probes"])
    same_scores = None
    for name in CHALLENGERS:
        arm, scores, result, opening = _trial(name, choices, model, readout, root_expanded, audit=saved is not None)
        if _shared_probes(arm["probes"]) != common_probes or (same_scores is not None and scores != same_scores):
            raise ValueError("the scorers did not receive identical shortlist and finalist observations")
        if name == LEARNED and any(arm[key] != previous_40[key] for key in ("probes", "outcome")):
            raise ValueError("the learned single readout changed its verified right-40 result")
        same_scores = scores
        if saved is not None:
            short.paired_routes._check_trace(target, target, duplicate, seed, name, saved["methods"][name], result, opening, None, traces)
            if result.solved:
                arm["winning_path"] = saved["methods"][name]["winning_path"]
        elif result.solved:
            short.splits._record_path(target.parent, seed, name, arm, result, opening, [])
        arms[name] = arm
    return {"seed": seed, "route": route, "continued_root_solved": continued, "same_pause_scores": same_scores, "methods": arms}


def _section(runtime, cases, previous, target, name, *, recorded=None, duplicate=None, traces=None):
    saved = [None] * len(cases) if recorded is None else recorded["cases"]
    rows = []
    for data, old, row in zip(cases, previous, saved, strict=True):
        rows.append(_case(runtime, data, old, target, saved=row, duplicate=duplicate, traces=traces))
        if len(rows) % 25 == 0 or len(rows) == len(cases):
            print(f"compared both 40-node readouts on {len(rows)}/{len(cases)} {name} pauses", file=sys.stderr, flush=True)
    wins, routed = {}, {}
    for method in (BASELINE, *CHALLENGERS):
        wins[method] = {row["seed"] for row in rows if row["methods"][method]["outcome"]["solved"]}
        if name != "historical":
            routed[method] = {row["seed"] for row in rows if (row["methods"][method]["outcome"]["solved"]
                                                            if row["route"] == short.routes.MODEL else row["continued_root_solved"])}
    summary = {}
    for method in wins:
        summary[method] = {"wins": sorted(wins[method]), "added": sorted(wins[method] - wins[BASELINE]), "lost": sorted(wins[BASELINE] - wins[method]),
                           "expanded_nodes": sum(row["methods"][method]["outcome"]["total_expanded_nodes"] for row in rows)}
        if routed:
            summary[method].update(routed_wins=sorted(routed[method]), routed_added=sorted(routed[method] - routed[BASELINE]),
                                   routed_lost=sorted(routed[BASELINE] - routed[method]))
    return {"cases": rows, "summary": summary}


def _build(proof, target, *, recorded=None, duplicate=None):
    partner_proof, review_proof, scan_proof, previous, evidence = _inputs(proof, target)
    (historical_proof, _, _), _, _ = short.wider._plans(partner_proof, target)
    historical_model, hist, refs = short.partners._historical(historical_proof, target)
    historical = [(seed, baseline["trial"], route, continued) for seed, _, _, baseline, route, continued in hist]
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    traces = set()
    common = {"duplicate": duplicate, "traces": traces}
    sections = {"historical": _section(historical_model, historical, previous["historical"]["cases"], target, "historical",
                                       recorded=None if recorded is None else recorded["historical"], **common)}
    summary = sections["historical"]["summary"]
    eligible = [method for method in CHALLENGERS if summary[method]["added"] and not summary[method]["lost"]]
    chosen = min(eligible, default=BASELINE, key=lambda method: (-len(summary[method]["wins"]), summary[method]["expanded_nodes"],
                                                                 CHALLENGERS.index(method)))
    lock = {"selected": chosen, "eligible": eligible}
    path = target.with_name("selection.json")
    if recorded is None:
        write_json(path, lock)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, recorded["selection"], path.name)
        if json.loads(raw) != lock:
            raise ValueError("the historical rule did not reproduce before opening observation outcomes")
    print(f"locked {chosen}; opening observed deals", file=sys.stderr, flush=True)
    old_review, _ = short.partners._review(review_proof, target, historical_proof, refs["locked_40_readout"])
    review = [(seed, baseline["trial"], route, continued) for seed, _, _, baseline, route, continued in old_review]
    recent_model, recent, first_wins, _, _ = short._observed(scan_proof, target)
    all_seeds = {case[0] for group in (historical, review, recent) for case in group}
    reserved = short.failed.paired.pooled.RESERVED
    if len(all_seeds) != len(historical) + len(review) + len(recent) or all_seeds.intersection(reserved):
        raise ValueError("the paired pause groups overlap each other or the next fresh cohort")
    for name, cases, model in (("review_8701_8800", review, historical_model), ("observed_8801_8900", recent, recent_model)):
        sections[name] = _section(model, cases, previous[name]["cases"], target, name,
                                  recorded=None if recorded is None else recorded[name], **common)
    qualifies = bool(sections["observed_8801_8900"]["summary"][chosen]["routed_added"] and not any(
        sections[name]["summary"][chosen]["routed_lost"] for name in GROUPS[1:]))
    return {"inputs": {"short_probe_comparison": evidence}, "settings": SETTINGS, "selection": _reference(path, raw, target),
            "selected": chosen, **sections, "observed_first_stage_wins": first_wins, "reserved_validation_deals": reserved,
            "qualifies_for_fresh_validation": qualifies}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical same-pause comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["short_probe_comparison"]["verification"])
    rebuilt, traces = _build(proof, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("the independently reproduced terminal scores, decisions or traces differ")
    counts = {name: len(report[name]["cases"]) for name in GROUPS}
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "selection_reproduced_before_observation": True, "first_stage_pauses_reproduced": counts,
            "same_pause_trials_reproduced": sum(counts.values()) * len(CHALLENGERS),
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 2}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path)
    task.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target, report = comparison, _build(args.verification.resolve(), comparison)[0]
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            report = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, report)
    except (KeyError, IndexError, ImportError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"same-pause finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
