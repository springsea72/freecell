"""Replay 40-only and 120-only finalist selection, then check the history-selected policy."""

import argparse
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import build_narrow_window_finalist_labels as labels
from benchmarks import compare_historical_third_slot_finalists as history
from benchmarks import compare_narrow_window_later_finalist_probes as late
from benchmarks import compare_narrow_window_opening_representatives as reps
from benchmarks import compare_paused_initial_routes as routes
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.train_refreshed_opening_pause_heads import _reproduction_file
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame


CONTROL = "joint"
PROBE = history.PROBE
METHODS = {"score_40": late.ranks.EARLIER, "score_120": PROBE}
LOCK = "selection.json"
SETTINGS = {**history.SETTINGS, "scope": "single_score_terminal_replays", "methods": [CONTROL, *METHODS],
            "historical_gate": "retain_all_original_panel_wins_and_add_a_win",
            "selection_order": ["original_panel_wins_descending", "original_panel_expanded_nodes_ascending", "method_order"],
            "observation_after_freeze": True}


def _history_inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    proof, _ = read_file_reference(source, report["inputs"]["third_promotion_fit"]["verification"])
    routing, model, readout, cases, refs = history._inputs(proof, source)
    receipt, rows = json.loads(verification.read_bytes()), report["cases"]
    if (
        report["inputs"] != refs or report["settings"] != history.SETTINGS or report["summary"] != history._summary(rows)
        or receipt["archived_model_trials_reproduced"] != len(cases)
        or receipt["forced_model_trials_reproduced"] != report["summary"]["forced_substitution_count"]
        or receipt["reservation_disjointness_verified"] is not True or report["reserved_validation_deals"] != labels.RESERVED
        or [row["seed"] for row in rows] != [case[0]["seed"] for case in cases]
    ):
        raise ValueError("expected the verified fixed-budget historical panels and substitutions")
    batches = []
    for row, (coverage, labeled, archived) in zip(rows, cases, strict=True):
        seed = row["seed"]
        initial = history._initial(seed, archived, labeled)
        fixed = {str(label["index"]): {key: value for key, value in label["outcome"].items() if key != "trace"} for label in labeled}
        expected = {"archived_finalists": coverage["baseline_promoted"]}
        if coverage["third_slot_can_add_deal_coverage"]:
            expected.update({f"forced_{i}_3": [*coverage["baseline_promoted"][:2], i] for i in coverage["unpromoted_winning_indices"]})
        if {name: arm["finalists"] for name, arm in row["panels"].items()} != expected:
            raise ValueError("a historical finalist panel differs from its independently verified labels")
        batches.append((seed, initial, fixed, row["panels"], archived["route"], None))
    return routing, model, readout, batches, {"historical_joint_comparison": evidence,
                                             "locked_40_readout": _reference(*read_file_reference(source, refs["locked_40_readout"]), target)}


def _review_inputs(verification, target, readout_reference):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    previous, _ = read_file_reference(source, report["inputs"]["frozen_readout_comparison"]["verification"])
    _, _, _, cases, refs = late._inputs(previous, source)
    receipt = json.loads(verification.read_bytes())
    rows = report["cases"]
    if (
        report["inputs"] != refs or report["settings"] != late.SETTINGS or report["summary"] != late._summary(rows)
        or report["reserved_validation_deals"] != labels.RESERVED
        or receipt["reservation_disjointness_verified"] is not True
        or receipt["model_trials_reproduced"] != len(late.PROBES) * sum(len(row["panels"]) for row in rows)
        or _reference(*read_file_reference(source, refs["locked_readout"]), target) != readout_reference
    ):
        raise ValueError("the observation panels or locked 40-node readout differ")
    batches = []
    for row, (representative, _, _) in zip(rows, cases, strict=True):
        seed = row["seed"]
        if seed != representative["seed"] or seed not in labels.PARTITIONS["review"]:
            raise ValueError("the replay must use only the isolated observed pauses")
        initial = {**representative["methods"][reps.CANDIDATE], "seed": seed,
                   "updated_20": representative["diagnostics"][reps.CANDIDATE]["updated_20"]}
        panels = {name: {**panel["probes"][str(PROBE)], "finalists": panel["finalists"]} for name, panel in row["panels"].items()}
        batches.append((seed, initial, row["fixed_cap_winners"][str(PROBE)], panels,
                        row["recorded_route"], row["recorded_continuation_solved"]))
    return batches, evidence


def _outcome(arm):
    trial = arm["trial"]
    return {"selected_index": trial["probes"]["selected_index"], "solved": trial["outcome"]["solved"],
            "total_expanded_nodes": trial["outcome"]["total_expanded_nodes"]}


def _replay(target, routing, model, readout, cases, methods, name, *, recorded=None, duplicate=None, traces=None):
    rows = []
    old = [None] * len(cases) if recorded is None else recorded
    for (seed, initial, fixed, panels, route, continued), saved in zip(cases, old, strict=True):
        if saved is not None and (saved["seed"] != seed or saved["panels"].keys() != panels.keys()):
            raise ValueError("the original replay panel inventory changed")
        board = FreeCellGame(seed=seed)
        results = {}
        for panel, baseline in panels.items():
            finalists = baseline["finalists"]
            arms = {}
            for method in methods:
                previous = None if saved is None else saved["panels"][panel]["alternatives"][method]
                arm = late._arm(board, target, routing, model, readout, initial, panel, finalists, None, fixed, PROBE,
                                saved=previous, duplicate=duplicate, traces=traces, score_stage=METHODS[method])
                if arm["rankings"] != baseline["rankings"] or arm["observations"] != baseline["observations"]:
                    raise ValueError("changing finalist score altered the actual 40- or 120-node pause")
                arms[method] = arm
            results[panel] = {"finalists": finalists, "joint_control": _outcome(baseline), "alternatives": arms}
        rows.append({"seed": seed, "recorded_route": route, "recorded_continuation_solved": continued, "panels": results})
        if len(rows) % 20 == 0 or len(rows) == len(cases):
            print(f"replayed the {name} selection on {len(rows)}/{len(cases)} deals", file=sys.stderr, flush=True)
    return rows


def _summary(rows, methods):
    result = {}
    for method in (CONTROL, *methods):
        wins, forced, expanded, routed_wins = [], [], 0, []
        for row in rows:
            for name, panel in row["panels"].items():
                outcome = panel["joint_control"] if method == CONTROL else _outcome(panel["alternatives"][method])
                if name == "archived_finalists":
                    expanded += outcome["total_expanded_nodes"]
                    if outcome["solved"]:
                        wins.append(row["seed"])
                    routed_solved = outcome["solved"] if row["recorded_route"] == routes.MODEL else row["recorded_continuation_solved"]
                    if routed_solved:
                        routed_wins.append(row["seed"])
                elif outcome["solved"]:
                    forced.append({"seed": row["seed"], "panel": name, "opening_index": outcome["selected_index"]})
        result[method] = {"original_panel_winning_seeds": wins, "forced_panel_wins": forced,
                          "original_panel_total_expanded_nodes": expanded}
        if rows and rows[0]["recorded_continuation_solved"] is not None:
            result[method]["wins_with_recorded_routing"] = routed_wins
    return result


def _select(summary):
    control = set(summary[CONTROL]["original_panel_winning_seeds"])
    pairs, qualified = {}, []
    for method in METHODS:
        wins = set(summary[method]["original_panel_winning_seeds"])
        added, lost = sorted(wins - control), sorted(control - wins)
        pairs[method] = {"added": added, "lost": lost}
        if added and not lost:
            qualified.append(method)
    selected = min(qualified, key=lambda method: (-len(pairs[method]["added"]),
                                                  summary[method]["original_panel_total_expanded_nodes"], list(METHODS).index(method)),
                   default=CONTROL)
    return {"historical_original_panel_pairs": pairs, "selected_method": selected}


def _build(historical, observed, target, *, recorded=None, duplicate=None):
    routing, model, readout, cases, refs = _history_inputs(historical, target)
    if recorded is None:
        target.parent.mkdir(parents=True, exist_ok=False)
    traces = set()
    rows = _replay(target, routing, model, readout, cases, METHODS, "historical",
                   recorded=None if recorded is None else recorded["historical"]["cases"], duplicate=duplicate, traces=traces)
    summary = _summary(rows, METHODS)
    selection = _select(summary)
    if recorded is None:
        path = target.parent / LOCK
        write_json(path, selection)
        raw = path.read_bytes()
    else:
        path, raw = _reproduction_file(target, duplicate, recorded["selection"], LOCK)
        if selection != json.loads(raw):
            raise ValueError("the history-selected rule differs before opening observation input")
    selected = json.loads(raw)["selected_method"]
    reviewed = None
    if selected != CONTROL:
        if observed is None:
            raise ValueError("the qualified historical selection requires its isolated observation archive")
        print(f"locked {selected} on historical outcomes; opening the separate observation panels", file=sys.stderr, flush=True)
        cases, evidence = _review_inputs(observed, target, refs["locked_40_readout"])
        refs["observation_joint_comparison"] = evidence
        review = _replay(target, routing, model, readout, cases, (selected,), "observation",
                         recorded=None if recorded is None else recorded["observation"]["cases"], duplicate=duplicate, traces=traces)
        reviewed = {"cases": review, "summary": _summary(review, (selected,))}
    return {"inputs": refs, "settings": SETTINGS, "selection": _reference(path, raw, target),
            "selected_method": selected, "historical": {"cases": rows, "summary": summary},
            "observation": reviewed, "reserved_validation_deals": labels.RESERVED}, traces


def verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected two independent byte-identical single-score comparisons")
    report = json.loads(raw)
    prior, _ = read_file_reference(comparison, report["inputs"]["historical_joint_comparison"]["verification"])
    ref = report["inputs"].get("observation_joint_comparison")
    observed = read_file_reference(comparison, ref["verification"])[0] if ref is not None else None
    rebuilt, traces = _build(prior, observed, comparison, recorded=report, duplicate=duplicate)
    if report != rebuilt or any({p.relative_to(root) for p in (root / "traces").rglob("*.json")} != traces
                                for root in (comparison.parent, duplicate.parent)):
        raise ValueError("independent replay decisions, selection or trace files differ")
    return {"report": _reference(comparison, raw, target), "summary_independently_recounted": True,
            "reservation_disjointness_verified": True, "byte_identical_reproduction": True,
            "historical_trials_reproduced": len(METHODS) * sum(len(row["panels"]) for row in report["historical"]["cases"]),
            "selection_reproduced_before_observation": True,
            "observation_trials_reproduced": sum(len(row["panels"]) for row in report["observation"]["cases"]) if report["observation"] else 0,
            "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 2}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--history-verification", type=Path, help="verified historical joint-rank replays")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--review-verification", type=Path, help="verified 8701–8800 120-node finalist comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.history_verification is None) != (args.review_verification is None):
        parser.error("--history-verification and --review-verification must be supplied together")
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.history_verification is not None:
            target, result = comparison, _build(args.history_verification.resolve(), args.review_verification.resolve(), comparison)[0]
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to.resolve(), target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"single-score finalist comparison failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
