"""Diagnose the 17 observation-only misses in the locked root-first holdout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_root_first_single_openings as collection
from benchmarks import compare_locked_root_first_single_opening as holdout
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from opening_probe_search import PROBE_DEPTH
from trace_io import move_to_dict


paired = holdout.paired
CAPS = (*collection.OPENING_CAPS, paired.CAP)
SETTINGS = {
    "root_nodes": paired.TOTAL, "single_opening_caps": list(CAPS), "shortlist_width": paired.OPENING_CANDIDATE_LIMIT,
    "ordinary_model_cap": paired.CAP, "replacement": "one_partner_preserve_frozen_leader_and_replay_every_potentially_winning_panel",
    "scope": "observation_only_neither_fit_nor_calibrate_on_any_of_the_50_holdout_deals",
}
FOCUS = 12551


def _inputs(proof, target):
    source, report, refs = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    lock, _ = read_file_reference(source, report["inputs"]["verified_locked_candidate"]["verification"])
    runtime, fits, excluded, previous = holdout._inputs(lock, source)
    cases = report["cases"]
    summary = holdout._summary(cases)
    if (report["settings"] != holdout.SETTINGS or report["inputs"] != previous or report["deals"] != holdout.DEALS
            or [row["seed"] for row in cases] != holdout.DEALS or report["excluded_observation_deals"] != excluded
            or set(excluded).intersection(holdout.DEALS) or summary != report["summary"] or summary["qualifies"]
            or summary["switched"] != [FOCUS] or summary["added"] or summary["lost"]
            or not receipt["byte_identical_reproduction"] or not receipt["locked_readouts_used_without_refitting"]
            or receipt["full_game_arms_reproduced"] != 2 * len(cases) or receipt["gate_scores_reproduced"] != len(summary["root_gate_scores"])):
        raise ValueError("expected the verified and isolated locked 50-deal comparison")
    misses = [row for row in cases if not row["methods"][holdout.INCUMBENT]["outcome"]["solved"]]
    if Counter(row["methods"][holdout.INCUMBENT]["initial_route"] for row in misses) != {paired.ROOT: 8, paired.MODEL: 9}:
        raise ValueError("the diagnostic cohort must contain exactly eight root and nine model misses")
    return misses, runtime, fits, sorted(set(excluded) | set(holdout.DEALS)), {"verified_locked_holdout": refs}


def _opening_labels(seed, known, runtime, output, *, audit):
    choices = paired.promotion._choices(seed, runtime)
    results = []
    for position, (choice, archived) in enumerate(zip(choices, known, strict=True), 1):
        identity = {"index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class, "position": position}
        if any(archived[key] != value for key, value in identity.items()) or archived["terminal_cap"] != paired.CAP:
            raise ValueError("the reduced budgets did not use the same shortlist as the existing model branch")
        measured_min, winner, measured = collection._measure(choice, audit=audit)
        terminal = archived["outcome"]
        if terminal["solved"]:
            minimum = terminal["generated_nodes"] + 1
            if minimum > CAPS[-2]:
                winner = collection._boundary(choice, minimum, audit=audit)
            expected_min = minimum if minimum <= CAPS[-2] else None
            if (measured_min != expected_min or winner is None
                    or paired.collection._head(winner) != {k: v for k, v in terminal.items() if k != "trace"}):
                raise ValueError("the measured short and full-cap results disagree on the winning boundary")
            trace = paired._arm(seed, winner, output, f"minimum_{choice.index}_{minimum}.json", minimum,
                                PROBE_DEPTH, opening=choice.move)["trace"]
            target = output / "comparison.json"
            min_data, full_data = (json.loads(read_file_reference(target, ref)[1]) for ref in (trace, terminal["trace"]))
            min_data["max_nodes"] = paired.CAP
            if min_data != full_data:
                raise ValueError("the minimum winning result changes the 910-node path")
        else:
            if measured_min is not None:
                raise ValueError("a short-budget win contradicted the 910-node result")
            minimum, trace = None, None
        results.append({**identity, "minimum_nodes": minimum, "minimum_trace": trace,
                        "budgets": {**measured, str(paired.CAP): terminal}})
    return results


def _case(archived, runtime, fits, output, *, audit):
    seed = archived["seed"]
    actual = holdout._case(seed, runtime, fits, output, audit=audit)
    if actual != archived:
        raise ValueError("the incumbent and locked outcomes changed before diagnosis")
    incumbent, locked = (actual["methods"][name] for name in (holdout.INCUMBENT, holdout.CANDIDATE))
    data, _ = paired._case(seed, runtime, output, audit=audit, label_openings=True)
    if data["route"] != incumbent["initial_route"] or data["won"] or data["first_stage"] != incumbent["first_stage"]["outcome"]:
        raise ValueError("the diagnostic search changed the original first-stage route or result")
    ordinary = data["root"]["direct"] if data["route"] == paired.ROOT else data["model"]
    if any(ordinary[key] != incumbent[key] for key in ("allocated", "expanded", "outcome")):
        raise ValueError("the original model or root result differs from the holdout")
    candidates = _opening_labels(seed, data["opening_limits"], runtime, output, audit=audit)
    by_index = {candidate["index"]: candidate for candidate in candidates}
    winning = {str(cap): [row["index"] for row in candidates if row["budgets"][str(cap)]["solved"]] for cap in CAPS}
    decision = locked.get("decision")
    decision_detail = None
    if decision is not None:
        for opening in decision["candidates"]:
            observed = by_index[opening["index"]]
            if any(observed[k] != opening[k] for k in ("position", "move", "symmetry_class")):
                raise ValueError("the diagnostic shortlist changed the locked gate's opening coordinates")
        proposed = decision["proposed"]
        budget = str(holdout.OPENING_CAP)
        possible = winning[budget]
        attempted = locked["route"] == holdout.study.OPENING
        if attempted and locked["outcome"] != by_index[proposed]["budgets"][budget]:
            raise ValueError("the live gate-selected opening differs from its standalone budget result")
        decision_detail = {"route": locked["route"], "proposed": proposed, "score": decision["score"], "cutoff": decision["cutoff"],
                           "proposed_wins_at_900": proposed in possible, "winning_openings_at_900": possible}
    return {"seed": seed, "incumbent_route": data["route"], "original_queue": data["root"], "ordinary_model": data["model"],
            "nominated_finalists": data["nominated_finalists"], "replacements": data["replacements"],
            "openings": candidates, "winning_openings": winning, "locked_decision": decision_detail}


def _summary(rows):
    cap, tail = str(holdout.OPENING_CAP), str(paired.CAP)
    gates = [(row, row["locked_decision"]) for row in rows if row["locked_decision"] is not None]
    return {"routes": dict(Counter(row["incumbent_route"] for row in rows)),
            "candidate_count": sum(len(row["openings"]) for row in rows),
            "candidate_budget_count": sum(len(candidate["budgets"]) for row in rows for candidate in row["openings"]),
            "standalone_winning_deals": {str(limit): [row["seed"] for row in rows if row["winning_openings"][str(limit)]] for limit in CAPS},
            "original_queue_wins": [row["seed"] for row in rows if row["original_queue"]["direct"]["outcome"]["solved"]],
            "ordinary_model_wins": [row["seed"] for row in rows if row["ordinary_model"]["outcome"]["solved"]],
            "replacement_wins": [row["seed"] for row in rows if any(arm["outcome"]["solved"] for arm in row["replacements"])],
            "replacements_replayed": sum(not arm.get("bounded_by_candidate_cap", False) for row in rows for arm in row["replacements"]),
            "replacements_bounded": sum(arm.get("bounded_by_candidate_cap", False) for row in rows for arm in row["replacements"]),
            "winner_outside_panel": [row["seed"] for row in rows if set(row["winning_openings"][tail]) - set(row["nominated_finalists"])],
            "winner_inside_unselected_panel": [row["seed"] for row in rows if set(row["winning_openings"][tail]).intersection(
                                                row["nominated_finalists"]) - {row["ordinary_model"]["selected"]}],
            "gate_kept_root_with_opening_win": [row["seed"] for row, gate in gates if gate["route"] != holdout.study.OPENING and row["winning_openings"][cap]],
            "gate_switched_but_missed_winner": [row["seed"] for row, gate in gates if gate["route"] == holdout.study.OPENING
                                                and row["winning_openings"][cap] and not gate["proposed_wins_at_900"]],
            "gate_without_an_opening_win": [row["seed"] for row, _ in gates if not row["winning_openings"][cap]],
            "without_tested_winning_queue": [row["seed"] for row in rows if not row["winning_openings"][tail]
                and not row["original_queue"]["direct"]["outcome"]["solved"] and not row["ordinary_model"]["outcome"]["solved"]
                and not any(arm["outcome"]["solved"] for arm in row["replacements"])]}


def _run(proof, output, *, audit=False):
    misses, runtime, fits, excluded, refs = _inputs(proof, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=audit)
    rows = []
    for row in misses:
        try:
            rows.append(_case(row, runtime, fits, output, audit=audit))
        except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"deal {row['seed']}: {exc}") from exc
        print(f"checked the root queue, eight openings and model panels on {row['seed']}", file=sys.stderr, flush=True)
    return {"settings": SETTINGS, "inputs": refs, "diagnostic_deals": [row["seed"] for row in rows], "excluded_observation_deals": excluded,
            "summary": _summary(rows), "focus_deal": FOCUS, "cases": rows}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical diagnostic reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_locked_holdout"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as directory:
        output = Path(directory)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for folder in (primary.parent, duplicate.parent):
            if traces != {path.relative_to(folder) for path in (folder / "traces").rglob("*.json")}:
                raise ValueError("the diagnostic winning trace inventories differ")
        for path in (Path(primary.name), *sorted(traces)):
            paths = (primary.parent / path, duplicate if path == Path(primary.name) else duplicate.parent / path, output / path)
            if same_file_path(paths[0], paths[1]) or paths[0].read_bytes() != paths[1].read_bytes() or paths[0].read_bytes() != paths[2].read_bytes():
                raise ValueError(f"the cold diagnostic search changed {path}")
    stats = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "original_queues_reproduced": len(report["cases"]), "candidate_queues_reproduced": stats["candidate_count"],
            "candidate_budget_results_reproduced": stats["candidate_budget_count"], "replacement_panels_reproduced": stats["replacements_replayed"],
            "bounded_replacement_panels_verified": stats["replacements_bounded"],
            "bounded_replacement_witnesses_reproduced": sum(any(arm.get("bounded_by_candidate_cap", False) for arm in row["replacements"])
                                                           for row in report["cases"]),
            "minimum_opening_limits_reproduced": sum(candidate["minimum_nodes"] is not None for row in report["cases"] for candidate in row["openings"]),
            "winning_traces_reproduced": len(traces),
            "diagnostic_deals_used_for_fitting": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verification is not None:
            target, report = primary, _run(args.verification.resolve(), output)
        else:
            duplicate = args.compare_to.resolve()
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, duplicate)):
                raise ValueError("write verification to a separate file")
            report = _verify(primary, duplicate, target)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"locked single-opening diagnosis failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
