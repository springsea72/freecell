"""Compare two released modes with the frozen first-rank final rule on 7551–7600."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_matched_opening_final_scores import (
    CONTROL, FIRST, RESERVED, SETTINGS as HISTORY_SETTINGS, SUMMARY_KEY, _inputs as _history_inputs, _summary as _history_summary,
)
from benchmarks.compare_matched_opening_finalist_counts import BASELINE, CAPS
from benchmarks.compare_matched_opening_finalist_holdout import _audit_cohort, _capture_candidate, _outcome, _probes, _summary
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, MATCHED, _case, _diagnose_branch, _references
from benchmarks.time_initial_branch_search import _result_fields
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_first_probe_cli_replication import _check_promotion
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES
from opening_probe_search import ADVANCE, PROBE_DEPTH, SECOND_PROBE_NODES, search_opening_probes
from replay import SEARCH_COUNT_FIELDS
from solver import solve
from trace_io import move_to_dict


FINAL_RANK = "pairwise_74_20_final_rank"
METHODS = (FROZEN, MATCHED, FINAL_RANK)
SETTINGS = {"search_history": HISTORY_SETTINGS, "terminal_methods": [FROZEN, MATCHED], "candidate": FINAL_RANK,
            "candidate_final_rule": FIRST, "finalists": ADVANCE, "final_cap": CAPS[BASELINE],
            "total_nodes": FIRST_STAGE_NODES + FALLBACK_NODES, "retry_options": []}


def _inputs(verification, target):
    source, history, evidence = _archive(verification, target, summary_key=SUMMARY_KEY)
    proof = json.loads(verification.read_bytes())
    replication_proof, _ = read_file_reference(source, history["inputs"]["replication"]["verification"])
    cases, routing, refs = _history_inputs(replication_proof, target)
    rows = history["cases"]
    summaries = history["summary"]["advances"][BASELINE]["methods"]
    if (history["settings"] != HISTORY_SETTINGS or _references(source, history["inputs"], target) != refs
            or history["reserved_validation_deals"] != RESERVED or history["summary"] != _history_summary(rows)
            or history["deals"] != [row["seed"] for _, row in cases] or history["deals"] != [row["seed"] for row in rows]
            or proof["byte_identical_reproduction"] is not True or proof["reservation_disjointness_verified"] is not True
            or proof["archived_controls_checked"] != len(rows) * 2 or proof["final_choices_checked"] != len(rows) * 6
            or summaries[FIRST]["added_wins"] != [7547] or summaries[FIRST]["lost_wins"]
            or summaries[FIRST]["branch_expanded_nodes"] >= summaries[CONTROL]["branch_expanded_nodes"]):
        raise ValueError("expected the verified historical selection of the final rule")
    terminal, raw = read_file_reference(target, refs["replication"]["report"])
    earlier = json.loads(raw)
    window, window_raw = read_file_reference(terminal, earlier["inputs"]["window"])
    fit, fit_raw = read_file_reference(terminal, earlier["inputs"]["fit"])
    count, splits = _replication_plan(target, refs, earlier["splits"], earlier["historical_deals_isolated"], earlier["deals"], RESERVED)
    if count != 3800 or set(RESERVED).intersection(earlier["pooled_deals"]):
        raise ValueError("the reserved deals do not follow the accepted historical evaluations")
    return window, fit, routing, count, splits, {"historical_final_scores": evidence, "replication": refs["replication"],
        "window": _reference(window, window_raw, target), "fit": _reference(fit, fit_raw, target),
        "readout": refs["readout"], "frozen_manifest": refs["frozen_manifest"]}


def _candidate(board, routing, *, final_scores=None):
    observed_final_scores = []

    def probes(boards, score_nodes, **options):
        def scores(stage, nodes):
            raw = score_nodes(stage, nodes)
            if stage == SECOND_PROBE_NODES:
                observed_final_scores.extend(raw)
                if final_scores is not None:
                    return final_scores(nodes)
                # The remaining second-stage queues retain their first-stage rank order.
                return list(range(-1, -1 - len(raw), -1))
            return raw

        return search_opening_probes(boards, scores, **options)

    live, captured = _capture_candidate(board, routing, probes)
    return live, captured, observed_final_scores


def _branch_details(captured, observed):
    choices, search = captured
    first, second = _probes(choices, search.first), _probes(choices, search.second)
    pending = [entry for entry in second if entry["score"] is not None]
    late_scores = {str(entry["opening_index"]): score for entry, score in zip(pending, observed, strict=True)}
    fixed = {}
    for probe in search.second:
        choice = choices[probe.position]
        result = solve(choice.board, CAPS[BASELINE], PROBE_DEPTH, collapse_symmetries=True)
        fixed[str(choice.index)] = _result_fields(result)
        if search.chosen == probe.position and search.limit == CAPS[BASELINE] and result != search.result:
            raise ValueError("the candidate continuation differs from a fresh search at 1,080 nodes")
    return {"first_attempts": first, "second_attempts": second, "observed_frozen_scores": late_scores,
            "selected_index": None if search.chosen is None else choices[search.chosen].index,
            "fixed_cap_searches": fixed}


def _check_trial(row, *, candidate=FINAL_RANK, expected_scores=None):
    diagnostics = row["model_diagnostics"]
    _check_promotion(row)
    baseline = diagnostics["methods"][MATCHED]
    trial = diagnostics["methods"][candidate]
    outcomes = row["methods"]
    promoted = [entry["opening_index"] for entry in trial["second_attempts"]]
    if trial["first_attempts"] != baseline["first_attempts"] or [
            {**entry, "score": trial["observed_frozen_scores"].get(str(entry["opening_index"]))}
            for entry in trial["second_attempts"]] != baseline["second_attempts"]:
        raise ValueError("the final ranking changed the shared probes or promotions")
    for key in ("opening_probe_phase", "opening_nodes_allocated", "selected_opening_nodes", "node_limit"):
        if outcomes[candidate][key] != outcomes[MATCHED][key]:
            raise ValueError("the final ranking changed the budget or termination stage")
    pending = [entry for entry in trial["second_attempts"] if entry["score"] is not None]
    chosen = trial["selected_index"]
    if expected_scores is None:
        expected_scores = list(range(-1, -1 - len(pending), -1))
    positions = {index: rank for rank, index in enumerate(diagnostics["shortlist"])}
    ranked = list(zip(pending, expected_scores, strict=True))
    expected = baseline["selected_index"]
    if ranked:
        best = min(ranked, key=lambda item: (-item[1], positions[item[0]["opening_index"]]))
        expected = best[0]["opening_index"]
    if (chosen != expected or [entry["score"] for entry in pending] != expected_scores
            or set(trial["observed_frozen_scores"]) != {str(entry["opening_index"]) for entry in pending}):
        raise ValueError("the candidate did not select the highest-scoring remaining queue")
    legal = list(map(move_to_dict, FreeCellGame(seed=row["seed"]).generate_legal_moves()))
    if ((chosen is not None and chosen not in diagnostics["shortlist"])
            or (None if chosen is None else legal[chosen - 1]) != outcomes[candidate]["opening"]):
        raise ValueError("the candidate opening differs from its coordinate")
    fixed = trial["fixed_cap_searches"]
    if set(fixed) != set(map(str, promoted)) or any(not 0 <= result["generated_nodes"] < CAPS[BASELINE] for result in fixed.values()):
        raise ValueError("the direct finalist searches do not match their fixed cap")
    initial_costs = set()
    for method, branch in diagnostics["methods"].items():
        result = outcomes[method]
        index = branch["selected_index"]
        if method != FROZEN and index is not None and result["node_limit"] == CAPS[BASELINE]:
            checked = fixed[str(index)]
            if any(result[key] != checked[key] for key in (*SEARCH_COUNT_FIELDS, "reason", "solved", "expanded_nodes")):
                raise ValueError("a selected queue disagrees with its fresh fixed-cap search")
        expansions = {entry["opening_index"]: entry["expanded_nodes"] for entry in (*branch["first_attempts"], *branch["second_attempts"])}
        if index is not None:
            expansions[index] = result["expanded_nodes"]
        initial_costs.add(result["total_expanded_nodes"] - sum(expansions.values()))
    if len(initial_costs) != 1:
        raise ValueError("the configurations disagree on shared initial expansion cost")
    return chosen != baseline["selected_index"], len(fixed)


def run(verification, output):
    output = output.resolve()
    target = output / "comparison.json"
    window, fit, routing, count, splits, refs = _inputs(verification, target)
    control_routing = {FROZEN: load_fusion_routing(window), MATCHED: routing}
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in RESERVED:
            try:
                row = _case(seed, window, fit, output, scratch)
                live, captured, observed = _candidate(FreeCellGame(seed=seed), routing)
                row["methods"][FINAL_RANK] = _outcome(row, live, output, scratch, method=FINAL_RANK)
                if captured is not None:
                    controls = _diagnose_branch(row, control_routing, target)
                    row["model_diagnostics"] = {**controls, "methods": {**controls["methods"], FINAL_RANK: _branch_details(captured, observed)}}
                    _check_trial(row)
                rows.append(row)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"seed {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared final ranking on {len(rows)}/{len(RESERVED)} independent deals", file=sys.stderr, flush=True)
    return {"inputs": refs, "settings": SETTINGS, "deals": RESERVED, "splits": splits, "historical_deals_isolated": count,
            "cases": rows, "summary": _summary(rows, candidate=FINAL_RANK), "terminal_trials_checked": 2 * len(rows),
            "candidate_trials_checked": len(rows),
            "failed_outputs_preserved": {method: sum(not row["methods"][method]["solved"] for row in rows) for method in METHODS}}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected independent byte-identical final-rank reports")
    report = json.loads(raw)
    source, _ = read_file_reference(comparison, report["inputs"]["historical_final_scores"]["verification"])
    _, _, _, count, splits, refs = _inputs(source, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != RESERVED
            or [row["seed"] for row in rows] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != splits or report["terminal_trials_checked"] != 100 or report["candidate_trials_checked"] != 50):
        raise ValueError("the final-rank holdout changed its reserved deals, settings or source evidence")
    changed, searches, traces = _audit_cohort(comparison, report, reproduction, candidate=FINAL_RANK, check_trial=_check_trial)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True, SUMMARY_KEY: True,
            "reservation_disjointness_verified": True, "byte_identical_files": 1 + traces, "terminal_trials_reproduced": 100,
            "candidate_trials_reproduced": 50, "fixed_finalist_searches_reproduced": searches,
            "winning_traces_exact_replayed": traces, "changed_continuations_vs_pairwise": changed,
            "failed_outputs_preserved": report["failed_outputs_preserved"]}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified historical final-score comparison")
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
        print(f"matched final-rank holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
