"""Compare the 3,750 and 3,500 first-stage budgets on 8201–8250."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_routed_initial_budget_splits as observed
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_fusion_two_stage_cli_holdout import _replay_winner
from benchmarks.compare_matched_opening_value_holdout import _replication_plan
from benchmarks.compare_opening_first_probe_readout_cli import FROZEN, _references
from benchmarks.compare_paired_promotion_holdout import _terminal_case
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from game_model import FreeCellGame
from opening_probe_search import search_opening_probes


CONTROL, CANDIDATE = observed.CONTROL, "first_3500"
SPLITS = {method: observed.SPLITS[method] for method in (CONTROL, CANDIDATE)}
SETTINGS = {**observed.SETTINGS, "first_stage_nodes": SPLITS, "control": "--fusion-two-stage"}
DEALS = list(range(8201, 8251))
RESERVED = list(range(8251, 8301))


def _inputs(verification, target):
    source, report, evidence = _archive(verification, target, summary_key="summary_independently_recounted")
    receipt = json.loads(verification.read_bytes())
    holdout_proof, _ = read_file_reference(source, report["inputs"]["holdout"]["verification"])
    routing, cases, expected = observed._inputs(holdout_proof, source)
    if (report["inputs"] != expected or report["settings"] != observed.SETTINGS or report["deals"] != observed.DEALS
            or [row["seed"] for row in report["cases"]] != observed.DEALS or report["reserved_validation_deals"] != DEALS
            or report["summary"] != observed._summary(report["cases"])
            or receipt["byte_identical_reproduction"] is not True or receipt["reservation_disjointness_verified"] is not True
            or receipt["archived_cli_controls_matched"] != len(cases)
            or receipt["terminal_configurations_reproduced"] != len(cases) * len(observed.SPLITS)):
        raise ValueError("expected the verified observed budget comparison and its reserved holdout")
    cohort_path, payload = read_file_reference(source, expected["holdout"]["report"])
    cohort = json.loads(payload)
    model_inputs = expected["holdout_inputs"]
    count, splits = _replication_plan(source, model_inputs, cohort["splits"], cohort["historical_deals_isolated"], cohort["deals"], DEALS)
    _replication_plan(source, model_inputs, splits, count, DEALS, RESERVED)
    window, _ = read_file_reference(source, model_inputs["window"])
    return routing, window, count, splits, {"observed_budget_splits": evidence, **_references(source, expected, target)}


def _case(seed, routing, window, output, scratch, budgets, candidate_decision, *, candidate_probes=search_opening_probes):
    control_method, candidate_method = budgets
    archived = _terminal_case(seed, window, output, scratch, trace_method=control_method)
    board = FreeCellGame(seed=seed)
    control, result, opening = observed._trial(board, routing, budgets[control_method])
    observed._check_terminal_control(archived, control)
    paths = []
    if result.solved:
        reference = archived["methods"][FROZEN]["trace"]
        _, payload = read_file_reference(output / "comparison.json", reference)
        moves = json.loads(payload)["moves"]
        if moves != observed._path_moves(result, opening):
            raise ValueError("the in-process control changed the terminal winning path")
        control["winning_path"] = reference
        paths.append((moves, reference))
    candidate, result, opening = observed._trial(board, routing, budgets[candidate_method], should_continue=candidate_decision,
                                                 run_probes=candidate_probes)
    if result.solved:
        observed._record_path(output, seed, candidate_method, candidate, result, opening, paths)
    return {"seed": seed, "methods": {control_method: control, candidate_method: candidate}}


def _measure_deals(deals, routing, window, output, *, budgets=SPLITS, candidate_decision=None,
                   candidate_probes=search_opening_probes):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder) / "trace.json"
        for seed in deals:
            try:
                rows.append(_case(seed, routing, window, output, scratch, budgets, candidate_decision,
                                  candidate_probes=candidate_probes))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            if len(rows) % 10 == 0:
                print(f"compared {len(rows)}/{len(deals)} reserved deals", file=sys.stderr, flush=True)
    return rows


def run(verification, output):
    output = output.resolve()
    routing, window, count, splits, refs = _inputs(verification, output / "comparison.json")
    print(f"verified {count} historical deals and the untouched {DEALS[0]}–{DEALS[-1]} cohort", file=sys.stderr, flush=True)
    rows = _measure_deals(DEALS, routing, window, output)
    return {"inputs": refs, "settings": SETTINGS, "historical_deals_isolated": count, "splits": splits, "deals": DEALS,
            "reserved_validation_deals": RESERVED, "cases": rows, "summary": observed._summary(rows, splits=SPLITS)}


def _audit_cases(comparison, reproduction, rows, routing, *, budgets=SPLITS, candidate_decision=None,
                 candidate_probes=search_opening_probes, candidate_audit_options=None, control_audit_options=None,
                 method_audit_options=None):
    control_method = next(iter(budgets))
    traces, branches = set(), 0
    for row in rows:
        seed = row["seed"]
        board = FreeCellGame(seed=seed)
        if set(row["methods"]) != set(budgets):
            raise ValueError("a configuration is missing from the paired holdout")
        for method, first_nodes in budgets.items():
            trial = row["methods"][method]
            is_candidate = method != control_method
            decision = candidate_decision if is_candidate else None
            run_probes = candidate_probes if is_candidate else search_opening_probes
            options = {"run_probes": run_probes}
            if is_candidate and candidate_audit_options is not None:
                options.update(candidate_audit_options(row))
            if method == control_method and control_audit_options is not None:
                options.update(control_audit_options(row))
            if method_audit_options is not None:
                options.update(method_audit_options(method, row))
            result, opening = observed._audit_trial(board, trial, routing, first_nodes, should_continue=decision,
                                                     **options)
            branches += trial["route"] == "model_branch"
            if not result.solved:
                if "winning_path" in trial:
                    raise ValueError("an unsuccessful configuration published a winning path")
                continue
            path, payload = read_file_reference(comparison, trial["winning_path"])
            relative = path.resolve().relative_to(comparison.parent.resolve())
            if json.loads(payload)["moves"] != observed._path_moves(result, opening):
                raise ValueError("a recorded winning move list differs from the independent search")
            if relative in traces:
                continue
            copy = reproduction.parent / relative
            if (relative != Path("traces") / f"seed_{seed:06d}" / f"{method}.json"
                    or same_file_path(path, copy) or copy.read_bytes() != payload):
                raise ValueError("the reproduced trace reference, origin or bytes differ")
            outcome = trial["outcome"]
            _replay_winner(path, seed, outcome["node_limit"], outcome["search_start_step"], outcome)
            traces.add(relative)
    if any({path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces
           for root in (comparison.parent, reproduction.parent)):
        raise ValueError("the exact-replay trace inventory differs")
    return {"model_branches_reprobed": branches, "winning_traces_exact_replayed": len(traces), "byte_identical_files": len(traces) + 1}


def verify(comparison, reproduction, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, reproduction) or raw != reproduction.read_bytes():
        raise ValueError("expected byte-identical independent holdout comparisons")
    report = json.loads(raw)
    proof, _ = read_file_reference(comparison, report["inputs"]["observed_budget_splits"]["verification"])
    routing, _, count, splits, refs = _inputs(proof, comparison)
    rows = report["cases"]
    if (report["inputs"] != refs or report["settings"] != SETTINGS or report["deals"] != DEALS
            or report["reserved_validation_deals"] != RESERVED or report["historical_deals_isolated"] != count
            or report["splits"] != splits or [row["seed"] for row in rows] != DEALS
            or report["summary"] != observed._summary(rows, splits=SPLITS)):
        raise ValueError("the verified inputs, reserved seeds, budget settings or summary changed")
    details = _audit_cases(comparison, reproduction, rows, routing)
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "summary_independently_recounted": True, "reservation_disjointness_verified": True,
            "cli_controls_recorded": len(DEALS), "terminal_configurations_reproduced": len(DEALS) * len(SPLITS),
            **details}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verification", type=Path, help="verified observed 8101–8200 budget comparison")
    task.add_argument("--compare-to", type=Path, help="independent reproduction of comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            result = run(args.verification, args.output_dir)
        else:
            target = args.output_dir / "verification.json"
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            result = verify(comparison, args.compare_to, target)
        write_json(target, result)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"routed budget split holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
