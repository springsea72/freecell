"""Collect 910- and 1,250-node opening labels for six verified model-route blocks."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks import compare_fixed_panel_terminal_readouts as historical
from benchmarks import compare_full_budget_opening_transfer as transfer
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.compare_opening_fusion_tie_rules_holdout import _check_model_splits
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from opening_probe_search import PROBE_DEPTH


paired, study = transfer.paired, transfer.study
CAPS = (transfer.SMALL, transfer.LARGE)
BLOCKS = [(block[0], block[-1]) for block in historical.BLOCKS] + [(paired.DEALS[0], paired.DEALS[-1])]
RESERVED = list(range(12651, 12701))
CASES = "cases.jsonl"
SETTINGS = {
    "first_stage_nodes": transfer.FIRST_STAGE_NODES, "total_nodes": transfer.TOTAL, "candidate_caps": list(CAPS),
    "blocks": [list(block) for block in BLOCKS], "route": paired.MODEL, "candidate_count": paired.OPENING_CANDIDATE_LIMIT,
    "features": ["frozen_value", "shortlist_position", "frozen_value_rank", "frozen_shared_initial_successor_encoding"],
    "historical_binding": "exact_candidate_coordinates_and_existing_910_node_results",
    "recent_binding": "exact_20_node_shortlist_and_existing_incumbent_result",
    "scope": "pre_probe_model_opening_training_only",
}


def _head(outcome):
    return {name: value for name, value in outcome.items() if name != "trace"}


def _historical(proof, target):
    source, report, ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    terminal_proof, _ = read_file_reference(source, report["inputs"]["verified_terminal_training"]["verification"])
    terminal, records, original, rosters, runtime, excluded, _, refs = historical._inputs(terminal_proof, target)
    held = [row for block in report["blocks"] for row in block["cases"]]
    if (report["settings"] != historical.SETTINGS or report["excluded_observation_deals"] != excluded
            or report["summary"] != historical._summary(held) or list(records) != [row["seed"] for row in held]
            or receipt["held_out_deals_reproduced"] != len(records) or receipt["held_out_blocks_reproduced"] != len(BLOCKS) - 1
            or receipt["observation_deals_used"] is not False or len(held) != 301):
        raise ValueError("expected the five verified historic terminal-comparison blocks")
    cases = []
    for row in held:
        seed = row["seed"]
        incumbent = row["methods"][historical.CONTROL]
        original_case = original[seed]
        if (row["finalists"] != rosters[seed] or incumbent["selected"] != original_case["incumbent"]
                or incumbent["outcome"]["solved"] != original_case["incumbent_won"]):
            raise ValueError("the historical control changed its actual selection or whole-game result")
        cases.append({"seed": seed, "first": original_case["first"], "finalists": rosters[seed], "selected": incumbent["selected"],
                      "allocated": incumbent["allocation"], "expanded": incumbent["expanded"], "incumbent": incumbent["outcome"],
                      "labels": records[seed], "source": source, "label_source": terminal})
    return cases, runtime, {"verified_fixed_panel_control": ref, **refs}


def _recent(proof, target):
    source, report, ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    path, raw = read_file_reference(source, report["inputs"]["route_signals"])
    signals = [json.loads(line) for line in raw.splitlines()]
    pending = [row for row in report["cases"] if row["route"] != paired.FIRST]
    model = [row for row in pending if row["route"] == paired.MODEL]
    if (report["settings"] != paired.SETTINGS or report["training_deals"] != paired.DEALS or report["reserved_validation_deals"] != paired.RESERVED
            or [item["seed"] for item in report["cases"]] != paired.DEALS or report["summary"] != paired._summary(report["cases"])
            or [item["seed"] for item in signals] != [item["seed"] for item in pending]
            or len(model) != 56 or receipt["paired_deals_reproduced"] != len(pending)
            or receipt["reserved_or_observed_deals_used_for_training"] is not False):
        raise ValueError("expected the verified new model-route training block")
    by_seed = {row["seed"]: row for row in signals}
    cases = []
    for row in model:
        seed, incumbent = row["seed"], row["model"]
        if incumbent["terminal_cap"] != CAPS[0] or row["nominated_finalists"] != incumbent["finalists"] or row["won"] != incumbent["outcome"]["solved"]:
            raise ValueError("the new block no longer has the same complete incumbent model arm")
        cases.append({"seed": seed, "first": row["first_stage"], "finalists": incumbent["finalists"], "selected": incumbent["selected"],
                      "allocated": incumbent["allocated"], "expanded": incumbent["expanded"], "incumbent": incumbent["outcome"],
                      "labels": by_seed[seed]["first_probe"]["openings"], "source": source, "label_source": None})
    return cases, {"verified_bidirectional_training": ref, "verified_recent_shortlists": _reference(path, raw, target)}


def _inputs(proof, target):
    source, report, evidence = _archive(proof, target, summary_key="byte_identical_reproduction")
    receipt = json.loads(proof.read_bytes())
    diagnosis, _ = read_file_reference(source, report["inputs"]["verified_priority_diagnosis"]["verification"])
    runtime, earlier_excluded, expected = transfer._inputs(diagnosis, source)
    excluded = sorted(set(earlier_excluded) | set(transfer.DEALS))
    if (report["settings"] != transfer.SETTINGS or report["inputs"] != expected or report["deals"] != transfer.DEALS
            or report["excluded_observation_deals"] != excluded or [row["seed"] for row in report["cases"]] != transfer.DEALS
            or report["summary"] != transfer._summary(report["cases"]) or receipt["deals_reproduced"] != len(transfer.DEALS)
            or receipt["paired_policy_outcomes_reproduced"] != len(transfer.DEALS) * len(transfer.METHODS)
            or receipt["observation_deals_used_for_fitting"] is not False or max(excluded) + 1 != RESERVED[0]):
        raise ValueError("expected the verified observation packet and its next unused reservation")
    root = source.parent.parent
    old, historical_runtime, old_refs = _historical(root / "fixed_panel_terminal_readouts_9501_12000" / "verification.json", target)
    recent, new_refs = _recent(root / "bidirectional_route_training_12051_12550" / "verification.json", target)
    rows = old + recent
    seeds = [row["seed"] for row in rows]
    if (len(seeds) != 357 or seeds != sorted(set(seeds)) or set(seeds).intersection(excluded + RESERVED)
            or any(not any(low <= seed <= high for low, high in BLOCKS) for seed in seeds)
            or any(a.resolve() != b.resolve() for a, b in zip(runtime[0].input_paths, historical_runtime[0].input_paths, strict=True))):
        raise ValueError("the model routes overlap observations, reservations, or frozen model revisions")
    manifest, raw = read_file_reference(source, report["inputs"]["frozen_manifest"])
    _check_model_splits(manifest, raw, set(seeds + excluded + RESERVED))
    return rows, runtime, excluded, {"verified_full_budget_observation": evidence, **old_refs, **new_refs,
                                    "frozen_manifest": _reference(manifest, raw, target)}


def _match_trace(actual, expected, output, source):
    first, old = (json.loads(read_file_reference(container, reference)[1]) for container, reference in
                  ((output / "comparison.json", actual), (source, expected)))
    if not first["max_nodes"] <= old["max_nodes"] <= CAPS[0]:
        raise ValueError("an existing winning trace is outside its confirmed minimum and 910-node limit")
    first["max_nodes"] = old["max_nodes"]
    if first != old:
        raise ValueError("the new minimum trace changed the existing winning path")


def _case(case, runtime, output, *, audit):
    seed = case["seed"]
    choices, entries, vectors = study._unprobed_features(seed, runtime)
    records, traces_checked = [], 0
    source = case["label_source"]
    for choice, entry, old in zip(choices, entries, case["labels"], strict=True):
        position = old["probe_order"] if source is not None else old["position"]
        if any(entry[key] != old[key] for key in ("index", "move", "symmetry_class")) or entry["position"] != position:
            raise ValueError("the unstaged shortlist does not match the verified candidate coordinates")
        if source is not None and old["promoted"] != (choice.index in case["finalists"]):
            raise ValueError("the preserved incumbent promotion does not match the measured candidate")
        measured = transfer.prior._measure(choice.board, PROBE_DEPTH, CAPS, transfer.prior.DEFAULT, seed,
                                           f"opening_{choice.index}", output, audit=audit, prefix=(choice.move,))
        if source is not None:
            prior = old["outcomes"][str(CAPS[0])]
            if _head(prior) != measured["budgets"][str(CAPS[0])]:
                raise ValueError("a new standalone result differs from the verified lower cap")
            if prior["solved"]:
                _match_trace(measured["minimum_trace"], prior["trace"], output, source)
                traces_checked += 1
        records.append({**entry, "frozen_encoding": vectors[seed, choice.index][3:], **measured})
    proposals = {item["index"]: item for item in records}
    incumbent = case["incumbent"]
    selected = proposals[case["selected"]]
    if (len(records) != paired.OPENING_CANDIDATE_LIMIT or len({item["symmetry_class"] for item in records}) != len(records)
            or len(case["finalists"]) != paired.checkpoint.FINALIST_COUNT or not set(case["finalists"]) <= proposals.keys()
            or case["selected"] not in case["finalists"] or _head(incumbent) != selected["budgets"][str(CAPS[0])]
            or not 0 <= case["first"]["expanded_nodes"] + incumbent["expanded_nodes"] <= case["expanded"] <= case["allocated"] == transfer.TOTAL):
        raise ValueError("the measured current first step does not reproduce the verified whole-game incumbent")
    if incumbent["solved"]:
        _match_trace(selected["minimum_trace"], incumbent["trace"], output, case["source"])
        incumbent = {**incumbent, "trace": _reference(*read_file_reference(case["source"], incumbent["trace"]), output / "comparison.json")}
    return {"seed": seed, "first": case["first"], "incumbent": {"selected": case["selected"], "finalists": case["finalists"],
            "allocated": case["allocated"], "expanded": case["expanded"], "outcome": incumbent}, "candidates": records,
            "bound_existing_910_results": len(records) if source is not None else 1, "bound_historical_candidate_traces": traces_checked}


def _summary(rows):
    both = {str(cap): [] for cap in CAPS}
    counts = dict.fromkeys(both, 0)
    early, new, fused, value = [], [], [], []
    for row in rows:
        seed, candidates = row["seed"], row["candidates"]
        for cap, wins in both.items():
            n = sum(item["budgets"][cap]["solved"] for item in candidates)
            counts[cap] += n
            if n:
                wins.append(seed)
        if row["incumbent"]["outcome"]["solved"]:
            early.append(seed)
        elif seed in both[str(CAPS[-1])]:
            new.append(seed)
        if candidates[0]["budgets"][str(CAPS[-1])]["solved"]:
            fused.append(seed)
        if max(candidates, key=lambda item: item["frozen_value"])["budgets"][str(CAPS[-1])]["solved"]:
            value.append(seed)
    return {"candidate_labels": sum(len(row["candidates"]) for row in rows), "incumbent_wins": early, "candidate_wins": counts,
            "deals_with_opening_win": both, "deals_only_with_extra_budget": sorted(set(both[str(CAPS[-1])]) - set(both[str(CAPS[0])])),
            "incumbent_misses_with_full_budget_win": new, "frozen_fused_wins": fused, "frozen_value_wins": value,
            "bound_existing_910_results": sum(row["bound_existing_910_results"] for row in rows),
            "bound_historical_candidate_traces": sum(row["bound_historical_candidate_traces"] for row in rows)}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    inputs, runtime, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    all_rows, blocks = [], []
    for low, high in BLOCKS:
        rows = []
        for case in inputs:
            if low <= case["seed"] <= high:
                try:
                    rows.append(_case(case, runtime, output, audit=audit))
                except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                    raise ValueError(f"deal {case['seed']}: {exc}") from exc
        all_rows.extend(rows)
        blocks.append({"first_seed": low, "last_seed": high, "training_deals": [row["seed"] for row in rows], "summary": _summary(rows)})
        print(f"measured eight full-budget candidates on {len(rows)} model routes in {low}–{high}", file=sys.stderr, flush=True)
    if [row["seed"] for row in all_rows] != [case["seed"] for case in inputs]:
        raise ValueError("the six disjoint training blocks did not consume every input route exactly once")
    data = output / CASES
    write_jsonl(data, all_rows)
    refs[CASES] = _reference(data, data.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "reserved_validation_deals": RESERVED,
            "summary": _summary(all_rows), "blocks": blocks}


def _verify(primary, target):
    raw = primary.read_bytes()
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_full_budget_observation"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        original = {path.relative_to(primary.parent) for path in (primary.parent / "traces").rglob("*.json")}
        if traces != original:
            raise ValueError("the independent winning trace inventory differs")
        for path in (Path(primary.name), Path(CASES), *sorted(traces)):
            if (primary.parent / path).read_bytes() != (output / path).read_bytes():
                raise ValueError(f"the independently capped opening label changed {path}")
    stats = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "model_routes_reproduced": sum(len(block["training_deals"]) for block in report["blocks"]),
            "candidate_labels_reproduced": stats["candidate_labels"], "candidate_cap_results_reproduced": 2 * stats["candidate_labels"],
            "existing_910_results_verified": stats["bound_existing_910_results"], "winning_minimum_traces_reproduced": len(traces),
            "training_reservation_disjointness_verified": True, "reserved_or_observed_deals_used_for_training": False}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    primary = output / "comparison.json"
    try:
        if args.verify:
            target = output / "verification.json"
            report = _verify(primary, target)
        else:
            target = primary
            report = _run(args.verification.resolve(), output)
        write_json(target, report)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"full-budget model-route labels failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
