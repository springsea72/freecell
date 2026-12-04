"""Complete the model-side labels for historical root-routed training deals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import collect_bidirectional_route_training as paired
from benchmarks import collect_finalist_budget_training as budget
from benchmarks import collect_finalist_route_training as checkpoint
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl


SOURCES = ("finalist_budget_training_9501_10000", "finalist_budget_training_10001_11500", "finalist_route_training_11501_12000")
COHORTS = (list(paired.fixed.BLOCKS[0]), [seed for block in paired.fixed.BLOCKS[1:4] for seed in block], list(paired.fixed.BLOCKS[-1]))
SETTINGS = {"paired_run": paired.SETTINGS, "scope": "all_incumbent_root_routes_in_the_five_verified_training_blocks",
            "standalone_opening_cap": paired.CAP, "replacement_bound": "full_panel_and_every_requested_opening_fails_at_cap",
            "bounded_panel_audit": "replay_first_bounded_replacement_per_deal"}


def _inputs(proof, target):
    source, recent, recent_ref = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    diagnosis_proof, _ = read_file_reference(source, recent["inputs"]["verified_diagnosis"]["verification"])
    runtime, old_reserved, refs = paired._inputs(diagnosis_proof, source)
    read_file_reference(source, recent["inputs"]["route_signals"])
    excluded = sorted(paired.holdout.DEALS + old_reserved)
    if (recent["settings"] != paired.SETTINGS or recent["training_deals"] != paired.DEALS
            or [row["seed"] for row in recent["cases"]] != paired.DEALS or recent["reserved_validation_deals"] != paired.RESERVED
            or recent["excluded_observation_deals"] != excluded or any(recent["inputs"][key] != ref for key, ref in refs.items())
            or recent["summary"] != paired._summary(recent["cases"]) or not receipt["byte_identical_reproduction"]
            or receipt["reserved_or_observed_deals_used_for_training"] is not False
            or receipt["first_stages_reproduced"] != len(paired.DEALS)
            or receipt["paired_deals_reproduced"] != recent["summary"]["paused_deals"]):
        raise ValueError("expected the verified new bidirectional block and its isolated seed partitions")
    prior, history = [], {}
    forbidden = set(excluded + paired.DEALS + paired.RESERVED)
    for name, seeds, settings in zip(SOURCES, COHORTS, (budget.SETTINGS, budget.SETTINGS, checkpoint.SETTINGS), strict=True):
        prior_proof = source.parent.parent / name / "verification.json"
        _, report, history[name] = _archive(prior_proof, target, summary_key="training_reservation_disjointness_verified")
        historical_receipt = json.loads(prior_proof.read_bytes())
        routes = Counter(row["route"] for row in report["cases"])
        reserved = report.get("reserved_validation_deals", report.get("excluded_observation_deals"))
        if (report["settings"] != settings or report["training_deals"] != seeds
                or [row["seed"] for row in report["cases"]] != seeds or forbidden.intersection(seeds)
                or reserved != old_reserved or not historical_receipt["byte_identical_reproduction"]
                or historical_receipt["routes_reproduced"] != routes):
            raise ValueError(f"historical reference {name} changed its verified cohort or route counts")
        prior.extend(row for row in report["cases"] if row["route"] == paired.ROOT)
    if len(prior) != 456 or sum(row["won"] for row in prior) != 91:
        raise ValueError("the complete historical root scope must contain 456 deals and 91 incumbent wins")
    return prior, runtime, excluded, {"verified_bidirectional_training": recent_ref, "historical_training": history}


def _case(prior, runtime, output, *, audit):
    row, signal = paired._case(prior["seed"], runtime, output, audit=audit, label_openings=True)
    root = row["root"]["direct"]
    root_head = {key: value for key, value in root["outcome"].items() if key != "trace"}
    if (signal is None or row["route"] != prior["route"] or row["won"] != prior["won"] or row["first_stage"] != prior["first"]
            or any(row[key] != prior[key] for key in ("peak_cards", "first_peak_expansion"))
            or root_head != prior["root"] or root["allocated"] != paired.TOTAL or root["root_cap"] != paired.TOTAL
            or root["expanded"] != prior["root"]["expanded_nodes"] or len(row["opening_limits"]) != paired.OPENING_CANDIDATE_LIMIT):
        raise ValueError("the historical route, root outcome, or total allocation did not reproduce")
    return row, signal


def _summary(rows):
    result = paired._summary(rows)
    trials = [(row, trial) for row in rows for trial in row["replacements"]]
    bounded = sum(trial.get("bounded_by_candidate_cap", False) for _, trial in trials)
    witnesses = [row["seed"] for row in rows if any(trial.get("bounded_by_candidate_cap") for trial in row["replacements"])]
    added = [(row["seed"], trial) for row, trial in trials if not row["won"] and trial["outcome"]["solved"]]
    lost = [(row["seed"], trial) for row, trial in trials if row["won"] and not trial["outcome"]["solved"]]
    return {**result, "opening_labels": sum(len(row["opening_limits"]) for row in rows),
            "winning_opening_labels": sum(label["outcome"]["solved"] for row in rows for label in row["opening_limits"]),
            "measured_replacements": len(trials) - bounded, "bounded_replacements": bounded,
            "bounded_replacement_audit_deals": witnesses,
            "replacement_vs_root": {"added_trials": len(added), "lost_trials": len(lost),
                                    "added_deals": sorted({seed for seed, _ in added}), "lost_deals": sorted({seed for seed, _ in lost})}}


def _run(proof, output, *, audit=False):
    prior, runtime, excluded, refs = _inputs(proof, output / "comparison.json")
    output.mkdir(parents=True, exist_ok=audit)
    blocks, signals = [], []
    for seed_block in paired.fixed.BLOCKS:
        rows = []
        for old in prior:
            seed = old["seed"]
            if seed not in seed_block:
                continue
            try:
                row, signal = _case(old, runtime, output, audit=audit)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            rows.append(row)
            signals.append(signal)
            if len(signals) % 50 == 0:
                print(f"verified {len(signals)}/{len(prior)} historical root deals", file=sys.stderr, flush=True)
        blocks.append({"first_seed": seed_block[0], "last_seed": seed_block[-1], "cases": rows, "summary": _summary(rows)})
    cases = [row for block in blocks for row in block["cases"]]
    if [row["seed"] for row in cases] != [row["seed"] for row in prior] or [signal["seed"] for signal in signals] != [row["seed"] for row in cases]:
        raise ValueError("the historical blocks lost a routed deal or changed its order")
    path = output / paired.SIGNALS
    write_jsonl(path, signals)
    refs["route_signals"] = _reference(path, path.read_bytes(), output / "comparison.json")
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded,
            "reserved_validation_deals": paired.RESERVED, "recent_training_deals": paired.DEALS,
            "summary": _summary(cases), "blocks": blocks}


def _verify(primary, duplicate, target):
    raw = primary.read_bytes()
    if same_file_path(primary, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected separate byte-identical historical root reports")
    proof, _ = read_file_reference(primary, json.loads(raw)["inputs"]["verified_bidirectional_training"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        for root in (primary.parent, duplicate.parent):
            if {path.relative_to(root) for path in (root / "traces").rglob("*.json")} != traces:
                raise ValueError("the reproduced winning trace inventories differ")
        for name in {Path(primary.name), Path(paired.SIGNALS), *traces}:
            original = primary.parent / name
            copy = duplicate if name == Path(primary.name) else duplicate.parent / name
            if same_file_path(original, copy) or original.read_bytes() != copy.read_bytes() or original.read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the historical route or replacement result changed for {name}")
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True,
            "training_reservation_disjointness_verified": True, "historical_root_deals_reproduced": summary["paused_deals"],
            "candidate_caps_reproduced": summary["opening_labels"], "measured_replacements_reproduced": summary["measured_replacements"],
            "bounded_replacements_verified": summary["bounded_replacements"],
            "bounded_replacement_witnesses_reproduced": len(summary["bounded_replacement_audit_deals"]),
            "charged_root_returns_reproduced": summary["charged_20"] + summary["charged_40"],
            "winning_traces_reproduced": len(traces), "reserved_or_observed_deals_used_for_training": False}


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
            target, data = primary, _run(args.verification.resolve(), output)
        else:
            target = output / "verification.json"
            if any(same_file_path(target, path) for path in (primary, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(primary, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"historical root training failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
