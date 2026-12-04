"""Measure the actual terminal outcome of every single-partner promotion replacement."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference, same_file_path
from benchmarks import compare_finalist_panel_supervision as panels
from benchmarks import compare_routed_promotion_readouts as readouts
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json


backup, promotion, limits = readouts.backup, readouts.promotion, readouts.limits
SETTINGS = {"search": readouts.inventory.SETTINGS, "promotion": "replace_one_of_two_incumbent_partners_with_one_of_five_outsiders",
            "terminal": "incumbent_joint_40_and_120_rank_then_continue_selected_live_queue",
            "labels": "actual_fixed_budget_win_and_promotion_coverage_changes", "observation_usage": "none"}


def _inputs(proof, target):
    source, comparison, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    prior, _ = read_file_reference(source, comparison["inputs"]["verified_opening_opportunities"]["verification"])
    label_source, cases, measured, runtime, reserved, refs = readouts._inputs(prior, target)
    archived = {row["seed"]: row for section in comparison["blocks"] for row in section["cases"]}
    path, raw = read_file_reference(source, comparison["inputs"]["promotion_pauses"])
    snapshots = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        snapshots[row["seed"]].append(row)
    if (comparison["settings"] != readouts.SETTINGS or comparison["excluded_observation_deals"] != reserved
            or receipt["observation_deals_used"] is not False or set(cases) & set(reserved)
            or receipt["held_out_blocks_reproduced"] != len(backup.BLOCKS)
            or receipt["candidate_probes_reproduced"] != 8 * len(cases)
            or receipt["live_promotion_and_terminal_trials_reproduced"] != len(readouts.METHODS) * len(cases)
            or archived.keys() != snapshots.keys() or archived.keys() != cases.keys()):
        raise ValueError("expected the verified routed promotion readouts and all four isolated training blocks")
    for seed, samples in snapshots.items():
        if len(samples) != 8:
            raise ValueError(f"the verified eight-candidate snapshot inventory changed on {seed}")
        for record, label in zip(samples, measured[seed]["candidates"], strict=True):
            outcome = record["outcomes"][str(limits.CAP)]
            expected = dict(label["outcome"])
            if expected["solved"]:
                expected["trace"] = _reference(*read_file_reference(label_source, expected["trace"]), path)
            if (record["probe_order"] != label["position"] or outcome != expected
                    or any(record[key] != label[key] for key in ("index", "move", "symmetry_class"))):
                raise ValueError(f"the frozen promotion snapshot lost its verified outcome on {seed}/{record['index']}")
            if outcome["solved"]:
                outcome["trace"] = _reference(*read_file_reference(path, outcome["trace"]), target)
    return cases, archived, snapshots, runtime, reserved, {"verified_promotion_readouts": reference, **refs,
                                                         "verified_20_node_snapshots": _reference(path, raw, target)}


def _solved(result):
    return bool(result["outcome"] and result["outcome"]["solved"])


def _labels(control, trial):
    baseline, changed = _solved(control), _solved(trial)
    return {"adds_win": changed and not baseline, "loses_win": baseline and not changed,
            "adds_coverage": bool(trial["covered"] and not control["covered"]),
            "loses_coverage": bool(control["covered"] and not trial["covered"]),
            "preserves_incumbent_win_path": baseline and control["selected"] in trial["finalists"]}


def _case(seed, archived, previous, records, runtime, target, *, audit):
    choices = promotion._choices(seed, runtime)
    if [choice.index for choice in choices] != archived["shortlist"]:
        raise ValueError(f"the live eight-candidate shortlist changed on {seed}")
    roster = [row["index"] for row in archived["finalists"]]
    lead = roster[0]
    outcomes = {row["index"]: row["outcomes"][str(limits.CAP)] for row in records}
    method = promotion.CONTROL
    control = readouts._live(seed, choices, runtime, method, {}, outcomes, lead, records, target, audit=audit)
    original = previous["methods"][method]
    if (control["finalists"] != roster or control["selected"] != archived["incumbent"] or _solved(control) != archived["won"]
            or any(control[key] != original[key] for key in ("covered", "selected", "finalists", "phase", "limit", "allocated", "expanded"))):
        raise ValueError(f"the live incumbent changed on {seed}")
    known = {tuple(result["finalists"]): result for result in previous["methods"].values()}
    trials = []
    for slot, incoming, roster_after in panels._panels(roster, archived["shortlist"]):
        trial = readouts._live(seed, choices, runtime, method, {}, outcomes, lead, records, target, audit=audit, finalists=roster_after)
        if trial["finalists"] != roster_after[:len(trial["finalists"])]:
            raise ValueError(f"the live search changed the requested single replacement on {seed}/{roster_after}")
        saved = known.get(tuple(trial["finalists"]))
        if saved is not None and (trial["selected"], trial["covered"], _solved(trial)) != (saved["selected"], saved["covered"], _solved(saved)):
            raise ValueError(f"the live replacement differs from the previously verified roster on {seed}/{roster_after}")
        trials.append({"slot": slot + 1, "incoming": incoming, "outgoing": roster[slot], "retained_partner": roster[3 - slot],
                       "requested_roster": roster_after, **trial, "labels": _labels(control, trial)})
    if len(trials) != 10:
        raise ValueError(f"expected ten distinct single-partner replacements on {seed}")
    return {"seed": seed, "frozen_leader": lead, "shortlist": archived["shortlist"], "incumbent": control, "trials": trials}


def _summary(rows):
    results = [(row["seed"], trial) for row in rows for trial in row["trials"]]
    added = [(seed, trial) for seed, trial in results if trial["labels"]["adds_win"]]
    lost = [(seed, trial) for seed, trial in results if trial["labels"]["loses_win"]]
    added_deals = Counter(seed for seed, _ in added)
    lost_deals = Counter(seed for seed, _ in lost)
    return {"model_routed_deals": len(rows), "substitutions": len(results),
            "incumbent_wins": [row["seed"] for row in rows if _solved(row["incumbent"])],
            "added_win_trials": len(added), "added_win_deals": sorted(added_deals),
            "lost_win_trials": len(lost), "lost_win_deals": sorted(lost_deals),
            "added_win_by_slot": {str(slot): sum(trial["slot"] == slot for _, trial in added) for slot in (2, 3)},
            "lost_win_by_slot": {str(slot): sum(trial["slot"] == slot for _, trial in lost) for slot in (2, 3)},
            "lost_win_with_incumbent_still_promoted": sum(trial["labels"]["preserves_incumbent_win_path"] for _, trial in lost),
            "lost_win_with_any_winning_finalist": sum(bool(trial["covered"]) for _, trial in lost),
            "added_coverage_trials": sum(trial["labels"]["adds_coverage"] for _, trial in results),
            "lost_coverage_trials": sum(trial["labels"]["loses_coverage"] for _, trial in results)}


def _run(proof, target, *, audit=False):
    cases, archived, snapshots, runtime, reserved, refs = _inputs(proof, target)
    blocks = []
    for block in backup.BLOCKS:
        rows = [_case(seed, cases[seed], archived[seed], snapshots[seed], runtime, target, audit=audit)
                for seed in cases if seed in block]
        blocks.append({"first_seed": block[0], "last_seed": block[-1], "cases": rows, "summary": _summary(rows)})
        print(f"measured {len(rows) * 10} live replacement schedules in deals {block[0]}–{block[-1]}", file=sys.stderr, flush=True)
    all_rows = [row for block in blocks for row in block["cases"]]
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": reserved,
            "blocks": blocks, "summary": _summary(all_rows)}


def _verify(comparison, duplicate, target):
    raw = comparison.read_bytes()
    if same_file_path(comparison, duplicate) or raw != duplicate.read_bytes():
        raise ValueError("expected independently produced byte-identical replacement labels")
    saved = json.loads(raw)
    proof, _ = read_file_reference(comparison, saved["inputs"]["verified_promotion_readouts"]["verification"])
    rebuilt = _run(proof, comparison, audit=True)
    with TemporaryDirectory(dir=comparison.parent) as folder:
        reproduced = Path(folder) / comparison.name
        write_json(reproduced, rebuilt)
        if reproduced.read_bytes() != raw:
            raise ValueError("independent terminal search changed the replacement labels")
    return {"report": _reference(comparison, raw, target), "byte_identical_reproduction": True,
            "training_reservation_disjointness_verified": True, "observation_deals_used": False,
            "reproduced_incumbent_runs": rebuilt["summary"]["model_routed_deals"],
            "reproduced_replacement_runs": rebuilt["summary"]["substitutions"],
            "reproduced_blocks": len(rebuilt["blocks"])}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verification", type=Path)
    mode.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    comparison = args.output_dir.resolve() / "comparison.json"
    try:
        if args.verification is not None:
            target = comparison
            target.parent.mkdir(parents=True, exist_ok=False)
            data = _run(args.verification.resolve(), target)
        else:
            target = comparison.with_name("verification.json")
            if any(same_file_path(target, path) for path in (comparison, args.compare_to)):
                raise ValueError("write verification to a separate file")
            data = _verify(comparison, args.compare_to.resolve(), target)
        write_json(target, data)
    except (ImportError, IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"routed partner replacement measurement failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
