import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from build_successor_positives import _verified_candidate, load_successor_report, save_candidate_trace
from comparison_dataset_builder import load_samples
from dataset_builder import sample_state_key, write_jsonl
from trace_io import move_from_dict


BRANCHES = ("trace_move", "alternative")
REFERENCE_POLICIES = ("first", "shortest")


def _file_record(path):
    path = Path(path)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def build_datasets(report_paths, known_dataset, output_dir, max_nodes, *, comparison_dataset=None, reference="first"):
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    if reference not in REFERENCE_POLICIES:
        raise ValueError(f"unknown reference policy: {reference}")
    base = load_samples(known_dataset)
    known_states = {sample_state_key(row) for row in base}
    groups = {}
    reports = []
    excluded_states = set()
    for path in report_paths:
        report, report_ref = load_successor_report(path, max_nodes)
        sources = {row["seed"]: row for row in report["source_records"]}
        source_index = len(reports)
        reports.append(report_ref)
        for pair in report["pairs"]:
            outcomes = pair["outcomes"][str(max_nodes)]
            if not all(outcomes[branch]["observed"] == "solved" for branch in BRANCHES):
                continue
            for branch in BRANCHES:
                outcome = outcomes[branch]
                if outcome["solved"] is not True:
                    raise ValueError(f"inconsistent successor outcome: {path}")
                sample, result, action = _verified_candidate(pair, sources[pair["seed"]], outcome, branch=branch)
                key = sample_state_key(sample)
                if key in known_states:
                    excluded_states.add(key)
                    continue
                entry = (sample, result, report["probe_max_depth"], report["probe_collapse_symmetries"], source_index)
                groups.setdefault(key, {}).setdefault(action, entry)

    comparison_ref = None
    if comparison_dataset is not None:
        comparison_ref = _file_record(comparison_dataset)
        for pair in load_samples(comparison_dataset):
            actions = groups.get(sample_state_key(pair), {})
            if move_from_dict(pair["rejected_action"]) in actions:
                raise ValueError(f"comparison rejects a verified winning action for seed {pair['seed']}")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    single_rows, multi_rows, traces = [], [], []
    for group_index, actions in enumerate(groups.values(), start=1):
        winning_samples = []
        for move_index, (sample, result, depth, symmetry, source_index) in enumerate(actions.values(), start=1):
            seed, step = sample["seed"], sample["step_index"]
            path = root / "traces" / f"seed_{seed:06d}_step_{step:03d}_{group_index:04d}_{move_index}.json"
            save_candidate_trace(path, sample, result, max_nodes, depth, symmetry)
            traces.append({"path": str(path), "source_report_index": source_index,
                           "action_index": sample["action_index"], "step_index": step, "seed": seed})
            winning_samples.append(sample)
        reference_index = 0
        if reference == "shortest":
            reference_index = min(range(len(winning_samples)), key=lambda i: winning_samples[i]["remaining_moves"])
        primary = winning_samples.pop(reference_index)
        single_rows.append(primary)
        multi_rows.append({**primary, "winning_alternatives": [
            {field: proof[field] for field in ("action_index", "step_index", "trace_provenance")}
            for proof in winning_samples
        ]})

    datasets = {}
    for name, rows in (("single_action", single_rows), ("multiple_actions", multi_rows)):
        path = root / f"{name}.jsonl"
        write_jsonl(path, [*base, *rows])
        datasets[name] = _file_record(path)
    summary = {
        "max_nodes": max_nodes, "reference": reference, "source_reports": reports, "known_dataset": _file_record(known_dataset),
        "comparison_dataset": comparison_ref, "excluded_known_states": len(excluded_states),
        "base_rows": len(base), "added_states": len(groups), "rows_per_dataset": len(base) + len(groups),
        "added_states_by_seed": dict(sorted(Counter(row["seed"] for row in single_rows).items())),
        "datasets": datasets, "traces": traces,
    }
    (root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build matched single- and multi-action FreeCell supervision.")
    parser.add_argument("--report", action="append", type=Path, required=True)
    parser.add_argument("--known-dataset", type=Path, required=True)
    parser.add_argument("--comparison-dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument(
        "--reference", choices=REFERENCE_POLICIES, default="first",
        help="Use the first verified move or the move with the shortest archived winning continuation.",
    )
    args = parser.parse_args(argv)
    try:
        summary = build_datasets(
            args.report, args.known_dataset, args.output_dir, args.max_nodes, comparison_dataset=args.comparison_dataset,
            reference=args.reference,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"failed to build winning action sets: {exc}", file=sys.stderr)
        return 1
    print(f"added states: {summary['added_states']}")
    print(f"rows per dataset: {summary['rows_per_dataset']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
