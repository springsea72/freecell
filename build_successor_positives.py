import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from autoplay import verify_solution
from comparison_dataset_builder import load_samples
from dataset_builder import observed_actions_by_state, sample_from_state, sample_state_key, write_jsonl
from game_model import FreeCellGame
from solver import SolveResult
from trace_io import load_trace, move_from_dict, save_trace, trace_provenance


def _verified_candidate(pair, source, outcome, *, branch="alternative"):
    seed, step = pair["seed"], pair["step_index"]
    prefix = pair["prefix"]
    if type(step) is not int or step != len(prefix):
        raise ValueError(f"invalid decision offset for seed {seed}")
    if source["won"] is not False or source["moves"][:step + 1] != [*prefix, pair["trace_move"]]:
        raise ValueError(f"decision does not match a failed play for seed {seed}")
    prefix_moves = [move_from_dict(move) for move in prefix]
    alternate = move_from_dict(pair["alternative"])
    original = move_from_dict(pair["trace_move"])
    suffix = [move_from_dict(move) for move in outcome["moves"]]
    parent = FreeCellGame(seed=seed)
    for move in prefix_moves:
        if not parent.apply_move(move):
            raise ValueError(f"illegal decision prefix for seed {seed}")
    if alternate == original or not parent.can_apply_move(original):
        raise ValueError(f"invalid model move for seed {seed} at step {step}")
    action = alternate if branch == "alternative" else original
    if not verify_solution(parent, [action, *suffix]):
        raise ValueError(f"{branch} does not replay to a win for seed {seed} at step {step}")

    sample = sample_from_state(
        parent, action, seed, source_trace=None, step_index=step, remaining_moves=len(suffix) + 1,
    )
    result = SolveResult(
        True, [*prefix_moves, action, *suffix], outcome["explored_nodes"],
        outcome["generated_nodes"], outcome["max_frontier"], outcome["reason"],
    )
    return sample, result, action


def load_successor_report(path, max_nodes):
    path = Path(path)
    payload = path.read_bytes()
    report = json.loads(payload)
    if report.get("version") != 1 or report.get("source_type") != "policy":
        raise ValueError(f"expected a policy successor comparison: {path}")
    max_depth = report.get("probe_max_depth")
    symmetry = report.get("probe_collapse_symmetries")
    if type(max_depth) is not int or max_depth < 0 or type(symmetry) is not bool:
        raise ValueError(f"invalid search settings: {path}")
    if str(max_nodes) not in report["budgets"]:
        raise ValueError(f"report does not contain the requested node budget: {path}")
    return report, {"path": str(path), "sha256": sha256(payload).hexdigest()}


def save_candidate_trace(path, sample, result, max_nodes, max_depth, symmetry):
    save_trace(
        path, sample["seed"], max_nodes, max_depth, result, collapse_symmetries=symmetry,
        search_start_step=sample["step_index"] + 1,
    )
    sample["source_trace"] = path.name
    sample["trace_provenance"] = trace_provenance(load_trace(path), result.moves)


def build_dataset(report_paths, output_dir, max_nodes, *, known_dataset=None):
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    known_actions = observed_actions_by_state(load_samples(known_dataset)) if known_dataset is not None else {}
    seen = set()
    accepted = []
    source_reports = []
    excluded = Counter()
    for path in report_paths:
        report, report_ref = load_successor_report(path, max_nodes)
        max_depth = report["probe_max_depth"]
        symmetry = report["probe_collapse_symmetries"]
        sources = {row["seed"]: row for row in report["source_records"]}
        source_index = len(source_reports)
        source_reports.append(report_ref)
        for pair in report["pairs"]:
            outcomes = pair["outcomes"][str(max_nodes)]
            alternative, model = outcomes["alternative"], outcomes["trace_move"]
            if alternative["observed"] != "solved" or model["observed"] != "unknown":
                continue
            if alternative["solved"] is not True or model["solved"] is not False:
                raise ValueError(f"inconsistent successor outcomes: {path}")
            sample, result, action = _verified_candidate(pair, sources[pair["seed"]], alternative)
            key = sample_state_key(sample)
            if action in known_actions.get(key, ()):
                excluded["already_known"] += 1
            elif (key, action) in seen:
                excluded["repeated_candidate"] += 1
            else:
                seen.add((key, action))
                accepted.append((sample, result, max_depth, symmetry, source_index))

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    traces = []
    for index, (sample, result, max_depth, symmetry, source_index) in enumerate(accepted, start=1):
        seed, step = sample["seed"], sample["step_index"]
        trace_name = f"seed_{seed:06d}_step_{step:03d}_{index:04d}.json"
        path = root / "traces" / trace_name
        save_candidate_trace(path, sample, result, max_nodes, max_depth, symmetry)
        rows.append(sample)
        traces.append({"path": str(path), "seed": seed, "step_index": step, "source_report_index": source_index})
    dataset = root / "positives.jsonl"
    write_jsonl(dataset, rows)
    summary = {
        "max_nodes": max_nodes, "source_reports": source_reports,
        "known_dataset": str(known_dataset) if known_dataset is not None else None,
        "known_dataset_sha256": sha256(Path(known_dataset).read_bytes()).hexdigest() if known_dataset is not None else None,
        "excluded": dict(excluded), "rows": len(rows), "rows_by_seed": dict(sorted(Counter(row["seed"] for row in rows).items())),
        "dataset": str(dataset), "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(), "traces": traces,
    }
    (root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export verified alternative moves from failed FreeCell policy games.")
    parser.add_argument("--report", action="append", type=Path, required=True, help="Policy successor comparison JSON. May repeat.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--known-dataset", type=Path, help="Exclude actions already verified in this supervision dataset.")
    args = parser.parse_args(argv)
    try:
        summary = build_dataset(args.report, args.output_dir, args.max_nodes, known_dataset=args.known_dataset)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"failed to build successor positives: {exc}", file=sys.stderr)
        return 1
    print(f"rows: {summary['rows']}")
    print(f"dataset: {summary['dataset']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
