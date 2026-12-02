"""Pair the released two-stage CLI and split retry on reserved deals 6401–6450."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from artifact_integrity import read_file_reference
from benchmarks.compare_fusion_two_stage_cli_holdout import CANDIDATE, _measure, _replay_winner
from benchmarks.verify_initial_single_branch_comparison import _reference
from benchmarks.verify_opening_retry_split_cli import FLAG, SENTINEL, _fields, _inputs as _prior_inputs, _invoke
from benchmarks.validate_selected_opening_continuation import _inputs as _check_isolation
from console_io import configure_console_encoding
from dataset_jsonl import write_json
from fusion_routing import FUSION_TAIL_EXPANSIONS, load_fusion_routing
from game_model import FreeCellGame
from initial_branch_search import FALLBACK_NODES, FIRST_STAGE_NODES, INITIAL_DEPTH
from opening_retry import RESTART_FUSION, RESUME_SELECTED, SPLIT_RETRY_SHARES
from replay import SEARCH_COUNT_FIELDS
from trace_io import move_from_dict, move_to_dict


DEALS = list(range(6401, 6451))
METHODS = (RESUME_SELECTED, RESTART_FUSION)
COUNTS = (*SEARCH_COUNT_FIELDS, "expanded_nodes", "path_length", "total_expanded_nodes")
PROBE_FIELDS = ("opening_probe_phase", "opening_nodes_allocated", "selected_opening_nodes")
SETTINGS = {"command": "--fusion-two-stage", "split_flag": FLAG, "shares": list(SPLIT_RETRY_SHARES),
            "first_stage_nodes": FIRST_STAGE_NODES, "additional_nodes": FALLBACK_NODES,
            "max_depth": INITIAL_DEPTH, "tail_expansions": FUSION_TAIL_EXPANSIONS}


def _scan_source(verification):
    report, raw = read_file_reference(verification, json.loads(verification.read_bytes())["report"])
    prior, prior_raw = read_file_reference(report, json.loads(raw)["inputs"]["holdout"]["report"])
    first, first_raw = read_file_reference(prior, json.loads(prior_raw)["inputs"]["first_holdout"]["report"])
    scan, _ = read_file_reference(first, json.loads(first_raw)["inputs"]["opening_scan"]["verification"])
    return scan


def _inputs(verification, target):
    window, cases, refs = _prior_inputs(verification, target)
    archived_deals = [row["seed"] for _, row in cases]
    expected, count, _, _ = _check_isolation(_scan_source(verification), target, deals=DEALS,
                                             earlier_holdout=[*range(6101, 6301), *archived_deals])
    if expected.resolve() != window.resolve() or count != 2650 or archived_deals != list(range(6301, 6401)):
        raise ValueError("the reserved deals do not follow the frozen and disjoint prior comparison")
    return window, cases, count, refs


def _read_stages(board, baseline, fused, fields):
    stages, keys = [], set()
    legal = {str(move): move_to_dict(move) for move in board.generate_legal_moves()}
    for method in METHODS:
        prefix = f"retry_{method}_"
        if f"{prefix}move" not in fields:
            continue
        keys.update(f"{prefix}{key}" for key in ("move", "node_limit", "nodes_allocated", "expanded_nodes", "reason"))
        stages.append({"method": method, "opening": legal[fields[f"{prefix}move"]],
                       **{key: int(fields[f"{prefix}{key}"]) for key in ("node_limit", "nodes_allocated", "expanded_nodes")},
                       "reason": fields[f"{prefix}reason"]})

    selected = baseline["opening"]
    retained = (baseline.get("opening_probe_phase") == "continuation" and baseline["reason"] == "max_nodes_exceeded"
                and selected is not None)
    expected = []
    same = retained and selected == fused
    if retained:
        added = FALLBACK_NODES if same or fused is None else SPLIT_RETRY_SHARES[0]
        expected.append((RESUME_SELECTED, selected, baseline["node_limit"] + added, added))
    if fused is not None and not same and (not retained or (stages and stages[0]["reason"] != "won")):
        added = SPLIT_RETRY_SHARES[1] if retained else FALLBACK_NODES
        expected.append((RESTART_FUSION, fused, added, added))
    actual = [(s["method"], s["opening"], s["node_limit"], s["nodes_allocated"]) for s in stages]
    extra = sum(stage["expanded_nodes"] for stage in stages)
    allocated = sum(stage["nodes_allocated"] for stage in stages)
    if actual != expected or any(stage["expanded_nodes"] < 0 for stage in stages):
        raise ValueError("split did not follow the retained queue, fused opening and fixed budgets")
    if stages:
        totals = {"retry_final_stage": stages[-1]["method"], "retry_extra_expanded_nodes": str(extra),
                  "retry_total_nodes_allocated": str(allocated)}
        keys.update(totals)
        if any(fields[key] != value for key, value in totals.items()):
            raise ValueError("split stage costs did not sum to the displayed totals")
    if ({key for key in fields if key.startswith("retry_")} != keys
            or fields["opening_retry_attempted"] != str(bool(stages))):
        raise ValueError("split CLI displayed an inconsistent stage list")
    return stages, extra, allocated, same


def _compare(seed, window, routing, output):
    target = output / "verification.json"
    directory = output / "traces" / f"seed_{seed:06d}"
    baseline_path, split_path = (directory / f"{method}.json" for method in ("primary", "split"))
    route, progress, baseline = _measure(seed, CANDIDATE, window, baseline_path)
    directory.mkdir(parents=True, exist_ok=True)
    split_path.write_bytes(SENTINEL)
    process = _invoke("--seed", seed, SETTINGS["command"], window, FLAG, "--save-trace", split_path)
    if process.returncode or process.stderr:
        raise ValueError(f"split CLI exited with {process.returncode}: {process.stderr.strip()}")
    fields = _fields(process.stdout)
    original = {"search_strategy": "fusion_two_stage", "first_stage_nodes": str(FIRST_STAGE_NODES),
                "tail_expansions": str(FUSION_TAIL_EXPANSIONS), "route": route, **progress,
                "opening_retry": "split_700_550"}
    if (any(fields[key] != value for key, value in original.items())
            or any(fields.get(key) != (str(baseline[key]) if baseline.get(key) is not None else None) for key in PROBE_FIELDS)):
        raise ValueError("the split flag changed the original routing or probe budgets")

    stages, extra, allocated, same = [], 0, 0, False
    if route == "model_branch" and not baseline["solved"]:
        board = FreeCellGame(seed=seed)
        choice = routing.select_opening(board)
        fused = move_to_dict(choice[0]) if choice is not None else None
        stages, extra, allocated, same = _read_stages(board, baseline, fused, fields)
    elif fields["opening_retry_attempted"] != "False" or any(key.startswith("retry_") for key in fields):
        raise ValueError("split ran outside an unsolved model branch")

    final = stages[-1] if stages else None
    opening, limit = (final["opening"], final["node_limit"]) if final else (baseline["opening"], baseline["node_limit"])
    offset = int(opening is not None)
    split = {key: int(fields[key]) for key in COUNTS}
    split.update(solved=fields["solved"] == "True", reason=fields["reason"], opening=opening,
                 search_start_step=int(fields["search_start_step"]), node_limit=limit)
    if (fields.get("fallback_move") != (str(move_from_dict(opening)) if opening is not None else None)
            or split["search_start_step"] != offset or fields["solved"] not in ("True", "False")
            or split["total_expanded_nodes"] != baseline["total_expanded_nodes"] + extra
            or not 0 <= split["generated_nodes"] < limit or split["solved"] != (split["reason"] == "won")):
        raise ValueError("split final opening, counts or result were inconsistent")
    if final:
        carried = baseline["expanded_nodes"] if final["method"] == RESUME_SELECTED else 0
        if final["reason"] != split["reason"] or final["expanded_nodes"] + carried != split["expanded_nodes"]:
            raise ValueError("the final search did not account for its stage expansions")
    elif any(baseline[key] != value for key, value in split.items()):
        raise ValueError("opting in without a retry changed the result")

    if baseline["solved"]:
        baseline["trace"] = _reference(baseline_path, baseline_path.read_bytes(), target)
    if split["solved"]:
        if fields.get("verified_won") != "True":
            raise ValueError("the split CLI did not verify its winning moves")
        _replay_winner(split_path, seed, limit, offset, split)
        raw = split_path.read_bytes()
        if baseline["solved"]:
            if raw != baseline_path.read_bytes():
                raise ValueError("the opt-in flag changed an existing winning trace")
            split_path.unlink()
            split_path = baseline_path
        split["trace"] = _reference(split_path, raw, target)
    else:
        if split["path_length"] != 0 or split_path.read_bytes() != SENTINEL:
            raise ValueError("a failed split produced moves or overwrote the existing output")
        split_path.unlink()
        directory.rmdir()
    return {"seed": seed, "route": route, "first_stage": progress, "primary": baseline, "split": split,
            "stages": stages, "extra_expanded_nodes": extra, "additional_nodes_allocated": allocated, "same_opening": same}


def _archived(row):
    primary, trial = row["primary"], row["split"]
    if trial is None:
        return {**row, "split": primary, "stages": [], "extra_expanded_nodes": 0,
                "additional_nodes_allocated": 0, "same_opening": False}
    stages = [{"method": method, "reason": trial["stages"][method]["outcome"]["reason"],
               "expanded_nodes": trial["stages"][method]["extra_expanded_nodes"]}
              for method in METHODS if method in trial["stages"]]
    return {**row, **{key: trial[key] for key in ("extra_expanded_nodes", "additional_nodes_allocated", "same_opening")},
            "stages": stages, "split": {"solved": trial["solved"],
                                       "total_expanded_nodes": primary["total_expanded_nodes"] + trial["extra_expanded_nodes"]}}


def _summary(rows):
    stages = {}
    for method in METHODS:
        runs = [(row["seed"], stage) for row in rows for stage in row["stages"] if stage["method"] == method]
        stages[method] = {"attempted_seeds": [seed for seed, _ in runs],
                          "winning_seeds": [seed for seed, stage in runs if stage["reason"] == "won"],
                          "expanded_nodes": sum(stage["expanded_nodes"] for _, stage in runs)}
    totals = {name: {"solved": sum(row[name]["solved"] for row in rows),
                     "total_expanded_nodes": sum(row[name]["total_expanded_nodes"] for row in rows)}
              for name in ("primary", "split")}
    extra = sum(row["extra_expanded_nodes"] for row in rows)
    if (totals["split"]["total_expanded_nodes"] - totals["primary"]["total_expanded_nodes"] != extra
            or sum(stage["expanded_nodes"] for stage in stages.values()) != extra):
        raise ValueError("cohort expansion totals do not match the stage counts")
    return {"deals": len(rows), "routes": dict(Counter(row["route"] for row in rows)), **totals,
            "additional_wins": [row["seed"] for row in rows if row["split"]["solved"] and not row["primary"]["solved"]],
            "losses": [row["seed"] for row in rows if row["primary"]["solved"] and not row["split"]["solved"]],
            "attempted_seeds": [row["seed"] for row in rows if row["stages"]],
            "same_opening_seeds": [row["seed"] for row in rows if row["same_opening"]],
            "extra_expanded_nodes": extra, "additional_nodes_allocated": sum(row["additional_nodes_allocated"] for row in rows),
            "stages": stages}


def run(verification, output):
    target = output / "verification.json"
    window, earlier, count, refs = _inputs(verification, target)
    routing = load_fusion_routing(window)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in DEALS:
        try:
            rows.append(_compare(seed, window, routing, output))
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ValueError(f"seed {seed}: {exc}") from exc
        if len(rows) % 10 == 0:
            print(f"compared {len(rows)}/{len(DEALS)} deals", file=sys.stderr, flush=True)
    archived = [_archived(row) for _, row in earlier]
    traces = {entry["trace"]["path"] for row in rows for name in ("primary", "split") if (entry := row[name])["solved"]}
    return {"inputs": {"previous_comparison": refs, "window": _reference(window, window.read_bytes(), target)},
            "settings": SETTINGS, "deals": DEALS, "historical_deals_verified": count, "cases": rows,
            "summary": _summary(rows), "prior_100_summary": _summary(archived), "pooled_summary": _summary(archived + rows),
            "exact_replayed_winning_traces": len(traces)}


def main(argv=None):
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verification", required=True, type=Path, help="verified 6351–6400 split holdout")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    target = args.output_dir / "verification.json"
    try:
        write_json(target, run(args.verification, args.output_dir))
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"split retry CLI holdout failed: {exc}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
