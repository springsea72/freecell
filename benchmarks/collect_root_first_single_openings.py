"""Collect standalone opening outcomes beside earlier root-queue checkpoints."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from artifact_integrity import read_file_reference
from benchmarks import measure_root_first_budget as prior
from benchmarks.calibrate_opening_fusion_route import _archive
from benchmarks.verify_initial_single_branch_comparison import _reference
from console_io import configure_console_encoding
from dataset_jsonl import write_json, write_jsonl
from opening_fusion import successor_values
from opening_probe_search import OPENING_CANDIDATE_LIMIT, PROBE_DEPTH
from solver import DEFAULT_SEARCH_PRIORITY, solve, solve_with_continuation
from trace_io import move_to_dict


paired = prior.paired
ROOT_CAPS = (4100, 4200, 4300)
OPENING_CAPS = tuple(sorted(paired.TOTAL - cap for cap in ROOT_CAPS))
CASES = "cases.jsonl"
SETTINGS = {
    "total_nodes": paired.TOTAL,
    "budget_splits": [[root, paired.TOTAL - root] for root in ROOT_CAPS],
    "shortlist": "unchanged_eight_unprobed_openings_in_frozen_order",
    "outcome": "each_opening_alone_at_the_remaining_budget",
    "archived_terminal_cap": paired.CAP,
    "archived_win_boundary": "generated_nodes_plus_one_verified_at_both_sides",
    "archived_loss_bound": "all_smaller_limits_lose_under_the_same_deterministic_search",
    "unseen_openings": "continued_search_at_700_800_900_with_independent_cold_checks",
    "scope": "root_route_training_only",
}


def _inputs(proof, target):
    source, study, reference = _archive(proof, target, summary_key="training_reservation_disjointness_verified")
    receipt = json.loads(proof.read_bytes())
    previous, _ = read_file_reference(source, study["inputs"]["verified_preprobe_gate"]["verification"])
    groups, ranges, signals, runtime, excluded, opportunities, refs = prior._inputs(previous, target)
    rows = [row for group in groups for row in group]
    seeds = [row["seed"] for row in rows]
    saved_seeds = [seed for block in study["blocks"] for seed in block["deals"]]
    if (study["settings"] != prior.SETTINGS or study["reserved_validation_deals"] != paired.RESERVED
            or study["excluded_observation_deals"] != excluded or study["prior_gain_opportunities"] != opportunities
            or [(block["first_seed"], block["last_seed"]) for block in study["blocks"]] != ranges or saved_seeds != seeds
            or study["incumbent_wins"] != [row["seed"] for row in rows if row["won"]]
            or any(study["summary"][str(cap)]["candidate_added"] or study["summary"][str(cap)]["candidate_kept"] for cap in prior.ROOT_CAPS)
            or not receipt["byte_identical_reproduction"] or receipt["deals_reproduced"] != len(seeds)
            or receipt["root_checkpoints_reproduced"] != len(seeds) * len(prior.ROOT_CAPS)
            or receipt["reserved_or_observed_deals_used_for_training"] is not False or set(seeds).intersection(excluded + paired.RESERVED)
            or any(("opening_limits" in row) != (row["seed"] < paired.DEALS[0]) for row in rows)):
        raise ValueError("expected the verified later root-first budgets and unchanged deal partitions")
    for name in (prior.CASES, prior.SNAPSHOTS):
        read_file_reference(source, study["inputs"][name])
    historical, _ = read_file_reference(target, refs["verified_historical_root_training"]["report"])
    return groups, ranges, signals, runtime, historical, excluded, {"verified_root_first_budget": reference, **refs}


def _winning_boundary(board, depth, minimum, *, audit, search_priority):
    below, queue = solve_with_continuation(board, minimum - 1, depth, collapse_symmetries=True, search_priority=search_priority)
    if queue is None or below.solved or below.generated_nodes != minimum - 2 or below.reason != "max_nodes_exceeded":
        raise ValueError("the candidate did not stop just below its minimum winning limit")
    winner = queue.resume(minimum)
    if not winner.solved or winner.generated_nodes + 1 != minimum:
        raise ValueError("the minimum opening limit did not generate the recorded win")
    if audit and (below != solve(board, minimum - 1, depth, collapse_symmetries=True, search_priority=search_priority)
                  or winner != solve(board, minimum, depth, collapse_symmetries=True, search_priority=search_priority)):
        raise ValueError("a cold solve changed either side of the winning boundary")
    return winner


def _boundary(choice, minimum, *, audit):
    return _winning_boundary(choice.board, PROBE_DEPTH, minimum, audit=audit, search_priority=DEFAULT_SEARCH_PRIORITY)


def _archive_label(seed, choice, label, historical, *, audit, check_loss):
    expected = label["outcome"]
    if not expected["solved"]:
        if expected["reason"] not in ("max_nodes_exceeded", "max_depth_exceeded", "frontier_exhausted") or "trace" in expected:
            raise ValueError("the historical opening does not prove an unsuccessful bounded search")
        if audit and check_loss and solve(choice.board, OPENING_CAPS[-1], PROBE_DEPTH, collapse_symmetries=True).solved:
            raise ValueError("the largest new budget disagrees with an archived losing bound")
        return None, None, None
    minimum = expected["generated_nodes"] + 1
    if not 1 < minimum <= paired.CAP:
        raise ValueError("the archived winning candidate falls outside its original budget")
    winner = _boundary(choice, minimum, audit=audit)
    _, raw = read_file_reference(historical, expected["trace"])
    trace = json.loads(raw)
    if (paired.collection._head(winner) != {key: value for key, value in expected.items() if key != "trace"}
            or trace["seed"] != seed or trace["max_nodes"] != paired.CAP or trace["max_depth"] != PROBE_DEPTH
            or trace["search_start_step"] != 1 or trace["collapse_symmetries"] is not True
            or trace["moves"] != [move_to_dict(move) for move in (choice.move, *winner.moves)]):
        raise ValueError("the new winning boundary changed the historical opening trace")
    return minimum, winner, None


def _measure_budgets(board, depth, caps, *, audit, search_priority):
    result, queue = solve_with_continuation(board, caps[0], depth, collapse_symmetries=True, search_priority=search_priority)
    measurements = {}
    for cap in caps:
        if cap > caps[0] and result.reason == "max_nodes_exceeded":
            result = queue.resume(cap)
        if audit and result != solve(board, cap, depth, collapse_symmetries=True, search_priority=search_priority):
            raise ValueError("a fresh search at a fixed budget differs from its continued search")
        measurements[str(cap)] = paired.collection._head(result)
    minimum = result.generated_nodes + 1 if result.solved else None
    winner = _winning_boundary(board, depth, minimum, audit=audit, search_priority=search_priority) if minimum is not None else None
    if winner is not None and winner != result:
        raise ValueError("the measured search differs from its minimum winning path")
    return minimum, winner, measurements


def _measure(choice, *, audit, caps=OPENING_CAPS):
    return _measure_budgets(choice.board, PROBE_DEPTH, caps, audit=audit, search_priority=DEFAULT_SEARCH_PRIORITY)


def _candidates(row, signal, runtime, historical, output, *, audit):
    seed = row["seed"]
    choices = paired.promotion._choices(seed, runtime)
    _, (value, torch, _), _ = runtime
    frozen = successor_values([choice.board for choice in choices], value, torch)
    saved = signal["first_probe"]["openings"]
    labels = row.get("opening_limits")
    if (len(choices) != OPENING_CANDIDATE_LIMIT or len({choice.symmetry_class for choice in choices}) != OPENING_CANDIDATE_LIMIT
            or labels is not None and len(labels) != OPENING_CANDIDATE_LIMIT):
        raise ValueError("the shortlist changed its eight opening classes")
    cases, checked_loss = [], False
    for position, (choice, score, prior_opening) in enumerate(zip(choices, frozen, saved, strict=True), 1):
        identity = {"index": choice.index, "move": move_to_dict(choice.move), "symmetry_class": choice.symmetry_class, "position": position}
        if any(prior_opening[key] != value for key, value in identity.items()):
            raise ValueError("the unprobed candidate no longer matches its archived coordinate")
        if labels is None:
            minimum, winner, measured = _measure(choice, audit=audit)
        else:
            label = labels[position - 1]
            if label["terminal_cap"] != paired.CAP or any(label[key] != value for key, value in identity.items()):
                raise ValueError("the source outcome concerns a different opening or budget")
            minimum, winner, measured = _archive_label(seed, choice, label, historical, audit=audit, check_loss=not checked_loss)
            checked_loss |= minimum is None
        wins = {str(cap): minimum is not None and minimum <= cap for cap in OPENING_CAPS}
        if measured is not None and wins != {cap: head["solved"] for cap, head in measured.items()}:
            raise ValueError("the minimum winning limit does not reproduce the opening budget labels")
        evidence = None
        if winner is not None:
            evidence = paired._arm(seed, winner, output, f"opening_{choice.index}_{minimum}.json", minimum, PROBE_DEPTH,
                                   opening=choice.move)["trace"]
        cases.append({**identity, "frozen_value": score, "frozen_value_rank": choice.value_rank, "wins": wins,
                      "minimum_nodes": minimum, "minimum_trace": evidence, "measurements": measured,
                      "source": "archived_910" if labels is not None else "measured"})
    return cases


def _summary(rows):
    labels = Counter(candidate["source"] for row in rows for candidate in row["candidates"])
    budgets = {}
    for cap in ROOT_CAPS:
        key, opening = str(cap), str(paired.TOTAL - cap)
        early, open_wins, added, kept, fused, value = [], 0, [], [], [], []
        for row in rows:
            seed, candidates = row["seed"], row["candidates"]
            open_wins += sum(candidate["wins"][opening] for candidate in candidates)
            if row["root"][key]["outcome"]["solved"]:
                early.append(seed)
                continue
            if any(candidate["wins"][opening] for candidate in candidates):
                (kept if row["incumbent"] else added).append(seed)
            if candidates[0]["wins"][opening]:
                fused.append(seed)
            if max(candidates, key=lambda candidate: candidate["frozen_value"])["wins"][opening]:
                value.append(seed)
        budgets[key] = {"early_root_wins": early, "winning_opening_labels": open_wins,
                        "remaining_incumbent_with_opening_win": kept, "added_opportunities": added,
                        "unprobed_fused_first_wins": fused, "unprobed_frozen_value_first_wins": value}
    return {"candidate_sources": dict(labels), "minimum_boundaries": sum(candidate["minimum_nodes"] is not None
            for row in rows for candidate in row["candidates"]), "budgets": budgets}


def _run(proof, output, *, audit=False):
    target = output / "comparison.json"
    groups, ranges, signals, runtime, historical, excluded, refs = _inputs(proof, target)
    output.mkdir(parents=True, exist_ok=audit)
    all_rows, blocks = [], []
    for (first, last), group in zip(ranges, groups, strict=True):
        rows = []
        for row in group:
            seed = row["seed"]
            try:
                roots = {str(cap): {**result, "snapshot": snapshot} for cap, result, snapshot in
                         prior._root_checkpoints(row, signals[seed]["root_pause"], output, caps=ROOT_CAPS, audit=audit)}
                candidates = _candidates(row, signals[seed], runtime, historical, output, audit=audit)
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
                raise ValueError(f"deal {seed}: {exc}") from exc
            rows.append({"seed": seed, "incumbent": row["won"], "root": roots, "candidates": candidates})
        all_rows.extend(rows)
        blocks.append({"first_seed": first, "last_seed": last, "deals": [row["seed"] for row in rows], "summary": _summary(rows)})
        print(f"collected {len(rows)} deals in {first}–{last}", file=sys.stderr, flush=True)
    artifact = output / CASES
    write_jsonl(artifact, all_rows)
    refs[CASES] = _reference(artifact, artifact.read_bytes(), target)
    return {"settings": SETTINGS, "inputs": refs, "excluded_observation_deals": excluded, "reserved_validation_deals": paired.RESERVED,
            "incumbent_wins": [row["seed"] for row in all_rows if row["incumbent"]], "blocks": blocks, "summary": _summary(all_rows)}


def _verify(primary, target):
    raw = primary.read_bytes()
    observed = json.loads(raw)
    proof, _ = read_file_reference(primary, observed["inputs"]["verified_root_first_budget"]["verification"])
    with TemporaryDirectory(dir=primary.parent.parent) as folder:
        output = Path(folder)
        report = _run(proof, output, audit=True)
        write_json(output / primary.name, report)
        traces = {path.relative_to(output) for path in (output / "traces").rglob("*.json")}
        saved = {path.relative_to(primary.parent) for path in (primary.parent / "traces").rglob("*.json")}
        if traces != saved:
            raise ValueError("the independent winning trace inventory changed")
        for name in (Path(primary.name), Path(CASES), *sorted(traces)):
            if (primary.parent / name).read_bytes() != (output / name).read_bytes():
                raise ValueError(f"the cold opening or root checkpoint did not reproduce {name}")
    deals = sum(len(block["deals"]) for block in report["blocks"])
    summary = report["summary"]
    return {"report": _reference(primary, raw, target), "byte_identical_reproduction": True, "deals_reproduced": deals,
            "root_checkpoints_reproduced": deals * len(ROOT_CAPS), "opening_outcomes_reproduced": deals * OPENING_CANDIDATE_LIMIT * len(OPENING_CAPS),
            "candidate_sources_verified": summary["candidate_sources"], "minimum_boundaries_reproduced": summary["minimum_boundaries"],
            "winning_traces_reproduced": len(traces), "training_reservation_disjointness_verified": True,
            "reserved_or_observed_deals_used_for_training": False}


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
        print(f"single opening collection failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
