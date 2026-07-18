import argparse
import json
import sys
from pathlib import Path


PREFERENCE_VERSION = 1
PREFERENCE_REASON = "solver_winning_path_preference"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build minimal preference candidates from solved solver observer logs.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-rejected-per-state", type=int, default=3)
    args = parser.parse_args(argv)
    if args.max_rejected_per_state < 0:
        parser.error("--max-rejected-per-state must be non-negative")
    return args


def build_preference_candidates(manifest_path, output_path, max_rejected_per_state: int = 3) -> dict:
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    output = Path(output_path)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "solved_seeds": [],
        "solution_steps": 0,
        "expanded_states_read": 0,
        "matched_solution_steps": 0,
        "pairs_written": 0,
        "skipped_unmatched_solution_steps": 0,
    }

    with output.open("w", encoding="utf-8") as handle:
        for result in manifest.get("results", []):
            if not (result.get("solved") and result.get("retained_events") and result.get("event_file")):
                continue

            seed = result["seed"]
            summary["solved_seeds"].append(seed)
            event_file = manifest_file.parent / result["event_file"]
            run_data = _read_solved_run_events(event_file)
            summary["expanded_states_read"] += len(run_data["expansions_by_node"])
            solution_moves = run_data["solution_moves"]
            summary["solution_steps"] += len(solution_moves)

            seed_summary = _write_seed_pairs(
                handle=handle,
                seed=seed,
                solution_moves=solution_moves,
                run_data=run_data,
                max_rejected_per_state=max_rejected_per_state,
                max_nodes=manifest.get("max_nodes"),
                max_depth=manifest.get("max_depth"),
            )
            summary["matched_solution_steps"] += seed_summary["matched_solution_steps"]
            summary["pairs_written"] += seed_summary["pairs_written"]
            summary["skipped_unmatched_solution_steps"] += seed_summary["skipped_unmatched_solution_steps"]

    return summary


def render_summary(summary: dict) -> str:
    return "\n".join(
        [
            f"solved_seeds: {summary['solved_seeds']}",
            f"solution_steps: {summary['solution_steps']}",
            f"expanded_states_read: {summary['expanded_states_read']}",
            f"matched_solution_steps: {summary['matched_solution_steps']}",
            f"pairs_written: {summary['pairs_written']}",
            f"skipped_unmatched_solution_steps: {summary['skipped_unmatched_solution_steps']}",
        ]
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        summary = build_preference_candidates(
            args.manifest,
            args.output,
            max_rejected_per_state=args.max_rejected_per_state,
        )
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(render_summary(summary))
    return 0


def _read_solved_run_events(event_file: Path) -> dict:
    expansions_by_node = {}
    node_by_state_key = {}
    children_by_parent = {}
    solution_moves = []

    with event_file.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            event = row.get("event")
            if event == "expand":
                node_id = row.get("node_id")
                expansion = {
                    "node_id": node_id,
                    "state_key": row.get("state_key"),
                    "state": row.get("state"),
                    "legal_moves": row.get("legal_moves", []),
                }
                expansions_by_node[node_id] = expansion
                node_by_state_key[_json_id(expansion["state_key"])] = node_id
            elif event == "child":
                children_by_parent.setdefault(row.get("parent_id"), []).append(row)
            elif event == "solution":
                solution_moves = row.get("moves", [])

    return {
        "expansions_by_node": expansions_by_node,
        "node_by_state_key": node_by_state_key,
        "children_by_parent": children_by_parent,
        "solution_moves": solution_moves,
    }


def _write_seed_pairs(
    handle,
    seed: int,
    solution_moves: list[dict],
    run_data: dict,
    max_rejected_per_state: int,
    max_nodes,
    max_depth,
) -> dict:
    current_node_id = 0
    matched_solution_steps = 0
    pairs_written = 0
    skipped_unmatched_solution_steps = 0

    for solution_step, preferred_action in enumerate(solution_moves):
        expansion = run_data["expansions_by_node"].get(current_node_id)
        if expansion is None:
            skipped_unmatched_solution_steps += len(solution_moves) - solution_step
            break

        legal_moves = expansion["legal_moves"]
        preferred_index = _find_move_index(legal_moves, preferred_action)
        if preferred_index is None:
            skipped_unmatched_solution_steps += 1
        else:
            matched_solution_steps += 1
            rejected_indexes = [idx for idx in range(len(legal_moves)) if idx != preferred_index]
            for rejected_index in rejected_indexes[:max_rejected_per_state]:
                row = {
                    "version": PREFERENCE_VERSION,
                    "source": "solver_observer",
                    "seed": seed,
                    "solution_step": solution_step,
                    "state_key": expansion["state_key"],
                    "preferred_action": preferred_action,
                    "rejected_action": legal_moves[rejected_index],
                    "preferred_action_index": preferred_index,
                    "rejected_action_index": rejected_index,
                    "reason": PREFERENCE_REASON,
                    "max_nodes": max_nodes,
                    "max_depth": max_depth,
                }
                if expansion.get("state") is not None:
                    row["state"] = expansion["state"]
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                pairs_written += 1

        if solution_step == len(solution_moves) - 1:
            break

        next_node_id = _next_node_id(current_node_id, preferred_action, run_data)
        if next_node_id is None:
            skipped_unmatched_solution_steps += len(solution_moves) - solution_step - 1
            break
        current_node_id = next_node_id

    return {
        "matched_solution_steps": matched_solution_steps,
        "pairs_written": pairs_written,
        "skipped_unmatched_solution_steps": skipped_unmatched_solution_steps,
    }


def _next_node_id(parent_id, preferred_action, run_data) -> int | None:
    for child in run_data["children_by_parent"].get(parent_id, []):
        if not (child.get("applied") and not child.get("duplicate")):
            continue
        if not _same_move(child.get("move"), preferred_action):
            continue
        return run_data["node_by_state_key"].get(_json_id(child.get("state_key")))
    return None


def _find_move_index(moves: list[dict], target: dict) -> int | None:
    for idx, move in enumerate(moves):
        if _same_move(move, target):
            return idx
    return None


def _same_move(left, right) -> bool:
    return _move_key(left) == _move_key(right)


def _move_key(move) -> tuple:
    if move is None:
        return None
    return (
        move.get("move_type"),
        move.get("from_idx"),
        move.get("to_idx"),
        move.get("count", 1),
    )


def _json_id(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    raise SystemExit(main())
