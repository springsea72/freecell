import argparse
import json
import sys
from pathlib import Path


OUTCOME_VERSION = 1
GENERATOR_VERSION = "solver_outcome_label_v1"
SOURCE = "solver_search_outcome"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build prototype outcome labels from solved solver observer logs.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def build_outcome_labels(manifest_path, output_path) -> dict:
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    output = Path(output_path)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)

    summary = _empty_summary()
    max_nodes = manifest.get("max_nodes")
    max_depth = manifest.get("max_depth")

    with output.open("w", encoding="utf-8") as handle:
        for result in manifest.get("results", []):
            if not (result.get("solved") and result.get("retained_events") and result.get("event_file")):
                continue

            seed = result.get("seed")
            if seed not in summary["seeds"]:
                summary["seeds"].append(seed)
            event_file = manifest_file.parent / result["event_file"]
            run_data = _read_run_events(event_file)
            solution_by_node = _solution_path_by_node(run_data, max_depth)

            for node_id in sorted(run_data["expansions_by_node"]):
                expansion = run_data["expansions_by_node"][node_id]
                if expansion.get("state") is None:
                    summary["skipped_missing_state"] += 1
                    continue

                summary["states_read"] += 1
                for action_index, action in enumerate(expansion.get("legal_moves", [])):
                    row = _outcome_row(
                        seed=seed,
                        expansion=expansion,
                        action=action,
                        action_index=action_index,
                        child=_find_child(run_data["children_by_parent"].get(node_id, []), action),
                        child_node_id=None,
                        solution_info=solution_by_node.get(node_id),
                        max_nodes=max_nodes,
                        max_depth=max_depth,
                        run_data=run_data,
                    )
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    _count_row(summary, row)

    summary["seeds"] = sorted(seed for seed in summary["seeds"] if seed is not None)
    return summary


def render_summary(summary: dict) -> str:
    fields = [
        "seeds",
        "rows_written",
        "states_read",
        "solution_path_rows",
        "duplicate_rows",
        "unapplied_rows",
        "expanded_rows",
        "generated_unexpanded_rows",
        "unresolved_rows",
        "skipped_missing_state",
    ]
    return "\n".join(f"{field}: {summary[field]}" for field in fields)


def main(argv=None):
    args = parse_args(argv)
    try:
        summary = build_outcome_labels(args.manifest, args.output)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(render_summary(summary))
    return 0


def _empty_summary() -> dict:
    return {
        "seeds": [],
        "rows_written": 0,
        "states_read": 0,
        "solution_path_rows": 0,
        "duplicate_rows": 0,
        "unapplied_rows": 0,
        "expanded_rows": 0,
        "generated_unexpanded_rows": 0,
        "unresolved_rows": 0,
        "skipped_missing_state": 0,
    }


def _read_run_events(event_file: Path) -> dict:
    expansions_by_node = {}
    node_by_state_key = {}
    children_by_parent = {}
    solution_moves = []

    with event_file.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            event = row.get("event")
            if event == "expand":
                node_id = row.get("node_id")
                expansion = {
                    "node_id": node_id,
                    "depth": row.get("depth"),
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


def _solution_path_by_node(run_data: dict, max_depth) -> dict:
    solution_by_node = {}
    current_node_id = 0
    solution_moves = run_data["solution_moves"]
    total_moves = len(solution_moves)

    for solution_step, action in enumerate(solution_moves):
        expansion = run_data["expansions_by_node"].get(current_node_id)
        if expansion is None:
            break
        action_index = _find_move_index(expansion.get("legal_moves", []), action)
        if action_index is None:
            break

        remaining_from_state = total_moves - solution_step
        remaining_after_action = max(total_moves - solution_step - 1, 0)
        solution_by_node[current_node_id] = {
            "action": action,
            "action_index": action_index,
            "solution_step": solution_step,
            "remaining_from_state": remaining_from_state,
            "remaining_after_action": remaining_after_action,
            "state_value": _state_value(remaining_from_state, max_depth),
        }

        next_node_id = _next_node_id(current_node_id, action, run_data)
        if next_node_id is None:
            break
        current_node_id = next_node_id

    return solution_by_node


def _outcome_row(
    seed,
    expansion: dict,
    action: dict,
    action_index: int,
    child,
    child_node_id,
    solution_info,
    max_nodes,
    max_depth,
    run_data: dict,
) -> dict:
    on_solution_path = bool(
        solution_info
        and action_index == solution_info["action_index"]
        and _same_move(action, solution_info["action"])
    )

    if child is not None:
        child_node_id = run_data["node_by_state_key"].get(_json_id(child.get("state_key")))
    child_expanded = child_node_id is not None
    status = _child_status(on_solution_path, child, child_expanded)
    duplicate = child.get("duplicate") if child is not None else None
    applied = child.get("applied") if child is not None else None

    labels = {
        "on_solution_path": on_solution_path,
        "child_search_status": status,
        "child_eventual_solution": _child_eventual_solution(status),
        "child_distance_to_solution": solution_info["remaining_after_action"] if on_solution_path else None,
        "child_min_remaining_solution_steps": solution_info["remaining_after_action"] if on_solution_path else None,
        "state_value": solution_info["state_value"] if solution_info else None,
        "child_dead_end": False,
        "child_duplicate_or_loop_risk": "duplicate" if status == "duplicate" else ("none" if child is not None else "unknown"),
    }

    return {
        "version": OUTCOME_VERSION,
        "source": SOURCE,
        "seed": seed,
        "state": expansion["state"],
        "state_key": expansion["state_key"],
        "legal_moves": expansion.get("legal_moves", []),
        "action": action,
        "action_index": action_index,
        "labels": labels,
        "solver_context": {
            "parent_node_id": expansion["node_id"],
            "child_node_id": child_node_id,
            "parent_depth": expansion.get("depth"),
            "child_depth": child.get("depth") if child is not None else None,
            "duplicate": duplicate,
            "applied": applied,
            "expanded": child_expanded,
        },
        "search_budget": {
            "max_nodes": max_nodes,
            "max_depth": max_depth,
        },
        "generator_version": GENERATOR_VERSION,
    }


def _child_status(on_solution_path: bool, child, child_expanded: bool) -> str:
    if on_solution_path:
        return "solution_path"
    if child is None:
        return "unresolved"
    if child.get("applied") is False:
        return "unapplied"
    if child.get("duplicate") is True:
        return "duplicate"
    if child_expanded:
        return "expanded"
    return "generated_unexpanded"


def _child_eventual_solution(status: str):
    if status == "solution_path":
        return True
    if status in {"duplicate", "unapplied"}:
        return False
    return None


def _count_row(summary: dict, row: dict) -> None:
    summary["rows_written"] += 1
    status = row["labels"]["child_search_status"]
    key_by_status = {
        "solution_path": "solution_path_rows",
        "duplicate": "duplicate_rows",
        "unapplied": "unapplied_rows",
        "expanded": "expanded_rows",
        "generated_unexpanded": "generated_unexpanded_rows",
        "unresolved": "unresolved_rows",
    }
    summary[key_by_status[status]] += 1


def _next_node_id(parent_id, action, run_data) -> int | None:
    for child in run_data["children_by_parent"].get(parent_id, []):
        if not (child.get("applied") and not child.get("duplicate")):
            continue
        if not _same_move(child.get("move"), action):
            continue
        return run_data["node_by_state_key"].get(_json_id(child.get("state_key")))
    return None


def _find_child(children: list[dict], action: dict):
    for child in children:
        if _same_move(child.get("move"), action):
            return child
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


def _state_value(remaining_steps, max_depth):
    if not isinstance(max_depth, int) or max_depth <= 0:
        return None
    value = 1.0 - (remaining_steps / max_depth)
    return max(0.0, min(1.0, value))


def _json_id(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


if __name__ == "__main__":
    raise SystemExit(main())
