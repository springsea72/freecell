import hashlib
import json
from os import linesep
from pathlib import Path

from dataset_jsonl import write_json
from game_model import FreeCellGame, Move, MoveType


TRACE_VERSION = 1
TRACE_STEP_METAVAR = "STEP|search-start|before-intervention"


def move_to_dict(move: Move) -> dict:
    return {
        "move_type": move.move_type.name,
        "from_idx": move.from_idx,
        "to_idx": move.to_idx,
        "count": move.count,
    }


def move_from_dict(data) -> Move:
    return Move(
        MoveType[data["move_type"]],
        data["from_idx"],
        data.get("to_idx"),
        data.get("count", 1),
    )


def save_trace(
    path, seed, max_nodes, max_depth, result, *, collapse_symmetries=None, search_priority=None, policy_play=None,
    search_start_step=None,
) -> None:
    if not result.solved:
        raise ValueError("only solved traces can be saved")

    trace = {
        "version": TRACE_VERSION,
        "seed": seed,
        "max_nodes": max_nodes,
        "max_depth": max_depth,
        "solved": result.solved,
        "reason": result.reason,
        "moves": [move_to_dict(move) for move in result.moves],
        "stats": {
            "explored_nodes": result.explored_nodes,
            "generated_nodes": result.generated_nodes,
            "max_frontier": result.max_frontier,
            "path_length": len(result.moves),
        },
    }
    if collapse_symmetries is not None:
        trace["collapse_symmetries"] = collapse_symmetries
    if search_priority is not None and search_priority != "default":
        trace["search_priority"] = search_priority
    if policy_play is not None:
        trace["policy_play"] = policy_play
    if search_start_step is not None:
        trace["search_start_step"] = search_start_step
        trace_search_start_step(trace, len(result.moves))

    write_json(path, trace, sort_keys=False, newline=linesep)


def load_trace(path) -> dict:
    return parse_trace(Path(path).read_text(encoding="utf-8"))


def parse_trace(text: str) -> dict:
    trace = json.loads(text)
    if not isinstance(trace, dict):
        raise ValueError("trace must be a JSON object")
    return trace


def moves_from_trace(trace) -> list[Move]:
    return [move_from_dict(move_data) for move_data in trace.get("moves", [])]


def trace_search_start_step(trace, move_count):
    step = trace.get("search_start_step", 0)
    if type(step) is not int or not 0 <= step <= move_count:
        raise ValueError("search_start_step must be a valid move offset")
    return step


def trace_policy_intervention(trace):
    play = trace.get("policy_play")
    if not isinstance(play, dict) or "intervention" not in play:
        return None
    record = play["intervention"]
    path = trace.get("moves", [])
    step = record.get("step") if isinstance(record, dict) else None
    if type(step) is not int or not 1 <= step <= len(path):
        raise ValueError("trace intervention step must be within the recorded path")
    try:
        move = move_from_dict(record["move"])
        path_move = move_from_dict(path[step - 1])
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("trace does not record a valid intervention move") from exc
    if (type(move.from_idx) is not int or type(move.count) is not int
            or (move.to_idx is not None and type(move.to_idx) is not int)):
        raise ValueError("trace does not record a valid intervention move")
    if move != path_move:
        raise ValueError(f"trace intervention move does not match the recorded action at step {step}")
    return step, move


def parse_trace_step(value):
    if value in ("search-start", "before-intervention"):
        return value
    return int(value)


def resolve_trace_step(step, move_count, *, search_start_step=0, intervention_step=None):
    if step == "search-start":
        step = search_start_step
    elif step == "before-intervention":
        if intervention_step is None:
            raise ValueError("--at-step before-intervention requires a valid recorded intervention")
        step = intervention_step - 1
    if type(step) is not int or not 0 <= step <= move_count:
        raise ValueError(f"--at-step must be between 0 and {move_count}")
    return step


def trace_provenance(trace, moves) -> dict:
    settings = {}
    for key in ("max_nodes", "max_depth"):
        value = trace.get(key)
        if type(value) is int and value >= 0:
            settings[key] = value
    symmetry = trace.get("collapse_symmetries")
    if type(symmetry) is bool:
        settings["collapse_symmetries"] = symmetry
    priority = trace.get("search_priority")
    if isinstance(priority, str) and priority != "default":
        settings["search_priority"] = priority
    if isinstance(trace.get("policy_play"), dict):
        settings["policy_play"] = dict(trace["policy_play"])
    search_start_step = trace_search_start_step(trace, len(moves))
    if search_start_step:
        settings["search_start_step"] = search_start_step

    identity = {"seed": trace["seed"], "moves": [move_to_dict(move) for move in moves], "search": settings}
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"id": hashlib.sha256(canonical).hexdigest(), **settings}


def has_trace_fields(trace) -> bool:
    return (
        isinstance(trace, dict)
        and type(trace.get("version")) is int
        and trace["version"] == TRACE_VERSION
        and trace.get("solved") is True
        and type(trace.get("seed")) is int
        and isinstance(trace.get("moves"), list)
    )


def verify_trace(trace) -> bool:
    if not has_trace_fields(trace):
        return False

    game = FreeCellGame(seed=trace["seed"])
    try:
        moves = moves_from_trace(trace)
        trace_search_start_step(trace, len(moves))
    except (KeyError, TypeError, ValueError):
        return False

    for move in moves:
        if (
            type(move.from_idx) is not int
            or (move.to_idx is not None and type(move.to_idx) is not int)
            or type(move.count) is not int
            or not game.apply_move(move)
        ):
            return False
    return game.is_won()
