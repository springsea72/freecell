import json
from pathlib import Path

from trace_io import move_to_dict


class JsonlSolverObserver:
    def __init__(self, path, include_state=False):
        self.path = Path(path)
        self.include_state = include_state
        if self.path.parent != Path("."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")

    def on_start(self, root_key, max_nodes, max_depth):
        self._write(
            _event(
                "start",
                state_key=root_key,
                max_nodes=max_nodes,
                max_depth=max_depth,
            )
        )

    def on_expand(self, node_id, state_key, depth, legal_moves):
        self._write(
            _event(
                "expand",
                node_id=node_id,
                depth=depth,
                state_key=state_key,
                legal_moves=[move_to_dict(move) for move in legal_moves],
            )
        )

    def on_expand_state(self, node_id, game, depth, legal_moves):
        if not self.include_state:
            self.on_expand(node_id, game.state_key(), depth, legal_moves)
            return

        from dataset_builder import state_to_dict

        self._write(
            _event(
                "expand",
                node_id=node_id,
                depth=depth,
                state_key=game.state_key(),
                legal_moves=[move_to_dict(move) for move in legal_moves],
                state=state_to_dict(game),
            )
        )

    def on_child(self, parent_id, move, child_state_key, depth, duplicate, applied):
        self._write(
            _event(
                "child",
                parent_id=parent_id,
                depth=depth,
                state_key=child_state_key,
                move=move,
                duplicate=duplicate,
                applied=applied,
            )
        )

    def on_solution(self, moves):
        self._write(
            _event(
                "solution",
                moves=[move_to_dict(move) for move in moves],
            )
        )

    def on_finish(self, result):
        self._write(
            _event(
                "finish",
                solved=result.solved,
                reason=result.reason,
                explored_nodes=result.explored_nodes,
                generated_nodes=result.generated_nodes,
                max_frontier=result.max_frontier,
                moves=[move_to_dict(move) for move in result.moves],
            )
        )

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _write(self, event):
        self._file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._file.flush()


def _json_safe(value):
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value


def _event(event, node_id=None, parent_id=None, depth=None, state_key=None, move=None, duplicate=None, applied=None, **extra):
    row = {
        "event": event,
        "node_id": node_id,
        "parent_id": parent_id,
        "depth": depth,
        "state_key": _json_safe(state_key),
        "move": None if move is None else move_to_dict(move),
        "duplicate": duplicate,
        "applied": applied,
    }
    row.update(extra)
    return row
