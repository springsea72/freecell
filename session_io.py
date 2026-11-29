import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from game_model import FreeCellGame, Move
from trace_io import has_trace_fields, move_from_dict, move_to_dict


SESSION_FORMAT = "freecell_session"
SESSION_VERSION = 1


@dataclass
class Turn:
    before: FreeCellGame
    moves: tuple[Move, ...]


def session_moves(history: list[Turn]) -> list[Move]:
    return [move for turn in history for move in turn.moves]


def save_session(path, seed: int, history: list[Turn]) -> None:
    save_session_moves(path, seed, (turn.moves for turn in history))


def save_session_moves(path, seed: int, turns: Iterable[Iterable[Move]]) -> None:
    target = Path(path)
    data = {
        "format": SESSION_FORMAT,
        "version": SESSION_VERSION,
        "seed": seed,
        "turns": [[move_to_dict(move) for move in moves] for moves in turns],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_session(path) -> tuple[int, FreeCellGame, list[Turn]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if has_trace_fields(data) and data.get("format") != SESSION_FORMAT:
        raise ValueError("这是解法 trace。请用 replay.py 回放，或在桌面选择「加载 trace」。")
    if (
        not isinstance(data, dict)
        or data.get("format") != SESSION_FORMAT
        or type(data.get("version")) is not int
        or data["version"] != SESSION_VERSION
    ):
        raise ValueError("不支持的牌局存档格式")
    seed, turns = data.get("seed"), data.get("turns")
    if type(seed) is not int or not isinstance(turns, list):
        raise ValueError("存档缺少发牌 seed 或动作记录")

    game = FreeCellGame(seed=seed)
    history = []
    for index, raw_moves in enumerate(turns, start=1):
        if not isinstance(raw_moves, list) or not raw_moves:
            raise ValueError(f"第 {index} 次操作没有有效动作")
        try:
            moves = tuple(move_from_dict(raw_move) for raw_move in raw_moves)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"第 {index} 次操作的动作格式无效") from exc

        before = game.clone()
        for move in moves:
            if (
                type(move.from_idx) is not int
                or (move.to_idx is not None and type(move.to_idx) is not int)
                or type(move.count) is not int
                or not game.apply_move(move)
            ):
                raise ValueError(f"第 {index} 次操作包含非法动作")
        history.append(Turn(before, moves))

    return seed, game, history
