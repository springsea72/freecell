import argparse
import random
import sys

from console_io import configure_console_encoding
from game_model import FreeCellGame, Move, MoveType
from initial_branch_search import solve_staged_initial, solve_tail_progress_initial
from session_io import Turn, load_session, save_session
from solver import (
    BURIED_FIRST_SEARCH_PRIORITY, DEFAULT_SEARCH_PRIORITY, INTERACTIVE_EXTENDED_MAX_NODES, INTERACTIVE_RETRY_MAX_NODES,
    INTERACTIVE_SOLVE_MAX_DEPTH, INTERACTIVE_SOLVE_MAX_NODES, solve_with_continuation,
)


EXTENDED_HINTS = {"h++": ("h+", "继续默认排序"), "h2+": ("h2", "继续低牌优先")}
NEXT_HINT = {"h": "h+", **{retry: extended for extended, (retry, _) in EXTENDED_HINTS.items()}}


def describe_move(game, move):
    if move.move_type in (MoveType.FREE_TO_COL, MoveType.FREE_TO_HOME):
        card = game.free_cells[move.from_idx]
    else:
        card = game.columns[move.from_idx][-move.count]
    label = f"{card} 起" if move.count > 1 else str(card)
    return f"{move}（{label}）"


def read_play_command(game, legal_moves, prompt, *, initial_deal=False) -> str | Move:
    continuations = {}
    hints = {}
    tail_budget_exhausted = False
    while True:
        cmd = input(prompt).strip().lower()
        if cmd not in ("h", "h+", "h2", "hs", "ht", *EXTENDED_HINTS):
            if cmd in ("a", "s", "u", "d", "r", "w", "q"):
                return cmd
            try:
                index = int(cmd)
            except ValueError:
                index = -1
            if 0 <= index < len(legal_moves):
                return legal_moves[index]
            print("无效编号，请重新输入。")
            continue
        if cmd == "hs" and not initial_deal:
            print("回到发牌起点后可用两阶段提示。")
            continue
        if cmd == "ht" and not initial_deal:
            print("回到发牌起点后可用末段分流提示。")
            continue
        if not legal_moves:
            print("当前没有合法动作。")
            continue
        if cmd in EXTENDED_HINTS and cmd not in continuations and cmd not in hints:
            retry, _ = EXTENDED_HINTS[cmd]
            print(f"先用 {retry}，用完 {INTERACTIVE_RETRY_MAX_NODES:,} 节点后可继续该排序。")
            continue
        if cmd not in hints:
            try:
                prefix_move = None
                if cmd == "hs":
                    first, prefix_move, fallback = solve_staged_initial(game)
                    result = first if fallback is None else fallback
                elif cmd == "ht":
                    routed = solve_tail_progress_initial(game)
                    result, prefix_move = routed.result, routed.opening_move
                    tail_budget_exhausted = not result.solved and result.reason == "max_nodes_exceeded"
                else:
                    pending = continuations.pop(cmd, None)
                    if pending is not None:
                        limit = INTERACTIVE_EXTENDED_MAX_NODES if cmd in EXTENDED_HINTS else INTERACTIVE_RETRY_MAX_NODES
                        result = pending.resume(limit)
                    else:
                        limit = INTERACTIVE_SOLVE_MAX_NODES if cmd == "h" else INTERACTIVE_RETRY_MAX_NODES
                        priority = BURIED_FIRST_SEARCH_PRIORITY if cmd == "h2" else DEFAULT_SEARCH_PRIORITY
                        result, pending = solve_with_continuation(
                            game, limit, max_depth=INTERACTIVE_SOLVE_MAX_DEPTH,
                            collapse_symmetries=True, search_priority=priority,
                        )
                    next_hint = NEXT_HINT.get(cmd)
                    if (pending is not None and result.reason == "max_nodes_exceeded"
                            and next_hint is not None and next_hint not in hints):
                        continuations[next_hint] = pending
            except KeyboardInterrupt:
                print("\n已取消走牌提示。")
                if cmd in EXTENDED_HINTS:
                    retry, _ = EXTENDED_HINTS[cmd]
                    hints.pop(retry, None)
                    print(f"可先重新输入 {retry}，再继续该排序。")
                continue
            move = prefix_move if prefix_move is not None else next(iter(result.moves), None)
            hints[cmd] = move if result.solved and move in legal_moves else None

        move = hints[cmd]
        if move is not None:
            print(f"走牌提示：输入 {legal_moves.index(move)}，{describe_move(game, move)}。")
            continue
        print("当前求解预算内未找到走牌提示。")
        if tail_budget_exhausted and cmd in ("ht", "h+", "h2"):
            remaining = [label for key, label in (("h+", "h+ 加预算"), ("h2", "h2 换排序")) if key not in hints]
            if remaining:
                print(f"可输入 {' 或 '.join(remaining)}，重试上限为 {INTERACTIVE_RETRY_MAX_NODES:,} 节点。")
        extended = [f"{key} {label}" for key, (_, label) in EXTENDED_HINTS.items() if key in continuations]
        if extended:
            print(f"可输入 {' 或 '.join(extended)}，累计上限为 {INTERACTIVE_EXTENDED_MAX_NODES:,} 节点。")


def write_current_session(path, seed, history):
    try:
        save_session(path, seed, history)
    except (OSError, ValueError) as exc:
        print(f"保存牌局失败：{exc}", file=sys.stderr)
        return False
    print("牌局已保存。")
    return True


def ask_session_path(default=None):
    prompt = "保存路径（回车取消）：" if default is None else f"保存路径 [{default}]（回车采用此路径）："
    try:
        return input(prompt).strip() or default
    except (EOFError, KeyboardInterrupt):
        return None


def main(seed=None, resume_path=None, save_path=None, *, stay_on_win=False, retry_save_on_exit=False):
    configure_console_encoding()
    if resume_path is None:
        seed = random.randrange(1, 2**31) if seed is None else seed
        game = FreeCellGame(seed=seed)
        history = []
    else:
        try:
            seed, game, history = load_session(resume_path)
        except (OSError, ValueError) as exc:
            print(f"恢复牌局失败：{exc}", file=sys.stderr)
            return 1
    print(f"发牌 seed {seed}")
    redo = []
    prompt = (
        "\n请输入动作编号（a 批量归堆，s 安全归堆，h 提示，h+ 加预算，h2 换排序，"
        "hs 两阶段提示，ht 末段分流提示，u 撤销，d 重做，r 重玩，w 保存，q 退出）："
    )
    won_prompt = "\n获胜后可选（u 撤销，r 重玩，w 保存，q 退出）："

    while True:
        print("\n======= 当前牌局状态 =======")
        print(f"归堆 {game.home_card_count()}/52")
        game.display()

        won = game.is_won()
        moves = []
        if won:
            print("恭喜，全部 52 张牌已归堆！")
            if not stay_on_win:
                break
        else:
            moves = game.generate_legal_moves()
            if moves:
                print("\n可选动作：")
                for idx, move in enumerate(moves):
                    print(f"{idx}: {describe_move(game, move)}")
            else:
                print("当前没有合法动作，可以撤销、重做、重玩或退出。")

        try:
            cmd = input(won_prompt).strip().lower() if won else read_play_command(game, moves, prompt, initial_deal=not history)
            if cmd == "r" and history and not won:
                confirm = input("清除本局操作并从同一发牌重玩？[y/N] ").strip().lower()
                if confirm not in ("y", "yes"):
                    print("已取消重玩。")
                    continue
        except (EOFError, KeyboardInterrupt):
            print("\n退出游戏。")
            break
        if cmd == "q":
            print("退出游戏。")
            break
        if cmd == "w":
            path = ask_session_path(save_path if save_path is not None else resume_path)
            if path is None:
                print("已取消保存。")
            else:
                write_current_session(path, seed, history)
            continue
        if cmd == "u":
            if history:
                turn = history.pop()
                redo.append((turn, game))
                game = turn.before
            else:
                print("没有可撤销的操作。")
            continue
        if cmd == "r":
            game = FreeCellGame(seed=seed)
            history.clear()
            redo.clear()
            print("已从同一发牌重玩。")
            continue
        if won:
            print("请输入 u 撤销、r 重玩、w 保存或 q 退出。")
            continue
        if cmd == "d":
            if redo:
                turn, game = redo.pop()
                history.append(turn)
            else:
                print("没有可重做的操作。")
            continue
        if cmd in ("a", "s"):
            safe_only = cmd == "s"
            before = game.clone()
            home_moves = game.move_available_home_cards(safe_only=safe_only)
            if home_moves:
                history.append(Turn(before, home_moves))
                redo.clear()
                print(f"已安全归堆 {len(home_moves)} 张牌。" if safe_only else f"已将 {len(home_moves)} 张牌归堆。")
            else:
                print("当前没有可安全归堆的牌。" if safe_only else "当前没有可归堆的牌。")
            continue

        move = cmd
        before = game.clone()
        if game.apply_move(move):
            history.append(Turn(before, (move,)))
            redo.clear()
        else:
            print("执行失败，可能是非法状态。")

    while save_path is not None:
        if write_current_session(save_path, seed, history):
            break
        if not retry_save_on_exit:
            return 1
        print("可以改用其他路径保存当前牌局。")
        save_path = ask_session_path()
        if save_path is None:
            return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在终端中游玩空当接龙。")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, help="用指定 seed 开局。")
    source.add_argument("--resume", help="从一个牌局存档继续。")
    parser.add_argument("--save-session", help="结束时将当前牌局保存到此路径。")
    args = parser.parse_args()
    interactive = sys.stdin is not None and sys.stdin.isatty()
    sys.exit(main(
        seed=args.seed, resume_path=args.resume, save_path=args.save_session,
        stay_on_win=interactive, retry_save_on_exit=interactive,
    ))
