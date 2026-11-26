import argparse
import sys

from game_model import FreeCellGame


def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

def main(seed=None):
    configure_console_encoding()
    game = FreeCellGame(seed=seed)

    while True:
        print("\n======= 当前牌局状态 =======")
        game.display()

        if game.is_won():
            print("恭喜，全部 52 张牌已归堆！")
            break

        moves = game.generate_legal_moves()
        if not moves:
            print("没有任何合法动作，游戏结束！")
            break

        print("\n可选动作：")
        for idx, move in enumerate(moves):
            print(f"{idx}: {move}")

        try:
            cmd = input("\n请输入动作编号（或输入 q 退出）：")
        except (EOFError, KeyboardInterrupt):
            print("\n退出游戏。")
            break
        if cmd.strip().lower() == "q":
            print("退出游戏。")
            break

        try:
            move_idx = int(cmd)
        except ValueError:
            print("无效编号，请重新输入。")
            continue
        if not 0 <= move_idx < len(moves):
            print("无效编号，请重新输入。")
            continue
        if not game.apply_move(moves[move_idx]):
            print("执行失败，可能是非法状态。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在终端中游玩空当接龙。")
    parser.add_argument("--seed", type=int, help="用指定 seed 开局。")
    main(seed=parser.parse_args().seed)
