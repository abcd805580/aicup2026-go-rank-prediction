"""產生假的 packed 資料，用來在真資料到手前就把整條流程跑通。

假資料裡刻意埋了一個「等級 -> 落子偏好」的訊號：
等級低的偏愛靠邊走，等級高的偏愛中腹。所以訓練跑幾百步之後
score 應該明顯高過亂猜基準（約 0.167）。如果沒有，就是管線有 bug，
而不是模型不夠大——這個檢查在真資料到之前就能做完。

  python -m src.make_fake_games --out packed/dummy --games 3000 --players 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.go_board import NEIGH, NN, encode, play_move
from src.rank_metric import LEVEL_ORDER, NUM_LEVELS

# 每點到最近邊線的距離（0 = 第一線）
_R, _C = np.divmod(np.arange(NN), 19)
EDGE_DIST = np.minimum(np.minimum(_R, 18 - _R), np.minimum(_C, 18 - _C)).astype(np.float64)


def gen_game(level: int, rng: np.random.Generator, n_moves: int = 120) -> np.ndarray:
    beta = -0.35 + 0.09 * level  # 低等級 -> 偏邊；高等級 -> 偏中
    w_all = np.exp(beta * EDGE_DIST)
    board = np.zeros(NN, dtype=np.int8)
    out = np.empty(n_moves, dtype=np.int16)
    for t in range(n_moves):
        color = 1 if t % 2 == 0 else 2
        empty = np.nonzero(board == 0)[0]
        if empty.size == 0:
            out = out[:t]
            break
        w = w_all[empty]
        idx = int(rng.choice(empty, p=w / w.sum()))
        out[t] = encode(idx, color)
        play_move(board, NEIGH, idx, color)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--players", type=int, default=300)
    ap.add_argument("--moves", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--handicap-frac", type=float, default=0.0,
                    help="多少比例的棋標成讓子棋（HD 2~9）；同時有 16%% 標成讓先。0 = 全部互先（hd.npy 全 0）")
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)

    per_player = max(1, a.games // a.players)
    chunks, offsets, labels, colors, sets, gids, hds = [], [0], [], [], [], [], []
    total = 0
    gi = 0
    for pid in range(a.players):
        level = int(rng.integers(0, NUM_LEVELS))
        tcolor = int(rng.integers(1, 3))
        for _ in range(per_player):
            mv = gen_game(level, rng, a.moves)
            chunks.append(mv)
            total += mv.size
            offsets.append(total)
            labels.append(level)
            colors.append(tcolor)
            sets.append(pid)
            gids.append(f"dummy_{gi:07d}")
            u = rng.random() if a.handicap_frac > 0 else 1.0
            hds.append(int(rng.integers(2, 10)) if u < a.handicap_frac
                       else (1 if u < a.handicap_frac + 0.16 else 0))
            gi += 1

    np.save(a.out / "moves.npy", np.concatenate(chunks).astype(np.int16))
    np.save(a.out / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(a.out / "labels.npy", np.asarray(labels, dtype=np.int8))
    np.save(a.out / "target_color.npy", np.asarray(colors, dtype=np.int8))
    np.save(a.out / "set_id.npy", np.asarray(sets, dtype=np.int32))
    np.save(a.out / "hd.npy", np.asarray(hds, dtype=np.int8))
    (a.out / "game_ids.json").write_text(json.dumps(gids), encoding="utf-8")
    (a.out / "meta.json").write_text(json.dumps({
        "num_games": gi, "num_moves": int(total), "dummy": True,
        "level_order": LEVEL_ORDER,
        "handicap_counts": {"HD0 互先": int(sum(h == 0 for h in hds)), "HD1 讓先": int(sum(h == 1 for h in hds)),
                            "HD2-9 讓子": int(sum(h >= 2 for h in hds))},
        "has_handicap_info": bool(any(h >= 1 for h in hds)),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{gi} 盤假棋譜 -> {a.out}  ({total*2/1e6:.1f} MB of moves)")


if __name__ == "__main__":
    main()
