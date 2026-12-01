"""src.game_overlap 的測試：假的訓練集與測試題，裡面刻意放「雙方各記一次」與「同一方重複」的棋。

  python3 tests/test_overlap.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.game_overlap import game_hashes, main as overlap_main  # noqa: E402
from src.go_board import encode  # noqa: E402
from src.sgf_to_packed import pack  # noqa: E402

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


rng = np.random.default_rng(0)


def rand_game(n=60):
    pts = rng.choice(361, size=n, replace=False)
    return np.array([encode(int(p), 1 if t % 2 == 0 else 2) for t, p in enumerate(pts)], dtype=np.int16)


print("== game_hashes ==")
g1, g2 = rand_game(), rand_game()
mv = np.concatenate([g1, g2, g1])
off = np.array([0, len(g1), len(g1) + len(g2), 2 * len(g1) + len(g2)])
h = game_hashes(mv, off)
check("同一串手順雜湊相同", h[0] == h[2])
check("不同手順雜湊不同", h[0] != h[1])
h2 = game_hashes(mv, off, np.array([0, 0, 2], dtype=np.int8))
check("讓子數不同就當成不同盤", h2[0] != h2[2])

print("== 假資料：訓練集 10 級 × 8 位 × 8 盤 ==")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    train_recs, games = [], {}
    for lv in range(10):
        for p in range(8):
            for k in range(8):
                g = rand_game()
                games[(lv, p, k)] = g
                train_recs.append((f"{lv}/{p}/{k}", g, lv, 1 if k % 2 == 0 else 2, f"P{lv}_{p}", 0))
    # 雙方各記一次：玩家 (3,0) 的第 0 盤（他執黑）也記在玩家 (5,1) 名下（執白）——等級差 2
    train_recs.append(("mirror1", games[(3, 0, 0)], 5, 2, "P5_1", 0))
    # 同一方重複：玩家 (2,2) 第 1 盤重複一次
    train_recs.append(("dup1", games[(2, 2, 1)], 2, 2, "P2_2", 0))
    # 很短的棋（10 手）兩位不同玩家剛好一樣：--min-len 20 不該算進來
    # 每位玩家的第 0 盤（執黑）也記在一位只有 1 盤的「對手」名下（執白、高一級）：
    # 這些對手只有 1 盤，不會被抽成驗證玩家，所以 20 位驗證玩家每人至少有 1 盤對得到
    for lv in range(10):
        for p in range(8):
            train_recs.append((f"x{lv}/{p}", games[(lv, p, 0)], lv + 1 if lv < 9 else 8, 2, f"X{lv}_{p}", 0))
    short = rand_game(10)
    train_recs.append(("short1", short, 0, 1, "P0_0", 0))
    train_recs.append(("short2", short, 9, 2, "P9_0", 0))
    pack(train_recs, td / "train")

    # 測試題：q1 三盤裡一盤是訓練集的 (6,3,0)（訓練集裡執黑），題目裡改成對手執白 -> 對手名義
    #         q2 一盤和訓練集 (7,4,1) 同一方（執白）；另有一盤短棋不該比對
    test_recs = [("q1#1", games[(6, 3, 0)], -1, 2, "pub_q1", 0),
                 ("q1#2", rand_game(), -1, 2, "pub_q1", 0),
                 ("q1#3", rand_game(), -1, 2, "pub_q1", 0),
                 ("q2#1", games[(7, 4, 1)], -1, 2, "pub_q2", 0),
                 ("q2#2", short, -1, 2, "pub_q2", 0),
                 ("q3#1", rand_game(), -1, 1, "pub_q3", 0)]
    pack(test_recs, td / "test_public")
    rep = overlap_main(["--train", str(td / "train"), "--tests", str(td / "test_public"),
                        "--out", str(td / "out"), "--val-players-per-rank", "2", "--val-games-per-player", "9"])
    t = rep["train"]
    check("訓練集：找到 81 組重複（短棋不算）", t["dup_groups"] == 81 and t["group_sizes"] == {"2": 80, "3": 1}, str(t))
    check("訓練集：80 組雙方各記一次、等級差 1×79＋2×1", t["mirror_pairs"] == 80
          and t["mirror_label_absdiff"] == {"1": 79, "2": 1}, str(t))
    check("訓練集：1 組同一方重複、同一位玩家", t["same_side_pairs"] == 1 and t["same_side_same_player"] == 1, str(t))
    s = rep["test_public"]
    check("測試題：6 盤裡找到 2 盤", s["found"] == 2, str(s))
    # q1#1 在訓練集對到兩筆：原玩家（執黑，對手名義，3D）與 X6_3（執白，同一方，4D）——優先回報對手名義
    check("測試題：對手名義 1（標籤 3D）", s["as_opponent"] == 1 and s["labels_as_opponent"] == {"3D": 1}, str(s))
    check("測試題：同一方 1（標籤 4D）", s["same_side"] == 1 and s["labels_same_side"] == {"4D": 1}, str(s))
    check("測試題：3 題裡 2 題至少一盤", s["questions"] == 3 and s["questions_with_any"] == 2, str(s))
    check("短棋不比對", s["compared"] == 5, str(s))
    z = np.load(td / "out" / "test_public_matches.npz")
    check("npz：每盤一列、對到的列有訓練索引", len(z["train_idx"]) == 6 and (z["train_idx"] >= 0).sum() == 2)
    check("npz：題號照原樣存", list(z["set_keys"]) == ["pub_q1", "pub_q2", "pub_q3"], str(list(z["set_keys"])))
    js = json.loads((td / "out" / "overlap_summary.json").read_text(encoding="utf-8"))
    check("summary json 寫出", js["test_public"]["found"] == 2)

    v = rep["val"]
    check("驗證玩家：每級 2 位共 20 位", v["players"] == 20, str(v))
    check("驗證玩家：每人至少 1 盤以對手名義對到", v["as_opponent"] >= 20, str(v))
    # 驗證玩家的棋若對到「其他玩家」名下才算；同一位玩家自己的重複不算（exclude 掉驗證玩家）
    vz = np.load(td / "out" / "val_matches.npz")
    check("驗證玩家：對到的都不是驗證玩家自己的棋",
          all(v2 < 0 or not np.isin(np.load(td / "train" / "set_id.npy")[v2],
                                    np.unique(np.load(td / "train" / "set_id.npy")[vz["games"]]))
              for v2 in vz["train_idx"]))

print(f"\n{ok} passed, {len(fail)} failed")
for f in fail:
    print("  -", f)
sys.exit(1 if fail else 0)
