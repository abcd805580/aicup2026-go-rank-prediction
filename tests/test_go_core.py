"""不需要 GPU、不需要 torch 的正確性檢查。

    python -m tests.test_go_core
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.go_board import (  # noqa: E402
    C_PLANES, NEIGH, NN, PASS, decode, encode, final_board,
    liberty_map, make_planes, play_move, replay_and_sample,
)
from src.rank_metric import (  # noqa: E402
    NUM_LEVELS, bayes_decision, random_baseline, score_matrix,
    soft_targets, strength_score, top5_decay_score,
)
from src.sgf_to_packed import moves_from_text, sgf_coord_to_idx, CSV_MOVE_RE, SGF_MOVE_RE  # noqa: E402

ok = 0
fail = []


def check(name, cond):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(name)
    print(("  PASS  " if cond else "  FAIL  ") + name)


def xy(r, c):
    return r * 19 + c


print("== 編碼 ==")
check("encode/decode 黑", decode(encode(xy(3, 3), 1)) == (xy(3, 3), 1))
check("encode/decode 白", decode(encode(xy(18, 18), 2)) == (xy(18, 18), 2))
check("pass 編碼在 int16 內", encode(PASS, 2) < 2 ** 15)

print("== 提子 ==")
b = np.zeros(NN, np.int8)
play_move(b, NEIGH, xy(3, 3), 2)              # 白
for p in [xy(2, 3), xy(4, 3), xy(3, 2)]:
    play_move(b, NEIGH, p, 1)
check("三面包圍還沒提子", b[xy(3, 3)] == 2)
ncap = play_move(b, NEIGH, xy(3, 4), 1)
check("第四面提掉一子", ncap == 1 and b[xy(3, 3)] == 0)
check("黑子都還在", all(b[p] == 1 for p in [xy(2, 3), xy(4, 3), xy(3, 2), xy(3, 4)]))

b = np.zeros(NN, np.int8)
play_move(b, NEIGH, xy(0, 0), 2)              # 角上白子只有兩氣
play_move(b, NEIGH, xy(0, 1), 1)
ncap = play_move(b, NEIGH, xy(1, 0), 1)
check("角上兩手提子", ncap == 1 and b[xy(0, 0)] == 0)

b = np.zeros(NN, np.int8)
for p in [xy(0, 0), xy(0, 1)]:
    play_move(b, NEIGH, p, 2)
for p in [xy(0, 2), xy(1, 0), xy(1, 1)]:
    play_move(b, NEIGH, p, 1)
check("兩子棋串一起被提", b[xy(0, 0)] == 0 and b[xy(0, 1)] == 0)

print("== 氣數圖 ==")
b = np.zeros(NN, np.int8)
play_move(b, NEIGH, xy(9, 9), 1)
lm = liberty_map(b, NEIGH)
check("盤中孤子 4 氣", lm[xy(9, 9)] == 4)
b2 = np.zeros(NN, np.int8)
play_move(b2, NEIGH, xy(0, 0), 1)
check("角上孤子 2 氣", liberty_map(b2, NEIGH)[xy(0, 0)] == 2)

print("== 特徵平面 ==")
b = np.zeros(NN, np.int8)
play_move(b, NEIGH, xy(3, 3), 1)
play_move(b, NEIGH, xy(15, 15), 2)
hist = np.array([xy(15, 15), xy(3, 3), -1, -1], np.int32)
p = make_planes(b, NEIGH, 1, hist, xy(9, 9), 42)
check("平面形狀", p.shape == (C_PLANES, 19, 19))
check("我方子平面", p[0, 3, 3] == 1 and p[0, 15, 15] == 0)
check("對方子平面", p[1, 15, 15] == 1)
check("空點平面互斥", abs(float(p[0].sum() + p[1].sum() + p[2].sum()) - NN) < 1e-5)
check("氣數 one-hot 只有一個", abs(float(p[3:7, 3, 3].sum()) - 1.0) < 1e-5)
check("這一手的平面", p[11, 9, 9] == 1 and float(p[11].sum()) == 1.0)
check("前一手的平面", p[12, 15, 15] == 1)
check("常數平面", float(p[16].mean()) == 1.0)
check("手數進度", abs(float(p[17, 0, 0]) - 42 / 300) < 1e-6)

print("== 重播取樣 ==")
mv = np.array([encode(xy(3, 3), 1), encode(xy(15, 15), 2), encode(xy(3, 4), 1),
               encode(PASS, 2), encode(xy(9, 9), 1)], np.int16)
out = replay_and_sample(mv, NEIGH, np.array([0, 2, 4], np.int32))
check("取樣形狀", out.shape == (3, C_PLANES, 19, 19))
check("第 0 手盤面是空的", float(out[0, 0].sum() + out[0, 1].sum()) == 0.0)
check("第 0 手標的是 (3,3)", out[0, 11, 3, 3] == 1)
check("第 2 手看得到自己的 (3,3)", out[1, 0, 3, 3] == 1)
check("第 2 手看得到對手的 (15,15)", out[1, 1, 15, 15] == 1)
check("pass 讓最近一手平面留空", float(out[2, 12].sum()) == 0.0)
check("pass 前的那一手退到 plane 13", float(out[2, 13].sum()) == 1.0 and out[2, 13, 3, 4] == 1)
fb = final_board(mv, NEIGH)
check("終局盤面子數", int((fb != 0).sum()) == 4)

print("== 指標 ==")
s = score_matrix()
check("完全正確 1 分", s[5, 5] == 1.0)
check("差一級 0.368", abs(s[5, 4] - 0.36788) < 1e-4 and abs(s[5, 6] - 0.36788) < 1e-4)
check("差兩級 0 分", s[5, 7] == 0.0)
check("邊界不繞回去", s[0, NUM_LEVELS - 1] == 0.0)
check("全對 = 1.0", strength_score([0, 5, 9], [0, 5, 9]) == 1.0)
check("全差一級 = 0.368", abs(strength_score([1, 5], [2, 4]) - 0.36788) < 1e-4)
check("亂猜基準合理", 0.15 < random_baseline() < 0.20)
# 2 的機率最高但鄰居是 0；4 機率略低但 5 很肥 -> 期望得分反而高
prob = np.array([[0.0, 0.0, 0.34, 0.0, 0.32, 0.28, 0.0, 0.0, 0.0, 0.06]])
check("bayes 決策會偏離 argmax", int(prob.argmax()) == 2 and int(bayes_decision(prob)[0]) == 4)
check("bayes 期望得分不低於 argmax",
      float((prob @ score_matrix())[0, int(bayes_decision(prob)[0])])
      >= float((prob @ score_matrix())[0, int(prob.argmax())]))
t = soft_targets(np.array([0, 5, 9]))
check("軟標籤每列和為 1", np.allclose(t.sum(1), 1.0))
check("軟標籤峰值在正解", t[1].argmax() == 5 and t[1, 4] > 0 and t[1, 6] > 0)
check("軟標籤邊界安全", t[0, 1] > 0 and t[2, 8] > 0)
ranked = np.array([[3, 1, 2, 4, 5], [7, 3, 1, 2, 4]])
check("Top-5 衰減", abs(top5_decay_score(ranked, [3, 3]) - (1.0 + 0.36788) / 2) < 1e-4)

print("== 棋譜解析 ==")
check("SGF 座標", sgf_coord_to_idx("aa") == 0 and sgf_coord_to_idx("qd") == 3 * 19 + 16)
check("SGF pass", sgf_coord_to_idx("tt") == PASS and sgf_coord_to_idx("") == PASS)
sgf = "(;GM[1]SZ[19];B[qd];W[dd];B[oc];W[tt])"
m = moves_from_text(sgf, SGF_MOVE_RE)
check("SGF 手數", m.size == 4)
check("SGF 第一手是黑 qd", decode(m[0]) == (3 * 19 + 16, 1))
check("SGF pass 解析", decode(m[3]) == (PASS, 2))
csv_line = "PSJ0000001,B[pd],W[dd],B[qf]"
m2 = moves_from_text(csv_line, CSV_MOVE_RE)
check("CSV 手數", m2.size == 3)
check("CSV 顏色交替", [decode(v)[1] for v in m2] == [1, 2, 1])

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)
