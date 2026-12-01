"""報告「陸、分析與結論」用的數字：L 的合併 5 折預測（和 meta_pool.pooled_cv 同一套），
另外拆出「只看目標玩家自己的落子」與「只看對手的落子」兩個部分，給成功／失敗的例子用。只用 CPU。
  python3 docs/report/report_numbers.py OUT.npz"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")  # 在 repo 根目錄執行
from src.meta_matchmaking import decide, load_evidence, logits, pack  # noqa: E402
from src.meta_pool import cv_folds, fit_recipe, load_members, per_game_TO, predict  # noqa: E402
from src.meta_tied import per_player_se, score  # noqa: E402

S = os.environ.get("AICUP_SCRATCH", "scratch")  # 各主幹特徵與 mm_choice.json 所在的資料夾
rec = json.load(open(f"{S}/rel16b/mm/mm_choice.json"))
mem0, pool = load_members(load_evidence([tuple(e) for e in rec["evidence"]]), likc_bins=False, learned=True)
qt, labt, pqt, f = cv_folds(pool, 5)
pf = np.array([f[int(p)] for p in pqt])
allp = np.unique(pool["player"])
src = np.array([pool["src"][q[0]] for q in qt])
nq = np.array([len(q) for q in qt])
P = np.zeros((len(qt), 10))
OWN = np.zeros((len(qt), 10))
OPP = np.zeros((len(qt), 10))
t0 = time.time()
for k in range(5):
    te = np.nonzero(pf == k)[0]
    trp = np.array([p for p in allp if f.get(int(p), -1) != k])
    mem = [dict(m, Fp=m["Fp_fold"][k]) for m in mem0]
    ws, mm, th = fit_recipe(mem, pool, trp, (1, 11, 21))
    qk = [qt[i] for i in te]
    P[te] = predict(mem, ws, mm, th, [m["Fp"] for m in mem], [m["Gp"] for m in mem], pool["hd"], qk)
    T, O = per_game_TO([m["Fp"] for m in mem], mem, ws)
    OWN[te] = logits(mm, pack(T, np.zeros_like(O), pool["hd"], qk))
    OPP[te] = logits(mm, pack(np.zeros_like(T), O, pool["hd"], qk))
    print(f"折 {k}：{score(P[te], labt[te]).mean():.4f}  [{time.time() - t0:.0f}s]", flush=True)
sc = score(P, labt)
dec = decide(P)
print(f"L 合併 5 折：{sc.mean():.4f}（應為 0.7388）；只看自己 {score(OWN, labt).mean():.4f}、只看對手 {score(OPP, labt).mean():.4f}")
np.savez(sys.argv[1], P=P, OWN=OWN, OPP=OPP, lab=labt, dec=dec, score=sc, players=pqt, src=src, n=nq, fold=pf,
         q_games=np.array([np.asarray(q) for q in qt], dtype=object), game_player=pool["player"])
