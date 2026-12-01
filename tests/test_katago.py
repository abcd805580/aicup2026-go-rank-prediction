"""KataGo 人類棋風模型特徵（src/katago_features.py）：座標、取樣、查詢格式、policy 解析，
以及用「假的 KataGo」跑完整條管線（回應亂序、結束記號、查詢錯誤、分塊續跑、設定不符時擋下）。
不需要真的 KataGo；真的 KataGo 用 `python -m src.katago_features --check …` 檢查。

    python -m tests.test_katago
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.go_board import PASS, STRIDE, encode  # noqa: E402
from src.katago_features import (LOGP_FLOOR, gtp_to_idx, idx_to_gtp, katago_moves, komi_for,  # noqa: E402
                                 load_features, make_query, pick_plies, policy_stats)

ok = 0
fail = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def run(args, env=None):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True, env=env)


print("== 座標 ==")
check("左上角（SGF aa，idx 0）= A19", idx_to_gtp(0) == "A19")
check("SGF pd（第 4 列第 16 行）= Q16", idx_to_gtp(3 * 19 + 15) == "Q16")
check("右下角 = T1（GTP 沒有 I）", idx_to_gtp(360) == "T1")
check("pass", idx_to_gtp(PASS) == "pass" and gtp_to_idx("pass") == PASS)
check("362 個座標來回轉換都一樣", all(gtp_to_idx(idx_to_gtp(i)) == i for i in range(362)))
check("沒有用到 I 這一行", not any(idx_to_gtp(i).startswith("I") for i in range(361)))
mv = np.array([encode(72, 1), encode(288, 2), encode(PASS, 1)], np.int16)
check("棋步轉成 KataGo 格式（顏色照棋譜）", katago_moves(mv) == [["B", "Q16"], ["W", "D4"], ["B", "pass"]],
      str(katago_moves(mv)))

print("\n== 取哪幾手 ==")
T = 60
mv = np.array([encode(i, 1 + (i % 2)) for i in range(T)], np.int16)     # 黑白交替
rng = np.random.default_rng(0)
pl = pick_plies(mv, 2, 8, 10, rng)
check("只取目標玩家的顏色（白）", all(mv[t] // STRIDE + 1 == 2 for t in pl), str(pl))
check("從第 min_ply 手以後", pl.min() >= 10)
check("取 k 手、遞增、不重複", len(pl) == 8 and np.all(np.diff(pl) > 0))
check("同一個 seed 取到一樣的手", np.array_equal(pl, pick_plies(mv, 2, 8, 10, np.random.default_rng(0))))
allw = pick_plies(mv, 2, 0, 10, rng)
check("k=0：目標玩家第 10 手以後的每一手", np.array_equal(allw, np.arange(11, T, 2)), str(allw))
few = pick_plies(mv[:16], 2, 8, 10, rng)
check("手數不夠時全取、不重複取", np.array_equal(few, np.array([11, 13, 15])), str(few))

print("\n== 查詢與 policy ==")
q = make_query("7|3", mv, np.array([11, 15, 21]), "rank_3d", komi_for(0))
check("查詢欄位", q["analyzeTurns"] == [11, 15, 21] and q["maxVisits"] == 1 and q["includePolicy"]
      and q["overrideSettings"]["humanSLProfile"] == "rank_3d" and q["komi"] == 7.5 and q["boardXSize"] == 19)
check("只送到最後一個要看的手數（第 21 手之前的 21 手）", len(q["moves"]) == 21)
check("讓先不貼目、互先 7.5", komi_for(1) == 0.0 and komi_for(0) == 7.5)
pol = np.full(362, -1.0)
pol[[5, 9]] = [0.75, 0.25]
lp, t1, ent = policy_stats(pol.tolist(), 5)
check("實際那一手的 log 機率、第一選擇", abs(lp - np.log(0.75)) < 1e-9 and t1)
check("熵", abs(ent - (-(0.75 * np.log(0.75) + 0.25 * np.log(0.25)))) < 1e-9)
lp2, t2, _ = policy_stats(pol.tolist(), 7)
check("非法或機率 0 的那一手：給下限、不是第一選擇", lp2 == LOGP_FLOOR and not t2)

print("\n== 假的 KataGo：整條管線 ==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_katago_"))
fake = tmp / "fake_katago.py"
fake.write_text(r'''#!/usr/bin/env python3
"""假的 KataGo analysis：下一手的機率 = 0.5（rank_20k）或 0.25（其他），其餘平均分。
回應放進緩衝區、由另一條執行緒每 20 毫秒亂序送出（模擬真的引擎非同步、亂序）；結束記號立刻回應。"""
import json, random, sys, threading, time
GTP = "ABCDEFGHJKLMNOPQRST"
def idx(s):
    if s.lower() == "pass": return 361
    return (19 - int(s[1:])) * 19 + GTP.index(s[0])
random.seed(1)
sys.stderr.write("Started, ready to begin handling requests\n"); sys.stderr.flush()
buf, lock, out_lock = [], threading.Lock(), threading.Lock()
def emit(lines):
    with out_lock:
        for x in lines:
            sys.stdout.write(x + "\n")
        sys.stdout.flush()
def flusher():
    while True:
        time.sleep(0.02)
        with lock:
            random.shuffle(buf)
            lines = buf[:]
            buf.clear()
        if lines:
            emit(lines)
threading.Thread(target=flusher, daemon=True).start()
for line in sys.stdin:
    q = json.loads(line)
    if q.get("action") == "query_version":
        emit([json.dumps({"id": q["id"], "version": "fake"})])
        continue
    if q["id"].startswith("3|"):
        with lock:
            buf.append(json.dumps({"id": q["id"], "error": "fake error"}))
        continue
    out = []
    if random.random() < 0.05:
        out.append(json.dumps({"warning": "fake warning", "id": q["id"]}))
    moves = q["moves"]
    p_next = 0.5 if q["overrideSettings"]["humanSLProfile"] == "rank_20k" else 0.25
    for t in q["analyzeTurns"]:
        if t < len(moves):
            pol = [(1.0 - p_next) / 361] * 362
            pol[idx(moves[t][1])] = p_next
        else:
            pol = [1.0 / 362] * 362
        out.append(json.dumps({"id": q["id"], "turnNumber": t, "policy": pol}))
    with lock:
        buf.extend(out)
time.sleep(0.2)
''', encoding="utf-8")
fake.chmod(fake.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
model = tmp / "fake_model.bin.gz"
model.write_bytes(b"x")
data = tmp / "dummy"
r = run(["src.make_fake_games", "--out", str(data), "--games", "40", "--players", "8", "--moves", "60"])
check("假資料", r.returncode == 0, r.stderr[-300:])
out = tmp / "feat"
base = ["src.katago_features", "--data", str(data), "--katago", str(fake), "--model", str(model),
        "--profiles", "rank_20k,rank_9d", "--k", "6", "--chunk", "7", "--split", "all", "--limit", "20",
        "--work-dir", str(tmp / "work"), "--max-inflight", "5"]
r1 = run(base + ["--out", str(out)])
check("跑完（3 塊）", r1.returncode == 0 and "完成" in r1.stdout, (r1.stdout + r1.stderr)[-600:])
check("查詢錯誤有回報、不會卡住", "查詢錯誤 2" in r1.stdout or "查詢錯誤 1" in r1.stdout, r1.stdout[-600:])
f = load_features(out)
check("盤數、手數、profile", f["games"].tolist() == list(range(20)) and f["logp"].shape[2] == 2
      and f["profiles"] == ["rank_20k", "rank_9d"], str(f["logp"].shape))
lp = f["logp"]
pl = f["plies"]
good = np.arange(20) % 7 != 3                      # 每塊（7 盤）的第 3 盤，假引擎都回錯誤
last = pl.max(1, keepdims=True)
inner = (pl >= 0) & (pl < last)
check("下一手的機率讀對了（rank_20k = 0.5、rank_9d = 0.25）",
      np.allclose(lp[good][inner[good]][:, 0], np.log(0.5), atol=1e-5)
      and np.allclose(lp[good][inner[good]][:, 1], np.log(0.25), atol=1e-5))
check("每盤最後一個手數（實際那一手不在送出的棋步裡）照樣讀到", np.allclose(
    lp[good][(pl == last)[good]], np.log(1 / 362), atol=1e-5))
check("錯誤的那幾盤是 NaN（之後評估會略過）", np.isnan(lp[~good]).all() and not np.isnan(lp[good][pl[good] >= 0]).any())
check("沒有取到的位置是 NaN", np.isnan(lp[pl < 0]).all())
check("第一選擇：0.5 的那一手是", f["top1"][good][inner[good]][:, 0].all())
r2 = run(base + ["--out", str(out)])
check("重跑：全部算過了，不再送查詢", r2.returncode == 0 and "全部算過了" in r2.stdout, r2.stdout[-300:])
os.remove(out / "chunk_00001.npz")
r3 = run(base + ["--out", str(out)])
check("刪掉一塊再跑：只補那一塊", r3.returncode == 0 and "還要算 1 塊" in r3.stdout, r3.stdout[-300:])
r4 = run([x if x != "rank_20k,rank_9d" else "rank_20k,rank_5d" for x in base] + ["--out", str(out)])
check("換了 profile 卻用同一個資料夾：擋下來", r4.returncode != 0 and "不同設定" in (r4.stdout + r4.stderr),
      (r4.stdout + r4.stderr)[-300:])
r5 = run(["src.katago_features", "--check", "--data", str(data), "--katago", str(fake), "--model", str(model),
          "--limit", "3", "--k", "6", "--work-dir", str(tmp / "work")])
check("--check：座標與 profile 的判斷", r5.returncode == 0 and "座標正確" in r5.stdout and "profile 有作用" in r5.stdout,
      (r5.stdout + r5.stderr)[-500:])
bad = tmp / "dead_katago.py"
bad.write_text("#!/usr/bin/env python3\nimport sys\nsys.stderr.write('cannot load libcudnn.so.9\\n')\nsys.exit(3)\n",
               encoding="utf-8")
bad.chmod(bad.stat().st_mode | stat.S_IEXEC)
r6 = run(base[:4] + [str(bad)] + base[5:] + ["--out", str(tmp / "feat_dead")])
check("KataGo 啟動失敗：印出 stderr 最後幾行", r6.returncode != 0 and "libcudnn" in (r6.stdout + r6.stderr),
      (r6.stdout + r6.stderr)[-400:])

print("\n== 試跑評估：r06 那一列要和第 7.6 節（choose_submission）的分數一模一樣 ==")
d2 = tmp / "dummy2"
run(["src.make_fake_games", "--out", str(d2), "--games", "400", "--players", "40", "--moves", "40"])
ckd = tmp / "ckpt"
common = ["--data", str(d2), "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
          "--eval-every", "40", "--save-every", "40", "--log-every", "40", "--workers", "0",
          "--warmup", "10", "--val-players-per-rank", "2", "--steps", "40", "--augment", "d4"]
tr = run(["src.train_rank", "--ckpt", str(ckd / "rA"), "--model", "policy"] + common)
check("訓練一個小模型", tr.returncode == 0, tr.stderr[-300:])
ck = ckd / "rA" / "last.pt"
fe = run(["src.katago_features", "--data", str(d2), "--katago", str(fake), "--model", str(model),
          "--profiles", "rank_20k,rank_9d", "--k", "4", "--split", "val", "--ckpt", str(ck),
          "--out", str(tmp / "feat_val"), "--work-dir", str(tmp / "work")])
check("驗證玩家的特徵（--split val 照 checkpoint 的切法）", fe.returncode == 0, (fe.stdout + fe.stderr)[-400:])
ev = run(["src.katago_eval", "--data", str(d2), "--features", str(tmp / "feat_val"), "--ckpt", str(ck),
          "--batch-games", "16", "--workers", "0"])
check("katago_eval 跑完、印出四種", ev.returncode == 0 and all(x in ev.stdout for x in
      ["KataGo + rA", "rA + 分類器", "最像"]), (ev.stdout + ev.stderr)[-600:])
cs = run(["src.choose_submission", "--data", str(d2), "--ckpt-dir", str(ckd), "--candidates", "rA",
          "--k", "0", "--tta", "d4", "--batch-games", "16", "--workers", "0", "--out", str(tmp / "c.json")])
if ev.returncode == 0 and cs.returncode == 0:
    pe = json.loads((tmp / "feat_val" / "pilot_eval.json").read_text(encoding="utf-8"))
    row = json.loads((tmp / "c.json").read_text(encoding="utf-8"))["table"][0]
    check("rA 的分數和 choose_submission 完全一樣（同一批盤、同一個順序、同一套分數）",
          abs(pe["rA"]["q_final"] - row["q_final"]) < 1e-9 and abs(pe["rA"]["score_bayes"] - row["score_bayes"]) < 1e-9,
          f"{pe['rA']['q_final']} vs {row['q_final']}")
else:
    check("choose_submission 也跑完", False, (cs.stdout + cs.stderr)[-400:])
ev2 = run(["src.katago_eval", "--data", str(d2), "--features", str(tmp / "feat_val"), "--ckpt", str(ck),
           "--batch-games", "16", "--workers", "0"])
check("重跑時 CNN 的輸出直接讀存檔", ev2.returncode == 0 and (tmp / "feat_val" / "cnn_logp__rA.npz").exists())

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for x in fail:
        print("  -", x)
    sys.exit(1)
