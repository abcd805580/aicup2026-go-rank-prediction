"""「做過的事不要重做」機制的整合測試。

會實際跑 parse / train / predict，所以需要 torch，但只用假資料與極小的模型，
在 CPU 上約一兩分鐘。

    python -m tests.test_reentrancy
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.step_cache import file_sig, fingerprint, is_fresh, write_stamp  # noqa: E402
from src import run_registry  # noqa: E402

ok = 0
fail = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def run(args, expect_ok=True):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT,
                       capture_output=True, text=True)
    if expect_ok and r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
    return r


tmp = Path(tempfile.mkdtemp(prefix="aicup_resume_"))
print(f"暫存目錄 {tmp}\n")

# ---------------------------------------------------------------- 指紋機制
print("== cache 指紋 ==")
f1 = tmp / "a.txt"
f1.write_text("hello")
fp_a = fingerprint(inputs=file_sig([f1]))
check("同樣輸入 -> 同樣指紋", fp_a == fingerprint(inputs=file_sig([f1])))
time.sleep(0.01)
f1.write_text("hello world")
fp_b = fingerprint(inputs=file_sig([f1]))
check("內容變了 -> 指紋變了", fp_a != fp_b)
d = tmp / "outdir"
d.mkdir()
(d / "x.npy").write_text("x")
write_stamp(d, fp_b)
check("寫過 stamp 後判定為 fresh", is_fresh(d, fp_b, ["x.npy"]))
check("指紋不同就不是 fresh", not is_fresh(d, fp_a, ["x.npy"]))
(d / "x.npy").unlink()
check("產物缺檔就不是 fresh（即使指紋相同）", not is_fresh(d, fp_b, ["x.npy"]))

# ---------------------------------------------------------------- 假資料 + parse
print("\n== parse 可重入 ==")
raw = tmp / "raw"
raw.mkdir()
(raw / "train_A.csv").write_text(
    "player_id,game_id,rank,color,sgf_content\n"
    "p1,g1,A,B,(;SZ[19];B[pd];W[dp];B[qq];W[cc];B[qc])\n"
    "p1,g2,A,W,(;SZ[19];B[dd];W[pp];B[dp];W[pd];B[cq])\n"
    "p2,g3,A,B,(;SZ[19];B[qd];W[dc];B[pq];W[cp];B[ee])\n", encoding="utf-8")
packed = tmp / "packed"

r1 = run(["src.sgf_to_packed", "--input", str(raw), "--out", str(packed)])
check("第一次 parse 成功", r1.returncode == 0)
check("第一次真的有打包", "已寫入" in r1.stdout, r1.stdout[-200:])

r2 = run(["src.sgf_to_packed", "--input", str(raw), "--out", str(packed)])
check("第二次 parse 直接跳過", "跳過" in r2.stdout, r2.stdout[-200:])

r3 = run(["src.sgf_to_packed", "--input", str(raw), "--out", str(packed), "--force"])
check("--force 會重做", "已寫入" in r3.stdout)

time.sleep(0.01)
(raw / "train_A.csv").write_text(
    (raw / "train_A.csv").read_text(encoding="utf-8")
    + "p3,g4,A,W,(;SZ[19];B[aa];W[bb];B[cc])\n", encoding="utf-8")
r4 = run(["src.sgf_to_packed", "--input", str(raw), "--out", str(packed)])
check("原始檔改了 -> 會重新打包", "已寫入" in r4.stdout, r4.stdout[-200:])
meta = json.loads((packed / "meta.json").read_text(encoding="utf-8"))
check("重新打包後筆數正確", meta["num_games"] == 4, str(meta["num_games"]))

# ---------------------------------------------------------------- 訓練續訓 + 登記簿
print("\n== train 續訓與登記簿 ==")
dummy = tmp / "dummy"
run(["src.make_fake_games", "--out", str(dummy), "--games", "400",
     "--players", "40", "--moves", "40"])
ck = tmp / "ckpt" / "v1"
base_args = ["src.train_rank", "--data", str(dummy), "--ckpt", str(ck),
             "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
             "--eval-every", "40", "--save-every", "40", "--log-every", "40",
             "--workers", "0", "--val-frac", "0.2", "--val-games", "80", "--warmup", "10"]

t1 = run(base_args + ["--steps", "40"])
check("第一次訓練成功", t1.returncode == 0, t1.stderr[-400:])
check("第一次沒有 resume 訊息", "[resume]" not in t1.stdout)

t2 = run(base_args + ["--steps", "80"])
check("第二次會續訓", "[resume] 從 step 40" in t2.stdout, t2.stdout[-300:])

reg = run_registry.load(ck)
check("登記簿有這個 run", "v1" in reg, str(list(reg)))
check("登記簿記了 best", isinstance(reg.get("v1", {}).get("best"), float))
check("登記簿記了 step", reg.get("v1", {}).get("step") == 80, str(reg.get("v1", {}).get("step")))
check("登記簿記了累計時間", reg.get("v1", {}).get("seconds", 0) > 0)
check("登記簿狀態是 done", reg.get("v1", {}).get("status") == "done",
      str(reg.get("v1", {}).get("status")))

# 同一個 ckpt 目錄、但把 --ch 16 換成 32
ci = base_args.index("--ch")
t3_args = base_args[:ci + 1] + ["32"] + base_args[ci + 2:] + ["--steps", "80"]
t3 = run(t3_args, expect_ok=False)
check("換了模型架構會擋下來", t3.returncode != 0 and "不同的模型架構" in (t3.stdout + t3.stderr),
      (t3.stdout + t3.stderr)[-300:])

ck2 = tmp / "ckpt" / "v2"
# 和 v1 最後一次跑的設定完全相同，只有 ckpt 目錄不同 -> 應該被提醒「跑過了」
v2_args = list(base_args)
v2_args[v2_args.index("--ckpt") + 1] = str(ck2)
t4 = run(v2_args + ["--steps", "80"])
check("設定完全相同的新 run 會被提醒", "設定和既有的 run 完全相同" in t4.stdout,
      t4.stdout[:300])

reg2 = run_registry.load(ck2)
check("登記簿現在有兩個 run", len(reg2) == 2, str(list(reg2)))
check("run_registry.table 印得出來", "v1" in run_registry.table(reg2))

# ---------------------------------------------------------------- 推論快取
print("\n== predict 快取 ==")
sub = tmp / "sub.csv"
p1 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck / "best.pt"),
          "--out", str(sub), "--k", "2", "--workers", "0", "--by-set"])
check("第一次推論成功", p1.returncode == 0, p1.stderr[-400:])
check("第一次寫入快取", "存入快取" in p1.stdout, p1.stdout[-200:])

p2 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck / "best.pt"),
          "--out", str(sub), "--k", "2", "--workers", "0", "--by-set"])
check("第二次命中快取", "用快取的推論結果" in p2.stdout, p2.stdout[-200:])

p3 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck / "best.pt"),
          "--out", str(sub), "--k", "4", "--workers", "0", "--by-set"])
check("換了 --k 就不該命中快取", "存入快取" in p3.stdout, p3.stdout[-200:])

p4 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck / "best.pt"),
          "--out", str(sub), "--k", "2", "--workers", "0", "--by-set", "--force"])
check("--force 會重算", "存入快取" in p4.stdout, p4.stdout[-200:])

# ---------------------------------------------------------------- 保底方案
print("\n== feature_baseline_rank ==")
gb = tmp / "gbdt"
b1 = run(["src.feature_baseline_rank", "--data", str(dummy), "--out", str(gb),
          "--train-games", "300", "--iters", "30", "--val-players-per-rank", "2"])
check("保底方案第一次訓練成功", b1.returncode == 0, b1.stderr[-400:])
check("保底方案有輸出模擬測試題分數", "模擬測試題" in b1.stdout, b1.stdout[-300:])
b2 = run(["src.feature_baseline_rank", "--data", str(dummy), "--out", str(gb),
          "--train-games", "300", "--iters", "30", "--val-players-per-rank", "2"])
check("保底方案第二次直接讀存好的模型", "用已訓練好的模型" in b2.stdout, b2.stdout[-300:])
b3 = run(["src.feature_baseline_rank", "--data", str(dummy), "--out", str(gb),
          "--train-games", "300", "--iters", "30", "--val-players-per-rank", "2",
          "--predict", str(dummy), "--submission", str(tmp / "sub_gbdt.csv")])
check("保底方案能產生 submission", b3.returncode == 0 and (tmp / "sub_gbdt.csv").exists(),
      b3.stderr[-300:])

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)
