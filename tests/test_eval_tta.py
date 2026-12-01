"""推論設定評估（eval_rank）、TTA、已練完的實驗不重跑。

    python -m tests.test_eval_tta
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.infer_utils import forward_logp, load_model, sym_torch  # noqa: E402
from src.packed_dataset import apply_symmetry  # noqa: E402

ok = 0
fail = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def run(args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)


print("== torch 版對稱和 numpy 版完全相同 ==")
x = np.random.default_rng(0).normal(size=(3, 18, 19, 19)).astype(np.float32)
same = all(np.array_equal(sym_torch(torch.from_numpy(x), s).numpy(), apply_symmetry(x, s))
           for s in range(8))
check("8 種對稱逐一相同", same)

tmp = Path(tempfile.mkdtemp(prefix="aicup_eval_"))
dummy = tmp / "dummy"
run(["src.make_fake_games", "--out", str(dummy), "--games", "400", "--players", "40", "--moves", "40"])
ck = tmp / "ckpt" / "r_test"
args = ["src.train_rank", "--data", str(dummy), "--ckpt", str(ck),
        "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
        "--eval-every", "40", "--save-every", "40", "--log-every", "40",
        "--workers", "0", "--warmup", "10", "--val-players-per-rank", "2", "--steps", "40",
        "--augment", "d4"]
t1 = run(args)
check("訓練一個小模型", t1.returncode == 0, (t1.stdout + t1.stderr)[-300:])

print("\n== TTA 前向 ==")
model, _ = load_model(ck / "last.pt", torch.device("cpu"))
xt = torch.from_numpy(x)
lp0 = forward_logp(model, xt, torch.device("cpu"), "none")
lp8 = forward_logp(model, xt, torch.device("cpu"), "d4")
manual = torch.stack([forward_logp(model, sym_torch(xt, s), torch.device("cpu"), "none")
                      for s in range(8)]).mean(0)
check("tta=none 形狀正確", tuple(lp0.shape) == (3, 10))
check("tta=d4 = 8 種對稱各自的 log-prob 平均", torch.allclose(lp8, manual, atol=1e-5))
check("tta=d4 和 none 不同（模型不是天生對稱）", not torch.allclose(lp8, lp0))

print("\n== eval_rank 重現訓練時的分數 ==")
with (ck / "log.csv").open(encoding="utf-8") as fh:
    last_eval = [r for r in csv.DictReader(fh) if r["score_question"]][-1]
e1 = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ck / "last.pt"),
          "--k", "2", "--tta", "none", "--batch-games", "16", "--workers", "0"])
check("eval_rank 執行成功", e1.returncode == 0, (e1.stdout + e1.stderr)[-400:])
res = json.loads((ck / "eval_last.json").read_text(encoding="utf-8"))["results"]
m = res.get("驗證玩家|k=2|none", {})
check("k=2、不轉：模擬測試題和訓練 log 完全相同",
      abs(m.get("score_question", -1) - float(last_eval["score_question"])) < 1e-9,
      f'{m.get("score_question")} vs {last_eval["score_question"]}')
check("k=2、不轉：單盤 bayes 和訓練 log 完全相同",
      abs(m.get("score_bayes", -1) - float(last_eval["score_bayes"])) < 1e-9)

e2 = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ck / "last.pt"),
          "--k", "2", "4", "--tta", "none", "d4", "--train-check", "--batch-games", "16",
          "--workers", "0"])
check("多組設定 + 訓練玩家檢查 執行成功", e2.returncode == 0, (e2.stdout + e2.stderr)[-400:])
res = json.loads((ck / "eval_last.json").read_text(encoding="utf-8"))["results"]
want = {"驗證玩家|k=2|none", "驗證玩家|k=2|d4", "驗證玩家|k=4|none", "驗證玩家|k=4|d4", "訓練玩家|k=2|none"}
check("五組結果都存下來", want <= set(res), str(sorted(res)))
check("k=2 只補算還沒算過的 d4", "驗證玩家 k=2 完成" in e2.stdout, e2.stdout[-500:])
check("印出過擬合程度", "過擬合程度" in e2.stdout)
check("印出建議的 predict 參數", "對應 predict_rank 參數：--k" in e2.stdout)
e3 = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ck / "last.pt"),
          "--k", "2", "4", "--tta", "none", "d4", "--train-check", "--batch-games", "16",
          "--workers", "0"])
check("同一個 checkpoint 再跑：全部直接讀結果", e3.returncode == 0 and "完成（" not in e3.stdout,
      e3.stdout[-300:])

# 訓練玩家和驗證玩家不能重疊
sys.path.insert(0, str(ROOT))
from src.packed_dataset import PackedGoGames, split_by_player_stratified  # noqa: E402
from src.eval_rank import train_sample  # noqa: E402
base = PackedGoGames(dummy, k=2)
_, va = split_by_player_stratified(base.set_id, base.labels, 2, 30, seed=0)
ti = train_sample(base, va, 2, 30, 0)
check("訓練玩家樣本和驗證玩家完全不重疊",
      len(ti) > 0 and not set(base.set_id[ti]) & set(base.set_id[va]))

print("\n== predict_rank --tta ==")
outn = tmp / "pred_none.csv"
outd = tmp / "pred_d4.csv"
p1 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck / "last.pt"), "--out", str(outn),
          "--k", "4", "--by-set", "--workers", "0"])
p2 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck / "last.pt"), "--out", str(outd),
          "--k", "4", "--by-set", "--workers", "0", "--tta", "d4"])
check("predict 不轉 / TTA 都成功", p1.returncode == 0 and p2.returncode == 0,
      (p1.stderr + p2.stderr)[-400:])
check("TTA 不會誤用不轉的快取", "推論完成並存入快取" in p2.stdout, p2.stdout[-300:])
check("輸出表頭正確", outd.read_text(encoding="utf-8").startswith("question_id,pred_rank\n"))

print("\n== 已練完的實驗不重跑 ==")
mt = (ck / "last.pt").stat().st_mtime_ns
rows = (ck / "log.csv").read_text(encoding="utf-8").count("\n")
t2 = run(args)
check("再跑一次直接結束", t2.returncode == 0 and "已經練完" in t2.stdout, t2.stdout[-300:])
check("last.pt 沒被重存", (ck / "last.pt").stat().st_mtime_ns == mt)
check("log.csv 沒有多寫", (ck / "log.csv").read_text(encoding="utf-8").count("\n") == rows)

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)
