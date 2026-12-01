"""r04 的新東西：依等級模仿落子的 policy 模型、多模型 ensemble、推論設定的挑法。

    python -m tests.test_policy_ensemble
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.go_board import NEIGH, encode, replay_and_sample  # noqa: E402
from src.rank_model import EMPTY_PLANE, MOVE_PLANE, build_model  # noqa: E402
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


def run(args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)


print("== policy 模型本身 ==")
torch.manual_seed(0)
cfg = SimpleNamespace(in_ch=18, ch=16, blocks=1, num_classes=10, dropout=0.0, model="policy")
m = build_model(cfg).eval()
for p in m.policy.parameters():          # 換掉「從均勻開始」的初始化，才看得出差異
    torch.nn.init.normal_(p, std=0.5)
rng = np.random.default_rng(0)
pts = rng.permutation(361)[:60]
moves = np.array([encode(int(p), 1 + (t % 2)) for t, p in enumerate(pts)], np.int16)
x = torch.from_numpy(replay_and_sample(moves, NEIGH, np.array([20, 40, 59], np.int32)))
with torch.no_grad():
    logits, lik = m(x, return_lik=True)
    x_in = x.clone()
    x_in[:, MOVE_PLANE] = 0
    h = m.trunk(m.stem(x_in))
    pol = m.policy(h).flatten(2)
    empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
    logp = F.log_softmax(pol.masked_fill(~empty[:, None, :], -1e9), -1)
    idx = x[:, MOVE_PLANE].flatten(1).argmax(1)
    want = logp[torch.arange(3), :, idx]
check("ℓ = 每個等級的落點分布在實際落點的 log 機率", torch.allclose(lik, want, atol=1e-5))
check("落點機率只分給空點（每個等級加起來都是 1）",
      torch.allclose(logp.exp().masked_fill(~empty[:, None, :], 0).sum(-1), torch.ones(3, 10), atol=1e-4))
check("實際落點在下之前是空點", bool(empty[torch.arange(3), idx].all()))

x2 = x.clone()
other = int(torch.nonzero(empty[0])[5])
x2[0, MOVE_PLANE] = 0
x2[0, MOVE_PLANE].view(-1)[other] = 1
with torch.no_grad():
    _, lik2 = m(x2, return_lik=True)
    x2_in = x2.clone()
    x2_in[:, MOVE_PLANE] = 0
check("主幹看不到「這一手」：換落點時主幹輸入完全相同", torch.equal(x_in, x2_in))
check("換落點只改變那一個局面的 ℓ", not torch.allclose(lik2[0], lik[0]) and torch.allclose(lik2[1:], lik[1:]))

fresh = build_model(cfg).eval()
with torch.no_grad():
    _, lik0 = fresh(x, return_lik=True)
check("剛初始化時每個等級的落點分布都一樣（似然項不影響判斷）",
      torch.allclose(lik0, lik0[:, :1].expand_as(lik0), atol=1e-6))

print("\n== 訓練、續訓防呆、登記簿 ==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_pol_"))
dummy = tmp / "dummy"
run(["src.make_fake_games", "--out", str(dummy), "--games", "400", "--players", "40", "--moves", "40"])
common = ["--data", str(dummy), "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
          "--eval-every", "40", "--save-every", "40", "--log-every", "20", "--workers", "0",
          "--warmup", "10", "--val-players-per-rank", "2", "--steps", "40", "--augment", "d4"]
ck_pol = tmp / "ck" / "r04_policy"
ck_dir = tmp / "ck" / "r02_direct"
t1 = run(["src.train_rank", "--ckpt", str(ck_pol), "--model", "policy"] + common)
check("policy 模型訓練成功", t1.returncode == 0, (t1.stdout + t1.stderr)[-400:])
check("訓練中印出落子損失", " 落子 " in t1.stdout, t1.stdout[-300:])
check("開頭印出模型種類", "模型 policy" in t1.stdout)
t2 = run(["src.train_rank", "--ckpt", str(ck_dir)] + common)
check("direct 模型照常訓練", t2.returncode == 0, (t2.stdout + t2.stderr)[-300:])
t3 = run(["src.train_rank", "--ckpt", str(ck_dir), "--model", "policy"] + common[:-4] + ["--steps", "80", "--augment", "d4"])
check("同一個實驗目錄換模型種類會擋下來",
      t3.returncode != 0 and "不同的模型架構" in (t3.stdout + t3.stderr), (t3.stdout + t3.stderr)[-300:])

from src.train_rank import check_resume_compat, parse_args  # noqa: E402
import io  # noqa: E402
import contextlib  # noqa: E402
a_now = parse_args(["--data", "x", "--ckpt", "y"])
legacy = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a_now).items()
          if k not in ("model", "policy_weight", "augment")}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        check_resume_compat(legacy, a_now)
    check("r01～r03 的舊 checkpoint（沒有 model 鍵）照常續訓、不誤報", buf.getvalue() == "", buf.getvalue())
except SystemExit as e:
    check("r01～r03 的舊 checkpoint（沒有 model 鍵）照常續訓、不誤報", False, str(e))

cfg_old = {k: legacy.get(k) for k in run_registry.CONFIG_KEYS}
check("model=direct 的雜湊和舊版相同",
      run_registry.config_hash(cfg_old) == run_registry.config_hash(dict(cfg_old, model="direct", policy_weight=1.0)))
check("model=policy 的雜湊不同",
      run_registry.config_hash(cfg_old) != run_registry.config_hash(dict(cfg_old, model="policy")))
tab = run_registry.table(run_registry.load(ck_pol))
check("登記簿表格顯示 model=policy", "model=policy" in tab, tab)

print("\n== 評估與推論：policy 模型、ensemble ==")
e1 = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ck_pol / "last.pt"), "--k", "2",
          "--tta", "none", "d4", "--batch-games", "16", "--workers", "0"])
check("eval_rank 能評估 policy 模型", e1.returncode == 0, (e1.stdout + e1.stderr)[-400:])
log_q = [ln for ln in (ck_pol / "log.csv").read_text(encoding="utf-8").splitlines() if ln.startswith("40,")][-1]
res = json.loads((ck_pol / "eval_last.json").read_text(encoding="utf-8"))["results"]
check("policy 模型：eval_rank 重現訓練時的分數",
      abs(res["驗證玩家|k=2|none"]["score_question"] - float(log_q.split(",")[-1])) < 1e-9,
      f'{res["驗證玩家|k=2|none"]["score_question"]} vs {log_q}')

e2 = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ck_dir / "last.pt"), str(ck_pol / "last.pt"),
          "--k", "2", "--tta", "none", "d4", "--batch-games", "16", "--workers", "0", "--train-check"])
check("兩個模型 ensemble 評估成功", e2.returncode == 0, (e2.stdout + e2.stderr)[-400:])
ens = tmp / "ck" / "eval_ensemble__r02_direct+r04_policy.json"
check("ensemble 結果存在 checkpoints/eval_ensemble__<實驗名>.json", ens.exists(), str(list((tmp / "ck").iterdir())))
check("印出建議設定與挑法", "建議的推論設定" in e2.stdout and "對應 predict_rank 參數" in e2.stdout)

# ensemble 的 log 機率 = 兩個模型各自 log 機率的平均
from src.infer_utils import forward_logp, load_model  # noqa: E402
ma, _ = load_model(ck_dir / "last.pt", torch.device("cpu"))
mb, _ = load_model(ck_pol / "last.pt", torch.device("cpu"))
la = forward_logp(ma, x, torch.device("cpu"), "d4")
lb = forward_logp(mb, x, torch.device("cpu"), "d4")
lab = forward_logp([ma, mb], x, torch.device("cpu"), "d4")
check("ensemble = 各模型 log 機率平均", torch.allclose(lab, (la + lb) / 2, atol=1e-5))

bad = tmp / "ck" / "r_badsplit"
run(["src.train_rank", "--ckpt", str(bad)] + common[:-6] + ["--val-players-per-rank", "3", "--steps", "40", "--augment", "d4"])
e3 = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ck_dir / "last.pt"), str(bad / "last.pt"),
          "--k", "2", "--tta", "none", "--batch-games", "16", "--workers", "0"])
check("驗證集切法不同的模型不能 ensemble", e3.returncode != 0 and "驗證集切法" in (e3.stdout + e3.stderr),
      (e3.stdout + e3.stderr)[-300:])

out = tmp / "pred_ens.csv"
p1 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck_dir / "last.pt"), str(ck_pol / "last.pt"),
          "--out", str(out), "--k", "4", "--tta", "d4", "--by-set", "--workers", "0"])
check("predict_rank 用 ensemble 產生答案", p1.returncode == 0 and out.exists(), (p1.stdout + p1.stderr)[-400:])
check("predict_rank 印出模型數與設定", "2 個模型" in p1.stdout and "tta=d4" in p1.stdout, p1.stdout[-300:])
p2 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck_dir / "last.pt"), str(ck_pol / "last.pt"),
          "--out", str(out), "--k", "4", "--tta", "d4", "--by-set", "--workers", "0"])
check("同樣的 ensemble 再推論一次直接用快取", "用快取的推論結果" in p2.stdout, p2.stdout[-300:])
# v2026-11-05d 起每個模型各自快取：換成單一模型時直接用它自己那一份（不是 ensemble 的），結果要和重算一樣
out3, out4 = tmp / "pred_single_cache.csv", tmp / "pred_single_force.csv"
p3 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck_dir / "last.pt"),
          "--out", str(out3), "--k", "4", "--tta", "d4", "--by-set", "--workers", "0"])
p4 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ck_dir / "last.pt"),
          "--out", str(out4), "--k", "4", "--tta", "d4", "--by-set", "--workers", "0", "--force"])
check("換成單一模型：用它自己的快取，結果和重算一樣",
      "用快取的推論結果" in p3.stdout and "推論完成並存入快取" in p4.stdout
      and out3.read_text() == out4.read_text(), (p3.stdout + p4.stdout)[-300:])

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)
