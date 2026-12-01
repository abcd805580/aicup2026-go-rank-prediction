"""強度分數模型（v2026-11-11）：損失、模型初始化、名單抽樣、訓練／續訓、特徵、合併。

會實際訓練極小的模型（假資料、CPU），約一兩分鐘。

    python3 tests/test_strength.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import run_registry  # noqa: E402
from src.meta_strength import apply, bases, cv_fit, fit_stats, fit_theta, nll_of, question_feats  # noqa: E402
from src.meta_tied import score  # noqa: E402
from src.packed_dataset import PackedGoGames, holdout_split, split_by_player_stratified  # noqa: E402
from src.rank_model import EMPTY_PLANE, MOVE_PLANE, build_model  # noqa: E402
from src.strength_features import feature_names, side_block  # noqa: E402
from src.strength_model import (GoStrengthScoreNet, beta_question_metrics, composite_logp, init_from_policy,  # noqa: E402
                                listwise_bt_loss)
from src.train_strength import ListDataset  # noqa: E402

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def run(args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)


# ---------------------------------------------------------------- 損失
print("== listwise Bradley-Terry 損失 ==")
b = torch.tensor([[0.0, 1.5]])
check("兩個等級：= log(1 + e^-(強 − 弱))", abs(float(listwise_bt_loss(b)) - float(np.log1p(np.exp(-1.5)))) < 1e-6)
good, bad = torch.arange(10.0)[None], torch.arange(10.0).flip(0)[None]
check("排對的損失比排反的小", float(listwise_bt_loss(good)) < float(listwise_bt_loss(bad)))
check("全部加一個常數，損失不變", abs(float(listwise_bt_loss(good + 7.0)) - float(listwise_bt_loss(good))) < 1e-5)
x = torch.zeros(1, 10, requires_grad=True)
listwise_bt_loss(x).backward()
check("梯度：最強的要往上、最弱的要往下、中間照順序", x.grad[0, 9] < 0 < x.grad[0, 0]
      and bool((x.grad[0, 1:] < x.grad[0, :-1]).all()), str(x.grad))
hand = sum(float(torch.logsumexp(good[0, :i + 1], 0) - good[0, i]) for i in range(1, 10))
check("和逐項手算一致", abs(float(listwise_bt_loss(good)) - hand) < 1e-5)
two = torch.stack([good[0], bad[0]])
check("多份名單 = 各自的平均", abs(float(listwise_bt_loss(two)) - (float(listwise_bt_loss(good)) + float(listwise_bt_loss(bad))) / 2) < 1e-5)
lg = torch.randn(2 * 3 * 4, 10)
cl = composite_logp(lg, 2, 3, 4)
check("composite_logp：同一格 m 手的 log 機率平均", cl.shape == (6, 10)
      and torch.allclose(cl[1], torch.log_softmax(lg[4:8], -1).mean(0), atol=1e-6))

# ---------------------------------------------------------------- 模型
print("\n== 模型與初始化 ==")
torch.manual_seed(0)
cfg = SimpleNamespace(in_ch=18, ch=16, blocks=2, num_classes=10, dropout=0.0, model="policy")
pol = build_model(cfg).eval()
with torch.no_grad():                        # 讓 policy 頭、BN 都不是初始值
    for p in pol.parameters():
        p.add_(0.05 * torch.randn_like(p))
net = GoStrengthScoreNet(ch=16, blocks=2, dropout=0.0).eval()
xb = torch.zeros(6, 18, 19, 19)
rng = np.random.default_rng(0)
for i in range(6):
    st = rng.integers(0, 3, size=(19, 19))
    xb[i, 0] = torch.tensor(st == 1).float()
    xb[i, 1] = torch.tensor(st == 2).float()
    xb[i, EMPTY_PLANE] = torch.tensor(st == 0).float()
    r, c = np.argwhere(st == 0)[i]
    xb[i, MOVE_PLANE, r, c] = 1
    xb[i, 16] = 1
beta0, logit0 = net(xb)
check("forward：β (N,)、logits (N, 10)", beta0.shape == (6,) and logit0.shape == (6, 10))
copied = init_from_policy(net, pol.state_dict())
with torch.no_grad():
    lp, lik = pol(xb, return_lik=True)
    direct = lp - pol.lik_scale * (lik - lik.mean(1, keepdim=True))
    _, logit1 = net(xb)
check("初始化後 cls 輸出 = policy 的直接頭（去掉似然項）", torch.allclose(logit1, direct, atol=1e-4),
      f"{float((logit1 - direct).abs().max())}")
check("「這一手」的輸入通道從 0 開始、其他通道照抄", float(net.stem[0].weight[:, MOVE_PLANE].detach().abs().max()) == 0
      and torch.equal(net.stem[0].weight[:, 0], pol.stem[0].weight[:, 0]))
check("policy 頭、lik_scale 沒有被複製；β 頭保持隨機", not any(k.startswith(("policy", "lik_scale", "beta_head")) for k in copied)
      and len(copied) > 10)
try:
    init_from_policy(GoStrengthScoreNet(ch=32, blocks=2), pol.state_dict())
    check("架構不同要擋下來", False)
except ValueError as e:
    check("架構不同要擋下來", "形狀" in str(e), str(e))
try:
    init_from_policy(GoStrengthScoreNet(ch=16, blocks=3), pol.state_dict())
    check("層數不同（來源缺參數）要擋下來", False)
except ValueError as e:
    check("層數不同（來源缺參數）要擋下來", "缺少" in str(e), str(e))

print("\n== β 的模擬測試題分數 ==")
pl = np.repeat(np.arange(300), 20)
yy = pl % 10
m_sig = beta_question_metrics(yy + rng.normal(0, 1.0, len(yy)), yy, pl)
m_rand = beta_question_metrics(rng.normal(0, 1.0, len(yy)), yy, pl)
check("β 有訊號：相關高、分數高", m_sig["corr"] > 0.95 and m_sig["score"] > 0.7, str(m_sig))
check("β 沒訊號：分數接近亂猜", m_rand["score"] < 0.3 and abs(m_rand["corr"]) < 0.25, str(m_rand))
check("盤數不夠組題目時不會壞", beta_question_metrics(np.zeros(4), np.zeros(4, int), np.arange(4))["n_questions"] == 0)

# ---------------------------------------------------------------- 名單抽樣
print("\n== 名單抽樣（ListDataset）==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_strength_"))
data = tmp / "dummy"
r = run(["src.make_fake_games", "--out", str(data), "--games", "1200", "--players", "120", "--moves", "40"])
check("假資料", r.returncode == 0, r.stderr[-300:])
base = PackedGoGames(data, k=4, min_ply=10)
tr, va = split_by_player_stratified(base.set_id, base.labels, 2, 10, seed=0)
hp, _ = holdout_split(base.set_id, base.labels, va, 2, 10, seed=1001)
tr = tr[~np.isin(base.set_id[tr], hp)]
ds = ListDataset(base, tr, m=8, plies_per_game=2, comp_players=0, num_classes=10, augment="d4", seed=3)
planes, info = ds[0]
check("一份名單：(10 級, m, 18, 19, 19) 與每格用到的 (玩家, 盤)", planes.shape == (10, 8, 18, 19, 19) and info.shape == (10, 4, 2))
gi = info[:, :, 1].numpy()
check("每一格的盤都是那個等級的", all((base.labels[gi[r_]] == r_).all() for r_ in range(10)))
check("玩家欄位就是那盤的玩家", np.array_equal(base.set_id[gi], info[:, :, 0].numpy()))
check("只用訓練盤：不含驗證玩家、保留玩家", np.isin(gi, tr).all() and not np.isin(info[:, :, 0].numpy(), hp).any()
      and not np.isin(info[:, :, 0].numpy(), np.unique(base.set_id[va])).any())
mvp = planes[:, :, MOVE_PLANE].flatten(2)
check("每個局面恰好一個「這一手」，而且下在空點", bool((mvp.sum(2) == 1).all())
      and bool(((planes[:, :, EMPTY_PLANE].flatten(2) * mvp).sum(2) == 1).all()))
n_pl = np.array([len(p) for p in ds.rank_players])
distinct = np.array([len(np.unique(info[r_, :, 0].numpy())) for r_ in range(10)])
check("預設每盤換一位玩家（該等級玩家數夠的話）", bool((distinct[n_pl >= 4] == 4).all()), f"{distinct} {n_pl}")
p2, i2 = ds[0]
check("固定 seed 可以重現、換 index 就不同", torch.equal(planes, p2) and not torch.equal(info, ds[1][1]))
ds1 = ListDataset(base, tr, m=8, plies_per_game=2, comp_players=1, num_classes=10, seed=3)
_, i1 = ds1[0]
check("--comp-players 1：整格同一位玩家", all(len(np.unique(i1[r_, :, 0].numpy())) == 1 for r_ in range(10)))
try:
    ListDataset(base, tr, m=8, plies_per_game=3, comp_players=0, num_classes=10)
    check("m 不能被每盤手數整除要擋下來", False)
except SystemExit as e:
    check("m 不能被每盤手數整除要擋下來", "整除" in str(e))
try:
    ListDataset(base, tr[base.labels[tr] != 4], m=8, plies_per_game=2, comp_players=0, num_classes=10)
    check("某個等級沒有玩家要擋下來", False)
except SystemExit as e:
    check("某個等級沒有玩家要擋下來", "沒有任何可訓練的玩家" in str(e))

# ---------------------------------------------------------------- 訓練
print("\n== 訓練、續訓、防呆 ==")
ckd = tmp / "ckpt"
split = ["--val-players-per-rank", "2", "--val-games-per-player", "10"]
hold = ["--holdout-per-rank", "2", "--holdout-games-per-player", "10"]
pol_args = ["--model", "policy", "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1", "--steps", "30",
            "--eval-every", "30", "--save-every", "30", "--log-every", "30", "--workers", "0", "--warmup", "5", *split]
ra = run(["src.train_rank", "--data", str(data), "--ckpt", str(ckd / "rA"), *pol_args])
rb = run(["src.train_rank", "--data", str(data), "--ckpt", str(ckd / "rB"), *pol_args, *hold])
check("兩個小的 policy 模型（rA 沒保留玩家、rB 有）", ra.returncode == 0 and rb.returncode == 0, (ra.stderr + rb.stderr)[-400:])
s_base = ["src.train_strength", "--data", str(data), "--ckpt", str(ckd / "s01"), "--init-from", str(ckd / "rB" / "last.pt"),
          "--ch", "16", "--blocks", "1", "--lists", "2", "--m", "8", "--eval-every", "30", "--save-every", "30",
          "--log-every", "10", "--workers", "0", "--warmup", "5", "--lr", "1e-3", *split]
s_args = s_base + hold
t1 = run(s_args + ["--steps", "30"])
check("第一次訓練成功、用 rB 的權重開始", t1.returncode == 0 and "[init]" in t1.stdout and "[resume]" not in t1.stdout,
      (t1.stdout + t1.stderr)[-600:])
n_val, n_hold = len(np.unique(base.set_id[va])), len(hp)
check("保留玩家數和 rB 一樣、訓練玩家 = 全部 − 驗證 − 保留", f"保留玩家（訓練時完全不看，之後拿來學怎麼合併證據）：{n_hold} 位" in t1.stdout
      and f"/ {120 - n_val - n_hold} 位玩家" in t1.stdout, t1.stdout[:400])
ck = torch.load(ckd / "s01" / "last.pt", map_location="cpu", weights_only=False)
cb = torch.load(ckd / "rB" / "last.pt", map_location="cpu", weights_only=False)
check("checkpoint：model=score、步數、保留玩家數和 rB 一樣", ck["args"]["model"] == "score" and ck["step"] == 30
      and ck["args"]["holdout_players"] == cb["args"]["holdout_players"] == n_hold)
rows = list(csv.DictReader((ckd / "s01" / "log.csv").open(encoding="utf-8")))
ev = [r_ for r_ in rows if r_["beta_score"]]
check("log.csv：損失列與評估列", len(rows) == 4 and len(ev) == 1 and float(rows[0]["loss_bt"]) > 0 and float(ev[0]["score_question"]) > 0, str(rows))
t2 = run(s_args + ["--steps", "60"])
check("第二次會續訓", "[resume] 從 step 30" in t2.stdout and t2.returncode == 0, (t2.stdout + t2.stderr)[-400:])
rows2 = list(csv.DictReader((ckd / "s01" / "log.csv").open(encoding="utf-8")))
bt = [float(r_["loss_bt"]) for r_ in rows2 if r_["loss_bt"]]
check("假資料的訊號學得起來：Bradley-Terry 損失下降、β 和等級的相關 > 0.8", bt[-1] < bt[0]
      and float([r_ for r_ in rows2 if r_["beta_corr"]][-1]["beta_corr"]) > 0.8, f"{bt} {rows2[-1]}")
t3 = run(s_args + ["--steps", "60"])
check("練完再跑會直接跳過", "已經練完" in t3.stdout and t3.returncode == 0)
reg = run_registry.load(ckd / "s01")
check("登記簿有這個 run、狀態 done、記了 model=score", reg.get("s01", {}).get("status") == "done"
      and reg["s01"]["params"]["model"] == "score" and reg["s01"]["step"] == 60, str(reg.get("s01"))[:300])
ci = s_args.index("--ch")
t4 = run(s_args[:ci + 1] + ["32"] + s_args[ci + 2:] + ["--steps", "60"])
check("換了模型架構會擋下來", t4.returncode != 0 and "不同的模型架構" in (t4.stdout + t4.stderr), (t4.stdout + t4.stderr)[-300:])
t5 = run(s_base + ["--steps", "90"])
check("續訓時改保留玩家的設定會擋下來", t5.returncode != 0 and "保留玩家" in (t5.stdout + t5.stderr), (t5.stdout + t5.stderr)[-300:])
leak_args = [str(ckd / "rA" / "last.pt") if x_ == str(ckd / "rB" / "last.pt") else (str(ckd / "s02") if x_ == str(ckd / "s01") else x_)
             for x_ in s_args]
t6 = run(leak_args + ["--steps", "30"])
check("--init-from 沒保留同一批玩家的模型會被擋", t6.returncode != 0 and "看過" in (t6.stdout + t6.stderr), (t6.stdout + t6.stderr)[-300:])
t7 = run([str(ckd / "s01" / "last.pt") if x_ == str(ckd / "rB" / "last.pt") else (str(ckd / "s03") if x_ == str(ckd / "s01") else x_)
          for x_ in s_args] + ["--steps", "30"])
check("--init-from 不是 policy 模型會被擋", t7.returncode != 0 and "policy" in (t7.stdout + t7.stderr), (t7.stdout + t7.stderr)[-300:])
t8 = run(["src.train_strength", "--data", str(data), "--ckpt", str(ckd / "s04"), "--ch", "16", "--blocks", "1", "--lists", "2",
          "--m", "8", "--comp-players", "1", "--cls-weight", "0", "--steps", "20", "--eval-every", "20", "--save-every", "20",
          "--log-every", "10", "--workers", "0", *split])
check("不給 --init-from 從頭訓練、整格同一位玩家、只用 β 損失也能跑", t8.returncode == 0 and "每格 1 位玩家" in t8.stdout,
      (t8.stdout + t8.stderr)[-400:])

# ---------------------------------------------------------------- 特徵
print("\n== 每盤特徵（strength_features）==")
mv = {"beta": np.array([1.0, 3.0, 5.0, 2.0], np.float32), "slp": np.log(np.full((4, 10), 0.1, np.float32)),
      "ply": np.array([10, 70, 200, 12], np.int16), "starts": np.array([0, 3]), "lengths": np.array([3, 1], np.int32)}
sb = side_block(mv)
check("每盤 18 維：平均、三個階段、標準差、分位數、log 手數、slp", sb.shape == (2, 18) and np.allclose(sb[0, :4], [3.0, 1.0, 3.0, 5.0])
      and np.isclose(sb[0, 7], np.log(3)) and np.allclose(sb[1, :4], 2.0) and np.allclose(sb[0, 8:], np.log(0.1), atol=1e-5), str(sb[0]))
check("名稱：雙方各 18 維 + 讓先 + 執黑", len(feature_names()) == 38 and feature_names()[0] == "t_beta" and feature_names()[18] == "o_beta")
out, outp = tmp / "meta" / "s01", tmp / "meta" / "rB"
cks, ckb = ckd / "s01" / "last.pt", ckd / "rB" / "last.pt"
tests = {}
for nm in ("test_public", "test_private"):
    td = tmp / nm
    run(["src.make_fake_games", "--out", str(td), "--games", "120", "--players", "12", "--moves", "40",
         "--seed", "5" if nm.endswith("public") else "6"])
    (td / "set_keys.json").write_text(json.dumps([f"{'pub' if nm.endswith('public') else 'priv'}_q_{i + 1:04d}" for i in range(12)]))
    tests[nm] = td
jobs = [("holdout", data, []), ("val", data, [])] + [("all", td, ["--tag", nm]) for nm, td in tests.items()]
okf = True
for sp, dd, extra in jobs:
    a_ = run(["src.strength_features", "--data", str(dd), "--ckpt", str(cks), "--out", str(out), "--split", sp, *extra,
              "--batch-games", "16", "--workers", "0"])
    b_ = run(["src.move_features", "--data", str(dd), "--ckpt", str(ckb), "--out", str(outp), "--split", sp, *extra,
              "--batch-games", "16", "--workers", "0"])
    okf = okf and a_.returncode == 0 and b_.returncode == 0
    if a_.returncode or b_.returncode:
        print((a_.stdout + a_.stderr)[-400:], (b_.stdout + b_.stderr)[-400:])
check("保留／驗證／兩份測試題的強度特徵與落子特徵都算完", okf)
if okf:
    for tag in ("holdout", "val", "test_public"):
        zs_, zp_ = np.load(out / f"sfeats_{tag}__s01.npz"), np.load(outp / f"feats_{tag}__rB.npz")
        check(f"{tag}：和落子特徵是同一批棋、同樣的順序", np.array_equal(zs_["games"], zp_["games"])
              and np.array_equal(zs_["player"], zp_["player"]) and zs_["X"].shape == (len(zp_["games"]), 38)
              and int(zs_["seed"]) == int(zp_["seed"]))
    zh = np.load(out / "sfeats_holdout__s01.npz")
    check("保留玩家就是 holdout_split 的那幾位", np.array_equal(np.unique(zh["player"]), hp))
    nmz = [str(n) for n in zh["names"]]
    check("每盤的平均 β 和等級有相關（假資料的訊號）", np.corrcoef(zh["X"][:, nmz.index("t_beta")], zh["y"])[0, 1] > 0.5)
    sm = np.load(out / "smoves_val_target__s01.npz")
    so = np.load(out / "smoves_val_opponent__s01.npz")
    mvd, off, tcd = np.load(data / "moves.npy"), np.load(data / "offsets.npy"), np.load(data / "target_color.npy")
    g0, n0, n1 = int(sm["games"][0]), int(sm["lengths"][0]), int(so["lengths"][0])
    check("目標那一方取到的都是目標玩家的手、對手那一方都是對手的手",
          np.all(mvd[off[g0] + sm["ply"][:n0]] // 362 + 1 == tcd[g0]) and np.all(mvd[off[g0] + so["ply"][:n1]] // 362 + 1 == 3 - tcd[g0]))
    again = run(["src.strength_features", "--data", str(data), "--ckpt", str(cks), "--out", str(out), "--split", "val",
                 "--batch-games", "16", "--workers", "0"])
    check("重跑直接用快取", again.returncode == 0 and again.stdout.count("用快取") == 2, again.stdout[-300:])
wrong = run(["src.strength_features", "--data", str(data), "--ckpt", str(ckb), "--out", str(tmp / "x"), "--split", "val", "--workers", "0"])
check("不是強度分數模型會被擋", wrong.returncode != 0 and "不是強度分數模型" in (wrong.stdout + wrong.stderr))

# ---------------------------------------------------------------- 合併
print("\n== 合併（meta_strength）==")
Q = 600
lab = np.arange(Q) % 10
plq = np.arange(Q) // 10
nq = np.full(Q, 10.0)
qf = {"bt": lab + rng.normal(0, 1.0, Q), "bo": lab + rng.normal(0, 1.5, Q),
      "St": rng.normal(0, 1, (Q, 10)), "So": rng.normal(0, 1, (Q, 10))}
qf["St"][np.arange(Q), lab] += 1.0
st = fit_stats(qf)
Bb, Bc, Bboth = bases(qf, st, "beta"), bases(qf, st, "cls"), bases(qf, st, "both")
check("證據的形狀：beta 30、cls 2、both 32", Bb.shape == (Q, 10, 30) and Bc.shape == (Q, 10, 2) and Bboth.shape == (Q, 10, 32))
L0 = np.zeros((Q, 10))
th = fit_theta(L0, Bb, nq, lab, 0.0, 1e-3)
L1 = apply(L0, Bb, nq, 0.0, th)
check("有訊號的 β：對數損失下降、分數上升", nll_of(L1, lab) < nll_of(L0, lab) - 0.5 and score(L1, lab).mean() > 0.6,
      f"{nll_of(L1, lab)} {score(L1, lab).mean()}")
thc = fit_theta(L0, Bc, nq, lab, 0.25, 1e-3)
check("cls：目標那一邊有訊號 → 係數為正、對手那一邊沒有 → 係數接近 0", thc[0] > 0.3 and abs(thc[1]) < 0.15, str(thc))
eps, j = 1e-5, 7


def obj(t):
    return nll_of(apply(L0, Bb, nq, 0.0, t), lab) + 1e-3 * t @ t


e = np.zeros(30)
e[j] = eps
num = (obj(th * 0.5 + e) - obj(th * 0.5 - e)) / (2 * eps)
lp_ = apply(L0, Bb, nq, 0.0, th * 0.5)
P = np.exp(lp_ - lp_.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
P[np.arange(Q), lab] -= 1
ana = (P[:, :, None] * Bb).sum((0, 1))[j] / Q + 2e-3 * th[j] * 0.5
check("解析梯度和數值梯度一致", abs(num - ana) < 1e-5, f"{num} {ana}")
Lcv = cv_fit(L0, Bb, nq, lab, plq, 0.0, 1e-3, 5)
check("按玩家分折的交叉驗證也有進步", nll_of(Lcv, lab) < nll_of(L0, lab) - 0.4)
qn = {**qf, "bt": rng.normal(0, 1, Q), "bo": rng.normal(0, 1, Q)}
Bn = bases(qn, fit_stats(qn), "beta")
check("沒訊號的 β：交叉驗證的對數損失不會比不加好", nll_of(cv_fit(L0, Bn, nq, lab, plq, 0.0, 1e-3, 5), lab) > nll_of(L0, lab) - 0.01)
z_ = np.load(out / "sfeats_val__s01.npz") if okf else None
if okf:
    qs_ = [np.arange(5), np.arange(5, 12)]
    f_ = question_feats(z_, qs_)
    nz = [str(n) for n in z_["names"]]
    check("每題的 β = 各盤平均；cls 的 log 機率在 10 級之間減掉平均", np.isclose(f_["bt"][1], z_["X"][5:12, nz.index("t_beta")].mean())
          and np.allclose(f_["St"].sum(1), 0, atol=1e-4) and f_["So"].shape == (2, 10))

    mt = run(["src.meta_tied", "--fit", str(outp / "feats_holdout__rB.npz"), "--eval", str(outp / "feats_val__rB.npz"),
              "--out", str(tmp / "mt"), "--fit-questions", "10"])
    check("meta_tied（落子特徵的權重）", mt.returncode == 0, (mt.stdout + mt.stderr)[-400:])
    choice = str(tmp / "mt" / "meta_tied_choice.json")
    mem = ["--member", choice, str(outp / "feats_val__rB.npz"), str(outp / "feats_test_public__rB.npz"),
           str(outp / "feats_test_private__rB.npz")]
    ms_args = ["src.meta_strength", "--fit-feats", str(outp / "feats_holdout__rB.npz"), "--fit-choice", choice,
               "--fit-sfeats", str(out / "sfeats_holdout__s01.npz"), *mem,
               "--eval-sfeats", str(out / "sfeats_val__s01.npz"),
               "--test-sfeats", str(out / "sfeats_test_public__s01.npz"), str(out / "sfeats_test_private__s01.npz"),
               "--out", str(tmp / "ms")]
    sub = tmp / "sub_strength.csv"
    m1 = run(ms_args + ["--submission", str(sub), "--write-anyway"])
    check("meta_strength 跑完、三種證據都有結果", m1.returncode == 0 and all(f"  {v} " in m1.stdout for v in ("beta", "cls", "both"))
          and "挑到" in m1.stdout, (m1.stdout + m1.stderr)[-800:])
    if m1.returncode == 0:
        js = json.loads((tmp / "ms" / "meta_strength_choice.json").read_text(encoding="utf-8"))
        check("結果檔：每種證據的交叉驗證與驗證分數、挑到哪一種、係數", len(js["rows"]) == 3 and js["pick"]["variant"] in ("beta", "cls", "both")
              and len(js["theta"]) in (30, 2, 32) and all(k in js["rows"][0] for k in ("cv_nll", "eval", "gain", "gain_se", "alone", "l2")))
        rws = list(csv.reader(sub.open(encoding="utf-8")))
        check("submission：表頭、24 題、public 在前", rws[0] == ["question_id", "pred_rank"] and len(rws) == 25
              and rws[1][0] == "pub_q_0001" and rws[-1][0] == "priv_q_0012", str(rws[:2]))
    sub2 = tmp / "sub_gate.csv"
    m2 = run(ms_args + ["--submission", str(sub2), "--min-gain", "0.99"])
    check("進步沒超過門檻：不寫 submission", m2.returncode == 0 and not sub2.exists() and "沒有產生 submission" in m2.stdout,
          (m2.stdout + m2.stderr)[-300:])
    bad_args = [str(out / "sfeats_val__s01.npz") if x_ == str(out / "sfeats_holdout__s01.npz") else x_ for x_ in ms_args]
    m3 = run(bad_args)
    check("強度特徵和落子特徵不是同一批棋會被擋", m3.returncode != 0 and "不是同一批棋" in (m3.stdout + m3.stderr),
          (m3.stdout + m3.stderr)[-300:])
    m4 = run(ms_args[:-2] + ["--out", str(tmp / "ms4"), "--weights", "1", "1"])
    check("--weights 個數不對會被擋", m4.returncode != 0 and "--weights" in (m4.stdout + m4.stderr))

print(f"\n{ok} passed, {len(fail)} failed")
for f in fail:
    print("  -", f)
sys.exit(1 if fail else 0)
