"""v2026-10-21 的新東西：照測試集盤數分布出題、聚合溫度（τ、β）、換一組取樣的評估表、
choose_submission 決定要交的設定、predict_rank 的 --tau / --beta。
v2026-10-23：k=0（每一手都用）、聚合溫度改用對數損失挑、採用規則、best.pt 不再被誤判沒練完、--init-seed。

    python -m tests.test_choose
"""

from __future__ import annotations

import collections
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

from src.rank_metric import (CAL_MIN_GAIN, TEST_NUM_GAMES, aggregate_prob, bayes_decision,  # noqa: E402
                             decision_metrics, fit_aggregation, make_questions, question_means,
                             simulate_question_score)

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


print("== 出題：盤數分布 ==")
check("公開測試集盤數分布共 400 題", sum(TEST_NUM_GAMES.values()) == 400)
rng = np.random.default_rng(0)
P, G = 200, 30
lab = rng.integers(0, 10, P)
player = np.repeat(np.arange(P), G)
y = np.repeat(lab, G)
qt, lt, pt = make_questions(player, y, 80, "test", seed=1)
nt = np.array([len(q) for q in qt])
check("測試分布：只有 5／10／15／20 盤", set(np.unique(nt)) <= {5, 10, 15, 20}, str(np.unique(nt)))
check("測試分布：5 盤的題目約佔 25%", abs((nt == 5).mean() - 0.25) < 0.03, f"{(nt == 5).mean():.3f}")
qu, _, _ = make_questions(player, y, 80, "uniform", seed=1)
nu = np.array([len(q) for q in qu])
check("均勻分布：5~20 盤、平均約 12.5", nu.min() >= 5 and nu.max() <= 20 and abs(nu.mean() - 12.5) < 0.3,
      f"{nu.min()} {nu.max()} {nu.mean():.2f}")
check("同一題的盤都屬於同一位玩家、標籤正確",
      all(len(set(player[q])) == 1 and y[q[0]] == l for q, l in zip(qt[:500], lt[:500])))
check("同一題沒有重複的盤", all(len(set(q.tolist())) == len(q) for q in qt[:500]))
few = np.repeat(np.arange(3), 6)
qf, _, _ = make_questions(few, np.zeros(18, int), 50, "test", seed=0)
check("玩家盤數不夠時取到他全部的盤（不超過 6 盤）", max(len(q) for q in qf) <= 6)
check("固定 seed 出題可重現",
      all(np.array_equal(a, b) for a, b in zip(make_questions(player, y, 5, "test", seed=7)[0],
                                                make_questions(player, y, 5, "test", seed=7)[0])))

print("\n== 聚合：τ=1、β=0 與原本做法完全相同 ==")
mu = np.arange(10) * 1.0
x = mu[y] + rng.normal(0, 2.5, y.size)
ll = -(x[:, None] - mu[None, :]) ** 2 / (2 * 2.5 ** 2)
lp = ll - np.log(np.exp(ll).sum(1, keepdims=True))
m, n = question_means(lp, qt[:300])
p_new = aggregate_prob(m, n, 1.0, 0.0)
p_old = np.exp(m - m.max(1, keepdims=True))
p_old /= p_old.sum(1, keepdims=True)
check("機率完全相同", np.allclose(p_new, p_old))
check("決策完全相同", np.array_equal(bayes_decision(p_new), bayes_decision(p_old)))
check("τ 很大時 = 直接取平均 log 機率最大的等級",
      np.array_equal(bayes_decision(aggregate_prob(m, n, 1e4, 0.0)), m.argmax(1)))
check("β=1 時和「各盤 log 機率相加」一樣",
      np.allclose(aggregate_prob(m, n, 1.0, 1.0),
                  aggregate_prob(np.stack([lp[q].sum(0) for q in qt[:300]]), np.ones(300), 1.0, 0.0)))
sq, _ = simulate_question_score(lp, player, y)
check("訓練 eval 的模擬測試題沒有被改動（仍可算、介於 0~1）", 0 < sq < 1)

print("\n== 聚合參數的挑法（合成資料：每盤是獨立證據，理論上該用 β=1）==")
mt, ntt = question_means(lp, qt)
fit = fit_aggregation(mt, ntt, lt, pt)
check("預設用對數損失挑", fit["objective"] == "nll", str(fit))
check("每盤是獨立證據的精確似然 → 挑到 β≈1、τ≈1（各盤 log 機率相加）",
      fit["beta"] >= 0.75 and 0.75 <= fit["tau"] <= 1.5, str(fit))
check("交叉驗證分數高於不校準", fit["score_cv"] > fit["score_default"] + 0.01, str(fit))
check("對數損失比不校準低", fit["nll_fit"] < fit["nll_default"], str(fit))
fit_s = fit_aggregation(mt, ntt, lt, pt, objective="score")
check("舊做法（直接看分數挑）仍可用，且交叉驗證分數不高於挑參數時的樂觀分數",
      fit_s["objective"] == "score" and fit_s["score_cv"] <= fit_s["score_fit"] + 1e-9, str(fit_s))
d1 = decision_metrics(lp, y, player, per_player=40, seed=2)
check("有訊號時採用校準且 q_final = 交叉驗證分數", d1["use_cal"] and d1["q_final"] == d1["q_test_cal"], str(d1))
check("採用規則：交叉驗證進步 > 0.001", d1["use_cal"] == (d1["cal_gain"] > CAL_MIN_GAIN), str(d1))
check("decision_metrics 的欄位齊全",
      {"score_bayes", "q_uniform", "q_test", "q_test_cal", "use_cal", "q_final", "tau", "beta",
       "cal_gain", "cal_gain_se", "tau_fit", "beta_fit"} <= set(d1))
# 本來就校準好：同一位玩家每盤的證據完全相同、模型給的是精確後驗 → 平均後 softmax 就是正確機率
sig = 1.2
e_player = lab + rng.normal(0, sig, P)
zz = -(np.arange(10)[None, :] - e_player[player][:, None]) ** 2 / (2 * sig ** 2)
zz -= zz.max(1, keepdims=True)
lp_cal = zz - np.log(np.exp(zz).sum(1, keepdims=True))
dc = decision_metrics(lp_cal, y, player, per_player=40, seed=3)
check("本來就校準好：校準幾乎沒有進步（< 0.003）", dc["cal_gain"] < 0.003, str(dc))
check("本來就校準好：就算採用，參數也接近不校準（τ 0.75~1.5、β ≤ 0.25）",
      (not dc["use_cal"]) or (0.75 <= dc["tau"] <= 1.5 and dc["beta"] <= 0.25), str(dc))
noise = rng.normal(size=lp.shape)          # 完全沒有訊號
d0 = decision_metrics(noise, y, player, per_player=40, seed=2)
check("沒有訊號：採用與否，最後的分數都不低於不校準", d0["q_final"] >= d0["q_test"] - 1e-9, str(d0))

print("\n== eval_rank 的新表、choose_submission、predict_rank --tau/--beta ==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_choose_"))
dummy = tmp / "dummy"
run(["src.make_fake_games", "--out", str(dummy), "--games", "400", "--players", "40", "--moves", "40"])
ckd = tmp / "ckpt"
common = ["--data", str(dummy), "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
          "--eval-every", "40", "--save-every", "40", "--log-every", "40", "--workers", "0",
          "--warmup", "10", "--val-players-per-rank", "2", "--steps", "40", "--augment", "d4"]
ta = run(["src.train_rank", "--ckpt", str(ckd / "rA"), "--model", "policy"] + common)
tb = run(["src.train_rank", "--ckpt", str(ckd / "rB")] + common)
check("訓練兩個小模型", ta.returncode == 0 and tb.returncode == 0, (ta.stderr + tb.stderr)[-300:])

e = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ckd / "rA" / "last.pt"), "--k", "2",
         "--tta", "none", "d4", "--batch-games", "16", "--workers", "0", "--train-check"])
check("eval_rank 成功", e.returncode == 0, (e.stdout + e.stderr)[-400:])
check("eval_rank 印出表一、表二與建議", all(s in e.stdout for s in ["【表一】", "【表二】", "建議的推論設定",
                                                             "對應 predict_rank 參數"]), e.stdout[-500:])
res = json.loads((ckd / "rA" / "eval_last.json").read_text(encoding="utf-8"))["results"]
check("json 有換取樣的結果", "換取樣|k=2|d4" in res and "q_test" in res["換取樣|k=2|d4"], str(list(res)))
log_q = [ln for ln in (ckd / "rA" / "log.csv").read_text(encoding="utf-8").splitlines() if ln.startswith("40,")][-1]
check("表一第一行仍精確重現訓練時的分數",
      abs(res["驗證玩家|k=2|none"]["score_question"] - float(log_q.split(",")[-1])) < 1e-9)
check("換取樣的單盤分數和訓練那組不同（真的換了取樣）",
      res["換取樣|k=2|none"]["score_bayes"] != res["驗證玩家|k=2|none"]["score_bayes"]
      or res["換取樣|k=2|none"]["q_uniform"] != res["驗證玩家|k=2|none"]["score_question"])

# 做一個「還沒練完」的實驗：把 rA 的 last.pt 複製一份，把 step 改小
import shutil  # noqa: E402
from src.train_rank import load_ckpt  # noqa: E402
(ckd / "rU").mkdir()
ckU = load_ckpt(ckd / "rA" / "last.pt", "cpu")
ckU["step"] = 10
torch.save(ckU, ckd / "rU" / "last.pt")
out_json = ckd / "submission_choice.json"
c1 = run(["src.choose_submission", "--data", str(dummy), "--ckpt-dir", str(ckd),
          "--candidates", "rA", "rB", "rA+rB", "rU", "rX", "--k", "2", "4", "--tta", "d4",
          "--batch-games", "16", "--workers", "0"])
check("choose_submission 成功", c1.returncode == 0, (c1.stdout + c1.stderr)[-500:])
check("還沒練完的實驗被略過", "rU 還沒練完" in c1.stdout, c1.stdout[-500:])
check("找不到的實驗被略過", "略過 rX" in c1.stdout, c1.stdout[-500:])
ch = json.loads(out_json.read_text(encoding="utf-8"))
check("寫出要交的設定（模型、checkpoint、k、tta、τ、β）",
      all(k in ch for k in ["runs", "ckpts", "which", "k", "tta", "tau", "beta", "q_final", "table"]), str(list(ch)))
check("比較表有 3 個候選 × 2 種 k", len(ch["table"]) == 6, str(len(ch["table"])))
check("選中的那一列符合挑法（最高分 0.005 以內取單盤最高）",
      ch["score_bayes"] == max(r["score_bayes"] for r in ch["table"]
                               if r["q_final"] >= max(t["q_final"] for t in ch["table"]) - 0.005))
c2 = run(["src.choose_submission", "--data", str(dummy), "--ckpt-dir", str(ckd),
          "--candidates", "rA", "rB", "rA+rB", "--k", "2", "4", "--tta", "d4",
          "--batch-games", "16", "--workers", "0"])
check("重跑直接用快取（不再推論）", c2.returncode == 0 and "完成（" not in c2.stdout, c2.stdout[-300:])
c3 = run(["src.choose_submission", "--data", str(dummy), "--ckpt-dir", str(ckd),
          "--candidates", "rU", "--k", "2", "--tta", "d4", "--batch-games", "16", "--workers", "0"])
check("只有沒練完的候選時清楚停下來", c3.returncode != 0 and "沒有可以比較的候選" in (c3.stdout + c3.stderr))

# best.pt 的步數本來就可能比總步數少：「練完了沒」要看 last.pt（v2026-10-22 的錯誤：best 全被略過）
ckB = load_ckpt(ckd / "rA" / "best.pt", "cpu")
ckB["step"] = 20
torch.save(ckB, ckd / "rA" / "best.pt")
c4 = run(["src.choose_submission", "--data", str(dummy), "--ckpt-dir", str(ckd), "--out", str(tmp / "c4.json"),
          "--candidates", "rA", "rU", "--which", "last", "best", "--k", "2", "--tta", "d4",
          "--batch-games", "16", "--workers", "0"])
t4 = json.loads((tmp / "c4.json").read_text(encoding="utf-8"))["table"] if c4.returncode == 0 else []
check("best.pt 步數較少但實驗已練完：不會被略過", c4.returncode == 0 and {r["which"] for r in t4} == {"last", "best"},
      (c4.stdout + c4.stderr)[-500:])
check("last.pt 沒練完的實驗：best 也一起略過", "rU" not in {x for r in t4 for x in r["runs"]}, str(t4)[:300])

print("\n== k=0：每一手都用 ==")
from src.infer_utils import forward_logp, game_logp_syms, load_model  # noqa: E402
from src.packed_dataset import PackedGoGames as _PG, collate_varlen  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from src.go_board import STRIDE  # noqa: E402
modelA, _ = load_model(ckd / "rA" / "last.pt", torch.device("cpu"))
ds4 = _PG(dummy, k=4, train=False, seed=5).subset(np.arange(30), train=False, seed=5)
old = []
for planes, _, g in DataLoader(ds4, batch_size=8):
    b, k = planes.shape[0], planes.shape[1]
    old.append(forward_logp(modelA, planes.flatten(0, 1), torch.device("cpu"), "d4").view(b, k, -1).mean(1))
new = []
for planes, lengths, _, g in DataLoader(ds4, batch_size=8, collate_fn=collate_varlen):
    new.append(torch.stack(game_logp_syms(modelA, planes, lengths, torch.device("cpu"), range(8))).mean(0))
check("固定 k：新的推論路徑和原本完全一樣", torch.allclose(torch.cat(old), torch.cat(new), atol=1e-5))
ds0 = _PG(dummy, k=0, train=False, seed=5).subset(np.arange(12), train=False, seed=5)
# 假棋譜每盤一樣長，所以手動截成不同手數，確認「每盤手數不同 + 分段推論」的路徑
cuts = [3, 15, 7, 1, 12, 9, 15, 4, 6, 11, 2, 8]
items = [(ds0[i][0][:c], ds0[i][1], ds0[i][2]) for i, c in enumerate(cuts)]
want0 = torch.stack([forward_logp(modelA, it[0], torch.device("cpu"), "none").mean(0) for it in items])
got0 = []
for a_ in range(0, 12, 5):
    planes, lengths, _, _ = collate_varlen(items[a_:a_ + 5])
    got0.append(game_logp_syms(modelA, planes, lengths, torch.device("cpu"), [0], chunk=7)[0])
check("每盤手數不同（且分段推論）時，結果 = 逐盤取平均", torch.allclose(want0, torch.cat(got0), atol=1e-5))
lens = [ds0[i][0].shape[0] for i in range(12)]
g0 = int(ds0.idx[0])
mv0 = ds0.game_moves(g0)
check("k=0：取到的手數 = 這位玩家在這盤、第 10 手之後的所有手",
      lens[0] == int(((mv0[10:] // STRIDE + 1) == int(ds0.tcolor[g0])).sum()), f"{lens[0]}")
e0 = run(["src.eval_rank", "--data", str(dummy), "--ckpt", str(ckd / "rA" / "last.pt"), "--k", "2", "0",
          "--tta", "none", "--batch-games", "16", "--workers", "0", "--train-check", "--force"])
check("eval_rank --k 2 0 成功，表裡寫「k=全部」", e0.returncode == 0 and "k=全部" in e0.stdout, (e0.stdout + e0.stderr)[-400:])
check("過擬合檢查用最小的正 k（不是 0）", "訓練玩家 k=2" in e0.stdout, e0.stdout[-600:])
check("表二印出校準的進步±標準誤", "±" in e0.stdout, e0.stdout[-600:])
p0 = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ckd / "rA" / "last.pt"), "--out", str(tmp / "pk0.csv"),
          "--k", "0", "--tta", "d4", "--by-set", "--workers", "0", "--cache-dir", str(tmp / "pc0")])
check("predict_rank --k 0 成功", p0.returncode == 0 and "k=全部" in p0.stdout, (p0.stdout + p0.stderr)[-300:])
bad = run(["src.train_rank", "--ckpt", str(ckd / "rK0"), "--model", "policy", "--data", str(dummy), "--k", "0",
           "--steps", "4", "--workers", "0"])
check("訓練時 --k 0 會被擋下", bad.returncode != 0 and "只能用在推論" in (bad.stdout + bad.stderr))

print("\n== --init-seed：驗證玩家不變、模型不同，可以 ensemble ==")
tc = run(["src.train_rank", "--ckpt", str(ckd / "rC")] + common + ["--init-seed", "5"])
check("換 init-seed 訓練成功", tc.returncode == 0, (tc.stdout + tc.stderr)[-300:])
lb = [ln for ln in tb.stdout.splitlines() if ln.startswith("驗證集")]
lc = [ln for ln in tc.stdout.splitlines() if ln.startswith("驗證集")]
check("驗證玩家完全一樣", lb and lb == lc, f"{lb} {lc}")
sb, sc = load_ckpt(ckd / "rB" / "last.pt", "cpu")["model"], load_ckpt(ckd / "rC" / "last.pt", "cpu")["model"]
check("模型權重不同", any(not torch.equal(sb[k], sc[k]) for k in sb))
from src.run_registry import load as reg_load  # noqa: E402
reg = reg_load(ckd / "rB")
check("登記簿：設定雜湊不同（不會被當成重跑）", reg["rB"]["config_hash"] != reg["rC"]["config_hash"])
c5 = run(["src.choose_submission", "--data", str(dummy), "--ckpt-dir", str(ckd), "--out", str(tmp / "c5.json"),
          "--candidates", "rB+rC", "--k", "2", "--tta", "d4", "--batch-games", "16", "--workers", "0"])
check("rB + rC 可以 ensemble（驗證集切法相同）", c5.returncode == 0, (c5.stdout + c5.stderr)[-300:])

outs = {}
for tag, extra in [("plain", []), ("t1b0", ["--tau", "1", "--beta", "0"]), ("sharp", ["--tau", "1e4"])]:
    o = tmp / f"pred_{tag}.csv"
    pr = run(["src.predict_rank", "--data", str(dummy), "--ckpt", str(ckd / "rA" / "last.pt"), "--out", str(o),
              "--k", "4", "--tta", "none", "--by-set", "--workers", "0"] + extra)
    check(f"predict_rank（{tag}）成功", pr.returncode == 0, (pr.stdout + pr.stderr)[-300:])
    outs[tag] = list(csv.reader(o.open(encoding="utf-8")))
check("--tau 1 --beta 0 和不加參數的答案完全相同", outs["plain"] == outs["t1b0"])
check("印出聚合參數", "聚合 τ=1 β=0" in pr.stdout or "聚合 τ=10000 β=0" in pr.stdout, pr.stdout[-200:])
cache = list((tmp / ".predcache").glob("logp_*.npz"))
check("改 τ、β 不會重新推論（同一份快取）", len(cache) == 1, str(cache))
z = np.load(cache[0])
from src.packed_dataset import PackedGoGames  # noqa: E402
from src.rank_metric import LEVEL_ORDER  # noqa: E402
ds = PackedGoGames(dummy, k=4)
acc = collections.defaultdict(list)
for row, g in zip(z["logp"], z["gidx"]):
    acc[int(ds.set_id[g])].append(row)
want = {ds.set_keys[s] if s < len(ds.set_keys) else str(s): LEVEL_ORDER[int(np.mean(acc[s], 0).argmax())]
        for s in acc}
got = {r[0]: r[1] for r in outs["sharp"][1:]}
check("τ 很大時答案 = 平均 log 機率最大的等級", got == want)
check("submission 欄位不變", outs["sharp"][0] == ["question_id", "pred_rank"])

print("\n== v2026-11-04c：官方測試題沒有讓子棋 → choose 的驗證也拿掉讓子棋 ==")
dhd = tmp / "dummy_hd"
shutil.copytree(dummy, dhd)
hd = np.zeros(len(np.load(dhd / "labels.npy")), np.int8)
hd[::4] = 3                                   # 四分之一標成讓 3 子
np.save(dhd / "hd.npy", hd)
from src.packed_dataset import split_by_player_stratified as _split  # noqa: E402
_b = _PG(dhd, k=2)
_tr = load_ckpt(ckd / "rA" / "last.pt", "cpu").get("args", {})
_, _vi = _split(_b.set_id, _b.labels, int(_tr.get("val_players_per_rank", 20)),
                int(_tr.get("val_games_per_player", 30)), seed=int(_tr.get("seed", 0)))
n_drop = int((hd[_vi] >= 2).sum())
c5 = run(["src.choose_submission", "--data", str(dhd), "--ckpt-dir", str(ckd), "--out", str(tmp / "c5.json"),
          "--candidates", "rA", "--k", "2", "--tta", "d4", "--batch-games", "16", "--workers", "0"])
ch5 = json.loads((tmp / "c5.json").read_text(encoding="utf-8")) if c5.returncode == 0 else {}
check("預設拿掉驗證玩家的讓子棋，並印出拿掉幾盤",
      c5.returncode == 0 and n_drop > 0 and f"拿掉這 {n_drop} 盤，剩 {len(_vi) - n_drop} 盤" in c5.stdout
      and ch5.get("val_without_hd2") is True, (c5.stdout + c5.stderr)[-500:])
c6 = run(["src.choose_submission", "--data", str(dhd), "--ckpt-dir", str(ckd), "--out", str(tmp / "c6.json"),
          "--candidates", "rA", "--k", "2", "--tta", "d4", "--batch-games", "16", "--workers", "0",
          "--keep-handicap-games"])
ch6 = json.loads((tmp / "c6.json").read_text(encoding="utf-8")) if c6.returncode == 0 else {}
check("--keep-handicap-games 保留讓子棋（和拿掉時分數不同）",
      c6.returncode == 0 and "拿掉" not in c6.stdout and ch6.get("val_without_hd2") is False
      and ch6.get("score_bayes") != ch5.get("score_bayes"),
      f"rc={c6.returncode} v={ch6.get('val_without_hd2')} s5={ch5.get('score_bayes')} s6={ch6.get('score_bayes')} "
      + c6.stdout[-200:])
shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)
