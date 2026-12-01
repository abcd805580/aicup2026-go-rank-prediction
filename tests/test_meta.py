"""階段 A：GoRankPolicyNet.details、src.move_features（每一手的細節 → 每盤特徵）。

    python -m tests.test_meta
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.move_features import build_features, feature_names, side_block  # noqa: E402
from src.rank_model import GoRankPolicyNet  # noqa: E402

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


print("== GoRankPolicyNet.details ==")
torch.manual_seed(0)
m = GoRankPolicyNet(ch=16, blocks=1).eval()
torch.nn.init.normal_(m.policy.weight, std=0.5)
x = torch.zeros(6, 18, 19, 19)
x[:, 2] = 1.0                                   # 全部是空點
for i in range(6):
    x[i, 11, i, i] = 1.0                        # 這一手
    x[i, 2, i, i] = 1.0
x[:, 2, 0, 5] = 0.0                             # 一個不是空點的位置
with torch.no_grad():
    logits, lik = m(x, return_lik=True)
    d = m.details(x)
check("details 的 logits / lik 和 forward 一樣", torch.allclose(d["logits"], logits) and torch.allclose(d["lik"], lik))
check("top1 只有 0 或 1", bool(((d["top1"] == 0) | (d["top1"] == 1)).all()))
pol = m.policy(m.trunk(m.stem(x.clone().index_fill_(1, torch.tensor([11]), 0.0)))).float().flatten(2)
pol = pol.masked_fill(~(x[:, 2].flatten(1) > 0.5)[:, None, :], -1e9)
lp = F.log_softmax(pol, -1)
ent = -(lp.exp() * lp.masked_fill(~(x[:, 2].flatten(1) > 0.5)[:, None, :], 0)).sum(-1)
check("熵和手算的一樣、不超過 ln(空點數)", torch.allclose(d["ent"], ent, atol=1e-5)
      and bool((d["ent"] <= np.log(360) + 1e-4).all()))
top = (pol.argmax(-1) == x[:, 11].flatten(1).argmax(1)[:, None]).float()
check("top1 和手算的一樣", torch.equal(d["top1"], top))

print("\n== 每盤特徵 ==")
rng = np.random.default_rng(0)
lens = np.array([5, 0, 70, 200])
st = np.concatenate([[0], np.cumsum(lens)[:-1]])
T = lens.sum()
mv = {"lp": rng.normal(-2.3, .1, (T, 10)), "lik": rng.normal(-4, 1, (T, 10)), "top1": rng.random((T, 10)),
      "ent": rng.random((T, 10)) * 5, "ply": np.concatenate([np.arange(10, 10 + n) for n in lens]).astype(np.int16),
      "starts": st, "lengths": lens}
B = side_block(mv, st, lens)
check("每一方 92 維", B.shape == (4, 92))
check("沒有手的盤全是 0、沒有 NaN", np.all(B[1] == 0) and np.isfinite(B).all())
g = 2
lik = mv["lik"][st[g]:st[g] + lens[g]]
likc = lik - lik.mean(1, keepdims=True)
check("lp 平均 / likc 平均", np.allclose(B[g, :10], mv["lp"][st[g]:st[g] + lens[g]].mean(0), atol=1e-5)
      and np.allclose(B[g, 10:20], likc.mean(0), atol=1e-5))
ply = mv["ply"][st[g]:st[g] + lens[g]]
check("開局那一段 = 第 60 手以前", np.allclose(B[g, 20:30], likc[ply < 60].mean(0), atol=1e-5))
check("短的盤沒有收官：用全盤平均補", np.allclose(B[0, 40:50], B[0, 10:20]))
check("best = 各等級 lik 最高的比例", np.isclose(B[g, 60:70].sum(), 1.0)
      and np.allclose(B[g, 60:70], np.bincount(lik.argmax(1), minlength=10) / lens[g]))
X = build_features({"target": mv, "opponent": mv}, np.array([0, 1, 0, 1]), np.array([1, 1, 2, 2]))
check("雙方 + 讓先 + 執色 = 186 維，和名稱一致", X.shape == (4, 186) and len(feature_names()) == 186
      and X[1, -2] == 1 and X[2, -1] == 0)

print("\n== src.move_features 端到端 ==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_meta_"))
data = tmp / "dummy"
r = run(["src.make_fake_games", "--out", str(data), "--games", "300", "--players", "30", "--moves", "40"])
check("假資料", r.returncode == 0, r.stderr[-300:])
ckd = tmp / "ckpt"
tr = run(["src.train_rank", "--data", str(data), "--ckpt", str(ckd / "rA"), "--model", "policy", "--k", "2",
          "--batch-games", "16", "--ch", "16", "--blocks", "1", "--eval-every", "30", "--save-every", "30",
          "--log-every", "30", "--workers", "0", "--warmup", "5", "--val-players-per-rank", "2", "--steps", "30"])
check("訓練一個小模型", tr.returncode == 0, tr.stderr[-300:])
ck = ckd / "rA" / "last.pt"
ev = run(["src.opponent_eval", "--data", str(data), "--ckpt", str(ck), "--out", str(tmp / "opp"),
          "--batch-games", "16", "--workers", "0"])
check("opponent_eval（核對用的快取）", ev.returncode == 0, (ev.stdout + ev.stderr)[-300:])
out = tmp / "meta"
mf = run(["src.move_features", "--data", str(data), "--ckpt", str(ck), "--out", str(out), "--split", "val",
          "--check-cache", str(tmp / "opp" / "lp_target__rA.npz"), "--batch-games", "16", "--workers", "0"])
check("move_features --split val 跑完、和 opponent_eval 一致", mf.returncode == 0 and "（一致）" in mf.stdout,
      (mf.stdout + mf.stderr)[-500:])
if mf.returncode == 0:
    z = np.load(out / "feats_val__rA.npz")
    zo = np.load(tmp / "opp" / "lp_opponent__rA.npz")
    check("特徵檔的盤、標籤、玩家、seed", z["X"].shape == (len(z["games"]), 186) and np.array_equal(z["games"], zo["games"])
          and int(z["seed"]) == 0 and len(z["y"]) == len(z["player"]))
    check("對手那一方的每盤平均也和 opponent_eval 一致", np.abs(z["lp_opponent"] - zo["logp"]).max() < 0.02,
          f"{np.abs(z['lp_opponent'] - zo['logp']).max()}")
    mvz = np.load(out / "moves_val_target__rA.npz")
    tc = np.load(data / "target_color.npy")
    mvd = np.load(data / "moves.npy"); off = np.load(data / "offsets.npy")
    g0, n0 = int(mvz["games"][0]), int(mvz["lengths"][0])
    cols = mvd[off[g0] + mvz["ply"][:n0]] // 362 + 1
    check("目標玩家那一方取到的都是目標玩家的手", np.all(cols == tc[g0]))
    mvo = np.load(out / "moves_val_opponent__rA.npz")
    n1 = int(mvo["lengths"][0])
    cols = mvd[off[g0] + mvo["ply"][:n1]] // 362 + 1
    check("對手那一方取到的都是對手的手", np.all(cols == 3 - tc[g0]))
    mf2 = run(["src.move_features", "--data", str(data), "--ckpt", str(ck), "--out", str(out), "--split", "val",
               "--batch-games", "16", "--workers", "0"])
    check("重跑直接用快取", mf2.returncode == 0 and mf2.stdout.count("用快取") == 2, mf2.stdout[-300:])
mfa = run(["src.move_features", "--data", str(data), "--ckpt", str(ck), "--out", str(out), "--split", "all",
           "--tag", "all", "--batch-games", "16", "--workers", "0"])
check("move_features --split all 跑完", mfa.returncode == 0, (mfa.stdout + mfa.stderr)[-300:])
if mfa.returncode == 0:
    z = np.load(out / "feats_all__rA.npz")
    check("--split all：每一盤都有", len(z["games"]) == len(np.load(data / "labels.npy")) and int(z["seed"]) == -1)

print("\n== 4 向 + 另一半 = 8 向（v2026-11-18：--sym-set、--merge-tags）==")
if mf.returncode == 0:
    base_args = ["src.move_features", "--data", str(data), "--ckpt", str(ck), "--out", str(out), "--split", "val",
                 "--batch-games", "16", "--workers", "0"]
    s4 = run(base_args + ["--syms", "4", "--tag", "s4"])
    s4c = run(base_args + ["--sym-set", "1,3,4,6", "--tag", "s4c"])
    check("--syms 4 與 --sym-set 1,3,4,6 跑完", s4.returncode == 0 and s4c.returncode == 0, (s4.stderr + s4c.stderr)[-300:])
    mvc = np.load(out / "moves_s4c_target__rA.npz")
    check("每一手原始檔記下用了哪幾種轉法", list(mvc["sym_set"]) == [1, 3, 4, 6])
    mg = run(base_args + ["--syms", "4", "--merge-tags", "s4", "s4c", "--tag", "s8m"])
    check("--merge-tags 合併跑完（不用 GPU）", mg.returncode == 0 and "→ 8 向" in mg.stdout, (mg.stdout + mg.stderr)[-400:])
    if mg.returncode == 0:
        m8, mm_ = np.load(out / "moves_val_target__rA.npz"), np.load(out / "moves_s8m_target__rA.npz")
        dmax = max(float(np.abs(m8[k].astype(np.float32) - mm_[k].astype(np.float32)).max()) for k in ("lp", "lik", "top1", "ent"))
        check("合併後每一手的 lp/lik/top1/ent = 直接算 8 向（float16 誤差內）", dmax < 2e-2, f"{dmax}")
        z8, zm = np.load(out / "feats_val__rA.npz"), np.load(out / "feats_s8m__rA.npz")
        keep = np.array(["_best_" not in str(n) for n in z8["names"]])      # best = argmax，未訓練的小模型各等級幾乎一樣，float16 會翻轉
        check("合併後的每盤特徵 = 直接算 8 向（best 以外，float16 誤差內）", np.array_equal(z8["games"], zm["games"])
              and np.abs(z8["X"][:, keep] - zm["X"][:, keep]).max() < 5e-3, f"{np.abs(z8['X'][:, keep] - zm['X'][:, keep]).max()}")
    ov = run(base_args + ["--syms", "4", "--merge-tags", "s4", "s8m", "--tag", "bad"])
    check("轉法重疊的合併擋下來", ov.returncode != 0 and "重疊" in (ov.stdout + ov.stderr))
    nt = run(base_args + ["--syms", "4", "--merge-tags", "s4", "s4c"])
    check("合併沒給新的 --tag 擋下來", nt.returncode != 0 and "--tag" in (nt.stdout + nt.stderr))
    wr = run(base_args + ["--syms", "8", "--tag", "s4c"])
    check("快取的轉法和這次要的不同：擋下來（不會默默用錯）", wr.returncode != 0 and "換一個 --tag" in (wr.stdout + wr.stderr))

print("\n== 訓練玩家抽樣 + 等級共用權重（v2026-11-06b）==")
mt = run(["src.move_features", "--data", str(data), "--ckpt", str(ck), "--out", str(out), "--split", "train-sample",
          "--players-per-rank", "1", "--games-per-player", "10", "--batch-games", "16", "--workers", "0"])
check("move_features --split train-sample 跑完", mt.returncode == 0 and "訓練玩家抽樣" in mt.stdout,
      (mt.stdout + mt.stderr)[-400:])
if mt.returncode == 0:
    zt = np.load(out / "feats_train-sample__rA.npz")
    zv = np.load(out / "feats_val__rA.npz")
    check("抽到的玩家不含驗證玩家", not np.isin(zt["player"], zv["player"]).any() and len(zt["y"]) > 0)
    sid_all = np.load(data / "set_id.npy")
    check("每位玩家最多 10 盤", np.bincount(zt["player"]).max() <= 10)
    sub = tmp / "sub_meta.csv"
    m1 = run(["src.meta_tied", "--fit", str(out / "feats_train-sample__rA.npz"), "--eval", str(out / "feats_val__rA.npz"),
              "--out", str(tmp / "mt"), "--test", str(out / "feats_all__rA.npz"), "--submission", str(sub),
              "--write-anyway", "--fit-questions", "10"])
    check("meta_tied 跑完並寫出結果", m1.returncode == 0 and "用 --fit 挑到" in m1.stdout
          and (tmp / "mt" / "meta_tied_choice.json").exists(), (m1.stdout + m1.stderr)[-500:])
    if m1.returncode == 0:
        import csv as _csv
        rows = list(_csv.reader(sub.open(encoding="utf-8")))
        nq = len(np.unique(np.load(out / "feats_all__rA.npz")["player"]))
        check("submission：表頭 + 每題一列、等級合法", rows[0] == ["question_id", "pred_rank"] and len(rows) == nq + 1
              and all(r[1] in ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D") for r in rows[1:]),
              f"{len(rows)} vs {nq}")
        import json as _json
        js = _json.loads((tmp / "mt" / "meta_tied_choice.json").read_text(encoding="utf-8"))
        check("6 組特徵 × 2 個 β × 2 個 L2 = 24 列", len(js["rows"]) == 24 and js["best"] == js["rows"][0])
        # 「lp」那一組 = 只用雙方的 lp：w_t·lt + w_o·lo，就是 a 與 τ 的另一種寫法
        lp_row = [r for r in js["rows"] if r["variant"] == "lp"][0]
        check("lp 組只有兩個權重", set(lp_row["weights"]) == {"t_lp", "o_lp"})

print("\n== 階段 B：保留玩家（v2026-11-07）==")
from src.packed_dataset import holdout_split, split_by_player_stratified  # noqa: E402

sid_all = np.load(data / "set_id.npy")
lab_all = np.load(data / "labels.npy")
_, va0 = split_by_player_stratified(sid_all, lab_all, 2, 30, seed=0)
hp, hidx = holdout_split(sid_all, lab_all, va0, 1, 10, seed=1001)
left = {int(lab_all[sid_all == p][0]) for p in np.unique(sid_all) if not np.isin(p, sid_all[va0])}
check("holdout_split：還有玩家的等級各 1 位、不含驗證玩家、每人最多 10 盤",
      hp.size == len(left) and sorted(int(lab_all[sid_all == p][0]) for p in hp) == sorted(left)
      and not np.isin(hp, sid_all[va0]).any()
      and np.array_equal(np.unique(sid_all[hidx]), hp) and np.bincount(sid_all[hidx]).max() <= 10)
hp2, _ = holdout_split(sid_all, lab_all, va0, 1, 10, seed=1001)
check("holdout_split：同一個 seed 結果一樣", np.array_equal(hp, hp2))
common_tr = ["--model", "policy", "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
             "--eval-every", "30", "--save-every", "30", "--log-every", "30", "--workers", "0", "--warmup", "5",
             "--val-players-per-rank", "2", "--steps", "30"]
trb = run(["src.train_rank", "--data", str(data), "--ckpt", str(ckd / "rB"), "--holdout-per-rank", "1",
           "--holdout-games-per-player", "10", *common_tr])
check("訓練保留玩家的小模型（rB）", trb.returncode == 0 and "保留玩家" in trb.stdout, (trb.stdout + trb.stderr)[-400:])
ckb = ckd / "rB" / "last.pt"
if trb.returncode == 0:
    import json as _json
    cfgb = _json.loads((ckd / "rB" / "config.json").read_text(encoding="utf-8"))
    n_tr = int(trb.stdout.split("train ")[1].split(" 盤")[0])
    n_tr_a = int(tr.stdout.split("train ")[1].split(" 盤")[0])
    check("rB：保留玩家的盤全部不訓練（訓練盤數 = rA − 保留玩家的全部盤）",
          cfgb["holdout_players"] == hp.size and n_tr == n_tr_a - int(np.isin(sid_all, hp).sum())
          and cfgb["holdout_games"] == int(np.isin(sid_all, hp).sum()), f"{n_tr} {n_tr_a} {cfgb.get('holdout_games')}")
    bad = run(["src.train_rank", "--data", str(data), "--ckpt", str(ckd / "rB"), *common_tr])
    check("rB 續訓時拿掉 --holdout-per-rank 會被擋", bad.returncode != 0 and "holdout_per_rank" in (bad.stdout + bad.stderr),
          (bad.stdout + bad.stderr)[-300:])
    leg = run(["src.train_rank", "--data", str(data), "--ckpt", str(ckd / "rA"), *common_tr])
    check("舊 run（rA，沒有保留玩家）用新程式續訓不受影響", leg.returncode == 0 and "已經練完" in leg.stdout,
          (leg.stdout + leg.stderr)[-300:])
    leak = run(["src.train_rank", "--data", str(data), "--ckpt", str(ckd / "rC"), "--holdout-per-rank", "1",
                "--init-from", str(ck), *common_tr])
    check("--init-from 沒保留同一批玩家的模型會被擋", leak.returncode != 0 and "看過" in (leak.stdout + leak.stderr),
          (leak.stdout + leak.stderr)[-300:])
    mh = run(["src.move_features", "--data", str(data), "--ckpt", str(ckb), "--out", str(out), "--split", "holdout",
              "--batch-games", "16", "--workers", "0"])
    check("move_features --split holdout 跑完", mh.returncode == 0 and "保留玩家" in mh.stdout, (mh.stdout + mh.stderr)[-400:])
    nh = run(["src.move_features", "--data", str(data), "--ckpt", str(ck), "--out", str(out), "--split", "holdout",
              "--batch-games", "16", "--workers", "0"])
    check("沒有保留玩家的模型不能用 --split holdout", nh.returncode != 0 and "沒有保留玩家" in (nh.stdout + nh.stderr))
    for sp in (["--split", "val"], ["--split", "all", "--tag", "all"]):
        r_ = run(["src.move_features", "--data", str(data), "--ckpt", str(ckb), "--out", str(out), *sp,
                  "--batch-games", "16", "--workers", "0"])
        check(f"rB move_features {sp[1]}", r_.returncode == 0, (r_.stdout + r_.stderr)[-300:])
    if mh.returncode == 0:
        zh = np.load(out / "feats_holdout__rB.npz")
        zvb = np.load(out / "feats_val__rB.npz")
        check("保留玩家的特徵：就是 holdout_split 的那幾位、不含驗證玩家",
              np.array_equal(np.unique(zh["player"]), hp) and not np.isin(zh["player"], zvb["player"]).any())
        check("rB 和 rA 的驗證盤一樣（才能配對比較）", np.array_equal(zvb["games"], np.load(out / "feats_val__rA.npz")["games"]))
        sub2 = tmp / "sub_meta_b.csv"
        args_b = ["src.meta_tied", "--fit", str(out / "feats_holdout__rB.npz"), "--eval", str(out / "feats_val__rB.npz"),
                  "--out", str(tmp / "mtB"), "--fit-questions", "10",
                  "--eval-alt", str(out / "feats_val__rA.npz"),
                  "--test", str(out / "feats_all__rB.npz"), "--test-alt", str(out / "feats_all__rA.npz"),
                  "--current", str(tmp / "mt" / "meta_tied_choice.json"), "--current-eval", str(out / "feats_val__rA.npz"),
                  "--submission", str(sub2), "--write-anyway"]
        m2 = run(args_b)
        check("meta_tied 階段 B（--eval-alt、--current）跑完", m2.returncode == 0 and "誠實比較" in m2.stdout
              and "比目前交的" in m2.stdout, (m2.stdout + m2.stderr)[-600:])
        if m2.returncode == 0:
            js2 = _json.loads((tmp / "mtB" / "meta_tied_choice.json").read_text(encoding="utf-8"))
            check("結果檔：兩個模型都有分數與「比目前交的」、pick 是其中一個",
                  set(js2["models"]) == {"own", "alt"} and js2["pick"] in ("own", "alt")
                  and all("gain_vs_current" in v for v in js2["models"].values())
                  and js2["current_score"] is not None and len(js2["rows"]) == 24 and "eval_alt" in js2["rows"][0])
            js1 = _json.loads((tmp / "mt" / "meta_tied_choice.json").read_text(encoding="utf-8"))
            # 目前交的那一份在驗證盤上的分數，要和它自己的結果檔一樣（同一組題目、同一組權重）
            check("「目前交的」重算的分數和它自己的結果檔一致", abs(js2["current_score"] - js1["best"]["eval"]) < 1e-9,
                  f"{js2['current_score']} vs {js1['best']['eval']}")
            rows2 = list(_csv.reader(sub2.open(encoding="utf-8")))
            check("階段 B 的 submission：每題一列", len(rows2) == nq + 1 and rows2[0] == ["question_id", "pred_rank"])
            sub_own = tmp / "sub_own.csv"
            write_args = dict(js2["best"])
            from src.meta_tied import write_submission  # noqa: E402
            write_submission([out / ("feats_all__rA.npz" if js2["pick"] == "alt" else "feats_all__rB.npz")],
                             write_args, js2["channels"], js2["std"], sub_own)
            check("submission 用的是挑到的那個模型的測試特徵", sub_own.read_text() == sub2.read_text())
        m3 = run(["src.meta_tied", "--fit", str(out / "feats_val__rB.npz"), "--eval", str(out / "feats_val__rB.npz"),
                  "--out", str(tmp / "mtX"), "--fit-questions", "10"])
        check("--fit 和 --eval 有同一位玩家會被擋", m3.returncode != 0 and "同一位玩家" in (m3.stdout + m3.stderr))
        m4 = run(["src.meta_tied", "--fit", str(out / "feats_holdout__rB.npz"), "--eval", str(out / "feats_val__rB.npz"),
                  "--out", str(tmp / "mtX"), "--fit-questions", "10", "--eval-alt", str(out / "feats_all__rA.npz")])
        check("--eval-alt 的盤和 --eval 不同會被擋", m4.returncode != 0 and "--eval-alt" in (m4.stdout + m4.stderr))

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for x_ in fail:
        print("  -", x_)
    sys.exit(1)
