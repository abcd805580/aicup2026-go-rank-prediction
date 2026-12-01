"""src.meta_matchmaking 的測試：假的特徵檔（目標自己的落子有整個人共用的偏移、對手每盤獨立、讓先時對手差一級）。

  python3 tests/test_matchmaking.py
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta_matchmaking import (MatchmakingModel, fit_model, logits, main as mm_main, model_from_params, pack,  # noqa: E402
                                  per_game, player_folds, sub)
from src.meta_tied import BASES  # noqa: E402

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


NAMES = [n for s in "to" for n in [f"{s}_{b}_{k}" for b in BASES for k in range(10)] + [f"{s}_lik_all", f"{s}_log_n"]] + ["hd1", "black"]
COL = {n: i for i, n in enumerate(NAMES)}
CN = [f"{s}_{b}" for s in "to" for b in BASES]


def fake_feats(path: Path, n_players: int, games: int, rng, first_player=0, keys=None, own_bias=1.0, delta=1.0, hd_rate=0.4,
               noise_t=0.7, noise_o=1.2, p_out=0.0):
    """目標：看起來的等級 = r + b_p（整個人共用）+ 每盤雜訊；對手：r + 讓先挪移 + 每盤雜訊（每盤獨立）。
    讓先時目標執黑 → 對手強 delta 級。每位玩家的棋同一種執色（和測試題一樣）。"""
    lab = np.arange(n_players) % 10
    b = rng.normal(size=n_players) * own_bias
    black_p = rng.random(n_players) < 0.5
    y = np.repeat(lab, games)
    player = np.repeat(np.arange(n_players) + first_player, games)
    hd = (rng.random(len(y)) < hd_rate).astype(float)
    black = np.repeat(black_p, games).astype(float)
    sgn = np.where(black > 0.5, 1.0, -1.0) * hd
    X = (rng.normal(size=(len(y), len(NAMES))) * 0.1).astype(np.float64)
    t_seen = y + np.repeat(b, games) + rng.normal(size=len(y)) * noise_t
    o_seen = y + delta * sgn + rng.normal(size=len(y)) * noise_o
    if p_out > 0:                                       # 對手證據重尾：有 p_out 的盤對手和目標無關
        out = rng.random(len(y)) < p_out
        o_seen[out] = rng.uniform(0, 9, out.sum())
    for k in range(10):
        X[:, COL[f"t_lp_{k}"]] = -0.5 * (k - t_seen) ** 2
        X[:, COL[f"o_lp_{k}"]] = -0.5 * (k - o_seen) ** 2
    X[:, COL["hd1"]] = hd
    X[:, COL["black"]] = black
    np.savez(path, X=X.astype(np.float32), names=np.array(NAMES), y=y, player=player,
             games=np.arange(len(y)) + first_player * 1000, seed=np.int64(0),
             set_keys=np.array(keys if keys is not None else [f"q{i}" for i in range(n_players + first_player)]))


def choice(path: Path, weights: dict, beta=0.0):
    path.write_text(json.dumps({"best": {"weights": weights, "beta": beta}, "std": [1.0] * len(CN), "channels": CN}),
                    encoding="utf-8")


print("== 每盤的證據（per_game）==")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    fake_feats(td / "a.npz", 40, 10, np.random.default_rng(1))
    choice(td / "c.json", {"t_lp": 2.0, "o_lp": 3.0})
    z = np.load(td / "a.npz")
    ch = json.loads((td / "c.json").read_text())
    T, O, hd = per_game(z, ch)
    X = z["X"].astype(np.float64)
    tl = X[:, [COL[f"t_lp_{k}"] for k in range(10)]]
    check("T = 2 × 目標 lp（每盤先減掉 10 級平均）", np.allclose(T, 2 * (tl - tl.mean(1, keepdims=True)), atol=1e-5))
    ol = X[:, [COL[f"o_lp_{k}"] for k in range(10)]]
    check("O = 3 × 對手 lp（同上）", np.allclose(O, 3 * (ol - ol.mean(1, keepdims=True)), atol=1e-5))
    exp_hd = X[:, COL["hd1"]] * np.where(X[:, COL["black"]] > 0.5, 1, -1)
    check("hd：讓先且執黑 +1、讓先且執白 −1、互先 0", np.array_equal(hd, exp_hd) and set(np.unique(hd)) <= {-1.0, 0.0, 1.0})
    choice(td / "only_t.json", {"t_lp": 1.0})
    try:
        per_game(z, json.loads((td / "only_t.json").read_text()))
        check("權重只有目標的通道 → 擋下", False)
    except SystemExit:
        check("權重只有目標的通道 → 擋下", True)

print("== 模型本身 ==")
rng = np.random.default_rng(2)
G = 30
T = rng.normal(size=(G, 10)); O = rng.normal(size=(G, 10)); H = rng.choice([-1.0, 0.0, 1.0], size=G)
qs = [np.arange(0, 5), np.arange(5, 15), np.arange(15, 30), np.arange(3, 23)]
data = pack(T, O, H, qs)
m = MatchmakingModel()
L = logits(m, data)
check("輸出是 log 機率（每題 logsumexp = 0）", np.allclose(np.log(np.exp(L).sum(1)), 0, atol=1e-10))
m0 = MatchmakingModel(hier=False, mm=False)
L0 = logits(m0, data)
ref = np.stack([T[q].sum(0) + O[q].sum(0) for q in qs])
ref = ref - np.log(np.exp(ref - ref.max(1, keepdims=True)).sum(1, keepdims=True)) - ref.max(1, keepdims=True)
check("不用階層、不用配對核 = 兩邊直接相加再 softmax", np.allclose(L0, ref, atol=1e-9))
A = data[3].to_dense().numpy()
check("同一盤出現在兩題裡：兩題各算一次", A[1, 7] == 1 and A[3, 7] == 1 and A[0, 7] == 0)
check("題目×盤的矩陣列和 = 每題盤數", np.array_equal(A.sum(1), [len(q) for q in qs]) and A.max() == 1)
d2 = sub(data, [1, 3])
check("sub 取到對的題目", np.allclose(logits(m, d2), L[[1, 3]]))

# 讓先方向：對手證據指向 6 級；目標執黑（對手比較強）→ 推目標往低；執白 → 往高
lv = np.arange(10.0)
Op = (-0.5 * (lv - 6) ** 2)[None, :]
Tz = np.zeros((1, 10))
mm = MatchmakingModel(hier=False)
with torch.no_grad():
    mm.delta_dan.fill_(1.0); mm.delta_kyu.fill_(1.0 / 3)
mean = {}
for h in (-1.0, 0.0, 1.0):
    Lq = logits(mm, pack(Tz, Op, np.array([h]), [np.array([0])]))[0]
    mean[h] = float(np.exp(Lq) @ lv)
check("讓先執黑 → 期望等級比互先低；執白 → 比互先高", mean[1.0] < mean[0.0] < mean[-1.0], f"{mean}")
mm2 = MatchmakingModel(hier=False, hd=False)
L_a = logits(mm2, pack(Tz, Op, np.array([1.0]), [np.array([0])]))
L_b = logits(mm2, pack(Tz, Op, np.array([0.0]), [np.array([0])]))
check("hd=False 時讓先不影響結果", np.allclose(L_a, L_b))

# 自己的共用偏移：同樣的目標證據重複很多盤，階層版不會像直接相加那樣越來越尖
Tq = (-0.5 * (lv - 4) ** 2)[None, :]
ent = {}
for hier in (True, False):
    mh = MatchmakingModel(hier=hier, mm=False)
    with torch.no_grad():
        mh.log_tau_o.fill_(-30.0); mh.log_sigma_b.fill_(np.log(1.0))
    for n in (5, 50):
        Lq = logits(mh, pack(np.repeat(Tq, n, 0), np.zeros((n, 10)), np.zeros(n), [np.arange(n)]))[0]
        p = np.exp(Lq); ent[(hier, n)] = float(-(p * np.log(p + 1e-300)).sum())
check("沒有階層：50 盤比 5 盤尖很多（熵趨近 0）", ent[(False, 50)] < 1e-6 < ent[(False, 5)] + 1, f"{ent}")
check("有階層：50 盤的熵仍明顯大於 0（分不出 r 和 r+b）", ent[(True, 50)] > 0.3, f"{ent}")

print("== 在假資料上學參數 ==")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    from src.rank_metric import make_questions
    fake_feats(td / "h.npz", 400, 20, np.random.default_rng(3), own_bias=1.2, delta=1.0)
    choice(td / "c.json", {"t_lp": 1.0, "o_lp": 1.0})
    z = np.load(td / "h.npz")
    q, lab, pq = make_questions(z["player"], z["y"].astype(int), 10, "test", seed=1)
    d = pack(*per_game(z, json.loads((td / "c.json").read_text())), q)
    m1 = fit_model(d, lab, iters=150)
    m2 = fit_model(d, lab, iters=150)
    p1, p2 = m1.params(), m2.params()
    check("同樣資料學兩次，參數完全一樣", all(np.allclose(p1[k], p2[k]) for k in p1))
    check("學到的段位讓先挪移 > 0.4（模擬的是 1 級）", p1["delta_dan"] > 0.4, f"{p1['delta_dan']:.3f}")
    check("學到的共用偏移寬度 > 0.5 級（模擬的是 1.2）", p1["sigma_b"] > 0.5, f"{p1['sigma_b']:.3f}")
    # 共用偏移變小 → 學到的 σ_b 也變小
    fake_feats(td / "h0.npz", 400, 20, np.random.default_rng(3), own_bias=0.2, delta=1.0)
    z0 = np.load(td / "h0.npz")
    q0, lab0, _ = make_questions(z0["player"], z0["y"].astype(int), 10, "test", seed=1)
    p0 = fit_model(pack(*per_game(z0, json.loads((td / "c.json").read_text())), q0), lab0, iters=150).params()
    check("模擬的共用偏移小 → 學到的 σ_b 也比較小", p0["sigma_b"] < p1["sigma_b"], f"{p0['sigma_b']:.3f} vs {p1['sigma_b']:.3f}")
    fold = player_folds(pq, 5)
    check("按玩家分折：同一位玩家的題目都在同一折", all(len(np.unique(fold[pq == p])) == 1 for p in np.unique(pq)))

print("== 指令（main）==")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    fake_feats(td / "fit.npz", 300, 20, np.random.default_rng(10), first_player=0)
    fake_feats(td / "val.npz", 60, 20, np.random.default_rng(11), first_player=5000)
    keys = [f"pub_q_{i:04d}" for i in range(40)]
    fake_feats(td / "pub.npz", 40, 12, np.random.default_rng(12), keys=keys)
    keys2 = [f"priv_q_{i:04d}" for i in range(40)]
    fake_feats(td / "priv.npz", 40, 12, np.random.default_rng(13), keys=keys2)
    choice(td / "c.json", {"t_lp": 1.0, "o_lp": 1.0})
    choice(td / "base.json", {"t_lp": 1.0})            # 目前交的：只看目標自己
    base = ["--baseline-member", str(td / "base.json"), str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")]
    args = ["--fit-feats", str(td / "fit.npz"), "--fit-choice", str(td / "c.json"),
            "--feats", str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz"), *base,
            "--out", str(td / "out"), "--submission", str(td / "sub.csv")]
    mm_main(args)
    rec = json.loads((td / "out" / "mm_choice.json").read_text(encoding="utf-8"))
    check("mm_choice.json 有參數、平移、驗證分數", {"params", "shift", "eval", "worth_it", "fit_cv"} <= set(rec)
          and len(rec["shift"]["w"]) == 7)
    check("假資料上（目前交的只看目標）階層模型比較好、寫了 submission", rec["worth_it"] and (td / "sub.csv").exists(),
          f"{rec['eval']}")
    rows = list(csv.reader((td / "sub.csv").open(encoding="utf-8")))
    check("submission：表頭、80 題、public 在前、題號原樣", rows[0] == ["question_id", "pred_rank"] and len(rows) == 81
          and [r[0] for r in rows[1:]] == keys + keys2)
    # 門檻：要求的進步大到不可能 → 不寫
    (td / "sub2.csv").unlink(missing_ok=True)
    mm_main([*args[:-1], str(td / "sub2.csv"), "--min-gain", "5"])
    check("沒超過門檻 → 不寫 submission", not (td / "sub2.csv").exists())
    mm_main([*args[:-1], str(td / "sub2.csv"), "--min-gain", "5", "--write-anyway"])
    check("--write-anyway → 照樣寫", (td / "sub2.csv").exists())

    def blocked(name, argv):
        try:
            mm_main(argv)
            check(name, False)
        except SystemExit:
            check(name, True)
    no_base = ["--fit-feats", str(td / "fit.npz"), "--fit-choice", str(td / "c.json"),
               "--feats", str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz"), "--out", str(td / "out")]
    try:
        mm_main(no_base)
        check("沒給 --baseline-member → 擋下（說明要給目前交的）", False)
    except SystemExit as e:
        check("沒給 --baseline-member → 擋下（說明要給目前交的）", "baseline-member" in str(e.code), str(e.code))
    fake_feats(td / "val_overlap.npz", 60, 20, np.random.default_rng(11), first_player=0)
    blocked("保留玩家和驗證玩家重疊 → 擋下", [*args[:4], "--feats", str(td / "val_overlap.npz"), str(td / "pub.npz"), str(td / "priv.npz"),
                                    "--baseline-member", str(td / "base.json"), str(td / "val_overlap.npz"), str(td / "pub.npz"), str(td / "priv.npz"),
                                    "--out", str(td / "out")])
    fake_feats(td / "val_other.npz", 60, 20, np.random.default_rng(99), first_player=7000)
    blocked("目前交的成員的驗證特徵不是同一批盤 → 擋下", [*args[:4], "--feats", str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz"),
                                         "--baseline-member", str(td / "base.json"), str(td / "val_other.npz"), str(td / "pub.npz"), str(td / "priv.npz"),
                                         "--out", str(td / "out")])
    bs = td / "bs.json"
    bs.write_text(json.dumps({"members": ["a", "b"], "worth_it": True, "weights": [1, 1], "pick": {"scalars": ["t_top1"], "w": [0.1]}}))
    blocked("--baseline-shift 的成員數和 --baseline-member 不同 → 擋下", [*args, "--baseline-shift", str(bs)])

print("== 好幾個成員的證據、和上一次的階層模型比（v2026-11-16）==")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    fake_feats(td / "fit.npz", 300, 20, np.random.default_rng(10), first_player=0)
    fake_feats(td / "val.npz", 60, 20, np.random.default_rng(11), first_player=5000)
    keys = [f"pub_q_{i:04d}" for i in range(40)]
    keys2 = [f"priv_q_{i:04d}" for i in range(40)]
    fake_feats(td / "pub.npz", 40, 12, np.random.default_rng(12), keys=keys)
    fake_feats(td / "priv.npz", 40, 12, np.random.default_rng(13), keys=keys2)
    choice(td / "c.json", {"t_lp": 1.0, "o_lp": 1.0})
    choice(td / "base.json", {"t_lp": 1.0})
    ev = ["--evidence", str(td / "fit.npz"), str(td / "c.json"), str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")]
    base = ["--baseline-member", str(td / "base.json"), str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")]
    old = ["--fit-feats", str(td / "fit.npz"), "--fit-choice", str(td / "c.json"),
           "--feats", str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")]
    mm_main([*old, *base, "--out", str(td / "o1"), "--submission", str(td / "s1.csv"), "--write-anyway"])
    mm_main([*ev, *base, "--out", str(td / "o2"), "--submission", str(td / "s2.csv"), "--write-anyway"])
    check("--evidence 一個成員 = 舊寫法（submission 逐位元組相同）", (td / "s1.csv").read_bytes() == (td / "s2.csv").read_bytes())
    mm_main([*ev, *ev, *base, "--out", str(td / "o3"), "--submission", str(td / "s3.csv"), "--write-anyway"])
    check("同一個成員給兩次（平均不變）→ 答案一樣", (td / "s1.csv").read_bytes() == (td / "s3.csv").read_bytes())
    r1 = json.loads((td / "o1" / "mm_choice.json").read_text(encoding="utf-8"))
    check("mm_choice.json 記下證據來源", len(r1["evidence"]) == 1 and r1["evidence"][0][1] == str(td / "c.json"))
    mm_main([*ev, "--baseline-mm", str(td / "o1" / "mm_choice.json"), "--out", str(td / "o4"), "--submission", str(td / "s4.csv"),
             "--write-anyway"])
    r4 = json.loads((td / "o4" / "mm_choice.json").read_text(encoding="utf-8"))
    check("--baseline-mm 原樣重現上一次（同樣設定 → 進步 0、目前交的分數 = 上一次的分數）",
          abs(r4["eval"]["gain"]) < 1e-12 and abs(r4["eval"]["baseline"] - r1["eval"]["matchmaking"]) < 1e-12, f"{r4['eval']}")
    check("--baseline-mm：和上一次的答案完全一樣", (td / "s4.csv").read_bytes() == (td / "s1.csv").read_bytes())
    r_old = {k: v for k, v in r1.items() if k != "evidence"}          # v2026-11-15b 存的格式（Drive 上 mm_k02 那一份）
    r_old.update(fit_feats=str(td / "fit.npz"), fit_choice=str(td / "c.json"),
                 feats=[str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")])
    (td / "old_mm.json").write_text(json.dumps(r_old, ensure_ascii=False), encoding="utf-8")
    mm_main([*ev, "--baseline-mm", str(td / "old_mm.json"), "--out", str(td / "o6"), "--submission", str(td / "s6.csv"),
             "--write-anyway"])
    r6 = json.loads((td / "o6" / "mm_choice.json").read_text(encoding="utf-8"))
    check("--baseline-mm 吃 v2026-11-15b 的舊格式（沒有 evidence 欄）：照樣原樣重現",
          abs(r6["eval"]["gain"]) < 1e-12 and (td / "s6.csv").read_bytes() == (td / "s1.csv").read_bytes(), f"{r6['eval']}")
    zb = dict(np.load(td / "fit.npz"))                    # 同一批盤、另一個模型：證據加一點雜訊，讓先／執色不變
    Xb = zb["X"].astype(np.float64)
    for c in [COL[f"{s}_lp_{k}"] for s in "to" for k in range(10)]:
        Xb[:, c] += np.random.default_rng(20).normal(size=len(Xb)) * 0.3
    zb["X"] = Xb.astype(np.float32)
    np.savez(td / "fit_b.npz", **zb)
    choice(td / "c2.json", {"t_lp": 0.5, "o_lp": 2.0})
    ev2 = ["--evidence", str(td / "fit_b.npz"), str(td / "c2.json"), str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")]
    mm_main([*ev, *ev2, "--baseline-mm", str(td / "o1" / "mm_choice.json"), "--out", str(td / "o5")])
    r5 = json.loads((td / "o5" / "mm_choice.json").read_text(encoding="utf-8"))
    check("兩個不同成員：都記下來、照樣能比", len(r5["evidence"]) == 2 and "gain" in r5["eval"])

    def blocked2(name, argv, word=None):
        try:
            mm_main(argv)
            check(name, False)
        except SystemExit as e:
            check(name, word is None or word in str(e.code), str(e.code))
    blocked2("--baseline-member 和 --baseline-mm 都給 → 擋下", [*ev, *base, "--baseline-mm", str(td / "o1" / "mm_choice.json"), "--out", str(td / "x")],
             "其中一種")
    blocked2("舊寫法只給一半 → 擋下", ["--fit-feats", str(td / "fit.npz"), *base, "--out", str(td / "x")], "三個一起")
    blocked2("沒有任何證據 → 擋下", [*base, "--out", str(td / "x")], "--evidence")
    fake_feats(td / "fit_other.npz", 200, 20, np.random.default_rng(30), first_player=0)
    blocked2("成員的保留玩家特徵不是同一批盤 → 擋下",
             [*ev, "--evidence", str(td / "fit_other.npz"), str(td / "c.json"), str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz"),
              *base, "--out", str(td / "x")])

print("== 對手證據重尾（--robust，v2026-11-16b）==")
rng = np.random.default_rng(40)
G = 40
T = rng.normal(size=(G, 10)); O = rng.normal(size=(G, 10)) * 2; H = rng.choice([-1.0, 0.0, 1.0], size=G)
qs = [np.arange(0, 5), np.arange(5, 20), np.arange(20, 40), np.arange(2, 22)]
data = pack(T, O, H, qs)
mn = MatchmakingModel()
with torch.no_grad():
    for nm, v in (("log_tau_t", -0.5), ("log_tau_o", -0.3), ("log_sigma_b", 0.2), ("log_sigma_m", -0.4), ("delta_kyu", 0.3), ("delta_dan", 0.8)):
        getattr(mn, nm).fill_(v)
    mn.bias.copy_(torch.tensor(rng.normal(size=10) * 0.2))
mr = model_from_params({**mn.params(), "logit_eps_o": -40.0})
check("robust：參數照存、ε → 0 時和原本的模型一樣", mr.robust and np.allclose(logits(mr, data), logits(mn, data), atol=1e-9))
mr1 = model_from_params({**mn.params(), "logit_eps_o": 40.0})
mn0 = model_from_params({**mn.params(), "tau_o": float(np.exp(-60.0))})
check("robust：ε → 1 時對手的證據完全不算（= τ_o → 0）", np.allclose(logits(mr1, data), logits(mn0, data), atol=1e-8))
Lr = logits(model_from_params({**mn.params(), "logit_eps_o": -0.2}), data)
check("robust：輸出是 log 機率", np.allclose(np.log(np.exp(Lr).sum(1)), 0, atol=1e-10))
pr_ = {**mn.params(), "logit_eps_o": -0.2}
m_rt = model_from_params(model_from_params(pr_).params())
check("robust：params() → model_from_params 來回一樣", np.allclose(logits(m_rt, data), Lr, atol=1e-12) and "eps_o" in m_rt.params())
check("沒有 robust 的舊參數 → 舊模型（沒有 ε）", not model_from_params(mn.params()).robust and "eps_o" not in mn.params())

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    from src.rank_metric import make_questions
    choice(td / "c.json", {"t_lp": 1.0, "o_lp": 1.0})
    ch = json.loads((td / "c.json").read_text())
    res = {}
    for pout in (0.0, 0.5):
        fake_feats(td / "h.npz", 400, 20, np.random.default_rng(41), own_bias=1.2, delta=1.0, noise_o=0.6, p_out=pout)
        z = np.load(td / "h.npz")
        q, lab, _ = make_questions(z["player"], z["y"].astype(int), 10, "test", seed=1)
        d = pack(*per_game(z, ch), q)
        y = torch.tensor(lab)
        nll = {}
        for rb in (False, True):
            mm_ = fit_model(d, lab, robust=rb)
            with torch.no_grad():
                nll[rb] = float(torch.nn.functional.nll_loss(mm_(*d), y))
            if rb:
                res[pout] = (mm_.params()["eps_o"], nll)
    e0, n0 = res[0.0]
    e5, n5 = res[0.5]
    check("假資料：一半的盤對手和目標無關 → 學到的 ε 在 0.25～0.75", 0.25 < e5 < 0.75, f"{e5:.3f}")
    check("假資料：對手都正常 → 學到的 ε 很小（< 0.15）", e0 < 0.15, f"{e0:.3f}")
    check("假資料（重尾）：robust 的對數損失明顯比較好", n5[True] < n5[False] - 0.01, f"{n5}")

    fake_feats(td / "fit.npz", 300, 20, np.random.default_rng(50), first_player=0, noise_o=0.6, p_out=0.4)
    fake_feats(td / "val.npz", 60, 20, np.random.default_rng(51), first_player=5000, noise_o=0.6, p_out=0.4)
    keys = [f"pub_q_{i:04d}" for i in range(40)]
    keys2 = [f"priv_q_{i:04d}" for i in range(40)]
    fake_feats(td / "pub.npz", 40, 12, np.random.default_rng(52), keys=keys, noise_o=0.6, p_out=0.4)
    fake_feats(td / "priv.npz", 40, 12, np.random.default_rng(53), keys=keys2, noise_o=0.6, p_out=0.4)
    choice(td / "base.json", {"t_lp": 1.0})
    ev = ["--evidence", str(td / "fit.npz"), str(td / "c.json"), str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")]
    base = ["--baseline-member", str(td / "base.json"), str(td / "val.npz"), str(td / "pub.npz"), str(td / "priv.npz")]
    mm_main([*ev, *base, "--out", str(td / "o0"), "--submission", str(td / "s0.csv"), "--write-anyway"])
    mm_main([*ev, *base, "--robust", "--out", str(td / "o1"), "--submission", str(td / "s1.csv"), "--write-anyway"])
    r0 = json.loads((td / "o0" / "mm_choice.json").read_text(encoding="utf-8"))
    r1 = json.loads((td / "o1" / "mm_choice.json").read_text(encoding="utf-8"))
    check("--robust：mm_choice.json 記下 robust 與 ε", r1["robust"] is True and "eps_o" in r1["params"] and r0["robust"] is False
          and "eps_o" not in r0["params"])
    mm_main([*ev, "--robust", "--baseline-mm", str(td / "o1" / "mm_choice.json"), "--out", str(td / "o2"),
             "--submission", str(td / "s2.csv"), "--write-anyway"])
    r2 = json.loads((td / "o2" / "mm_choice.json").read_text(encoding="utf-8"))
    check("--baseline-mm 是 robust 的那一次：原樣重現（驗證進步 0、答案相同）",
          abs(r2["eval"]["gain"]) < 1e-12 and (td / "s2.csv").read_bytes() == (td / "s1.csv").read_bytes(), f"{r2['eval']}")
    check("--baseline-mm：保留玩家上也和上一次的設定比（同設定 → 進步 0）",
          r2["fit_cv"]["vs_baseline_mm"] is not None and abs(r2["fit_cv"]["vs_baseline_mm"]["gain"]) < 1e-12, f"{r2['fit_cv']}")
    mm_main([*ev, "--robust", "--baseline-mm", str(td / "o0" / "mm_choice.json"), "--out", str(td / "o3")])
    r3 = json.loads((td / "o3" / "mm_choice.json").read_text(encoding="utf-8"))
    check("假資料（重尾）：robust 比上一次（沒有 robust）在保留玩家上好",
          r3["fit_cv"]["vs_baseline_mm"]["gain"] > 0, f"{r3['fit_cv']['vs_baseline_mm']}")
    check("mm_choice.json 記下用的門檻", r3["min_gain"] == 0.005)

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    print("\n".join(fail))
    sys.exit(1)
