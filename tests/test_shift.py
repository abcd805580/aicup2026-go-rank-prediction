"""src.meta_shift 的測試：假的特徵檔（標籤越高、目標玩家的手越好猜）+ choice json。

  python3 tests/test_shift.py
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta_blend import blend, log_softmax, member_logits, test_questions  # noqa: E402
from src.meta_shift import CTR, SCALARS, VARIANTS, game_scalars, main as shift_main, question_scalars, shift_bases  # noqa: E402
from src.meta_strength import apply, cv_fit, fit_theta, nll_of  # noqa: E402
from src.meta_tied import BASES, score  # noqa: E402
from src.rank_metric import LEVEL_ORDER, bayes_decision, make_questions  # noqa: E402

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


def fake_feats(path: Path, n_players: int, games: int, rng, first_player=0, keys=None, signal=1.0, lik_scale=1.0, lik_off=0.0,
               bias=0.8):
    """模仿實際看到的現象：每位玩家的棋「看起來的等級」= 標籤 − bias × u（u 是這位玩家固定的偏差），
    t_lp 指向看起來的等級；t_lik_all = signal × u + 雜訊（目標玩家的手越好猜，標籤比看起來的高）。"""
    lab_p = np.arange(n_players) % 10
    u_p = rng.normal(size=n_players)
    y = np.repeat(lab_p, games)
    player = np.repeat(np.arange(n_players) + first_player, games)
    X = rng.normal(size=(len(y), len(NAMES))).astype(np.float32)
    seen = np.repeat(lab_p - bias * u_p, games) + rng.normal(size=len(y))
    for k in range(10):
        X[:, COL[f"t_lp_{k}"]] = (-0.5 * (k - seen) ** 2).astype(np.float32)
    lik = signal * np.repeat(u_p, games) + rng.normal(size=len(y))
    X[:, COL["t_lik_all"]] = (lik * lik_scale + lik_off).astype(np.float32)
    np.savez(path, X=X, names=np.array(NAMES), y=y, player=player, games=np.arange(len(y)) + first_player * 1000,
             seed=np.int64(0), set_keys=np.array(keys if keys is not None else [f"q{i}" for i in range(n_players + first_player)]))


def choice(path: Path, weights: dict, beta=0.0):
    cn = [f"{s}_{b}" for s in "to" for b in BASES]
    path.write_text(json.dumps({"best": {"weights": weights, "beta": beta}, "std": [1.0] * len(cn), "channels": cn}),
                    encoding="utf-8")


print("== 每盤的純量（game_scalars）==")
rng = np.random.default_rng(0)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    fake_feats(td / "a.npz", 30, 12, np.random.default_rng(1))
    z = np.load(td / "a.npz")
    G = game_scalars(z)
    X = z["X"].astype(np.float64)
    check("形狀 (盤, 7)、每一欄平均 0、標準差 1", G.shape == (360, len(SCALARS)) and np.allclose(G.mean(0), 0, atol=1e-9)
          and np.allclose(G.std(0), 1, atol=1e-6))
    raw = X[:, COL["t_lik_all"]]
    check("t_lik_all = 那一欄標準化", np.allclose(G[:, SCALARS.index("t_lik_all")], (raw - raw.mean()) / raw.std(), atol=1e-6))
    top = X[:, [COL[f"o_top1_{k}"] for k in range(10)]].mean(1)
    check("o_top1 = 10 個等級的平均再標準化", np.allclose(G[:, SCALARS.index("o_top1")], (top - top.mean()) / top.std(), atol=1e-6))
    ent = X[:, [COL[f"t_ent_{k}"] for k in range(10)]].mean(1)
    check("t_ent 同樣是 10 個等級的平均", np.allclose(G[:, SCALARS.index("t_ent")], (ent - ent.mean()) / ent.std(), atol=1e-6))

    def lvl(side):
        lp = X[:, [COL[f"{side}_lp_{k}"] for k in range(10)]]
        p = np.exp(lp - lp.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)) @ np.arange(10)
    d = lvl("t") - lvl("o")
    check("t_minus_o = 雙方各自估出來的等級（期望值）相減", np.allclose(G[:, SCALARS.index("t_minus_o")], (d - d.mean()) / d.std(), atol=1e-6))
    check("t_lp 有等級訊號時，t_minus_o 和標籤正相關", np.corrcoef(d, z["y"])[0, 1] > 0.5)
    check("假資料：玩家的平均 t_lik_all 和「標籤 − 看起來的等級」正相關", np.corrcoef(
        [raw[z["player"] == p_].mean() for p_ in range(30)],
        [z["y"][z["player"] == p_][0] - lvl("t")[z["player"] == p_].mean() for p_ in range(30)])[0, 1] > 0.4)

    # 刻度、位移不同的模型（例如 r10 的 log 機率整體比 r09 高）：各自標準化後一樣
    fake_feats(td / "b.npz", 30, 12, np.random.default_rng(1), lik_scale=3.0, lik_off=-7.0)
    check("同一批棋，t_lik_all 乘 3 再減 7：標準化後的純量不變", np.allclose(game_scalars(np.load(td / "b.npz")), G, atol=1e-5))

    print("== 每題的純量（question_scalars）、平移的形狀（shift_bases）==")
    qs, _ = test_questions(z)
    F1 = question_scalars([z], qs)
    check("每題 = 各盤平均", F1.shape == (30, 7) and np.allclose(F1[3], G[qs[3]].mean(0)))
    fake_feats(td / "c.npz", 30, 12, np.random.default_rng(2))
    zc = np.load(td / "c.npz")
    F2 = question_scalars([z, zc], qs)
    check("兩個成員 = 兩邊的平均", np.allclose(F2, (F1 + question_scalars([zc], qs)) / 2))
    use = [SCALARS.index("t_lik_all"), SCALARS.index("t_ent")]
    B = shift_bases(F1, use)
    w = np.array([0.4, -0.2])
    check("bases @ w = (F·w) × (k − 4.5)", B.shape == (30, 10, 2) and np.allclose(B @ w, (F1[:, use] @ w)[:, None] * CTR[None, :]))
    check("每題的平移在 10 個等級之間加起來是 0", np.allclose((B @ w).sum(1), 0))
    L0 = np.zeros((30, 10))
    up = apply(L0, B, np.ones(30), 0.0, w)
    lev = np.exp(log_softmax(up)) @ np.arange(10)
    pos = (F1[:, use] @ w) > 0
    check("F·w > 0 往高等級推、< 0 往低等級推", bool((lev[pos] > 4.5).all() and (lev[~pos] < 4.5).all()))
    check("四組純量都在 SCALARS 裡", all(s in SCALARS for v in VARIANTS.values() for s in v) and len(VARIANTS) == 4)

    print("== 學得到訊號、沒訊號時不亂動 ==")
    fake_feats(td / "hold.npz", 200, 25, np.random.default_rng(3), first_player=1000)
    zh = np.load(td / "hold.npz")
    choice(td / "c.json", {"t_lp": 1.0})
    cj = json.loads((td / "c.json").read_text())
    qh, labh, pqh = make_questions(zh["player"], zh["y"].astype(int), 10, "test", seed=1)
    nh = np.array([len(q) for q in qh], float)
    Lh = member_logits(cj, zh, qh)
    Fh = question_scalars([zh], qh)
    ix = [SCALARS.index("t_lik_all")]
    Bh = shift_bases(Fh, ix)
    wl = fit_theta(Lh, Bh, nh, labh, 0.0, 1e-3)
    L1 = apply(Lh, Bh, nh, 0.0, wl)
    check("標籤越高越好猜 → t_lik_all 的係數為正、對數損失下降、分數上升", wl[0] > 0.1 and nll_of(L1, labh) < nll_of(Lh, labh) - 0.02
          and score(L1, labh).mean() > score(Lh, labh).mean(), f"{wl} {nll_of(L1, labh)} {nll_of(Lh, labh)}")
    Lcv = cv_fit(Lh, Bh, nh, labh, pqh, 0.0, 1e-3, 5)
    check("按玩家分折的交叉驗證也有進步", nll_of(Lcv, labh) < nll_of(Lh, labh) - 0.02 and score(Lcv, labh).mean() > score(Lh, labh).mean())
    fake_feats(td / "hold0.npz", 200, 25, np.random.default_rng(4), first_player=1000, signal=0.0)
    z0 = np.load(td / "hold0.npz")
    q0, lab0, pq0 = make_questions(z0["player"], z0["y"].astype(int), 10, "test", seed=1)
    n0 = np.array([len(q) for q in q0], float)
    L00 = member_logits(cj, z0, q0)
    B0 = shift_bases(question_scalars([z0], q0), ix)
    w0 = fit_theta(L00, B0, n0, lab0, 0.0, 1e-2)
    check("沒訊號：t_lik_all 的係數接近 0、交叉驗證的對數損失沒有比較好", abs(w0[0]) < 0.1
          and nll_of(cv_fit(L00, B0, n0, lab0, pq0, 0.0, 1e-2, 5), lab0) > nll_of(L00, lab0) - 0.005, str(w0))

    print("== CLI ==")
    # 驗證玩家 0..59（兩個成員；第二個的刻度不同）、測試題 public／private 各 20 題
    fake_feats(td / "val_a.npz", 60, 25, np.random.default_rng(5))
    za = np.load(td / "val_a.npz")
    Xb = za["X"].copy()
    Xb[:, COL["t_lik_all"]] = Xb[:, COL["t_lik_all"]] * 2.0 + 5.0
    Xb[:, [COL[f"t_lp_{k}"] for k in range(10)]] += np.random.default_rng(6).normal(size=(len(Xb), 10)).astype(np.float32) * 0.5
    np.savez(td / "val_b.npz", **{k: (Xb if k == "X" else za[k]) for k in za.files})
    for nm, seed in (("pub", 7), ("priv", 8)):
        ks = [f"{nm}_{i:03d}" for i in range(20)]
        fake_feats(td / f"{nm}_a.npz", 20, 9, np.random.default_rng(seed), keys=ks)
        zz = np.load(td / f"{nm}_a.npz")
        Xz = zz["X"].copy()
        Xz[:, COL["t_lik_all"]] = Xz[:, COL["t_lik_all"]] * 2.0 + 5.0
        np.savez(td / f"{nm}_b.npz", **{k: (Xz if k == "X" else zz[k]) for k in zz.files})
    choice(td / "cb.json", {"t_lp": 0.8, "o_lp": 0.1})
    mem_a = ["--member", str(td / "c.json"), str(td / "val_a.npz"), str(td / "pub_a.npz"), str(td / "priv_a.npz")]
    mem_b = ["--member", str(td / "cb.json"), str(td / "val_b.npz"), str(td / "pub_b.npz"), str(td / "priv_b.npz")]
    base = ["--fit-feats", str(td / "hold.npz"), "--fit-choice", str(td / "c.json")]
    sub = td / "sub.csv"
    shift_main(base + mem_a + mem_b + ["--baseline-members", "1", "--out", str(td / "out"), "--submission", str(sub), "--min-gain", "0.001"])
    js = json.loads((td / "out" / "meta_shift_choice.json").read_text(encoding="utf-8"))
    check("結果檔：四組純量各一列、挑到的那一組、係數個數對", len(js["rows"]) == 4 and js["pick"]["variant"] in VARIANTS
          and all(len(r["w"]) == len(r["scalars"]) for r in js["rows"]) and js["baseline_members"] == 1)
    check("挑的是保留玩家交叉驗證對數損失最低的那一組", js["pick"]["cv_nll"] == min(r["cv_nll"] for r in js["rows"]) and js["pick"]["cv_nll"] < js["base_cv_nll"])
    check("有訊號：驗證玩家上比基準好、值得換", js["worth_it"] and js["pick"]["gain"] > 0.001 and js["pick"]["cv_gain"] > 0, str(js["pick"]))
    lik_w = dict(zip(js["pick"]["scalars"], js["pick"]["w"]))["t_lik_all"]
    check("t_lik_all 的係數為正", lik_w > 0.1, str(lik_w))
    rows = list(csv.reader(sub.open(encoding="utf-8")))
    check("submission：表頭、40 題、public 在前、等級名稱合法", rows[0] == ["question_id", "pred_rank"] and len(rows) == 41
          and rows[1][0].startswith("pub_") and rows[-1][0].startswith("priv_") and all(r[1] in LEVEL_ORDER for r in rows[1:]))

    # 手算一次：三個步驟（合併 → 純量 → 平移）和 CLI 的輸出一致
    cA, cB = json.loads((td / "c.json").read_text()), json.loads((td / "cb.json").read_text())
    use = [SCALARS.index(s) for s in js["pick"]["scalars"]]
    wp = np.array(js["pick"]["w"])
    hand = []
    for nm in ("pub", "priv"):
        zs = [np.load(td / f"{nm}_a.npz"), np.load(td / f"{nm}_b.npz")]
        qs_, keys_ = test_questions(zs[0])
        Lb = blend([member_logits(cA, zs[0], qs_), member_logits(cB, zs[1], qs_)], [1, 1])
        Lx = Lb + (question_scalars(zs, qs_)[:, use] @ wp)[:, None] * CTR[None, :]
        p = np.exp(Lx - Lx.max(1, keepdims=True))
        hand += [(k, LEVEL_ORDER[int(d_)]) for k, d_ in zip(keys_, bayes_decision(p / p.sum(1, keepdims=True)))]
    check("和手算（合併 + (F·w)×(k−4.5)）逐題一致", [tuple(r) for r in rows[1:]] == hand)

    sub2 = td / "sub2.csv"
    shift_main(base + mem_a + mem_b + ["--baseline-members", "1", "--out", str(td / "out2"), "--submission", str(sub2), "--min-gain", "0.9"])
    check("進步沒超過門檻：不寫 submission", not sub2.exists()
          and not json.loads((td / "out2" / "meta_shift_choice.json").read_text(encoding="utf-8"))["worth_it"])
    shift_main(base + mem_a + mem_b + ["--baseline-members", "1", "--out", str(td / "out2"), "--submission", str(sub2), "--min-gain", "0.9",
                                      "--write-anyway"])
    check("--write-anyway：照寫，內容和過門檻時一樣", sub2.exists() and sub2.read_text() == sub.read_text())
    shift_main(base + mem_a + mem_b + ["--out", str(td / "out3")])
    j3 = json.loads((td / "out3" / "meta_shift_choice.json").read_text(encoding="utf-8"))
    check("--baseline-members 0：和全部成員的合併比（= 只算平移的進步）", j3["baseline_members"] == 2
          and all(abs(r["gain"] - r["gain_vs_full"]) < 1e-12 for r in j3["rows"]) and abs(j3["baseline_score"] - j3["full_blend_score"]) < 1e-12)
    check("保留玩家上學到的係數不受 --baseline-members 影響", all(np.allclose(r1["w"], r3["w"]) for r1, r3 in zip(js["rows"], j3["rows"])))

    # v2026-11-12b：--baseline-shift（目前交的那一份自己就有平移）
    subp = td / "sub_prev.csv"
    shift_main(base + mem_a + mem_b + ["--weights", "1", "3", "--out", str(td / "prev"), "--submission", str(subp), "--min-gain", "0.0005"])
    jp = json.loads((td / "prev" / "meta_shift_choice.json").read_text(encoding="utf-8"))
    check("（準備）上一次：兩個成員權重 1:3 + 平移，有採用", jp["worth_it"] and subp.exists() and jp["weights"] == [1.0, 3.0], str(jp["pick"]["gain"]))
    prev = ["--baseline-members", "2", "--baseline-shift", str(td / "prev" / "meta_shift_choice.json")]
    subs = td / "sub_same.csv"
    shift_main(base + mem_a + mem_b + ["--weights", "1", "3"] + prev + ["--out", str(td / "same"), "--submission", str(subs), "--write-anyway"])
    jsame = json.loads((td / "same" / "meta_shift_choice.json").read_text(encoding="utf-8"))
    check("同樣的成員 + --baseline-shift：目前交的分數 = 上一次挑到的那組在驗證玩家上的分數", abs(jsame["baseline_score"] - jp["pick"]["eval"]) < 1e-12
          and jsame["baseline_shift"] == str(td / "prev" / "meta_shift_choice.json"))
    check("同樣的成員：挑到的那一組和目前交的完全一樣（進步 0、不值得換）", abs(jsame["pick"]["gain"]) < 1e-12 and not jsame["worth_it"]
          and jsame["pick"]["variant"] == jp["pick"]["variant"])
    check("同樣的成員：--write-anyway 寫出來的 submission 和上一次逐字相同", subs.read_text() == subp.read_text())
    check("只算平移的進步仍然是和「全部成員、還沒平移」比", abs(jsame["pick"]["gain_vs_full"] - jp["pick"]["gain_vs_full"]) < 1e-12
          and abs(jsame["full_blend_score"] - jp["full_blend_score"]) < 1e-12)
    # 加第三個成員、新的權重 1:1:1：目前交的仍然是「前兩個照上一次的 1:3 合併 + 上一次的平移」
    mem_c = ["--member", str(td / "c.json"), str(td / "val_a.npz"), str(td / "pub_a.npz"), str(td / "priv_a.npz")]
    shift_main(base + mem_a + mem_b + mem_c + prev + ["--out", str(td / "plus")])
    jplus = json.loads((td / "plus" / "meta_shift_choice.json").read_text(encoding="utf-8"))
    check("多一個成員：目前交的分數不變（用上一次的權重，不是新權重的前兩個）", abs(jplus["baseline_score"] - jp["pick"]["eval"]) < 1e-12
          and jplus["weights"] == [1.0, 1.0, 1.0])
    check("多一個成員：進步 = 新的分數 − 目前交的分數", all(abs(r["gain"] - (r["eval"] - jplus["baseline_score"])) < 1e-12 for r in jplus["rows"])
          and abs(jplus["full_blend_score"] - jp["full_blend_score"]) > 1e-9)
    shift_main(base + mem_a + mem_b + mem_c + ["--baseline-members", "2", "--out", str(td / "plus0")])
    jplus0 = json.loads((td / "plus0" / "meta_shift_choice.json").read_text(encoding="utf-8"))
    check("沒給 --baseline-shift：目前交的 = 前兩個各半合併、沒有平移（行為和以前一樣）", jplus0["baseline_shift"] is None
          and abs(jplus0["baseline_score"] - jplus["baseline_score"]) > 1e-9
          and all(np.allclose(r0["w"], r1["w"]) and abs(r0["eval"] - r1["eval"]) < 1e-12 for r0, r1 in zip(jplus0["rows"], jplus["rows"])))

    # 保留玩家沒訊號：不採用
    sub4 = td / "sub4.csv"
    shift_main(["--fit-feats", str(td / "hold0.npz"), "--fit-choice", str(td / "c.json")] + mem_a + mem_b
               + ["--out", str(td / "out4"), "--submission", str(sub4), "--min-gain", "-1"])
    j4 = json.loads((td / "out4" / "meta_shift_choice.json").read_text(encoding="utf-8"))
    check("保留玩家上沒訊號：交叉驗證沒有比較好就不採用（門檻設 −1 也不寫）", (not j4["worth_it"] and not sub4.exists())
          or j4["pick"]["cv_nll"] < j4["base_cv_nll"], str(j4["pick"]["cv_nll"] - j4["base_cv_nll"]))

    def blocked(name, args, msg):
        try:
            shift_main(args)
            check(name, False)
        except SystemExit as e:
            check(name, msg in str(e), str(e))

    blocked("--weights 個數不對要擋下來", base + mem_a + mem_b + ["--weights", "1", "--out", str(td / "x")], "--weights")
    blocked("--baseline-members 超過成員數要擋下來", base + mem_a + mem_b + ["--baseline-members", "3", "--out", str(td / "x")], "--baseline-members")
    blocked("--baseline-shift 的成員數和 --baseline-members 不同要擋下來", base + mem_a + mem_b + mem_c + ["--baseline-members", "1",
            "--baseline-shift", str(td / "prev" / "meta_shift_choice.json"), "--out", str(td / "x")], "--baseline-members 要給 2")
    blocked("--baseline-shift 那一次沒有採用平移要擋下來", base + mem_a + mem_b + mem_c + ["--baseline-members", "2",
            "--baseline-shift", str(td / "out2" / "meta_shift_choice.json"), "--out", str(td / "x")], "不值得換")
    fake_feats(td / "hold_overlap.npz", 100, 25, np.random.default_rng(9), first_player=30)
    blocked("保留玩家和驗證玩家重疊要擋下來", ["--fit-feats", str(td / "hold_overlap.npz"), "--fit-choice", str(td / "c.json")] + mem_a
            + ["--out", str(td / "x")], "重疊")
    fake_feats(td / "val_other.npz", 60, 24, np.random.default_rng(10))
    blocked("成員的驗證盤不同要擋下來", base + mem_a + ["--member", str(td / "cb.json"), str(td / "val_other.npz"), str(td / "pub_b.npz"),
                                              str(td / "priv_b.npz"), "--out", str(td / "x")], "驗證盤")
    fake_feats(td / "pub_bad.npz", 20, 9, np.random.default_rng(11), keys=[f"pub_x{i:03d}" for i in range(20)])
    blocked("成員的測試題不同要擋下來", base + mem_a + ["--member", str(td / "cb.json"), str(td / "val_b.npz"), str(td / "pub_bad.npz"),
                                              str(td / "priv_b.npz"), "--out", str(td / "x"), "--submission", str(td / "bad.csv"),
                                              "--write-anyway"], "不是同一批題目")

print(f"\n{ok} passed, {len(fail)} failed")
for f in fail:
    print("  -", f)
sys.exit(1 if fail else 0)
