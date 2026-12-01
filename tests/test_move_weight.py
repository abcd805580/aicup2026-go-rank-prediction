"""src.move_weight（讓模型自己學每一手的權重）與 src.meta_pool --likc-learned 的測試（v2026-11-18c）。

假資料：每一手有難度 d；對手難的手 lik 很能分辨等級、簡單的手是雜訊；目標玩家每一手都普通。
每盤特徵檔直接用 move_features.build_features 從每一手算，兩邊一定一致。

  python3 tests/test_move_weight.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta_pool import cv_folds, main as pool_main, pool_arrays  # noqa: E402
from src.move_features import build_features, feature_names  # noqa: E402
from src.move_weight import (NB, basis_sums, concat_sides, descriptors, fit_gam, hat, knots_from, load_side,  # noqa: E402
                             main as mw_main, weight_curves)

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def fake_side(y_games, lens, rng, informative_hard: bool):
    """每盤的「看起來的等級」有一點雜訊；對手：難的手很準、簡單的手雜訊很大；目標：每一手都一樣普通。lp 很弱。"""
    G, T = len(y_games), int(lens.sum())
    gid = np.repeat(np.arange(G), lens)
    yy = (y_games + rng.normal(size=G) * 1.0)[gid]
    d = rng.random(T)
    ent = (1 + 3 * d)[:, None] + rng.normal(size=(T, 10)) * 0.1
    sig = (12.0 * (1 - d) ** 2 + 0.8) if informative_hard else np.full(T, 6.0)
    r = np.arange(10)[None, :]
    lik = -0.5 * (r - yy[:, None] - rng.normal(size=(T, 1)) * sig[:, None]) ** 2 * 0.1 - 3 + rng.normal(size=(T, 10)) * 0.2
    yl = (y_games + rng.normal(size=G) * 4.0)[gid]
    lp = -0.5 * (r - yl[:, None]) ** 2 * 0.02
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    return {"lp": lp.astype(np.float16), "lik": lik.astype(np.float16), "top1": (rng.random((T, 10)) < 0.4).astype(np.float16),
            "ent": ent.astype(np.float16), "ply": np.concatenate([np.arange(10, 10 + 2 * n, 2) for n in lens]).astype(np.int16),
            "lengths": lens.astype(np.int32), "starts": np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)}


def fake_tag(d: Path, tag: str, name: str, n_players: int, games: int, rng, first_player=0, keys=None):
    y = np.repeat(np.arange(n_players) % 10, games)
    player = np.repeat(np.arange(n_players) + first_player, games)
    G = len(y)
    gids = np.arange(G) + first_player * 1000
    lens = rng.integers(15, 40, G)
    mv = {"target": fake_side(y, lens, rng, False), "opponent": fake_side(y, lens, rng, True)}
    for s in mv:
        mv[s]["games"] = gids
        np.savez_compressed(d / f"moves_{tag}_{s}__{name}.npz", **mv[s])
    hd = np.zeros(G, int)
    tcolor = np.repeat(np.where(rng.random(n_players) < 0.5, 1, 2), games)
    X = build_features(mv, hd, tcolor)
    sk = np.array(keys if keys is not None else [f"q{i}" for i in range(n_players + first_player)])
    np.savez(d / f"feats_{tag}__{name}.npz", X=X.astype(np.float32), names=np.array(feature_names()), y=y, player=player,
             games=gids, seed=np.int64(0), set_keys=sk)


def setup(td: Path, name="kw", seed=0):
    d = td / name
    d.mkdir()
    rng = np.random.default_rng(seed)
    fake_tag(d, "holdout", name, 120, 8, rng, 0)
    fake_tag(d, "val", name, 30, 8, rng, 5000)
    fake_tag(d, "test_public", name, 30, 6, rng, 0, keys=[f"pub_q_{i:04d}" for i in range(30)])
    fake_tag(d, "test_private", name, 30, 6, rng, 0, keys=[f"priv_q_{i:04d}" for i in range(30)])
    cn = [f"{s}_{b}" for s in "to" for b in ("lp", "likc", "likc_ph0", "likc_ph1", "likc_ph2", "likc_std", "best", "top1", "ent")]
    (d / "c.json").write_text(json.dumps({"best": {"weights": {"t_lp": 1.0, "o_lp": 1.0, "t_likc": 1.0, "o_likc": 1.0}, "beta": 0.25},
                                          "std": [1.0] * len(cn), "channels": cn}), encoding="utf-8")
    ev = [str(d / f"feats_holdout__{name}.npz"), str(d / "c.json"), str(d / f"feats_val__{name}.npz"),
          str(d / f"feats_test_public__{name}.npz"), str(d / f"feats_test_private__{name}.npz")]
    prev = {"params": {"tau_t": 0.3, "tau_o": 0.3, "sigma_b": 1.0, "sigma_m": 0.6, "delta_kyu": 0.3, "delta_dan": 0.8,
                       "bias": [0.0] * 10, "logit_eps_o": 0.0}, "shift": {"w": [0.0] * 7}, "evidence": [ev]}
    (d / "prev.json").write_text(json.dumps(prev), encoding="utf-8")
    return d, ev


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d, ev = setup(td)
        print("== 每一手的描述值、讀檔 ==")
        _ = torch
        mv = dict(np.load(d / "moves_val_opponent__kw.npz"))
        D = descriptors(mv)
        ent = mv["ent"].astype(np.float32)
        check("描述值 6 個：熵平均、lik 標準差、top1、第幾手、lik 平均、熵標準差", D.shape == (len(mv["ply"]), 6)
              and np.allclose(D[:, 0], ent.mean(1)) and np.allclose(D[:, 3], np.minimum(mv["ply"] / 100, 3)))
        a = load_side(d / "moves_holdout_opponent__kw.npz")
        b = load_side(d / "moves_val_opponent__kw.npz")
        c = concat_sides([a, b])
        check("合併保留＋驗證：盤號接著排、每一手都對到自己的盤", len(c["n"]) == len(a["n"]) + len(b["n"])
              and c["gid"][len(a["gid"])] == len(a["n"]) and np.bincount(c["gid"]).tolist() == c["n"].tolist())
        check("likc = lik − 各等級平均", np.allclose(a["likc"].mean(1), 0, atol=1e-5))

        print("\n== 折線基底、每盤的節點總和 ==")
        kn = knots_from(c["D"])
        check("節點：每個描述值 8 個、遞增", kn.shape == (6, NB) and bool((np.diff(kn, axis=1) > 0).all()))
        x = np.linspace(kn[0, 0] - 1, kn[0, -1] + 1, 50)
        i, t = hat(x, kn[0])
        xr = kn[0][i] * (1 - t) + kn[0][i + 1] * t
        inside = (x >= kn[0, 0]) & (x <= kn[0, -1])
        check("基底：範圍內可以還原 x、超出範圍用端點、比重在 0～1", np.allclose(xr[inside], x[inside]) and np.allclose(xr[~inside], np.clip(x[~inside], kn[0, 0], kn[0, -1]))
              and bool(((t >= 0) & (t <= 1)).all()))
        P, S = basis_sums(c, kn)
        exp_ = np.stack([c["likc"][c["gid"] == g].mean(0) for g in range(5)])
        check("likc 平均和手算一樣", np.allclose(P[:5], exp_, atol=1e-5))
        check("每個描述值的節點加起來 = likc 平均（基底加起來是 1）", all(np.allclose(S[:, j].sum(1), P, atol=1e-8) for j in range(6)))
        rng = np.random.default_rng(0)
        Q = 300
        Fq = rng.normal(size=(Q, 10, 1))
        Pq = rng.normal(size=(Q, 10, 2))
        Sq = rng.normal(size=(Q, 10, 2, 6, NB))
        lab = rng.integers(0, 10, Q)
        w, cc, gg, l0, l1 = fit_gam(Fq, Pq, Sq, lab, np.full(Q, 10.0), 0.25, np.array([0.3]), np.array([0.5, 0.5]))
        check("學完的交叉熵 ≤ 起點（凸問題、起點 g = 0）", l1 <= l0 + 1e-12 and gg.shape == (2, 6, NB))

        print("\n== 指令：學、存檔 ==")
        base = ["--evidence", *ev, "--folds", "3", "--question-seeds", "1"]
        mw_main(base)
        f = d / "likw__kw.npz"
        z = np.load(f)
        check("likw 檔：3 折＋全部、兩份測試題、盤號、折的分配、折線", all(k in z.files for k in ("pool_k0", "pool_k1", "pool_k2", "pool_all", "pub_all", "priv_all",
                                                                       "pool_games", "fold_players", "fold_of", "c_all", "g_all", "knots", "diag"))
              and z["pool_all"].shape == (150 * 8, 10, 2) and z["pub_all"].shape == (180, 10, 2))
        zf, zv = np.load(ev[0]), np.load(ev[2])
        _, _, _, fm = cv_folds(pool_arrays(zf, zv), 3)
        check("折的分配和 meta_pool.cv_folds 一樣", dict(zip(z["fold_players"].tolist(), z["fold_of"].tolist())) == fm)
        cur = weight_curves(z, 1)[0]
        check("對手：難的手權重較大（假資料就是這樣造的）", cur[-1] > cur[0] + 0.1, f"{np.round(cur, 2)}")
        check("題目層級的合併折：假資料上學的每一手權重比原本好", json.loads(str(z["diag"]))["gain"] > 0)
        diag = json.loads(str(z["diag"]))
        pr = json.loads(str(z["params"]))["all"]
        check("在學的那批題目上：學的每一手權重的交叉熵 ≤ 原本（起點就是原本、凸問題）", pr["loss"] <= pr["loss_plain"] + 1e-9,
              f"{pr['loss']} vs {pr['loss_plain']}")
        check("題目層級的合併折有記下來（原本、學的、差距 ± 標準誤）", {"plain", "learned", "gain", "se"} <= set(diag))
        check("各折版本不一樣（各自只用那一折的訓練玩家）", not np.array_equal(z["pool_k0"], z["pool_k1"]))
        md5 = hashlib.md5(f.read_bytes()).hexdigest()
        mw_main(base)
        check("同樣設定再跑一次：檔案逐位元組相同", hashlib.md5(f.read_bytes()).hexdigest() == md5)

        print("\n== meta_pool --likc-learned ==")
        pb = ["--evidence", *ev, "--baseline-mm", str(d / "prev.json"), "--folds", "3"]
        pool_main([*pb, "--likc-learned", "--out", str(td / "p1"), "--submission", str(td / "s1.csv"), "--write-anyway"])
        rec = json.loads((td / "p1" / "pool_choice.json").read_text(encoding="utf-8"))
        rows = list(csv.reader((td / "s1.csv").open(encoding="utf-8")))
        check("跑完：用的是學的每一手權重、60 題答案", rec["likc_learned"] and len(rows) == 61
              and set(rec["weights"][0]) >= {"t_likw", "o_likw"}, f"{rec['weights']}")
        # 把第 0 折的版本換掉：5 折的結果要變、最後的答案（用全部玩家那一版）不變
        zz = dict(np.load(f))
        zz["pool_k0"] = np.zeros_like(zz["pool_k0"])
        np.savez_compressed(f, **zz)
        pool_main([*pb, "--likc-learned", "--out", str(td / "p2"), "--submission", str(td / "s2.csv"), "--write-anyway"])
        rec2 = json.loads((td / "p2" / "pool_choice.json").read_text(encoding="utf-8"))
        check("合併 5 折的每一折用那一折自己學的版本", rec2["pooled_cv"]["new"] != rec["pooled_cv"]["new"])
        check("最後的答案只用全部玩家那一版", (td / "s2.csv").read_bytes() == (td / "s1.csv").read_bytes())

        def blocked(name, argv, word):
            try:
                pool_main(argv)
                check(name, False)
            except SystemExit as e:
                check(name, word in str(e.code), str(e.code))
        blocked("--likc-bins 和 --likc-learned 一起給 → 擋下", [*pb, "--likc-learned", "--likc-bins", "--out", str(td / "p3")], "只能選一個")
        blocked("折數和 likw 檔不同 → 擋下", ["--evidence", *ev, "--baseline-mm", str(d / "prev.json"), "--folds", "5",
                                       "--likc-learned", "--out", str(td / "p4")], "折")
        zz["fold_of"] = (zz["fold_of"] + 1) % 3
        np.savez_compressed(f, **zz)
        blocked("likw 檔的折分配和這次不同 → 擋下", [*pb, "--likc-learned", "--out", str(td / "p5")], "折")
        zz["pool_games"] = zz["pool_games"][::-1].copy()
        np.savez_compressed(f, **zz)
        blocked("likw 檔的盤和特徵檔不同 → 擋下", [*pb, "--likc-learned", "--out", str(td / "p6")], "不一樣")
        f.unlink()
        blocked("沒有 likw 檔 → 擋下（說要先跑 move_weight）", [*pb, "--likc-learned", "--out", str(td / "p7")], "move_weight")
        (d / "moves_val_target__kw.npz").rename(d / "x.npz")
        try:
            mw_main(base)
            check("少了每一手原始檔 → 擋下", False)
        except (SystemExit, FileNotFoundError):
            check("少了每一手原始檔 → 擋下", True)


if __name__ == "__main__":
    main()
    print(f"\n{ok} passed, {len(fail)} failed")
    for f in fail:
        print("  -", f)
    sys.exit(1 if fail else 0)
