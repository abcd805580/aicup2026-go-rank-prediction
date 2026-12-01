"""src.meta_pool 的測試（v2026-11-18b）：保留＋驗證合併、整條流程折內學、likc 依難度分組。

假資料：對手「難的手」的 likc 很準、簡單的手只是雜訊；目標自己的 lp 有整個人共用的偏移。

  python3 tests/test_meta_pool.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta_pool import (BINS, ext_channels, extra_path, fit_recipe, load_members, main as pool_main,  # noqa: E402
                           questions, wanted)
from src.meta_matchmaking import load_evidence  # noqa: E402
from src.meta_tied import BASES  # noqa: E402
from src.move_extra import EXTRA, extra_names  # noqa: E402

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
ECOL = {n: i for i, n in enumerate(extra_names())}


def fake(dirp: Path, tag: str, n_players: int, games: int, rng, first_player=0, keys=None, name="kx"):
    """feats_<tag>__<name>.npz + extra_<tag>__<name>.npz。對手 likc 三組：簡單 = 雜訊、中等 = 普通、困難 = 很準；三組加起來 = likc。"""
    lab = np.arange(n_players) % 10
    b = rng.normal(size=n_players)
    y = np.repeat(lab, games)
    player = np.repeat(np.arange(n_players) + first_player, games)
    G = len(y)
    X = rng.normal(size=(G, len(NAMES))) * 0.05
    E = rng.normal(size=(G, len(ECOL))) * 0.05
    t_seen = y + np.repeat(b, games) + rng.normal(size=G) * 1.0
    noise = (None, 1.5, 0.4)
    o_bins = []
    for e in range(3):
        seen = rng.uniform(0, 9, G) if noise[e] is None else y + rng.normal(size=G) * noise[e]
        o_bins.append(np.stack([-0.5 * (k - seen) ** 2 / 3 for k in range(10)], 1))
    t_bins = [np.stack([-0.5 * (k - t_seen) ** 2 / 3 for k in range(10)], 1) for _ in range(3)]
    for k in range(10):
        X[:, COL[f"t_lp_{k}"]] = -0.5 * (k - t_seen) ** 2 * 0.3
        X[:, COL[f"o_lp_{k}"]] = -0.5 * (k - (y + rng.normal(size=G) * 2.0)) ** 2 * 0.3
        X[:, COL[f"t_likc_{k}"]] = sum(tb[:, k] for tb in t_bins)
        X[:, COL[f"o_likc_{k}"]] = sum(ob[:, k] for ob in o_bins)
        for e in range(3):
            E[:, ECOL[f"t_likc_we{e}_{k}"]] = t_bins[e][:, k]
            E[:, ECOL[f"o_likc_we{e}_{k}"]] = o_bins[e][:, k]
    X[:, COL["hd1"]] = 0.0
    X[:, COL["black"]] = np.repeat(rng.random(n_players) < 0.5, games)
    games_id = np.arange(G) + first_player * 1000
    sk = np.array(keys if keys is not None else [f"q{i}" for i in range(n_players + first_player)])
    np.savez(dirp / f"feats_{tag}__{name}.npz", X=X.astype(np.float32), names=np.array(NAMES), y=y, player=player,
             games=games_id, seed=np.int64(0), set_keys=sk)
    np.savez(dirp / f"extra_{tag}__{name}.npz", X=E.astype(np.float16), names=np.array(extra_names()), games=games_id,
             thresholds=np.array([1.0, 2.0]), ref_tag="holdout")


def setup(td: Path, name="kx", seed=0, hgames=12):
    d = td / name
    d.mkdir()
    rng = np.random.default_rng(seed)
    fake(d, "holdout", 150, hgames, rng, 0, name=name)
    fake(d, "val", 40, 12, rng, 5000, name=name)
    fake(d, "test_public", 40, 10, rng, 0, keys=[f"pub_q_{i:04d}" for i in range(40)], name=name)
    fake(d, "test_private", 40, 10, rng, 0, keys=[f"priv_q_{i:04d}" for i in range(40)], name=name)
    (d / "c.json").write_text(json.dumps({"best": {"weights": {"t_lp": 1.0, "o_lp": 1.0, "t_likc": 0.5, "o_likc": 0.5}, "beta": 0.0},
                                          "std": [1.0] * len(CN), "channels": CN}), encoding="utf-8")
    ev = [str(d / f"feats_holdout__{name}.npz"), str(d / "c.json"), str(d / f"feats_val__{name}.npz"),
          str(d / f"feats_test_public__{name}.npz"), str(d / f"feats_test_private__{name}.npz")]
    prev = {"params": {"tau_t": 0.3, "tau_o": 0.3, "sigma_b": 1.0, "sigma_m": 0.6, "delta_kyu": 0.3, "delta_dan": 0.8,
                       "bias": [0.0] * 10, "logit_eps_o": 0.0}, "shift": {"w": [0.0] * 7}, "evidence": [ev]}
    (d / "prev.json").write_text(json.dumps(prev), encoding="utf-8")
    return d, ev


def main():
    print("== 檔名、證據種類 ==")
    check("feats_ → extra_（同一個資料夾）", extra_path("/a/b/feats_val__k02.npz") == Path("/a/b/extra_val__k02.npz"))
    try:
        extra_path("/a/b/val.npz")
        check("檔名不是 feats_ 開頭 → 擋下", False)
    except SystemExit:
        check("檔名不是 feats_ 開頭 → 擋下", True)
    ch = {"best": {"weights": {"t_lp": 1, "o_lp": 1, "t_likc": 1, "o_likc": 1, "t_top1": 1}}}
    w = wanted(ch, True)
    check("--likc-bins：likc 換成三組、其他照舊", w == ["t_lp", "o_lp", "t_top1"] + BINS and len(BINS) == 6)
    check("沒有 --likc-bins：照 choice 的種類", wanted(ch, False) == list(ch["best"]["weights"]))
    try:
        wanted({"best": {"weights": {"t_lp": 1, "o_lp": 1}}}, True)
        check("挑到的種類沒有 likc 又要分組 → 擋下", False)
    except SystemExit:
        check("挑到的種類沒有 likc 又要分組 → 擋下", True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d, ev = setup(td)
        z, ze = np.load(d / "feats_val__kx.npz"), np.load(d / "extra_val__kx.npz")
        F, cn = ext_channels(z, ze)
        check("ext_channels：18 + 18 種、每種在 10 級之間平均為 0", F.shape[2] == 36 and len(cn) == 36 and len(EXTRA) == 9
              and np.allclose(F.mean(1), 0, atol=1e-9))
        i_l, i0, i1, i2 = cn.index("o_likc"), cn.index("o_likc_we0"), cn.index("o_likc_we1"), cn.index("o_likc_we2")
        check("三組 likc 加起來 = likc（假資料照這樣造）", np.allclose(F[:, :, i0] + F[:, :, i1] + F[:, :, i2], F[:, :, i_l], atol=0.05))
        print("\n== 合併保留＋驗證 ==")
        mem, pool = load_members(load_evidence([tuple(ev)]), True)
        check("合併後的盤數 = 保留 + 驗證、標記來源", len(pool["y"]) == 150 * 12 + 40 * 12 and (pool["src"] == 1).sum() == 480)
        check("標準差在保留玩家上算（每種一個）", mem[0]["sd"].shape == (36,)
              and np.allclose(mem[0]["F"]["fit"].reshape(-1, 36).std(0), 1.0, atol=1e-6))
        q1, l1, p1 = questions(pool, 40, 1)
        q3, _, p3 = questions(pool, 40, 1, players=np.arange(10))
        check("抽題：每位 40 題；限定玩家時只抽那幾位", len(q1) == 190 * 40 and set(np.unique(p3)) == set(range(10)) and len(q3) == 400)
        _, mm1, _ = fit_recipe(mem, pool, None, (1,))
        ws, mm, th = fit_recipe(mem, pool, None, (1, 11))
        wd = dict(zip([mem[0]["cn"][u] for u in mem[0]["use"]], ws[0]))
        check("學到的權重：對手困難那組 > 簡單那組（簡單的只是雜訊）", wd["o_likc_we2"] > wd["o_likc_we0"] + 0.1, f"{wd}")
        check("平移 7 個係數、模型是 robust", len(th) == 7 and "eps_o" in mm.params())

        print("\n== 指令 ==")
        base = ["--evidence", *ev, "--baseline-mm", str(d / "prev.json"), "--folds", "3"]
        pool_main([*base, "--likc-bins", "--out", str(td / "o1"), "--submission", str(td / "s1.csv")])
        rec = json.loads((td / "o1" / "pool_choice.json").read_text(encoding="utf-8"))
        cv = rec["pooled_cv"]
        check("pool_choice.json：合併 5 折的結果、權重、和目前交的比了幾題", cv is not None and {"gain", "se", "gain_holdout", "gain_val"} <= set(cv)
              and set(rec["changed_vs_baseline"]) == {"pub", "priv"} and len(rec["weights"]) == 1)
        check("假資料上 likc 分組比 A 的配方好", cv["gain"] > 0, f"{cv}")
        rows = list(csv.reader((td / "s1.csv").open(encoding="utf-8")))
        check("submission：表頭、80 題、public 在前、題號原樣", rows[0] == ["question_id", "pred_rank"] and len(rows) == 81
              and rows[1][0] == "pub_q_0000" and rows[41][0] == "priv_q_0000")
        md5 = hashlib.md5((td / "s1.csv").read_bytes()).hexdigest()
        pool_main([*base, "--likc-bins", "--out", str(td / "o1b"), "--submission", str(td / "s1b.csv")])
        check("同樣的設定再跑一次：逐位元組相同", hashlib.md5((td / "s1b.csv").read_bytes()).hexdigest() == md5)
        pool_main([*base, "--out", str(td / "o0")])
        cv0 = json.loads((td / "o0" / "pool_choice.json").read_text(encoding="utf-8"))["pooled_cv"]
        check("什麼都沒改（不分組、一個種子）：新配方 = A 的配方，差 0", abs(cv0["gain"]) < 1e-12 and cv0["new"] == cv0["a_recipe"], f"{cv0}")
        pool_main([*base, "--likc-bins", "--min-gain", "5", "--out", str(td / "o2"), "--submission", str(td / "s2.csv")])
        check("沒超過門檻 → 不寫 submission", not (td / "s2.csv").exists())
        pool_main([*base, "--likc-bins", "--skip-cv", "--out", str(td / "o3"), "--submission", str(td / "s3.csv")])
        check("--skip-cv → 不寫 submission", not (td / "s3.csv").exists())
        pool_main([*base, "--likc-bins", "--skip-cv", "--write-anyway", "--out", str(td / "o4"), "--submission", str(td / "s4.csv")])
        r4 = list(csv.reader((td / "s4.csv").open(encoding="utf-8")))
        check("--skip-cv --write-anyway → 照樣寫、答案和有跑 5 折的那次一樣（最後都在全部玩家上學）", r4 == rows)

        def blocked(name, argv, word):
            try:
                pool_main(argv)
                check(name, False)
            except SystemExit as e:
                check(name, word in str(e.code), str(e.code))
        (d / "extra_test_private__kx.npz").rename(d / "x.npz")
        blocked("少了 extra_ 檔 → 擋下（說要先跑 move_extra）", [*base, "--likc-bins", "--out", str(td / "o5")], "move_extra")
        (d / "x.npz").rename(d / "extra_test_private__kx.npz")
        rng = np.random.default_rng(5)
        fake(d, "valov", 40, 12, rng, 0)
        blocked("保留玩家和驗證玩家重疊 → 擋下", ["--evidence", ev[0], ev[1], str(d / "feats_valov__kx.npz"), ev[3], ev[4],
                                        "--baseline-mm", str(d / "prev.json"), "--out", str(td / "o6")], "重疊")
        d2, ev2 = setup(td, "ky", seed=9, hgames=11)
        blocked("兩個主幹的保留玩家盤不一樣 → 擋下", [*base, "--evidence", *ev2, "--out", str(td / "o7")], "不同")


if __name__ == "__main__":
    main()
    print(f"\n{ok} passed, {len(fail)} failed")
    for f in fail:
        print("  -", f)
    sys.exit(1 if fail else 0)
