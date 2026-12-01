"""v2026-11-18：src.move_extra（依難度分組、截斷、投票的每盤證據）與 move_features 的對稱合併（merge_moves、sym_set）。

    python -m tests.test_move_extra
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.move_extra import EXTRA, extra_names, game_sums, side_extra, thresholds  # noqa: E402
from src.move_features import SYM_SETS, merge_moves, side_block, stored_syms, sym_set  # noqa: E402

ok = 0
fail = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def fake_moves(lens, seed=0, games=None):
    rng = np.random.default_rng(seed)
    lens = np.asarray(lens)
    T = int(lens.sum())
    lik = rng.normal(-4, 1, (T, 10))
    lp = rng.normal(0, 1, (T, 10))
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    return {"lp": lp, "lik": lik, "top1": rng.random((T, 10)), "ent": rng.random((T, 10)) * 5,
            "ply": np.concatenate([np.arange(10, 10 + n) for n in lens]).astype(np.int16),
            "starts": np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64), "lengths": lens.astype(np.int32),
            "games": np.arange(len(lens)) if games is None else games}


def main():
    print("== 每盤總和 ==")
    lens = np.array([5, 0, 70, 3, 0, 120])
    mv = fake_moves(lens)
    V = mv["lik"]
    S = game_sums(V, mv["starts"], mv["lengths"])
    exp = np.stack([V[s:s + n].sum(0) if n else np.zeros(10) for s, n in zip(mv["starts"], lens)])
    check("沒有手的盤是 0、其他和逐盤加總一樣", np.allclose(S, exp))

    print("\n== 依難度分組、截斷、投票 ==")
    thr = thresholds([mv])
    d = mv["ent"].mean(1)
    check("門檻是三等分", abs((d < thr[0]).mean() - 1 / 3) < 0.02 and abs((d < thr[1]).mean() - 2 / 3) < 0.02)
    E = side_extra(mv, thr)
    B = side_block(mv, mv["starts"], mv["lengths"])
    check("每一方 9 種 × 10 = 90 維、沒有 NaN", E.shape == (len(lens), 90) and np.isfinite(E).all())
    likc_sum = E[:, 0:10] + E[:, 10:20] + E[:, 20:30]
    lp_sum = E[:, 30:40] + E[:, 40:50] + E[:, 50:60]
    nz = lens > 0
    check("三組 likc 加起來 = 原本的 likc 平均", np.allclose(likc_sum[nz], B[nz, 10:20], atol=1e-4))
    check("三組 lp 加起來 = 原本的 lp 平均", np.allclose(lp_sum[nz], B[nz, 0:10], atol=1e-4))
    check("沒有手的盤全是 0", np.all(E[~nz] == 0))
    big = {k: v for k, v in mv.items()}
    big["lik"] = mv["lik"] * 0.01                                   # likc 都很小：截斷沒有作用
    Eb, Bb = side_extra(big, thr), side_block(big, big["starts"], big["lengths"])
    check("likc 都在 ±1 以內時，截斷 = 原本的平均", np.allclose(Eb[nz, 60:70], Bb[nz, 10:20], atol=1e-5)
          and np.allclose(Eb[nz, 70:80], Bb[nz, 10:20], atol=1e-5))
    g = 2
    lik = mv["lik"][mv["starts"][g]:mv["starts"][g] + lens[g]]
    likc = lik - lik.mean(1, keepdims=True)
    check("截在 ±1 和手算一樣", np.allclose(E[g, 60:70], np.clip(likc, -1, 1).mean(0), atol=1e-5))
    check("投票：每盤 10 個等級加起來 = 1", np.allclose(E[nz, 80:90].sum(1), 1.0, atol=1e-5))
    hard = (d[mv["starts"][g]:mv["starts"][g] + lens[g]] >= thr[1])
    check("難的那一組 = 難的手的 likc 總和 ÷ 總手數", np.allclose(E[g, 20:30], likc[hard].sum(0) / lens[g], atol=1e-5))
    check("名稱 180 個、順序是 目標 → 對手", len(extra_names()) == 180 and extra_names()[0] == "t_likc_we0_0"
          and extra_names()[90] == "o_likc_we0_0" and len(EXTRA) == 9)

    print("\n== 對稱：轉法編號、合併 ==")
    check("sym_set：數字照 SYM_SETS", sym_set(4) == SYM_SETS[4] and sym_set("8") == tuple(range(8)))
    check("sym_set：直接給編號（字串或 list）會排序", sym_set("6,1,4,3") == (1, 3, 4, 6) and sym_set([5, 0]) == (0, 5))
    for bad in ("1,1", "9", "0,9", [], 3):
        try:
            sym_set(bad)
            check(f"sym_set({bad!r}) 要擋下來", False)
        except ValueError:
            check(f"sym_set({bad!r}) 擋下來", True)
    a = fake_moves(lens, seed=1)
    b = fake_moves(lens, seed=2)
    a["sym_set"] = np.array(SYM_SETS[4], np.int8)
    b["sym_set"] = np.array([1, 3, 4, 6], np.int8)
    m = merge_moves([(a, stored_syms(a, 8)), (b, stored_syms(b, 8))])
    check("4 向 + 另一半：每個欄位都是平均", all(np.allclose(m[k], (a[k] + b[k]) / 2) for k in ("lp", "lik", "top1", "ent")))
    check("合併後記下 8 種轉法、盤／手數照舊", list(m["sym_set"]) == list(range(8)) and np.array_equal(m["ply"], a["ply"])
          and np.array_equal(m["lengths"], a["lengths"]))
    one = fake_moves(lens, seed=3)
    one["sym_set"] = np.array([2], np.int8)
    try:
        merge_moves([(a, SYM_SETS[4]), (one, (2,))])        # 2 在 SYM_SETS[4] 裡
        check("轉法重疊要擋下來", False)
    except SystemExit:
        check("轉法重疊擋下來", True)
    c = fake_moves(lens, seed=4)
    m2 = merge_moves([(a, (0, 2, 5, 7)), (c, (1,))])
    check("轉法數不同時依數量加權（4:1）", np.allclose(m2["lik"], 0.8 * a["lik"] + 0.2 * c["lik"]))
    old = {k: v for k, v in a.items() if k != "sym_set"}
    check("舊的原始檔沒有 sym_set：照當時的 --syms", stored_syms(old, 4) == SYM_SETS[4])
    other = fake_moves(np.array([5, 0, 70, 3, 0, 121]), seed=5)
    try:
        merge_moves([(a, (0, 2, 5, 7)), (other, (1, 3, 4, 6))])
        check("不是同一批盤／手數不同要擋下來", False)
    except SystemExit:
        check("不是同一批盤／手數不同擋下來", True)

    print("\n== 指令（假的每一手原始檔）==")
    tmp = Path(tempfile.mkdtemp(prefix="aicup_extra_"))
    meta = tmp / "kx_model"
    meta.mkdir()
    for tag, L, sd in (("holdout", np.array([40, 0, 90, 12]), 10), ("val", np.array([30, 25]), 20)):
        for i, s in enumerate(("target", "opponent")):
            mv = fake_moves(L, seed=sd + i, games=np.arange(len(L)) + 100)
            np.savez_compressed(meta / f"moves_{tag}_{s}__kx_model.npz", **mv)
    r = subprocess.run([sys.executable, "-m", "src.move_extra", "--meta", str(meta), "--tags", "holdout", "val"],
                       cwd=ROOT, capture_output=True, text=True)
    check("move_extra 跑完", r.returncode == 0, (r.stdout + r.stderr)[-400:])
    if r.returncode == 0:
        z = np.load(meta / "extra_val__kx_model.npz")
        mvt = dict(np.load(meta / "moves_val_target__kx_model.npz"))
        mvo = dict(np.load(meta / "moves_val_opponent__kx_model.npz"))
        thr2 = [float(x) for x in z["thresholds"]]
        ref = [dict(np.load(meta / f"moves_holdout_{s}__kx_model.npz")) for s in ("target", "opponent")]
        check("門檻在 --ref-tag（預設第一個）雙方上決定", np.allclose(thr2, thresholds(ref)))
        exp = np.column_stack([side_extra(mvt, thr2), side_extra(mvo, thr2)])
        check("輸出 = 雙方 side_extra（float16）、盤的順序照原始檔", z["X"].shape == (2, 180)
              and np.allclose(z["X"].astype(np.float32), exp, atol=2e-2) and np.array_equal(z["games"], [100, 101]))
        r2 = subprocess.run([sys.executable, "-m", "src.move_extra", "--meta", str(meta), "--tags", "val", "--ref-tag", "val"],
                            cwd=ROOT, capture_output=True, text=True)
        check("同一個模型換一個 ref-tag 會擋下來（各份要同一組門檻）", r2.returncode != 0 and "門檻" in (r2.stdout + r2.stderr))
        r3 = subprocess.run([sys.executable, "-m", "src.move_extra", "--meta", str(meta), "--tags", "val"],
                            cwd=ROOT, capture_output=True, text=True)
        z3 = np.load(meta / "extra_val__kx_model.npz")
        check("之後只算一份：沿用存下來的門檻", r3.returncode == 0 and np.allclose(z3["thresholds"], z["thresholds"]))


if __name__ == "__main__":
    main()
    print(f"\n{ok} passed, {len(fail)} failed")
    for f in fail:
        print("  -", f)
    sys.exit(1 if fail else 0)
