"""v2026-11-18c：讓模型自己學每一手該給多少權重（notebook 第 27 節；只用 CPU，凸問題、結果逐位元組可重現）。

為什麼（docs/breakthrough/README.md 第 4c、4d 節）：v2026-11-18b 把 likc 依「這一手難不難」分三組、各自一個權重，
合併 5 折 +0.0018。這裡把「三組」推廣成每一手的權重函數：每一手 m 先算 6 個描述值 x_m，
  難度（各等級 policy 熵的平均）、各等級對這一手的看法差多少（lik 的標準差）、是不是 policy 的第一選擇（top1 平均）、
  第幾手（/100，最多 3）、這一手本身多常見（lik 平均）、熵在各等級之間的差異（熵的標準差），
權重 a_s(x) = c_s + Σ_j g_sj(x_j)（目標 s=t、對手 s=o 各一組；每條 g_sj 是 8 個節點的折線，節點在保留玩家的手上取分位數），
每盤的證據 likw_s(r) = Σ_m a_s(x_m) · likc_m(r) / 手數。g = 0 時 likw = c × 原本的 likc 平均，起點就是 A 的每盤合併權重。

因為 a 對參數是線性的，先把每一盤「每條折線每個節點」的加權 likc 總和算好（一次掃過每一手），
之後就和 meta_tied 一樣是「整題」交叉熵的凸問題：題目分數 = n^β [Σ_c w_c × 各盤平均的其他證據 + Σ_s (c_s × likc 平均 + Σ_jb g_sjb × 節點總和)]，
懲罰：w、c、g 的 L2（--l2，和 meta_tied 一樣 0.001）＋ 折線的彎曲度（相鄰節點二次差分，--smooth）。L-BFGS、float64、CPU。
（11/18 先試過「小網路」版本：假資料上過擬合 −0.037；這個版本是凸的、起點就是原本。）

合併 5 折（和 src.meta_pool 同一組折，`meta_pool.cv_folds`）：第 k 折只用不在第 k 折的玩家學，輸出全部盤的 likw；
另外在全部玩家上學一次（最後出答案用）。同時在題目層級（還沒進階層模型）印出每一折的測試玩家上：
原本的合併權重 vs 學的每一手權重（有 extra_ 檔時也比依難度分三組）。

輸出 likw__<主幹>.npz（和特徵檔同一個資料夾，每個主幹約 5 MB）：pool_k0…k4、pool_all（保留＋驗證的盤，(盤, 10, 2)，已除以標準差）、
pub_all、priv_all、各份的盤號、折的分配、學到的折線。下一步：src.meta_pool --likc-learned。

  python -m src.move_weight --evidence FIT CHOICE VAL PUB PRIV（每個主幹一組，和 meta_pool 一樣）--question-seeds 1 11 21
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.meta_matchmaking import K, load_evidence
from src.meta_pool import BINS, cv_folds, ext_channels, extra_path, likw_path, pool_arrays, questions
from src.meta_tied import channels, fit_weights, per_player_se, question_tensor, score
from src.move_features import SIDES

DESC = ("難度（熵平均）", "看法分歧（lik 標準差）", "第一選擇比例", "第幾手/100", "lik 平均", "熵的標準差")
NB = 8                                       # 每條折線的節點數
TAGMAP = {"fit": "holdout", "val": "val", "pub": "test_public", "priv": "test_private"}


def descriptors(mv: dict) -> np.ndarray:
    """每一手的 6 個描述值 (手, 6)。"""
    ent = mv["ent"].astype(np.float32)
    lik = mv["lik"].astype(np.float32)
    ply = np.asarray(mv["ply"], np.float32)
    return np.stack([ent.mean(1), lik.std(1), mv["top1"].astype(np.float32).mean(1), np.minimum(ply / 100.0, 3.0),
                     lik.mean(1), ent.std(1)], 1)


def moves_path(feats_path, tag: str, side: str) -> Path:
    p = Path(feats_path)
    return p.with_name(f"moves_{tag}_{side}__{p.name.split('__', 1)[1]}")


def load_side(path: Path) -> dict:
    z = np.load(path)
    lik = z["lik"].astype(np.float32)
    lengths = np.asarray(z["lengths"], np.int64)
    return dict(likc=lik - lik.mean(1, keepdims=True), D=descriptors(z), n=lengths,
                gid=np.repeat(np.arange(len(lengths)), lengths), games=np.asarray(z["games"]))


def concat_sides(parts: list) -> dict:
    """好幾份（保留、驗證）同一方的每一手 → 一份；盤的編號接著排。"""
    off, gids = 0, []
    for p in parts:
        gids.append(p["gid"] + off)
        off += len(p["n"])
    return dict(likc=np.concatenate([p["likc"] for p in parts]), D=np.concatenate([p["D"] for p in parts]),
                n=np.concatenate([p["n"] for p in parts]), gid=np.concatenate(gids), games=np.concatenate([p["games"] for p in parts]))


def knots_from(D: np.ndarray, nb: int = NB) -> np.ndarray:
    """每個描述值的節點：分位數（重複的值往後推一點，保證遞增）。(描述值, 節點)。"""
    q = np.quantile(D.astype(np.float64), np.linspace(0, 1, nb), axis=0).T.copy()
    for j in range(q.shape[0]):
        for b in range(1, nb):
            if q[j, b] <= q[j, b - 1]:
                q[j, b] = q[j, b - 1] + 1e-6
    return q


def hat(x: np.ndarray, kn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """折線的基底：每個 x 落在哪兩個節點之間、右邊節點的比重（超出範圍的用端點）。回傳 (左節點編號, 右邊比重)。"""
    x = np.clip(x, kn[0], kn[-1])
    i = np.clip(np.searchsorted(kn, x, side="right") - 1, 0, len(kn) - 2)
    t = (x - kn[i]) / (kn[i + 1] - kn[i])
    return i, t


def basis_sums(side: dict, kn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每盤：likc 平均 (盤, 10)，以及「描述值 j 的節點 b」加權的 likc 平均 (盤, 描述值, 節點, 10)。
    每個描述值的節點加起來 = likc 平均（基底加起來是 1）。"""
    G = len(side["n"])
    n = np.maximum(side["n"], 1).astype(np.float64)[:, None]
    likc = side["likc"].astype(np.float64)
    P = np.zeros((G, K))
    np.add.at(P, side["gid"], likc)
    J, B = kn.shape
    S = np.zeros((G, J, B, K))
    for j in range(J):
        i, t = hat(side["D"][:, j].astype(np.float64), kn[j])
        flat = side["gid"] * B
        Sj = np.zeros((G * B, K))
        np.add.at(Sj, flat + i, likc * (1 - t)[:, None])
        np.add.at(Sj, flat + i + 1, likc * t[:, None])
        S[:, j] = Sj.reshape(G, B, K)
    return P / n, S / n[:, :, None, None]


def second_diff(B: int) -> np.ndarray:
    M = np.zeros((B - 2, B))
    for i in range(B - 2):
        M[i, i:i + 3] = [1, -2, 1]
    return M


def fit_gam(Fq_fix, Pq, Sq, lab, n, beta, w0, c0, l2=1e-3, smooth=1e-2, iters=300):
    """凸的題目層級交叉熵。Fq_fix (題, 10, 其他證據)、Pq (題, 10, 2)、Sq (題, 10, 2, J, B)。回傳 (w, c, g, 起點的交叉熵, 學完的)。"""
    Ft = torch.tensor(Fq_fix, dtype=torch.float64)
    Pt = torch.tensor(Pq, dtype=torch.float64)
    St = torch.tensor(Sq, dtype=torch.float64)
    nb = torch.tensor(n ** beta, dtype=torch.float64)[:, None]
    y = torch.tensor(lab)
    J, B = Sq.shape[3], Sq.shape[4]
    w = torch.tensor(np.asarray(w0, np.float64), requires_grad=True)
    c = torch.tensor(np.asarray(c0, np.float64), requires_grad=True)
    g = torch.zeros(2, J, B, dtype=torch.float64, requires_grad=True)
    D2 = torch.tensor(second_diff(B), dtype=torch.float64)

    def ce():
        L = (Pt * c).sum(2) + torch.einsum("qrsjb,sjb->qr", St, g)
        if Ft.shape[2]:
            L = L + Ft @ w
        return torch.nn.functional.cross_entropy(nb * L, y)

    opt = torch.optim.LBFGS([w, c, g], max_iter=iters, tolerance_grad=1e-10, tolerance_change=1e-13, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = ce() + l2 * ((w ** 2).sum() + (c ** 2).sum() + (g ** 2).sum()) + smooth * ((g @ D2.T) ** 2).sum()
        loss.backward()
        return loss

    with torch.no_grad():
        start = float(ce())
    opt.step(closure)
    with torch.no_grad():
        end = float(ce())
    return w.detach().numpy(), c.detach().numpy(), g.detach().numpy(), start, end


def likw_of(P, S, c, g) -> np.ndarray:
    """每盤的學出來的證據 (盤, 10, 2)。P (盤, 10, 2)、S (盤, 2, J, B, 10)。"""
    return np.stack([c[s] * P[:, :, s] + np.einsum("gjbr,jb->gr", S[:, s], g[s]) for s in range(2)], 2)


def qmean(X: np.ndarray, qs) -> np.ndarray:
    return np.stack([X[q].mean(0) for q in qs])


def weight_curves(z, side: int) -> list:
    """（看結果用）每個描述值從最低到最高節點，這一手的權重怎麼變（其他描述值在中間節點；相對於全部在中間節點時）。"""
    c, g = float(z["c_all"][side]), z["g_all"][side]
    mid = g[:, NB // 2].sum()
    base = c + mid
    return [(base - g[j, NB // 2] + g[j]) / base for j in range(g.shape[0])]


def run_member(choice: dict, paths: dict, seeds, folds: int, l2: float, smooth: float, log=print) -> tuple[dict, dict]:
    t0 = time.time()
    zs = {t: np.load(paths[t]) for t in ("fit", "val", "pub", "priv")}
    pool = pool_arrays(zs["fit"], zs["val"])
    ng = len(zs["fit"]["y"])
    F = {t: channels(zs[t]) for t in zs}
    cn = F["fit"][1]
    sd = F["fit"][0].reshape(-1, len(cn)).std(0) + 1e-12             # 和 meta_pool 一樣：保留玩家上的標準差
    Fall = {t: F[t][0] / sd for t in zs}
    wanted = list(choice["best"]["weights"])
    if "t_likc" not in wanted or "o_likc" not in wanted:
        raise SystemExit("這個主幹挑到的證據種類沒有 likc，沒有東西可以學每一手的權重")
    fixed = [c for c in wanted if c[2:] != "likc"]
    ufix = [cn.index(c) for c in fixed]
    uall = ufix + [cn.index("t_likc"), cn.index("o_likc")]
    sdl = sd[uall[-2:]]                                               # likc 的標準差（目標、對手）
    beta = choice["best"]["beta"]
    Fp = np.concatenate([Fall["fit"], Fall["val"]])
    # 每一手 → 每盤的節點總和
    sides = {}
    for s in SIDES:
        parts = {t: load_side(moves_path(paths[t], TAGMAP[t], s)) for t in zs}
        for t in zs:
            if not np.array_equal(parts[t]["games"], zs[t]["games"]):
                raise SystemExit(f"每一手原始檔（{TAGMAP[t]} {s}）的盤和特徵檔不一樣")
        sides[s] = dict(pool=concat_sides([parts["fit"], parts["val"]]), pub=parts["pub"], priv=parts["priv"],
                        hold_D=parts["fit"]["D"])
    kn = knots_from(np.concatenate([sides[s]["hold_D"] for s in SIDES]))   # 節點在保留玩家雙方的手上決定
    PS = {}
    for part in ("pool", "pub", "priv"):
        Ps, Ss = zip(*[basis_sums(sides[s][part], kn) for s in SIDES])
        PS[part] = (np.stack(Ps, 2) / sdl, np.stack(Ss, 1) / sdl[None, :, None, None, None])   # 和 likc 通道同一個刻度
    nmv = [len(sides[s]["pool"]["gid"]) for s in SIDES]
    del sides
    log(f"  資料：保留＋驗證 {len(pool['y'])} 盤、每一手 目標 {nmv[0]}／對手 {nmv[1]} 手；節點總和已算好 [{time.time() - t0:.0f}s]")
    bins = None
    if all(extra_path(paths[t]).exists() for t in ("fit", "val")):
        Fb = [ext_channels(zs[t], np.load(extra_path(paths[t]))) for t in ("fit", "val")]
        cnb = Fb[0][1]
        Fbp = np.concatenate([Fb[0][0], Fb[1][0]])
        bins = (Fbp / (Fbp[:ng].reshape(-1, len(cnb)).std(0) + 1e-12), [cnb.index(c) for c in fixed + BINS])

    qt, labt, pqt, f = cv_folds(pool, folds)
    pf = np.array([f[int(p)] for p in pqt])
    allp = np.unique(pool["player"])
    sc = {k: np.zeros(len(qt)) for k in ("plain", "learned", "bins")}
    Pp, Sp = PS["pool"]
    out, params = {}, {}
    nf = len(ufix)
    for k in list(range(folds)) + ["all"]:
        trp = allp if k == "all" else np.array([p for p in allp if f.get(int(p), -1) != k])
        qs, lab = [], []
        for sq in seeds:
            q, l, _ = questions(pool, 40, sq, trp)
            qs += q
            lab.append(l)
        lab = np.concatenate(lab)
        n = np.array([len(q) for q in qs], float)
        Fq_all = question_tensor(Fp, qs)
        w_plain = fit_weights(Fq_all, lab, n, uall, beta, 0.001)         # 起點：A 的每盤合併權重（這次的訓練玩家上重學）
        Sq = qmean(Sp, qs).transpose(0, 4, 1, 2, 3)                        # (題, 10, 2, J, B)
        w, c, g, loss0, loss1 = fit_gam(Fq_all[:, :, ufix], qmean(Pp, qs), Sq, lab, n, beta, w_plain[:nf], w_plain[nf:],
                                        l2=l2, smooth=smooth)
        del Sq
        Lp = likw_of(Pp, Sp, c, g)
        scale = Lp.std((0, 1)) + 1e-12                                    # 存檔前除以標準差（float16 不會溢位；meta_pool 會再標準化）
        out[f"pool_{'all' if k == 'all' else f'k{k}'}"] = (Lp / scale).astype(np.float16)
        params[str(k)] = {"w": w.tolist(), "c": c.tolist(), "w_plain": w_plain.tolist(), "loss_plain": loss0, "loss": loss1}
        if k == "all":
            out["pub_all"] = (likw_of(*PS["pub"], c, g) / scale).astype(np.float16)
            out["priv_all"] = (likw_of(*PS["priv"], c, g) / scale).astype(np.float16)
            out.update(c_all=c, g_all=g, scale_all=scale)
        else:
            te = np.nonzero(pf == k)[0]
            qk = [qt[i] for i in te]
            nk = np.array([len(q) for q in qk], float)
            Fk = question_tensor(Fp, qk)
            sc["plain"][te] = score((nk ** beta)[:, None] * (Fk[:, :, uall] @ w_plain), labt[te])
            Lk = qmean(Lp, qk).sum(2)
            sc["learned"][te] = score((nk ** beta)[:, None] * ((Fk[:, :, ufix] @ w if nf else 0.0) + Lk), labt[te])
            if bins is not None:
                wb = fit_weights(question_tensor(bins[0], qs), lab, n, bins[1], beta, 0.001)
                sc["bins"][te] = score((nk ** beta)[:, None] * (question_tensor(bins[0], qk)[:, :, bins[1]] @ wb), labt[te])
            log(f"  折 {k}：原本 {sc['plain'][te].mean():.4f}  學的每一手權重 {sc['learned'][te].mean():.4f}"
                + (f"  分三組 {sc['bins'][te].mean():.4f}" if bins is not None else "") + f"  [{time.time() - t0:.0f}s]")
    d = sc["learned"] - sc["plain"]
    diag = {"plain": float(sc["plain"].mean()), "learned": float(sc["learned"].mean()), "gain": float(d.mean()),
            "se": per_player_se(d, pqt)}
    if bins is not None:
        db = sc["bins"] - sc["plain"]
        diag.update(bins=float(sc["bins"].mean()), gain_bins=float(db.mean()), se_bins=per_player_se(db, pqt))
    out.update(pool_games=np.concatenate([zs["fit"]["games"], zs["val"]["games"]]), pub_games=zs["pub"]["games"],
               priv_games=zs["priv"]["games"], folds=np.int64(folds),
               fold_players=np.array(sorted(f), np.int64), fold_of=np.array([f[p] for p in sorted(f)], np.int64),
               knots=kn, params=json.dumps(params), diag=json.dumps(diag), seeds=np.asarray(seeds),
               l2=np.float64(l2), smooth=np.float64(smooth))
    return out, diag


def main(argv=None):
    ap = argparse.ArgumentParser(description="讓模型自己學每一手該給多少權重（每個主幹、合併 5 折＋全部玩家）")
    ap.add_argument("--evidence", nargs=5, action="append", required=True, metavar=("FIT", "CHOICE_JSON", "VAL", "PUB", "PRIV"))
    ap.add_argument("--question-seeds", type=int, nargs="+", default=[1, 11, 21])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--l2", type=float, default=1e-3, help="w、c、折線的 L2（和 meta_tied 一樣）")
    ap.add_argument("--smooth", type=float, default=1e-2, help="折線彎曲度的懲罰（大 = 比較直）")
    ap.add_argument("--threads", type=int, default=0, help="CPU 執行緒（0 = torch 預設）")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    ev = load_evidence([tuple(e) for e in a.evidence])
    summary = []
    for (choice, paths), e in zip(ev, a.evidence):
        name = Path(e[0]).name.split("__", 1)[1].removesuffix(".npz")
        print(f"== {name}", flush=True)
        out, diag = run_member(choice, paths, a.question_seeds, a.folds, a.l2, a.smooth, log=lambda s: print(s, flush=True))
        dst = likw_path(e[0])
        np.savez_compressed(dst, **out)
        line = (f"  題目層級（合併 {a.folds} 折）：原本 {diag['plain']:.4f} → 學的每一手權重 {diag['learned']:.4f}"
                f"（{diag['gain']:+.4f} ± {diag['se']:.4f}）")
        if "bins" in diag:
            line += f"；分三組 {diag['bins']:.4f}（{diag['gain_bins']:+.4f} ± {diag['se_bins']:.4f}）"
        print(line + f" → {dst.name}（{dst.stat().st_size / 1e6:.1f} MB）", flush=True)
        z = np.load(dst)
        for s, sn in enumerate(("目標", "對手")):
            cur = weight_curves(z, s)
            print(f"  {sn}每一手的權重（每個描述值 最低 → 最高節點，相對於中間）：" +
                  "  ".join(f"{DESC[j]} {cur[j][0]:.2f}→{cur[j][-1]:.2f}" for j in range(len(DESC))), flush=True)
        summary.append(dict(name=name, **diag))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
