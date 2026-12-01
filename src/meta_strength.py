"""在目前交的合併版上，加強度分數模型（train_strength）的證據（v2026-11-11，notebook 第 20 節）。

兩種證據，都來自 sfeats_*（strength_features）：
  beta  每題的平均強度分數（目標玩家 zt、對手 zo）。每個等級一組係數：常數、zt、zo
        （= 各等級平均不同、變異數共用的高斯判別），加到合併版的 log 機率上。
  cls   強度分數模型的 10 級分類頭（聚合後才算損失的那個）：目標、對手各一個係數，10 個等級共用。
  both  兩者一起。

係數在**保留玩家**上學（基準 = r09 特徵 + 保留玩家權重，和 meta_extra 一樣：r06、r10 看過保留玩家，不能當基準），
用哪一種、n^β 的 β、L2 也只看保留玩家的交叉驗證（按玩家分折）。驗證玩家（198 位）完全沒參與，分數是誠實估計；
和目前交的合併版配對比較，進步超過 --min-gain（預設 0.005）才寫 submission。

  python -m src.meta_strength \\
      --fit-feats r09/feats_holdout__r09.npz --fit-choice r10/meta_tied_choice.json --fit-sfeats s01/sfeats_holdout__s01.npz \\
      --member r06/meta_tied_choice.json r06/feats_val.npz r06/feats_test_public.npz r06/feats_test_private.npz \\
      --member r10/meta_tied_choice.json r10/feats_val.npz r10/feats_test_public.npz r10/feats_test_private.npz \\
      --eval-sfeats s01/sfeats_val__s01.npz --test-sfeats s01/sfeats_test_public__s01.npz s01/sfeats_test_private__s01.npz \\
      --out meta/s01 --submission predictions/xxx.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.meta_blend import blend, log_softmax, member_logits, test_questions
from src.meta_tied import per_player_se, same_games, score
from src.rank_metric import LEVEL_ORDER, bayes_decision, make_questions

VARIANTS = ("beta", "cls", "both")
BETAS = (0.0, 0.25)
L2S = (1e-3, 1e-2, 1e-1)
K = 10
NPHI = 3            # 每個等級：常數、zt、zo。試過再加二次項（6 個）：保留玩家的交叉驗證反而變差（過擬合）
Z_CLIP = 4.0


def question_feats(sz, qs) -> dict:
    """每題：目標／對手的平均 β、cls 頭的平均 log 機率（10 個等級之間減掉平均）。"""
    names = [str(n) for n in sz["names"]]
    col = {n: i for i, n in enumerate(names)}
    X = sz["X"].astype(np.float64)
    out = {}
    for s in "to":
        b = X[:, col[f"{s}_beta"]]
        S = X[:, [col[f"{s}_slp_{k}"] for k in range(K)]]
        S = S - S.mean(1, keepdims=True)
        out[f"b{s}"] = np.array([b[q].mean() for q in qs])
        out[f"S{s}"] = np.stack([S[q].mean(0) for q in qs])
    return out


def fit_stats(qf: dict) -> dict:
    return {"mu_t": float(qf["bt"].mean()), "sd_t": float(qf["bt"].std() + 1e-9),
            "mu_o": float(qf["bo"].mean()), "sd_o": float(qf["bo"].std() + 1e-9),
            "sd_St": float(qf["St"].std() + 1e-9), "sd_So": float(qf["So"].std() + 1e-9)}


def bases(qf: dict, st: dict, variant: str) -> np.ndarray:
    """(題, 10, J)：額外的 log 機率 = bases @ θ。beta：J = 30（每個等級 3 個）；cls：J = 2。"""
    if variant not in VARIANTS:
        raise ValueError(f"variant 只能是 {VARIANTS}")
    Q = len(qf["bt"])
    parts = []
    if variant in ("beta", "both"):
        zt = np.clip((qf["bt"] - st["mu_t"]) / st["sd_t"], -Z_CLIP, Z_CLIP)
        zo = np.clip((qf["bo"] - st["mu_o"]) / st["sd_o"], -Z_CLIP, Z_CLIP)
        phi = np.stack([np.ones(Q), zt, zo], 1)
        B = np.zeros((Q, K, K * NPHI))
        for k in range(K):
            B[:, k, k * NPHI:(k + 1) * NPHI] = phi
        parts.append(B)
    if variant in ("cls", "both"):
        parts.append(np.stack([qf["St"] / st["sd_St"], qf["So"] / st["sd_So"]], 2))
    return np.concatenate(parts, 2)


def nll_of(L: np.ndarray, lab: np.ndarray) -> float:
    return float(-log_softmax(L)[np.arange(len(lab)), lab].mean())


def fit_theta(L: np.ndarray, B: np.ndarray, n: np.ndarray, lab: np.ndarray, beta: float, l2: float) -> np.ndarray:
    """題目層級的交叉熵（L-BFGS，解析梯度）：log 機率 = L + n^β · (B @ θ)。對 θ 是凸的。"""
    from scipy.optimize import minimize

    Bs = B * (n ** beta)[:, None, None]
    Q, rows = len(lab), np.arange(len(lab))

    def f(th):
        lp = log_softmax(L + Bs @ th)
        P = np.exp(lp)
        P[rows, lab] -= 1.0
        return -lp[rows, lab].mean() + l2 * th @ th, np.einsum("qk,qkj->j", P, Bs) / Q + 2 * l2 * th

    return minimize(f, np.zeros(B.shape[2]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


def apply(L, B, n, beta, theta):
    return L + (n ** beta)[:, None] * (B @ theta)


def cv_fit(L, B, n, lab, players, beta, l2, folds, seed=0):
    """按玩家分折：回傳每題的（沒看過這位玩家的係數算出來的）log 機率。"""
    up = np.unique(players)
    f = {p: i % folds for i, p in enumerate(np.random.default_rng(seed).permutation(up))}
    fold = np.array([f[p] for p in players])
    out = np.zeros_like(L)
    for k in range(folds):
        tr, te = fold != k, fold == k
        out[te] = apply(L[te], B[te], n[te], beta, fit_theta(L[tr], B[tr], n[tr], lab[tr], beta, l2))
    return out


def check_same(z, s, what: str) -> None:
    for k in ("games", "player"):
        if not np.array_equal(np.asarray(z[k]), np.asarray(s[k])):
            raise SystemExit(f"{what}：強度特徵和落子特徵不是同一批棋（{k} 不一樣）。"
                             "強度分數模型要和 r09 用同樣的 --seed、--val-*、--holdout-* 設定訓練")


def main(argv=None):
    ap = argparse.ArgumentParser(description="合併版 + 強度分數模型的證據")
    ap.add_argument("--fit-feats", required=True, type=Path, help="r09 保留玩家的特徵檔（move_features --split holdout）")
    ap.add_argument("--fit-choice", required=True, type=Path, help="保留玩家上學的那組權重（第 15 節的 meta_tied_choice.json）")
    ap.add_argument("--fit-sfeats", required=True, type=Path, help="保留玩家的強度特徵（strength_features --split holdout）")
    ap.add_argument("--member", nargs=4, action="append", required=True,
                    metavar=("CHOICE_JSON", "VAL_FEATS", "PUB_FEATS", "PRIV_FEATS"))
    ap.add_argument("--weights", type=float, nargs="*", default=None)
    ap.add_argument("--eval-sfeats", required=True, type=Path, help="驗證玩家的強度特徵")
    ap.add_argument("--test-sfeats", type=Path, nargs="*", default=[], help="測試題的強度特徵（public 在前）")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--write-anyway", action="store_true")
    a = ap.parse_args(argv)
    wts = a.weights or [1.0] * len(a.member)
    if len(wts) != len(a.member):
        raise SystemExit(f"--weights 要有 {len(a.member)} 個")

    # 保留玩家：基準 = r09 特徵 + 保留玩家上學的權重
    zf, sf = np.load(a.fit_feats), np.load(a.fit_sfeats)
    check_same(zf, sf, "保留玩家")
    cf = json.loads(a.fit_choice.read_text(encoding="utf-8"))
    yf, pf = zf["y"].astype(int), zf["player"]
    qf, labf, pqf = make_questions(pf, yf, 40, "test", seed=1)
    nf = np.array([len(q) for q in qf], float)
    Lf = member_logits(cf, zf, qf)
    # 驗證玩家：基準 = 目前交的合併版
    choices = [json.loads(Path(c).read_text(encoding="utf-8")) for c, *_ in a.member]
    zv = [np.load(v) for _, v, _, _ in a.member]
    for z in zv[1:]:
        same_games(zv[0], z, "--member 的驗證特徵")
    se = np.load(a.eval_sfeats)
    check_same(zv[0], se, "驗證玩家")
    ye, pe = zv[0]["y"].astype(int), zv[0]["player"]
    if np.isin(np.unique(pf), np.unique(pe)).any():
        raise SystemExit("保留玩家和驗證玩家有重疊")
    qe, labe, pqe = make_questions(pe, ye, 80, "test", seed=int(zv[0]["seed"]) + 1009)
    ne = np.array([len(q) for q in qe], float)
    Le = blend([member_logits(c, z, qe) for c, z in zip(choices, zv)], wts)
    s0f, s0 = score(Lf, labf), score(Le, labe)
    print(f"保留玩家 {len(np.unique(pf))} 位 / {len(qf)} 題（基準 {s0f.mean():.4f}）| "
          f"驗證玩家 {len(np.unique(pe))} 位 / {len(qe)} 題，目前交的合併版 {s0.mean():.4f}", flush=True)

    Ff, Fe = question_feats(sf, qf), question_feats(se, qe)
    st = fit_stats(Ff)
    cc = lambda x, y: float(np.corrcoef(x, y)[0, 1])  # noqa: E731
    print(f"每題平均 β 和等級的相關：保留玩家 目標 {cc(Ff['bt'], labf):.3f}、對手 {cc(Ff['bo'], labf):.3f}｜"
          f"驗證玩家 目標 {cc(Fe['bt'], labe):.3f}、對手 {cc(Fe['bo'], labe):.3f}")

    rows, fitted = [], {}
    zero_f, zero_e = np.zeros_like(Lf), np.zeros_like(Le)
    for v in a.variants:
        Bf, Be = bases(Ff, st, v), bases(Fe, st, v)
        # 單獨用（不加在合併版上）：這種證據自己有多強
        th0 = fit_theta(zero_f, Bf, nf, labf, 0.25, L2S[0])
        alone = score(apply(zero_e, Be, ne, 0.25, th0), labe).mean()
        best = None
        for beta in BETAS:
            for l2 in L2S:
                Lcv = cv_fit(Lf, Bf, nf, labf, pqf, beta, l2, a.folds)
                r = {"beta": beta, "l2": l2, "cv_nll": nll_of(Lcv, labf), "cv_score": float(score(Lcv, labf).mean())}
                if best is None or r["cv_nll"] < best["cv_nll"]:
                    best = r
        theta = fit_theta(Lf, Bf, nf, labf, best["beta"], best["l2"])
        sv = score(apply(Le, Be, ne, best["beta"], theta), labe)
        row = {"variant": v, **best, "cv_gain": float(best["cv_score"] - s0f.mean()), "alone": float(alone),
               "eval": float(sv.mean()), "gain": float(sv.mean() - s0.mean()), "gain_se": per_player_se(sv - s0, pqe)}
        rows.append(row)
        fitted[v] = theta
        print(f"  {v:5s} β={row['beta']:<4} L2={row['l2']:<5g} | 單獨用（驗證）{alone:.4f} | 保留玩家交叉驗證 {row['cv_score']:.4f}（{row['cv_gain']:+.4f}，"
              f"對數損失 {row['cv_nll']:.4f}）| 驗證 {row['eval']:.4f}（比目前交的 {row['gain']:+.4f} ± {row['gain_se']:.4f}）", flush=True)
    base_nll = nll_of(Lf, labf)
    # 挑哪一種只看保留玩家的交叉驗證（對數損失）；都沒有比不加好，就是沒有幫助
    pick = min(rows, key=lambda r: r["cv_nll"])
    helps = pick["cv_nll"] < base_nll
    worth = helps and pick["gain"] > a.min_gain
    print(f"不加任何東西：保留玩家對數損失 {base_nll:.4f}")
    print(f"挑到 {pick['variant']}（依保留玩家）：驗證比目前交的 {pick['gain']:+.4f} ± {pick['gain_se']:.4f} → "
          + ("值得換" if worth else ("保留玩家上就沒有比較好，不採用" if not helps else f"沒超過 {a.min_gain}，不建議換")))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "meta_strength_choice.json").write_text(json.dumps(
        {"rows": rows, "pick": pick, "worth_it": bool(worth), "base_cv_nll": base_nll, "stats": st,
         "theta": fitted[pick["variant"]].tolist(), "members": [m[0] for m in a.member], "weights": wts,
         "fit_feats": str(a.fit_feats), "fit_choice": str(a.fit_choice), "fit_sfeats": str(a.fit_sfeats),
         "eval_sfeats": str(a.eval_sfeats), "current_score": float(s0.mean())}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"已寫入 {a.out / 'meta_strength_choice.json'}")

    if a.submission is None or not (worth or a.write_anyway):
        if a.submission is not None:
            print("沒有產生 submission；目前交的維持不變")
        return
    if len(a.test_sfeats) != 2:
        raise SystemExit("要給兩份 --test-sfeats（public 在前）")
    theta = fitted[pick["variant"]]
    out_rows = []
    for col, tp in zip((2, 3), a.test_sfeats):
        zs = [np.load(m[col]) for m in a.member]
        for z in zs[1:]:
            if not (np.array_equal(zs[0]["player"], z["player"]) and np.array_equal(zs[0]["set_keys"], z["set_keys"])):
                raise SystemExit(f"{tp.name}：各成員的測試特徵不是同一批題目")
        stt = np.load(tp)
        check_same(zs[0], stt, f"測試題 {tp.name}")
        qs, keys = test_questions(zs[0])
        n = np.array([len(q) for q in qs], float)
        L = blend([member_logits(c, z, qs) for c, z in zip(choices, zs)], wts)
        L = apply(L, bases(question_feats(stt, qs), st, pick["variant"]), n, pick["beta"], theta)
        p = np.exp(L - L.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out_rows += [(k, LEVEL_ORDER[int(x)]) for k, x in zip(keys, bayes_decision(p))]
        print(f"{tp.name}：{len(qs)} 題")
    a.submission.parent.mkdir(parents=True, exist_ok=True)
    with a.submission.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["question_id", "pred_rank"])
        wr.writerows(out_rows)
    print(f"寫入 {a.submission}（{len(out_rows)} 題）")


if __name__ == "__main__":
    main()
