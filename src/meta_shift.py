"""合併版 + 等級平移（v2026-11-11c，notebook 第 21 節）：用幾個「模型純量」把每題的 log 機率往上或往下推一點。

每題的 log 機率改成  L[k] + (F · w) × (k − 4.5)：F·w > 0 就整體往高等級推，< 0 往低等級推。
F 是每題各盤平均的純量（先在每個特徵檔自己的棋上標準化）：
  t_lik_all / o_lik_all  目標玩家／對手的手，在 10 個等級的 policy 下的平均 log 機率（「好不好猜」）
  t_top1 / o_top1        是各等級 policy 第一選擇的比例
  t_ent / o_ent          各等級 policy 的熵
  t_minus_o              目標玩家那一方估出來的等級 − 對手那一方估出來的等級
依據（11/10～11/11 的分析）：控制了估出來的等級之後，目標玩家的手越好猜，標籤越高
（每位玩家用全部的盤算偏相關：保留玩家 794 位 +0.11、驗證玩家 198 位 +0.26）。單一個 t_lik_all 就有大部分的效果。

w 在**保留玩家**上學（基準 = r09 特徵 + 保留玩家權重，和 meta_extra / meta_strength 一樣），
用哪幾個純量、L2 只看保留玩家的交叉驗證（按玩家分折）。驗證玩家完全沒參與，分數是誠實估計；
和 --baseline-members 指定的「目前交的」配對比較，進步超過 --min-gain（預設 0.005）才寫 submission。

  python -m src.meta_shift --fit-feats r09/feats_holdout__r09.npz --fit-choice r10/meta_tied_choice.json \\
      --member r06/meta_tied_choice.json r06_val r06_pub r06_priv \\
      --member r10/meta_tied_choice.json r10_val r10_pub r10_priv \\
      --member r10/meta_tied_choice.json r11_val r11_pub r11_priv \\
      --baseline-members 2 --out meta/shift --submission predictions/xxx.csv

v2026-11-12b：--baseline-shift <上一次的 meta_shift_choice.json>
  目前交的那一份自己就有平移時用（11/11 起交的 = 三個合併 + 平移）。給了之後，「目前交的」=
  前 N 個成員照**那一次的權重**合併，再加**那一次挑到的那組平移**（純量只用這 N 個成員算），
  這樣配對比較的對象才是真正交出去的那一份；N 要等於那一次的成員數。第 22 節加 KataGo 主幹那個成員時用。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.meta_blend import blend, member_logits, test_questions
from src.meta_strength import apply, cv_fit, fit_theta, nll_of
from src.meta_tied import per_player_se, same_games, score
from src.rank_metric import LEVEL_ORDER, bayes_decision, make_questions

SCALARS = ("t_top1", "o_top1", "t_lik_all", "o_lik_all", "t_ent", "o_ent", "t_minus_o")
VARIANTS = {
    "全部 7 個": list(SCALARS),
    "lik+ent": ["t_lik_all", "o_lik_all", "t_ent"],
    "top1+lik": ["t_top1", "t_lik_all"],
    "lik": ["t_lik_all"],
}
L2S = (1e-3, 1e-2, 3e-2)
K = 10
CTR = np.arange(K) - (K - 1) / 2


def game_scalars(z) -> np.ndarray:
    """(盤, 7)：每盤的純量，已在這個特徵檔自己的棋上標準化（不同模型的刻度不同，各自標準化才能互相套用）。"""
    names = [str(n) for n in z["names"]]
    col = {n: i for i, n in enumerate(names)}
    X = np.asarray(z["X"], dtype=np.float64)

    def over_ranks(side, base):
        return X[:, [col[f"{side}_{base}_{k}"] for k in range(K)]]

    def level(side):
        lp = over_ranks(side, "lp")
        p = np.exp(lp - lp.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)) @ np.arange(K)

    G = np.stack([over_ranks("t", "top1").mean(1), over_ranks("o", "top1").mean(1),
                  X[:, col["t_lik_all"]], X[:, col["o_lik_all"]],
                  over_ranks("t", "ent").mean(1), over_ranks("o", "ent").mean(1),
                  level("t") - level("o")], 1)
    return (G - np.nanmean(G, 0)) / (np.nanstd(G, 0) + 1e-9)


def question_scalars(zs, qs) -> np.ndarray:
    """(題, 7)：各盤平均；有好幾個成員就再平均。"""
    out = []
    for z in zs:
        G = game_scalars(z)
        out.append(np.stack([np.nanmean(G[q], 0) for q in qs]))
    return np.mean(out, 0)


def shift_bases(F: np.ndarray, use: list[int]) -> np.ndarray:
    """(題, 10, 幾個純量)：bases @ w = (F·w) × (k − 4.5)。"""
    return F[:, None, use] * CTR[None, :, None]


def main(argv=None):
    ap = argparse.ArgumentParser(description="合併版 + 模型純量的等級平移")
    ap.add_argument("--fit-feats", required=True, type=Path, help="r09 保留玩家的特徵檔（move_features --split holdout）")
    ap.add_argument("--fit-choice", required=True, type=Path, help="保留玩家上學的那組權重（第 15 節的 meta_tied_choice.json）")
    ap.add_argument("--member", nargs=4, action="append", required=True,
                    metavar=("CHOICE_JSON", "VAL_FEATS", "PUB_FEATS", "PRIV_FEATS"))
    ap.add_argument("--weights", type=float, nargs="*", default=None, help="預設各成員一樣")
    ap.add_argument("--baseline-members", type=int, default=0,
                    help="目前交的 = 前 N 個成員的合併（0 = 全部成員的合併，也就是只比有沒有平移）")
    ap.add_argument("--baseline-shift", type=Path, default=None,
                    help="目前交的那一份的 meta_shift_choice.json：「目前交的」= 前 N 個成員照那一次的權重合併 + 那一次挑到的平移")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--write-anyway", action="store_true")
    a = ap.parse_args(argv)
    m = len(a.member)
    wts = a.weights or [1.0] * m
    if len(wts) != m:
        raise SystemExit(f"--weights 要有 {m} 個")
    nb = a.baseline_members or m
    if not 1 <= nb <= m:
        raise SystemExit(f"--baseline-members 要在 1～{m} 之間")
    bwts, buse, bw = wts[:nb], None, None                  # 目前交的：合併權重、平移用的純量、平移係數
    if a.baseline_shift is not None:
        bs = json.loads(a.baseline_shift.read_text(encoding="utf-8"))
        if len(bs["members"]) != nb:
            raise SystemExit(f"--baseline-shift 那一次有 {len(bs['members'])} 個成員，--baseline-members 要給 {len(bs['members'])}")
        if not bs.get("worth_it"):
            raise SystemExit("--baseline-shift 那一次判斷不值得換（沒有採用平移）：不要給 --baseline-shift")
        bwts = [float(x) for x in bs["weights"]]
        buse = [SCALARS.index(x) for x in bs["pick"]["scalars"]]
        bw = np.asarray(bs["pick"]["w"], float)

    # 保留玩家：基準 = r09 特徵 + 保留玩家上學的權重
    zf = np.load(a.fit_feats)
    cf = json.loads(a.fit_choice.read_text(encoding="utf-8"))
    yf, pf = zf["y"].astype(int), zf["player"]
    qf, labf, pqf = make_questions(pf, yf, 40, "test", seed=1)
    nf = np.array([len(q) for q in qf], float)
    Lf = member_logits(cf, zf, qf)
    Ff = question_scalars([zf], qf)
    # 驗證玩家
    choices = [json.loads(Path(c).read_text(encoding="utf-8")) for c, *_ in a.member]
    zv = [np.load(v) for _, v, _, _ in a.member]
    for z in zv[1:]:
        same_games(zv[0], z, "--member 的驗證特徵")
    ye, pe = zv[0]["y"].astype(int), zv[0]["player"]
    if np.isin(np.unique(pf), np.unique(pe)).any():
        raise SystemExit("保留玩家和驗證玩家有重疊")
    qe, labe, pqe = make_questions(pe, ye, 80, "test", seed=int(zv[0]["seed"]) + 1009)
    ne = np.array([len(q) for q in qe], float)
    Ls = [member_logits(c, z, qe) for c, z in zip(choices, zv)]
    Lbase, Lfull = blend(Ls[:nb], bwts), blend(Ls, wts)
    if bw is not None:
        Lbase = apply(Lbase, shift_bases(question_scalars(zv[:nb], qe), buse), ne, 0.0, bw)
    Fe = question_scalars(zv, qe)
    s0f, s0, sfull = score(Lf, labf), score(Lbase, labe), score(Lfull, labe)
    print(f"保留玩家 {len(np.unique(pf))} 位 / {len(qf)} 題（基準 {s0f.mean():.4f}）| 驗證玩家 {len(np.unique(pe))} 位 / {len(qe)} 題")
    print(f"目前交的（前 {nb} 個成員的合併" + (" + 上一次的平移" if bw is not None else "") + f"）：{s0.mean():.4f}")
    if nb < m or bw is not None:
        print(f"全部 {m} 個成員的合併（還沒平移）：{sfull.mean():.4f}，比目前交的 {sfull.mean() - s0.mean():+.4f} ± {per_player_se(sfull - s0, pqe):.4f}")

    base_nll = nll_of(Lf, labf)
    rows, fitted = [], {}
    for vn, sc in VARIANTS.items():
        use = [SCALARS.index(s) for s in sc]
        Bf, Be = shift_bases(Ff, use), shift_bases(Fe, use)
        best = None
        for l2 in L2S:
            Lcv = cv_fit(Lf, Bf, nf, labf, pqf, 0.0, l2, a.folds)
            scv = score(Lcv, labf)
            r = {"l2": l2, "cv_nll": nll_of(Lcv, labf), "cv_score": float(scv.mean()),
                 "cv_gain": float(scv.mean() - s0f.mean()), "cv_gain_se": per_player_se(scv - s0f, pqf)}
            if best is None or r["cv_nll"] < best["cv_nll"]:
                best = r
        w = fit_theta(Lf, Bf, nf, labf, 0.0, best["l2"])
        sv = score(apply(Lfull, Be, ne, 0.0, w), labe)
        row = {"variant": vn, "scalars": sc, **best, "w": w.tolist(), "eval": float(sv.mean()),
               "gain": float(sv.mean() - s0.mean()), "gain_se": per_player_se(sv - s0, pqe),
               "gain_vs_full": float(sv.mean() - sfull.mean()), "gain_vs_full_se": per_player_se(sv - sfull, pqe)}
        rows.append(row)
        fitted[vn] = (use, w)
        print(f"  {vn:9s} L2={row['l2']:<5g} | 保留玩家交叉驗證 {row['cv_gain']:+.4f} ± {row['cv_gain_se']:.4f}（對數損失 {row['cv_nll']:.4f}）| "
              f"驗證 {row['eval']:.4f}：比目前交的 {row['gain']:+.4f} ± {row['gain_se']:.4f}、只算平移 {row['gain_vs_full']:+.4f} ± {row['gain_vs_full_se']:.4f}"
              f" | w = " + " ".join(f"{s}:{x:+.2f}" for s, x in zip(sc, w)), flush=True)
    print(f"不平移：保留玩家對數損失 {base_nll:.4f}")
    pick = min(rows, key=lambda r: r["cv_nll"])
    helps = pick["cv_nll"] < base_nll
    worth = helps and pick["gain"] > a.min_gain
    print(f"挑到「{pick['variant']}」（依保留玩家）：驗證比目前交的 {pick['gain']:+.4f} ± {pick['gain_se']:.4f} → "
          + ("值得換" if worth else ("保留玩家上就沒有比較好，不採用" if not helps else f"沒超過 {a.min_gain}，不建議換")))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "meta_shift_choice.json").write_text(json.dumps(
        {"rows": rows, "pick": pick, "worth_it": bool(worth), "base_cv_nll": base_nll, "members": [x[0] for x in a.member],
         "weights": wts, "baseline_members": nb, "baseline_score": float(s0.mean()), "full_blend_score": float(sfull.mean()),
         "baseline_shift": None if a.baseline_shift is None else str(a.baseline_shift),
         "fit_feats": str(a.fit_feats), "fit_choice": str(a.fit_choice)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {a.out / 'meta_shift_choice.json'}")

    if a.submission is None or not (worth or a.write_anyway):
        if a.submission is not None:
            print("沒有產生 submission；目前交的維持不變")
        return
    use, w = fitted[pick["variant"]]
    out_rows, changed = [], 0
    for col, split in ((2, "public"), (3, "private")):
        zs = [np.load(mem[col]) for mem in a.member]
        for z in zs[1:]:
            if not (np.array_equal(zs[0]["player"], z["player"]) and np.array_equal(zs[0]["set_keys"], z["set_keys"])):
                raise SystemExit(f"{split}：各成員的測試特徵不是同一批題目")
        qs, keys = test_questions(zs[0])
        n = np.array([len(q) for q in qs], float)
        Lm = [member_logits(c, z, qs) for c, z in zip(choices, zs)]
        L = apply(blend(Lm, wts), shift_bases(question_scalars(zs, qs), use), n, 0.0, w)

        def decide(x):
            p = np.exp(x - x.max(1, keepdims=True))
            return bayes_decision(p / p.sum(1, keepdims=True))
        d = decide(L)
        Lb = blend(Lm[:nb], bwts)
        if bw is not None:
            Lb = apply(Lb, shift_bases(question_scalars(zs[:nb], qs), buse), n, 0.0, bw)
        changed += int((d != decide(Lb)).sum())
        out_rows += [(k, LEVEL_ORDER[int(x)]) for k, x in zip(keys, d)]
        print(f"{split}：{len(qs)} 題")
    a.submission.parent.mkdir(parents=True, exist_ok=True)
    with a.submission.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["question_id", "pred_rank"])
        wr.writerows(out_rows)
    print(f"寫入 {a.submission}（{len(out_rows)} 題；和目前交的不同的有 {changed} 題）")


if __name__ == "__main__":
    main()
