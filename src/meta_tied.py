"""階段 A／B'（v2026-11-06b）：等級共用權重的證據合併。

每個等級 k 的題目分數 = n^β × Σ_c w_c × 特徵_c[k]（各盤平均），c 是「一種證據」（例如目標玩家的等級 log 機率、
對手那一方 policy 對實際那一手的 log 機率、熵…），**權重 w_c 十個等級共用**，所以只有幾個到十幾個參數。
（v2026-11-06 的試驗：每盤分類器單盤變好、題目變差；等級共用權重在驗證玩家上 +0.007～+0.017。）

這支程式用 --fit 那份特徵（例如 2,000 位訓練玩家）學權重，在 --eval（198 位驗證玩家）上計分，
和目前交的 r06 + a=0.8（τβ 照第 7.6 節的方法挑）比。挑哪一組特徵只看 --fit 上的交叉驗證，
所以 --eval 的分數是誠實估計。另外印出以驗證玩家為單位的配對標準誤。

  python -m src.meta_tied --fit .../feats_train_sample__r06.npz --eval .../feats_val__r06.npz --out .../meta/r06 \\
      --test .../feats_test_public__r06.npz .../feats_test_private__r06.npz --submission .../predictions/xxx.csv

給了 --test 而且判斷值得（誠實估計進步 > 0.01；或加 --write-anyway），就用挑到的設定（在 --fit 全部玩家上學的權重）
對測試題出答案：每題 = 同一個 question 的各盤平均 → 貝氏決策，public 在前、private 在後合併成一份。

階段 B（v2026-11-07）：--fit 改用 r09 訓練時**完全沒看過**的保留玩家（move_features --split holdout），
在他們身上學到的權重沒有「看過的玩家 lp 過度自信」的偏差，--fit 上的交叉驗證也變成誠實估計。
  --eval-alt / --test-alt  同一組權重直接套到 r06 的特徵（r06 用全部訓練玩家練、比 r09 多約 1 成資料）
  --current / --current-eval  和目前交的那一份（v2026-11-06b 的設定）配對比較；比它進步超過 0.005 才建議換

  python -m src.meta_tied --fit .../r09/feats_holdout__r09.npz --eval .../r09/feats_val__r09.npz --out .../meta/r09 \\
      --eval-alt .../r06/feats_val__r06.npz --test r09_pub r09_priv --test-alt r06_pub r06_priv \\
      --current .../r06/meta_tied_choice.json --current-eval .../r06/feats_val__r06.npz --submission ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.rank_metric import (BETA_GRID, NEIGHBOR_CREDIT, TAU_GRID, _scores_and_nll, bayes_decision,
                             make_questions, question_means)

BASES = ("lp", "likc", "likc_ph0", "likc_ph1", "likc_ph2", "likc_std", "best", "top1", "ent")
VARIANTS = {
    "lp": [("t", "lp"), ("o", "lp")],
    "lp+likc": [("t", "lp"), ("o", "lp"), ("t", "likc"), ("o", "likc")],
    "lp+likc+ent": [("t", "lp"), ("o", "lp"), ("t", "likc"), ("o", "likc"), ("t", "ent"), ("o", "ent")],
    "lp+likc+top1": [("t", "lp"), ("o", "lp"), ("t", "likc"), ("o", "likc"), ("t", "top1"), ("o", "top1")],
    "lp+likc+ph": [("t", "lp"), ("o", "lp")] + [(s, f"likc_ph{p}") for s in "to" for p in range(3)],
    "全部": [(s, b) for s in "to" for b in BASES],
}
BETAS = (0.0, 0.25)
L2S = (1e-3, 1e-2)


def channels(z) -> tuple[np.ndarray, list[str]]:
    """(盤, 10, 18)：每種證據每個等級一個值，先在 10 個等級之間減掉平均（softmax 只看差）。"""
    names = [str(n) for n in z["names"]]
    col = {n: i for i, n in enumerate(names)}
    X = z["X"].astype(np.float64)
    out, cn = [], []
    for s in "to":
        for b in BASES:
            B = np.stack([X[:, col[f"{s}_{b}_{k}"]] for k in range(10)], 1)
            out.append(B - B.mean(1, keepdims=True))
            cn.append(f"{s}_{b}")
    return np.stack(out, 2), cn


def question_tensor(F: np.ndarray, qs) -> np.ndarray:
    return np.stack([F[q].mean(0) for q in qs])


def score(logit: np.ndarray, lab: np.ndarray) -> np.ndarray:
    p = np.exp(logit - logit.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    d = np.abs(bayes_decision(p) - lab)
    return np.where(d == 0, 1.0, np.where(d == 1, NEIGHBOR_CREDIT, 0.0))


def fit_weights(Fq: np.ndarray, lab: np.ndarray, n: np.ndarray, use: list[int], beta: float, l2: float) -> np.ndarray:
    """題目層級的交叉熵（L-BFGS）。Fq: (題, 10, 證據種類)。"""
    import torch

    Ft = torch.tensor(Fq[:, :, use], dtype=torch.float64)
    yt = torch.tensor(lab)
    nt = torch.tensor(n, dtype=torch.float64)[:, None] ** beta
    w = torch.zeros(len(use), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy((Ft @ w) * nt, yt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def predict(Fq, n, use, w, beta):
    return (Fq[:, :, use] @ w) * (n[:, None] ** beta)


def baseline_fit(Mb, n, lab):
    """目前交的做法：r06 + a=0.8 的每盤分數，τβ 用對數損失挑（和 decision_metrics 一樣）。"""
    best = None
    for b in BETA_GRID:
        for t in TAU_GRID:
            _, l = _scores_and_nll(Mb, n, lab, t, b)
            if best is None or l.mean() < best[0]:
                best = (l.mean(), t, b)
    return best[1], best[2]


def per_player_se(diff: np.ndarray, players: np.ndarray) -> float:
    up = np.unique(players)
    pp = np.array([diff[players == p].mean() for p in up])
    return float(pp.std(ddof=1) / np.sqrt(len(up)))


MIN_SWITCH = 0.005        # 和「目前交的」比，進步超過這個才建議換（和 opponent_combo 一樣）


def same_games(z1, z2, what: str) -> None:
    for k in ("games", "y", "player", "seed"):
        if not np.array_equal(z1[k], z2[k]):
            raise SystemExit(f"{what} 的驗證盤和 --eval 不同（{k} 不一樣）：要是同一批驗證玩家、同一個切法")


def current_scores(choice_path: Path, feats_path: Path, ze, qe, ne, labe) -> np.ndarray:
    """「目前交的」那一份 meta_tied 設定（它的 meta_tied_choice.json）在驗證題上的每題分數。"""
    js = json.loads(Path(choice_path).read_text(encoding="utf-8"))
    zc = np.load(feats_path)
    same_games(ze, zc, "--current-eval")
    Fc, cn = channels(zc)
    if list(cn) != list(js["channels"]):
        raise SystemExit(f"{choice_path} 的證據種類和現在的程式不同")
    Fc = Fc / np.asarray(js["std"])
    b = js["best"]
    use = [cn.index(k) for k in b["weights"]]
    w = np.array(list(b["weights"].values()))
    return score(predict(question_tensor(Fc, qe), ne, use, w, b["beta"]), labe)


def main(argv=None):
    ap = argparse.ArgumentParser(description="等級共用權重：在 --fit 上學、在 --eval 上誠實計分")
    ap.add_argument("--fit", required=True, type=Path)
    ap.add_argument("--eval", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fit-questions", type=int, default=40, help="--fit 每位玩家出幾題（題目只用來學權重）")
    ap.add_argument("--test", type=Path, nargs="*", default=[], help="測試題的特徵（public 在前、private 在後）")
    ap.add_argument("--submission", type=Path, default=None, help="合併後的 submission csv")
    ap.add_argument("--write-anyway", action="store_true", help="沒有過門檻也寫 submission（核對用）")
    ap.add_argument("--eval-alt", type=Path, default=None,
                    help="階段 B：另一個模型（例如 r06）在同一批驗證盤上的特徵。權重照樣用 --fit 學的，"
                         "看「在保留玩家上學到的權重」直接套到另一個模型上會不會更好")
    ap.add_argument("--test-alt", type=Path, nargs="*", default=[], help="--eval-alt 那個模型的測試題特徵（public 在前）")
    ap.add_argument("--current", type=Path, default=None,
                    help="目前交的 meta_tied 設定（它的 meta_tied_choice.json）；給了就和它配對比較")
    ap.add_argument("--current-eval", type=Path, default=None, help="--current 那個模型在驗證盤上的特徵")
    a = ap.parse_args(argv)
    if (a.current is None) != (a.current_eval is None):
        raise SystemExit("--current 和 --current-eval 要一起給")

    zf, ze = np.load(a.fit), np.load(a.eval)
    za = np.load(a.eval_alt) if a.eval_alt is not None else None
    if za is not None:
        same_games(ze, za, "--eval-alt")
    Ff, cn = channels(zf)
    Fe, _ = channels(ze)
    sd = Ff.reshape(-1, Ff.shape[2]).std(0) + 1e-9           # 標準化只用 --fit
    Ff, Fe = Ff / sd, Fe / sd
    yf, pf = zf["y"].astype(int), zf["player"]
    ye, pe = ze["y"].astype(int), ze["player"]
    if np.isin(np.unique(pf), np.unique(pe)).any():
        raise SystemExit("--fit 和 --eval 有同一位玩家：--eval 的分數就不是誠實估計了")
    s2 = int(ze["seed"]) + 1009                               # 和 decision_metrics / 第 7.6 節同一組題目
    qf, labf, pqf = make_questions(pf, yf, a.fit_questions, "test", seed=1)
    qe, labe, pqe = make_questions(pe, ye, 80, "test", seed=s2)
    nf = np.array([len(q) for q in qf], float)
    ne = np.array([len(q) for q in qe], float)
    Fqf, Fqe = question_tensor(Ff, qf), question_tensor(Fe, qe)
    Fqa = question_tensor(channels(za)[0] / sd, qe) if za is not None else None
    print(f"學權重：{len(np.unique(pf))} 位玩家 / {len(yf)} 盤 / {len(qf)} 題 | 計分：{len(np.unique(pe))} 位 / {len(ye)} 盤 / {len(qe)} 題")

    # 基準（目前交的）：τβ 在 --eval 上用交叉驗證挑（和第 7.6 節一樣的 q_final 算法），這裡用它在 --eval 的全部題目上挑的值
    zb = za if za is not None else ze                          # 基準 = 「--eval-alt（沒有就 --eval）的模型」+ a=0.8
    bname = Path(str(a.eval_alt if za is not None else a.eval)).name.replace("feats_val__", "").replace(".npz", "")
    lte, loe = zb["lp_target"].astype(np.float64), zb["lp_opponent"].astype(np.float64)
    Mb = question_means(0.2 * lte + 0.8 * loe, qe)[0]
    tb, bb = baseline_fit(Mb, ne, labe)
    sb, _ = _scores_and_nll(Mb, ne, labe, tb, bb)
    print(f"基準 {bname} + a=0.8（τ={tb:g} β={bb:g}，在驗證玩家上挑的，偏樂觀一點）：{sb.mean():.4f}")

    # 在 --fit 上按玩家分折，挑特徵組、β、L2
    up = np.unique(pqf)
    rng = np.random.default_rng(0)
    fold = {p: i % a.folds for i, p in enumerate(rng.permutation(up))}
    fq = np.array([fold[p] for p in pqf])
    rows = []
    for vn, chans in VARIANTS.items():
        use = [cn.index(f"{s}_{b}") for s, b in chans]
        for beta in BETAS:
            for l2 in L2S:
                cvs = np.zeros(len(qf))
                for f in range(a.folds):
                    tr, te = fq != f, fq == f
                    w = fit_weights(Fqf[tr], labf[tr], nf[tr], use, beta, l2)
                    cvs[te] = score(predict(Fqf[te], nf[te], use, w, beta), labf[te])
                w = fit_weights(Fqf, labf, nf, use, beta, l2)
                se = score(predict(Fqe, ne, use, w, beta), labe)
                row = {"variant": vn, "beta": beta, "l2": l2, "cv_fit": float(cvs.mean()),
                       "eval": float(se.mean()), "gain": float(se.mean() - sb.mean()),
                       "gain_se": per_player_se(se - sb, pqe),
                       "weights": {cn[u]: float(x) for u, x in zip(use, w)}}
                if Fqa is not None:
                    sa = score(predict(Fqa, ne, use, w, beta), labe)
                    row.update(eval_alt=float(sa.mean()), gain_alt=float(sa.mean() - sb.mean()))
                rows.append(row)
    rows.sort(key=lambda r: -r["cv_fit"])
    alt_hdr = " | 套到 --eval-alt" if Fqa is not None else ""
    print(f"\n--fit 交叉驗證（挑設定用） | 驗證玩家（誠實） | 比基準 ± 標準誤{alt_hdr} | 設定")
    for r in rows:
        alt = f" | {r['eval_alt']:.4f}（{r['gain_alt']:+.4f}）" if Fqa is not None else ""
        print(f"  {r['cv_fit']:.4f} | {r['eval']:.4f} | {r['gain']:+.4f} ± {r['gain_se']:.4f}{alt} | "
              f"{r['variant']} β={r['beta']:g} L2={r['l2']:g}")
    best = rows[0]
    use = [cn.index(k) for k in best["weights"]]
    wb = np.array(list(best["weights"].values()))
    print(f"\n用 --fit 挑到：{best['variant']} β={best['beta']:g} L2={best['l2']:g}；"
          f"驗證玩家 {best['eval']:.4f}，比基準 {best['gain']:+.4f} ± {best['gain_se']:.4f}")
    print("  權重：" + "  ".join(f"{k} {v:+.2f}" for k, v in best["weights"].items()))

    # 兩個模型（--eval 自己、--eval-alt）各一份：同一組權重
    cand = {"own": score(predict(Fqe, ne, use, wb, best["beta"]), labe)}
    if Fqa is not None:
        cand["alt"] = score(predict(Fqa, ne, use, wb, best["beta"]), labe)
    label = {"own": f"--eval 的模型（{Path(str(a.eval)).name}）",
             "alt": f"--eval-alt 的模型（{Path(str(a.eval_alt)).name}）" if a.eval_alt else ""}
    pick = max(cand, key=lambda k: cand[k].mean())
    sc = current_scores(a.current, a.current_eval, ze, qe, ne, labe) if a.current is not None else None
    print("\n誠實比較（驗證玩家；± 是以玩家為單位的配對標準誤）")
    print(f"  基準 {bname} + a=0.8：{sb.mean():.4f}")
    if sc is not None:
        print(f"  目前交的（{Path(str(a.current)).parent.name} 的設定） {sc.mean():.4f}  比基準 {sc.mean() - sb.mean():+.4f} ± "
              f"{per_player_se(sc - sb, pqe):.4f}")
    res = {}
    for k, v in cand.items():
        r = {"eval": float(v.mean()), "gain": float(v.mean() - sb.mean()), "gain_se": per_player_se(v - sb, pqe)}
        line = f"  {label[k]}：{r['eval']:.4f}  比基準 {r['gain']:+.4f} ± {r['gain_se']:.4f}"
        if sc is not None:
            r.update(gain_vs_current=float(v.mean() - sc.mean()), gain_vs_current_se=per_player_se(v - sc, pqe))
            line += f"  比目前交的 {r['gain_vs_current']:+.4f} ± {r['gain_vs_current_se']:.4f}"
        print(line + ("  ← 用這個" if k == pick and len(cand) > 1 else ""))
        res[k] = r
    if len(cand) > 1:
        print("  （兩個模型挑驗證分數高的那個：只有兩個選項，偏樂觀很少）")
    rp = res[pick]
    worth = rp["gain"] > 0.01 and (sc is None or rp["gain_vs_current"] > MIN_SWITCH)
    why = (f"比基準 {rp['gain']:+.4f}" + (f"、比目前交的 {rp['gain_vs_current']:+.4f}" if sc is not None else ""))
    print("判斷：" + (f"值得做成 submission（{why}）" if worth else
                    f"先不交（{why}；門檻：比基準 > 0.01" + (f"、比目前交的 > {MIN_SWITCH}" if sc is not None else "") + "）"))
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / "meta_tied_choice.json"
    out.write_text(json.dumps({"best": best, "rows": rows, "baseline": {"score": float(sb.mean()), "tau": tb, "beta": bb},
                               "std": sd.tolist(), "channels": cn, "worth_it": worth, "pick": pick, "models": res,
                               "current": str(a.current) if a.current else None,
                               "current_score": float(sc.mean()) if sc is not None else None,
                               "fit": str(a.fit), "eval": str(a.eval),
                               "eval_alt": str(a.eval_alt) if a.eval_alt else None}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"已寫入 {out}")
    tests = a.test_alt if pick == "alt" else a.test
    if pick == "alt" and a.test and not a.test_alt:
        print("（挑到 --eval-alt 的模型，但沒有給 --test-alt，不產生 submission）")
    elif tests and (worth or a.write_anyway):
        write_submission(tests, best, cn, sd, a.submission or a.out / "submission_meta_tied.csv")


def write_submission(test_paths, best, cn, sd, out_path: Path) -> None:
    import csv

    from src.rank_metric import LEVEL_ORDER

    use = [cn.index(k) for k in best["weights"]]
    w = np.array(list(best["weights"].values()))
    rows = []
    for tp in test_paths:
        zt = np.load(tp)
        Ft, _ = channels(zt)
        Ft = Ft / np.asarray(sd)
        sid = zt["player"]
        keys = [str(k) for k in zt["set_keys"]]
        qs = [np.nonzero(sid == q)[0] for q in np.unique(sid)]
        n = np.array([len(q) for q in qs], float)
        logit = predict(question_tensor(Ft, qs), n, use, w, best["beta"])
        p = np.exp(logit - logit.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        pred = bayes_decision(p)
        for q, k in zip(np.unique(sid), pred):
            rows.append((keys[int(q)] if int(q) < len(keys) else str(q), LEVEL_ORDER[int(k)]))
        print(f"{tp.name}：{len(qs)} 題")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["question_id", "pred_rank"])
        wr.writerows(rows)
    print(f"已合併 {len(rows)} 題 -> {out_path}")


if __name__ == "__main__":
    main()
