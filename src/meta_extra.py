"""在目前交的合併版上，加「CNN 沒看到的資訊」（v2026-11-10）：讓子方向、KataGo 每一手損失幾目、終局目差。

每盤一個小的多項邏輯迴歸（特徵 → 10 個等級的 log 機率，在保留玩家上學、按玩家交叉擬合），
每題 = 各盤平均 × n^β × w，加到合併版的 log 機率上。w、β 也在保留玩家上學（基準用 r09 + 第 14 節的權重，
因為 r06、r10 看過保留玩家）。驗證玩家（198 位）完全沒參與，分數是誠實估計；和目前交的合併版配對比較。

  變體  hcap   = 只用讓子資訊（讓子數、目標玩家是讓的一方還是被讓的一方）
        kata   = 只用 KataGo（每一手損失、大失誤比例、分階段、終局目差與勝率）
        both   = 兩者

  python -m src.meta_extra --data /content/data/train \\
      --fit-feats r09/feats_holdout__r09.npz --fit-choice r10/meta_tied_choice.json --fit-loss katago_loss/holdout \\
      --member r06/meta_tied_choice.json r06/feats_val.npz r06/feats_test_public.npz r06/feats_test_private.npz \\
      --member r10/meta_tied_choice.json r10/feats_val.npz r10/feats_test_public.npz r10/feats_test_private.npz \\
      --eval-loss katago_loss/val --test-data test_public test_private --test-loss katago_loss/test_public ... \\
      --out meta/extra --submission predictions/xxx.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.katago_features import load_packed
from src.meta_blend import blend, log_softmax, member_logits, test_questions
from src.meta_tied import MIN_SWITCH, per_player_se, same_games, score
from src.rank_metric import LEVEL_ORDER, bayes_decision, make_questions

BETAS = (0.0, 0.25, 0.5)
VARIANTS = ("hcap", "kata", "both")


def hcap_features(d: dict, games: np.ndarray) -> np.ndarray:
    """[讓子數（目標玩家讓人為正、被讓為負）, 讓先, 讓子 ≥2]。HD1 = 讓先（黑方不貼目）。"""
    hd = np.asarray(d["hd"][games], float)
    tc = np.asarray(d["tcolor"][games])
    sgn = np.where(tc == 2, 1.0, -1.0)                 # 黑方是被讓的一方
    return np.stack([np.where(hd >= 1, sgn * hd, 0.0), sgn * (hd == 1), sgn * (hd >= 2)], 1)


def game_matrix(d: dict, games: np.ndarray, loss_dir: Path | None, variant: str) -> np.ndarray:
    parts = []
    if variant in ("hcap", "both"):
        parts.append(hcap_features(d, games))
    if variant in ("kata", "both"):
        from src.katago_loss import features_for
        parts.append(features_for(d, loss_dir, games))
    return np.concatenate(parts, 1)


class GameModel:
    """標準化 + 缺值補平均（另加缺值指標）+ 多項邏輯迴歸。輸出每盤 10 級的 log 機率（減掉平均）。"""

    def __init__(self, C: float = 1.0):
        self.C = C

    def _prep(self, X):
        miss = ~np.isfinite(X)
        Z = np.where(miss, self.mu, X)
        Z = (Z - self.mu) / self.sd
        anym = miss.any(1, keepdims=True).astype(float)
        return np.concatenate([Z, anym], 1)

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.mu = np.nanmean(X, 0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        self.sd = np.nanstd(X, 0)
        self.sd = np.where(np.isfinite(self.sd) & (self.sd > 1e-9), self.sd, 1.0)
        self.clf = LogisticRegression(C=self.C, max_iter=2000)
        self.clf.fit(self._prep(X), y)
        return self

    def channel(self, X):
        lp = np.full((len(X), 10), -np.log(10.0))
        lp[:, self.clf.classes_] = self.clf.predict_log_proba(self._prep(X))
        return lp - lp.mean(1, keepdims=True)


def oof_channel(X, y, players, folds=5, seed=0):
    """按玩家分折的交叉擬合：每盤的通道都來自沒看過這位玩家的模型。"""
    up = np.unique(players)
    f = {p: i % folds for i, p in enumerate(np.random.default_rng(seed).permutation(up))}
    fold = np.array([f[p] for p in players])
    E = np.zeros((len(X), 10))
    for k in range(folds):
        tr, te = fold != k, fold == k
        E[te] = GameModel().fit(X[tr], y[tr]).channel(X[te])
    return E


def q_mean(E, qs):
    return np.stack([E[q].mean(0) for q in qs])


def fit_w(Lb, Eq, n, lab, beta):
    """題目層級對數損失，一個係數 w。"""
    from scipy.optimize import minimize_scalar

    s = n[:, None] ** beta

    def nll(w):
        Z = log_softmax(Lb + w * s * Eq)
        return -Z[np.arange(len(lab)), lab].mean()
    return float(minimize_scalar(nll, bounds=(0, 5), method="bounded").x)


def main(argv=None):
    ap = argparse.ArgumentParser(description="合併版 + 讓子資訊 / KataGo 每一手損失")
    ap.add_argument("--data", required=True, type=Path, help="訓練集 packed（保留玩家、驗證玩家的棋都在這裡）")
    ap.add_argument("--fit-feats", required=True, type=Path, help="r09 保留玩家的特徵檔（move_features --split holdout）")
    ap.add_argument("--fit-choice", required=True, type=Path, help="保留玩家上學的那組權重（第 15 節的 meta_tied_choice.json）")
    ap.add_argument("--fit-loss", type=Path, default=None, help="保留玩家的 katago_loss 資料夾")
    ap.add_argument("--member", nargs=4, action="append", required=True,
                    metavar=("CHOICE_JSON", "VAL_FEATS", "PUB_FEATS", "PRIV_FEATS"))
    ap.add_argument("--weights", type=float, nargs="*", default=None)
    ap.add_argument("--eval-loss", type=Path, default=None, help="驗證玩家的 katago_loss 資料夾")
    ap.add_argument("--test-data", type=Path, nargs="*", default=[], help="測試題 packed（public 在前）")
    ap.add_argument("--test-loss", type=Path, nargs="*", default=[], help="測試題的 katago_loss 資料夾（public 在前）")
    ap.add_argument("--variants", nargs="*", default=None, help=f"預設：有 KataGo 結果就 {VARIANTS}，沒有就只有 hcap")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--write-anyway", action="store_true")
    a = ap.parse_args(argv)
    has_kata = a.fit_loss is not None and a.eval_loss is not None
    variants = a.variants or (list(VARIANTS) if has_kata else ["hcap"])
    if any(v != "hcap" for v in variants) and not has_kata:
        raise SystemExit("kata / both 要給 --fit-loss 與 --eval-loss")
    wts = a.weights or [1.0] * len(a.member)
    d = load_packed(a.data)

    # 保留玩家：基準 = r09 特徵 + 保留玩家上學的權重
    zf = np.load(a.fit_feats)
    cf = json.loads(a.fit_choice.read_text(encoding="utf-8"))
    yf, pf, gf = zf["y"].astype(int), zf["player"], np.asarray(zf["games"], np.int64)
    qf, labf, pqf = make_questions(pf, yf, 40, "test", seed=1)
    nf = np.array([len(q) for q in qf], float)
    Lf = member_logits(cf, zf, qf)
    # 驗證玩家：基準 = 目前交的合併版
    choices = [json.loads(Path(c).read_text(encoding="utf-8")) for c, *_ in a.member]
    zv = [np.load(v) for _, v, _, _ in a.member]
    for z in zv[1:]:
        same_games(zv[0], z, "--member 的驗證特徵")
    ye, pe, ge = zv[0]["y"].astype(int), zv[0]["player"], np.asarray(zv[0]["games"], np.int64)
    if np.isin(np.unique(pf), np.unique(pe)).any():
        raise SystemExit("保留玩家和驗證玩家有重疊")
    qe, labe, pqe = make_questions(pe, ye, 80, "test", seed=int(zv[0]["seed"]) + 1009)
    ne = np.array([len(q) for q in qe], float)
    Le = blend([member_logits(c, z, qe) for c, z in zip(choices, zv)], wts)
    s0 = score(Le, labe)
    print(f"保留玩家 {len(np.unique(pf))} 位 / {len(qf)} 題（基準 {score(Lf, labf).mean():.4f}）| "
          f"驗證玩家 {len(np.unique(pe))} 位 / {len(qe)} 題，目前交的合併版 {s0.mean():.4f}", flush=True)

    rows, models = [], {}
    for v in variants:
        Xf = game_matrix(d, gf, a.fit_loss, v)
        Xe = game_matrix(d, ge, a.eval_loss, v)
        Ef = oof_channel(Xf, yf, pf)
        gm = GameModel().fit(Xf, yf)
        Ee = gm.channel(Xe)
        Eqf, Eqe = q_mean(Ef, qf), q_mean(Ee, qe)
        best = None
        for beta in BETAS:
            w = fit_w(Lf, Eqf, nf, labf, beta)
            sf = score(Lf + w * nf[:, None] ** beta * Eqf, labf).mean()
            Z = log_softmax(Lf + w * nf[:, None] ** beta * Eqf)
            nll = -Z[np.arange(len(labf)), labf].mean()
            if best is None or nll < best["fit_nll"]:
                best = {"beta": beta, "w": w, "fit_nll": float(nll), "fit_score": float(sf)}
        se = score(Le + best["w"] * ne[:, None] ** best["beta"] * Eqe, labe)
        row = {"variant": v, **best, "eval": float(se.mean()), "gain": float(se.mean() - s0.mean()),
               "gain_se": per_player_se(se - s0, pqe), "fit_gain": float(best["fit_score"] - score(Lf, labf).mean())}
        rows.append(row)
        models[v] = gm
        print(f"  {v:5s} β={row['beta']:<4} w={row['w']:.3f} | 保留玩家 {row['fit_score']:.4f}（{row['fit_gain']:+.4f}）"
              f" | 驗證 {row['eval']:.4f}（比目前交的 {row['gain']:+.4f} ± {row['gain_se']:.4f}）", flush=True)
    # 挑哪個變體只看保留玩家（題目層級對數損失），驗證分數才是誠實估計
    pick = min(rows, key=lambda r: r["fit_nll"])
    worth = pick["gain"] > MIN_SWITCH
    print(f"挑到 {pick['variant']}（依保留玩家）：驗證比目前交的 {pick['gain']:+.4f} ± {pick['gain_se']:.4f} → "
          + ("值得換" if worth else f"沒超過 {MIN_SWITCH}，不建議換"))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "meta_extra_choice.json").write_text(json.dumps(
        {"rows": rows, "pick": pick, "worth_it": bool(worth), "members": [m[0] for m in a.member], "weights": wts,
         "fit_feats": str(a.fit_feats), "fit_choice": str(a.fit_choice)}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    if a.submission is None or not (worth or a.write_anyway):
        return
    if len(a.test_data) != 2 or (pick["variant"] != "hcap" and len(a.test_loss) != 2):
        raise SystemExit("要給兩份 --test-data（以及 KataGo 變體要兩份 --test-loss）")
    out_rows = []
    for col, td, tl in zip((2, 3), a.test_data, a.test_loss or [None, None]):
        zs = [np.load(m[col]) for m in a.member]
        qs, keys = test_questions(zs[0])
        n = np.array([len(q) for q in qs], float)
        L = blend([member_logits(c, z, qs) for c, z in zip(choices, zs)], wts)
        dt = load_packed(td)
        Et = models[pick["variant"]].channel(game_matrix(dt, np.asarray(zs[0]["games"], np.int64), tl, pick["variant"]))
        L = L + pick["w"] * n[:, None] ** pick["beta"] * q_mean(Et, qs)
        p = np.exp(L - L.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        out_rows += [(k, LEVEL_ORDER[int(x)]) for k, x in zip(keys, bayes_decision(p))]
        print(f"{td.name}：{len(qs)} 題")
    a.submission.parent.mkdir(parents=True, exist_ok=True)
    with a.submission.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["question_id", "pred_rank"])
        wr.writerows(out_rows)
    print(f"寫入 {a.submission}（{len(out_rows)} 題）")


if __name__ == "__main__":
    main()
