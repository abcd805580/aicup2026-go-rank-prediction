"""試跑評估：KataGo 人類棋風模型的特徵，在驗證玩家上和 r06 比。

  python -m src.katago_eval --data /content/data/train --features .../katago/val_pilot16_k24 \\
      --ckpt .../checkpoints/r06_policy_ch192_b10_k8_sym8_180k/last.pt

比較的四種（都用第 7.6 節同一套分數：換一組取樣、測試分布的模擬測試題、聚合溫度交叉驗證）：
  r06            CNN 每盤的 log 機率（k=全部 + 8 向對稱），和第 7.6 節表上的 r06 應該一模一樣（核對用）
  r06 + 分類器   r06 的輸出再過一次分類器（只是為了公平：看分類器本身帶來多少）
  KataGo         KataGo 特徵 -> 分類器
  KataGo + r06   兩者的特徵一起進分類器

分類器 = 標準化 + 多項邏輯迴歸。驗證玩家同時要訓練分類器和打分數，所以**按玩家分 5 折**：
每一折用其他 4 折的玩家訓練，預測這一折（同一位玩家的盤不會同時出現在訓練和預測）。
正式版（下一步）會改用訓練玩家的特徵訓練分類器，驗證玩家只用來打分數。

KataGo 特徵（每盤，對每個 profile）：實際那一手的平均 log 機率、各 profile 之間正規化之後的平均機率、
是第一選擇的比例；另外加上局面的平均熵與取了幾手。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.katago_features import load_features
from src.rank_metric import LEVEL_ORDER, decision_metrics

CNN_SEED_OFFSET = 1009   # 和 eval_rank.FRESH_OFFSET 一樣（不 import，避免沒有 GPU 時也要載 torch）


def game_features(f: dict) -> np.ndarray:
    lp = f["logp"].astype(np.float64)                         # (G, K, P)
    valid = ~np.isnan(lp[..., 0])                             # (G, K)
    n = valid.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(lp, axis=1)                            # 平均 log 機率
        z = lp - np.nanmax(lp, axis=2, keepdims=True)
        post = np.exp(z) / np.nansum(np.exp(z), axis=2, keepdims=True)
        post = np.nanmean(post, axis=1)                       # 各 profile 之間正規化之後的平均
        t1 = np.where(valid[..., None], f["top1"], np.nan)
        t1 = np.nanmean(t1, axis=1)
        ent = np.nanmean(np.nanmean(f["ent"].astype(np.float64), axis=2), axis=1)
    return np.column_stack([m, post, t1, ent, np.log1p(n)])


def cv_logproba(X: np.ndarray, y: np.ndarray, groups: np.ndarray, Cs=(0.03, 0.1, 0.3, 1.0, 3.0),
                folds: int = 5, seed: int = 0) -> tuple[np.ndarray, float]:
    """按玩家分折的 out-of-fold log 機率；C 用 out-of-fold 對數損失挑。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    K = len(LEVEL_ORDER)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = {g: i for i, g in enumerate(rng.permutation(ug))}
    gid = np.array([perm[g] for g in groups])                 # 打亂玩家順序，折才不會照等級排
    best = None
    for C in Cs:
        out = np.zeros((len(y), K))
        for tr, te in GroupKFold(n_splits=folds).split(X, y, gid):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
            clf.fit(X[tr], y[tr])
            lp = np.full((len(te), K), -30.0)
            lp[:, clf.classes_] = clf.predict_log_proba(X[te])
            out[te] = lp
        nll = float(-out[np.arange(len(y)), y].mean())
        if best is None or nll < best[0]:
            best = (nll, C, out)
    return best[2], best[1]


def cnn_logp(data: Path, ckpt: Path, games: np.ndarray, seed: int, cache: Path, batch_games: int,
             workers: int) -> np.ndarray:
    """r06 在這些盤上的每盤 log 機率（k=全部 + 8 向對稱，和第 7.6 節同一種算法）。結果存檔，重跑秒回。"""
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["games"], games):
            return z["logp"]
    import torch

    from src.eval_rank import infer_val
    from src.infer_utils import load_models
    from src.packed_dataset import PackedGoGames

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, cks = load_models([ckpt], device)
    tr = cks[0].get("args", {})
    base = PackedGoGames(data, k=8, min_ply=int(tr.get("min_ply", 10)), max_ply=tr.get("max_ply"))
    lps, _, g = infer_val(models, base, games, 0, ["d4"], seed, device, batch_games, workers)
    assert np.array_equal(g, games)
    np.savez(cache, games=games, logp=lps["d4"])
    return lps["d4"]


def val_order(data: Path, ckpt: Path | None, hd: np.ndarray) -> tuple[np.ndarray, int]:
    """驗證玩家的盤，順序和第 7.6 節一樣（拿掉讓子棋）——模擬題怎麼組和盤的順序有關。"""
    tr = {}
    if ckpt is not None:
        import torch

        tr = torch.load(ckpt, map_location="cpu", weights_only=False).get("args", {})
    from src.packed_dataset import split_by_player_stratified

    labels = np.load(data / "labels.npy")
    set_id = np.load(data / "set_id.npy")
    seed = int(tr.get("seed", 0))
    _, val_idx = split_by_player_stratified(set_id, labels, int(tr.get("val_players_per_rank", 20)),
                                            int(tr.get("val_games_per_player", 30)), seed=seed)
    return val_idx[hd[val_idx] < 2], seed


def holdout_order(data: Path, ckpt: Path, hd: np.ndarray) -> tuple[np.ndarray, int, int]:
    """階段 B：這個 checkpoint 訓練時保留（完全沒看）的玩家的盤（拿掉讓子棋），和 train_rank 同一套切法重算。

    回傳 (盤索引, 驗證集 seed, 保留玩家數)。checkpoint 沒有保留玩家就停下來。
    """
    import torch

    tr = torch.load(ckpt, map_location="cpu", weights_only=False).get("args", {})
    n = int(tr.get("holdout_per_rank", 0))
    if n <= 0:
        raise SystemExit(f"{ckpt} 訓練時沒有保留玩家（--holdout-per-rank），不能用 --split holdout")
    from src.packed_dataset import holdout_split, split_by_player_stratified

    labels = np.load(data / "labels.npy")
    set_id = np.load(data / "set_id.npy")
    seed = int(tr.get("seed", 0))
    _, val_idx = split_by_player_stratified(set_id, labels, int(tr.get("val_players_per_rank", 20)),
                                            int(tr.get("val_games_per_player", 30)), seed=seed)
    players, idx = holdout_split(set_id, labels, val_idx, n, int(tr.get("holdout_games_per_player", 25)),
                                 seed=int(tr.get("holdout_seed", 1001)))
    if "holdout_players" in tr and int(tr["holdout_players"]) != players.size:
        raise SystemExit(f"保留玩家數和訓練時不同（訓練時 {tr['holdout_players']} 位、現在 {players.size} 位）：資料不一樣？")
    return idx[hd[idx] < 2], seed, int(players.size)


def main(argv=None):
    ap = argparse.ArgumentParser(description="KataGo 特徵在驗證玩家上的試跑評估")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--features", required=True, type=Path, help="katago_features 的輸出資料夾（--split val）")
    ap.add_argument("--ckpt", type=Path, default=None, help="r06 的 last.pt（給了才比 r06、也用它的驗證集切法）")
    ap.add_argument("--batch-games", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    f = load_features(a.features)
    labels = np.load(a.data / "labels.npy").astype(np.int64)
    set_id = np.load(a.data / "set_id.npy")
    hd = np.load(a.data / "hd.npy") if (a.data / "hd.npy").exists() else np.zeros(len(labels), np.int8)
    order, seed = val_order(a.data, a.ckpt, hd)
    pos = {int(g): i for i, g in enumerate(f["games"])}
    missing = [g for g in order if int(g) not in pos]
    if missing:
        raise SystemExit(f"特徵裡少了 {len(missing)} 盤驗證玩家的棋（例如 {missing[:3]}）：特徵是不是用別的 --split 算的？")
    rows = np.array([pos[int(g)] for g in order])
    X_kg = game_features(f)[rows]
    ok = ~np.isnan(X_kg).any(1)
    if (~ok).sum():
        print(f"注意：{(~ok).sum()} 盤沒有 KataGo 結果（查詢錯誤），用平均值補上")
        X_kg[~ok] = np.nanmean(X_kg[ok], axis=0)
    y = labels[order]
    player = set_id[order]
    s2 = seed + CNN_SEED_OFFSET
    print(f"驗證玩家 {len(np.unique(player))} 位 / {len(order)} 盤（拿掉讓子棋，順序和第 7.6 節一樣）"
          f"| profile {len(f['profiles'])} 個 | 每盤最多 {f['logp'].shape[1]} 手")

    # 各等級在各 profile 下的平均 log 機率（看 KataGo 的棋力刻度怎麼對到我們的 10 級）
    m = X_kg[:, :len(f["profiles"])]
    print("\n各等級：實際那一手的平均 log 機率，最高的 profile（越像哪個棋力）")
    for lv in range(len(LEVEL_ORDER)):
        sel = y == lv
        if sel.any():
            mm = m[sel].mean(0)
            print(f"  {LEVEL_ORDER[lv]:>3}：最像 {f['profiles'][int(mm.argmax())]:<9}"
                  f"（{mm.max():+.3f}；最弱 {f['profiles'][0]} {mm[0]:+.3f}、最強 {f['profiles'][-1]} {mm[-1]:+.3f}）")

    cands = {}
    lp_kg, c_kg = cv_logproba(X_kg, y, player)
    cands["KataGo"] = (lp_kg, f"C={c_kg:g}")
    cnn = a.ckpt.parent.name.split("_")[0] if a.ckpt is not None else None
    if a.ckpt is not None:
        lp_cnn = cnn_logp(a.data, a.ckpt, order, s2, a.features / f"cnn_logp__{a.ckpt.parent.name}.npz",
                          a.batch_games, a.workers)
        cands[cnn] = (lp_cnn, "k=全部 + TTA")
        Xc = lp_cnn - lp_cnn.max(1, keepdims=True)
        lp_c2, c_c2 = cv_logproba(Xc, y, player)
        cands[f"{cnn} + 分類器"] = (lp_c2, f"C={c_c2:g}")
        lp_both, c_b = cv_logproba(np.column_stack([X_kg, Xc]), y, player)
        cands[f"KataGo + {cnn}"] = (lp_both, f"C={c_b:g}")

    print("\n換一組取樣、題目盤數照測試題分布（和第 7.6 節同一套）")
    print("測試分布模擬題  單盤bayes  模擬題(均勻)  校準的進步±標準誤  聚合 τ/β  設定")
    print("-" * 86)
    res = {}
    for name, (lp, note) in cands.items():
        dm = decision_metrics(lp, y, player, seed=s2)
        res[name] = {**dm, "note": note}
    for name, dm in sorted(res.items(), key=lambda kv: -kv[1]["q_final"]):
        agg = f"{dm['tau']:g}/{dm['beta']:g}" if dm["use_cal"] else "不校準"
        print(f"{dm['q_final']:>13.4f}  {dm['score_bayes']:>9.4f}  {dm['q_uniform']:>12.4f}  "
              f"{dm['cal_gain']:+.4f}±{dm['cal_gain_se']:.4f}  {agg:<8}  {name} {dm['note']}")
    if cnn is not None:
        d = res[f"KataGo + {cnn}"]["q_final"] - res[cnn]["q_final"]
        print(f"\nKataGo + {cnn} 比 {cnn}：{d:+.4f}（{cnn} 這一列應該和第 7.6 節表上 k=全部 + TTA 的分數一樣，"
              "r06 是 0.6426）")
        print("判斷：" + ("值得做正式版（訓練玩家的特徵 + 測試題）" if d > 0.01 else
                        "進步不到 0.01，先不花 3 小時做正式版" if d > 0 else "沒有幫助"))
    out = a.features / "pilot_eval.json"
    out.write_text(json.dumps({k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else vv)
                                    for kk, vv in v.items()} for k, v in res.items()},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()
