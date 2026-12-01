"""試跑：把對手的棋也當證據。

現在每盤只看目標玩家自己下的手。線上對弈通常配對棋力相近的人，所以對手下得像幾段，
也透露了目標玩家的棋力；而且每盤的對手不同，剛好分散「某些玩家整體被判錯」的誤差。

做法：同一個模型（例如 r06），在驗證玩家的每盤上各算一次
  目標玩家的手  -> 每盤 log 機率 lp_t（就是第 7.6 節的算法：k=全部 + 8 向對稱）
  對手的手      -> 每盤 log 機率 lp_o
再用 (1 − a) × lp_t + a × lp_o 出題計分（和第 7.6 節同一套），a = 0 那一列就是原本的 r06、a = 1 = 只看對手。
（v2026-11-05b 用的是 lp_t + w × lp_o；聚合溫度 τ 會吸收整體的倍數，兩種寫法只差在 a = w / (1 + w)。）
讓先（HD1）的棋，弱的一方執黑：目標執黑時對手大約強一級，執白時大約弱一級，
所以另外比一種「讓先時把對手的等級平移一級」的版本（只列出來參考，正式推論不用）。

a 是在同一批驗證玩家上挑的（偏樂觀）；另外印「玩家分兩半、一半挑 a 與 τβ、另一半計分」重複 300 次的誠實估計。
結果檔的 recommended 就是正式推論要用的設定（predict_rank --opponent-weight）。

  python -m src.opponent_eval --data /content/data/train \\
      --ckpt .../checkpoints/r06_policy_ch192_b10_k8_sym8_180k/last.pt --out .../opponent/r06
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.katago_eval import CNN_SEED_OFFSET, val_order
from src.rank_metric import (BETA_GRID, LEVEL_ORDER, TAU_GRID, _scores_and_nll, decision_metrics,
                             make_questions, question_means)

OPP_WEIGHTS = tuple(round(0.1 * i, 1) for i in range(11))   # a = 0, 0.1, …, 1
N_SPLITS = 300


def side_logp(data: Path, ckpt: Path, games: np.ndarray, seed: int, side: str, cache: Path,
              batch_games: int, workers: int) -> np.ndarray:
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
    lps, _, g = infer_val(models, base.with_side(side), games, 0, ["d4"], seed, device, batch_games, workers)
    assert np.array_equal(g, games)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, games=games, logp=lps["d4"])
    return lps["d4"]


def shift_hd1(lp_o: np.ndarray, hd: np.ndarray, tcolor: np.ndarray) -> np.ndarray:
    """讓先：目標執黑（較弱）-> 目標等級 ≈ 對手等級 − 1，所以 P(目標 = k) 用對手 k+1 的分數；執白反過來。"""
    out = lp_o.copy()
    blk = (hd == 1) & (tcolor == 1)
    wht = (hd == 1) & (tcolor == 2)
    out[blk, :-1] = lp_o[blk, 1:]
    out[blk, -1] = lp_o[blk, -1]
    out[wht, 1:] = lp_o[wht, :-1]
    out[wht, 0] = lp_o[wht, 0]
    return out


def nested_honest(cands: dict, base: str, y: np.ndarray, player: np.ndarray, seed: int,
                  n_splits: int = N_SPLITS) -> dict:
    """誠實估計：玩家分兩半，A 半挑「哪個設定 + 聚合 τβ」，B 半計分，重複 n_splits 次。

    題目和 decision_metrics 同一套（同一個 seed），τβ 和它一樣用對數損失挑。
    回傳挑出來的設定比 base 平均進步多少、分位數、變差的比例、各設定被挑中的次數，
    以及「每個固定設定」在 B 半的平均進步（看哪個設定最穩）。
    base 在 B 半也是用 A 半挑的 τβ，所以比的是「同樣的挑法、換不換設定」。
    （v2026-11-05d：先把每位玩家的分數加總，分半時只要加總玩家——候選很多時也快、記憶體小；結果和逐題平均相同）
    """
    qs, lab, pq = make_questions(player, y, 80, "test", seed=seed)
    grid = [(float(t), float(b)) for b in BETA_GRID for t in TAU_GRID]
    names = list(cands)
    up, pidx = np.unique(pq, return_inverse=True)
    cnt = np.bincount(pidx, minlength=len(up)).astype(np.float64)
    sc = np.zeros((len(names), len(grid), len(up)))          # 每位玩家的題目分數加總
    nl = np.zeros_like(sc)
    for i, k in enumerate(names):
        m, n = question_means(cands[k], qs)
        for j, (t, b) in enumerate(grid):
            s_, l_ = _scores_and_nll(m, n, lab, t, b)
            sc[i, j] = np.bincount(pidx, weights=s_, minlength=len(up))
            nl[i, j] = np.bincount(pidx, weights=l_, minlength=len(up))
    rng = np.random.default_rng(seed)
    b0 = names.index(base)
    gains, picks, fixed = [], [], []
    ar = np.arange(len(names))
    for _ in range(n_splits):
        in_a = np.isin(up, rng.permutation(up)[: len(up) // 2])
        na, nb = cnt[in_a].sum(), cnt[~in_a].sum()
        ja = (nl[:, :, in_a].sum(2) / na).argmin(1)
        sa = sc[ar, ja][:, in_a].sum(1) / na
        sb = sc[ar, ja][:, ~in_a].sum(1) / nb
        best = int(sa.argmax())
        gains.append(sb[best] - sb[b0])
        picks.append(names[best])
        fixed.append(sb - sb[b0])
    gains, fixed = np.array(gains), np.array(fixed)
    return {"gain": float(gains.mean()), "p10": float(np.percentile(gains, 10)),
            "p90": float(np.percentile(gains, 90)), "worse": float((gains < 0).mean()),
            "picks": {k: picks.count(k) for k in names if picks.count(k)},
            "fixed": {k: float(fixed[:, i].mean()) for i, k in enumerate(names)},
            "fixed_sd": {k: float(fixed[:, i].std()) for i, k in enumerate(names)}}


def expected_level(lp: np.ndarray) -> np.ndarray:
    p = np.exp(lp - lp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p @ np.arange(lp.shape[1])


def main(argv=None):
    ap = argparse.ArgumentParser(description="試跑：對手的棋也當證據")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="快取與結果的資料夾")
    ap.add_argument("--batch-games", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    labels = np.load(a.data / "labels.npy").astype(np.int64)
    set_id = np.load(a.data / "set_id.npy")
    tcolor = np.load(a.data / "target_color.npy")
    hd = np.load(a.data / "hd.npy") if (a.data / "hd.npy").exists() else np.zeros(len(labels), np.int8)
    order, seed = val_order(a.data, a.ckpt, hd)
    s2 = seed + CNN_SEED_OFFSET
    name = a.ckpt.parent.name
    y, player, hd_v, tc_v = labels[order], set_id[order], hd[order], tcolor[order]
    print(f"驗證玩家 {len(np.unique(player))} 位 / {len(order)} 盤（拿掉讓子棋，順序和第 7.6 節一樣）| 模型 {name}")
    lp_t = side_logp(a.data, a.ckpt, order, s2, "target", a.out / f"lp_target__{name}.npz", a.batch_games, a.workers)
    lp_o = side_logp(a.data, a.ckpt, order, s2, "opponent", a.out / f"lp_opponent__{name}.npz",
                     a.batch_games, a.workers)

    # 對手的棋力和目標玩家有多接近（用模型估的「期望等級」，0 = D … 9 = 6D）
    et, eo = expected_level(lp_t), expected_level(lp_o)
    print("\n真實等級 | 模型估的目標玩家等級 | 模型估的對手等級（平均，0 = D … 9 = 6D）")
    for lv in range(len(LEVEL_ORDER)):
        m = y == lv
        if m.any():
            print(f"  {LEVEL_ORDER[lv]:>3} | {et[m].mean():5.2f} | {eo[m].mean():5.2f}")
    print(f"和真實等級的相關：目標玩家 {np.corrcoef(et, y)[0, 1]:.3f}、對手 {np.corrcoef(eo, y)[0, 1]:.3f}")
    for h, c, txt in ((0, 0, "互先"), (1, 1, "讓先、目標執黑"), (1, 2, "讓先、目標執白")):
        m = (hd_v == h) & ((tc_v == c) if c else True)
        if m.any():
            print(f"  {txt}（{m.sum()} 盤）：對手 − 目標 的估計等級差 平均 {np.mean(eo[m] - et[m]):+.2f}")

    lp_os = shift_hd1(lp_o, hd_v, tc_v)
    rows = {}
    for w in OPP_WEIGHTS:
        rows[f"a={w:.1f}"] = (w, False, (1.0 - w) * lp_t + w * lp_o)
    for w in OPP_WEIGHTS[1:]:
        rows[f"a={w:.1f}｜讓先平移"] = (w, True, (1.0 - w) * lp_t + w * lp_os)
    res = {k: decision_metrics(lp, y, player, seed=s2) for k, (_, _, lp) in rows.items()}
    print("\n換一組取樣、題目盤數照測試題分布（和第 7.6 節同一套）")
    print("每盤 = (1 − a) × 目標玩家 + a × 對手；a = 0 就是原本只看目標玩家、a = 1 = 只看對手")
    print("測試分布模擬題  單盤bayes  模擬題(均勻)  聚合 τ/β  設定")
    print("-" * 70)
    for k in rows:
        dm = res[k]
        agg = f"{dm['tau']:g}/{dm['beta']:g}" if dm["use_cal"] else "不校準"
        print(f"{dm['q_final']:>13.4f}  {dm['score_bayes']:>9.4f}  {dm['q_uniform']:>12.4f}  {agg:<8}  {k}")

    # 正式推論只用不平移的版本（v2026-11-05b 的試跑：平移在 a ≥ 0.4 都比較差）
    plain = [k for k in rows if not rows[k][1]]
    hon = nested_honest({k: rows[k][2] for k in plain}, "a=0.0", y, player, s2)
    print(f"\n誠實估計（玩家分兩半、一半挑 a 與 τβ、另一半計分，重複 {N_SPLITS} 次）：比 a=0 平均 {hon['gain']:+.4f}"
          f"（10%～90%：{hon['p10']:+.4f} ～ {hon['p90']:+.4f}，變差的比例 {hon['worse']:.0%}）")
    print("  挑到的設定：" + "、".join(f"{k} {n} 次" for k, n in sorted(hon["picks"].items(), key=lambda kv: -kv[1])))
    print("  固定設定在另一半的平均進步：" + "  ".join(f"{k} {hon['fixed'][k]:+.4f}" for k in plain[1:]))
    best = max(plain, key=lambda k: res[k]["q_final"])
    d = res[best]["q_final"] - res["a=0.0"]["q_final"]
    print(f"同一批挑的最好：{best}，比 a=0 {d:+.4f}（偏樂觀）")
    verdict = ("值得做進正式推論" if hon["gain"] > 0.01 else
               "有一點幫助但不到 0.01" if hon["gain"] > 0 else "沒有幫助")
    print("判斷：" + verdict)
    rb = res[best]
    rec = {"opponent_weight": rows[best][0], "tau": rb["tau"], "beta": rb["beta"], "k": 0, "tta": "d4",
           "q_final": rb["q_final"], "score_bayes": rb["score_bayes"],
           "base_q_final": res["a=0.0"]["q_final"], "honest_gain": hon["gain"],
           "worth_it": hon["gain"] > 0.01, "ckpt": str(a.ckpt)}
    print(f"正式推論的設定：--opponent-weight {rec['opponent_weight']:g} --tau {rec['tau']:g} --beta {rec['beta']:g}"
          " --k 0 --tta d4" + ("" if rec["worth_it"] else "（判斷沒有值得，第 11.2 節不會產生 submission）"))
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"opponent_eval__{name}.json"
    out.write_text(json.dumps({"rows": {k: {kk: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                            for kk, v in dm.items()} for k, dm in res.items()},
                               "honest": hon, "recommended": rec},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()
