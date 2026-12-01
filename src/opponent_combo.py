"""多個模型 × 對手權重：用 opponent_eval 存下的快取，挑正式推論要用哪幾個模型、對手權重多少。

每個模型先各跑一次 opponent_eval（驗證玩家上目標玩家與對手的每盤 log 機率，存在 {opp-dir}/{實驗名}/），
這裡不用 GPU，直接組合：
  每個模型組合 S（單一模型、兩兩一起、全部一起）× 對手權重 a = 0, 0.1, …, 1
  每盤 = (1 − a) × 平均_S(目標玩家) + a × 平均_S(對手)        （和 predict_rank 多個 --ckpt 的算法相同）
用第 7.6 節同一套分數出題計分；誠實估計 = 玩家分兩半、一半挑「組合 + a + τβ」、另一半計分，重複 300 次，
和「目前交的設定」（--current，例如 r06 + a=0.8）比。進步超過 0.005 才建議換。

  python -m src.opponent_combo --data /content/data/train --ckpt-dir .../checkpoints \\
      --opp-dir .../opponent --runs r06_… r07_… r08_… --current r06_…:0.8
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from src.katago_eval import CNN_SEED_OFFSET, val_order
from src.opponent_eval import OPP_WEIGHTS, nested_honest
from src.rank_metric import decision_metrics

MIN_GAIN = 0.005


def short(run: str) -> str:
    return run.split("_")[0]


def load_side(opp_dir: Path, run: str, side: str, games: np.ndarray) -> np.ndarray:
    p = opp_dir / run / f"lp_{side}__{run}.npz"
    if not p.exists():
        raise SystemExit(f"找不到 {p}：先對 {run} 跑一次 opponent_eval（第 11.1 / 12.2 節）")
    z = np.load(p)
    if not np.array_equal(z["games"], games):
        raise SystemExit(f"{p} 的驗證盤和這次不同（驗證集切法不一樣？）")
    return z["logp"].astype(np.float64)


def cand_name(runs, a: float) -> str:
    return "+".join(short(r) for r in runs) + f"｜a={a:.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="多個模型 × 對手權重，挑正式推論的設定")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--opp-dir", required=True, type=Path, help="opponent_eval 的輸出（底下是各實驗）")
    ap.add_argument("--runs", required=True, nargs="+", help="實驗名（opponent_eval 跑過的）")
    ap.add_argument("--current", required=True, help="目前交的設定：實驗名[+實驗名…]:a，例如 r06_…:0.8")
    ap.add_argument("--max-size", type=int, default=3, help="組合最多幾個模型")
    ap.add_argument("--out", type=Path, default=None, help="預設 <opp-dir>/combo_choice.json")
    a = ap.parse_args(argv)

    labels = np.load(a.data / "labels.npy").astype(np.int64)
    set_id = np.load(a.data / "set_id.npy")
    hd = np.load(a.data / "hd.npy") if (a.data / "hd.npy").exists() else np.zeros(len(labels), np.int8)
    order, seed = val_order(a.data, a.ckpt_dir / a.runs[0] / "last.pt", hd)
    s2 = seed + CNN_SEED_OFFSET
    y, player = labels[order], set_id[order]
    lt = {r: load_side(a.opp_dir, r, "target", order) for r in a.runs}
    lo = {r: load_side(a.opp_dir, r, "opponent", order) for r in a.runs}
    print(f"驗證玩家 {len(np.unique(player))} 位 / {len(order)} 盤 | 模型 {len(a.runs)} 個："
          + "、".join(short(r) for r in a.runs))

    cur_runs, cur_a = a.current.rsplit(":", 1)
    cur_runs, cur_a = cur_runs.split("+"), float(cur_a)
    if any(r not in a.runs for r in cur_runs):
        raise SystemExit(f"--current 的模型 {cur_runs} 要在 --runs 裡")

    combos = [c for n in range(1, min(a.max_size, len(a.runs)) + 1)
              for c in itertools.combinations(a.runs, n)]
    if tuple(cur_runs) not in combos:
        combos.append(tuple(cur_runs))
    cands, meta = {}, {}
    for c in combos:
        mt = np.mean([lt[r] for r in c], axis=0)
        mo = np.mean([lo[r] for r in c], axis=0)
        for w in OPP_WEIGHTS:
            k = cand_name(c, w)
            cands[k] = (1.0 - w) * mt + w * mo
            meta[k] = (list(c), float(w))
    cur = cand_name(cur_runs, round(cur_a, 1))
    if cur not in cands:
        raise SystemExit(f"--current 的對手權重要是 0, 0.1, …, 1 其中之一，收到 {cur_a}")

    res = {k: decision_metrics(v, y, player, seed=s2) for k, v in cands.items()}
    print("\n換一組取樣、題目盤數照測試題分布（和第 7.6 節同一套）；每個組合只列 a=0 與最好的 a")
    print("測試分布模擬題  單盤bayes  聚合 τ/β  設定")
    print("-" * 60)
    for c in combos:
        ks = [cand_name(c, w) for w in OPP_WEIGHTS]
        best_k = max(ks, key=lambda k: res[k]["q_final"])
        for k in dict.fromkeys([ks[0], best_k]):
            dm = res[k]
            agg = f"{dm['tau']:g}/{dm['beta']:g}" if dm["use_cal"] else "不校準"
            print(f"{dm['q_final']:>13.4f}  {dm['score_bayes']:>9.4f}  {agg:<8}  {k}"
                  + ("  ← 目前交的" if k == cur else ""))
    print(f"目前交的 {cur}：{res[cur]['q_final']:.4f}")

    hon = nested_honest(cands, cur, y, player, s2)
    best = max(cands, key=lambda k: res[k]["q_final"])
    print(f"\n誠實估計（玩家分兩半、一半挑「組合 + a + τβ」、另一半計分，重複 300 次）：比目前交的平均 {hon['gain']:+.4f}"
          f"（10%～90%：{hon['p10']:+.4f} ～ {hon['p90']:+.4f}，變差的比例 {hon['worse']:.0%}）")
    print("  挑到的設定：" + "、".join(f"{k} {n} 次" for k, n in
                                   sorted(hon["picks"].items(), key=lambda kv: -kv[1])[:6]))
    d = res[best]["q_final"] - res[cur]["q_final"]
    print(f"同一批挑的最好：{best}，比目前交的 {d:+.4f}（偏樂觀）")
    switch = hon["gain"] > MIN_GAIN and best != cur
    rb = res[best if switch else cur]
    runs, w = meta[best if switch else cur]
    rec = {"runs": runs, "opponent_weight": w, "tau": rb["tau"], "beta": rb["beta"], "k": 0, "tta": "d4",
           "q_final": rb["q_final"], "score_bayes": rb["score_bayes"], "current": cur,
           "current_q_final": res[cur]["q_final"], "honest_gain_vs_current": hon["gain"], "switch": switch}
    print("判斷：" + (f"換成 {best}（誠實估計進步 > {MIN_GAIN}）" if switch else
                    f"維持目前交的 {cur}（誠實估計進步不到 {MIN_GAIN}）"))
    out = a.out or a.opp_dir / "combo_choice.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"recommended": rec, "honest": hon,
                               "rows": {k: {kk: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                            for kk, v in dm.items()} for k, dm in res.items()}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {out}")


if __name__ == "__main__":
    main()
