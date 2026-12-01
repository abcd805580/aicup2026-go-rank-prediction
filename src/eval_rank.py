"""用「和訓練時完全相同的驗證玩家」評估一個 checkpoint：挑推論設定、量過擬合程度。

訓練時的 eval 固定用訓練的 k（每盤取 8 手）、不轉盤面。正式推論可以多取幾手、
也可以把 8 種對稱都算一次取平均（TTA）。這兩個選擇要用驗證集決定，不能憑感覺。

印出的表：
  驗證玩家 k=8           和訓練 log 最後那次 eval 應該幾乎一樣（核對用）
  驗證玩家 k=8 / 24 × TTA none / d4
  訓練玩家 k=8           同樣的考法，但換成訓練過的玩家；和驗證玩家差越多 = 越過擬合

  換一組取樣 k=… × TTA   **挑設定看這張**（v2026-10-21 起；v2026-10-23 起 k=0 = 每盤全部的手）：
                         best.pt 是用訓練時那組固定取樣挑出來的，在同一組取樣上分數一定偏高；
                         這裡換一組取樣、題目盤數照官方測試題的分布（5／10／15／20 盤各 1/4），
                         每位玩家抽 80 題取平均，並估計「聚合溫度」校準的效果（rank_metric.decision_metrics）。

結果存到 checkpoint 旁邊的 eval_<檔名>.json，同一個 checkpoint 再跑會直接讀結果。
--ckpt 給多個就是 ensemble（各模型的 log 機率平均），結果存在 checkpoints/eval_ensemble__<實驗名>.json。

  python -m src.eval_rank --data /content/data/train \
      --ckpt /content/drive/MyDrive/比賽/AICUP2026_Go/checkpoints/r02_ch128_b8_k8_sym8/best.pt \
      --k 8 24 0 --tta none d4 --train-check

--k 0 表示「這位玩家在這盤下的每一手都用」（約 100 手，比 k=24 慢約 4 倍；只用在推論，訓練不行）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.handicap import inference_mode, model_mode
from src.infer_utils import TTA_CHOICES, ckpt_signature, game_logp_syms, load_models
from src.packed_dataset import (HANDICAP_MODES, PackedGoGames, collate_varlen, k_label,
                                split_by_player_stratified)
from src.rank_metric import decision_metrics, summarize_logp
from src.step_cache import atomic_write_json, read_stamp

EVAL_VERSION = 5   # v5：測試分布改成官方 10/30 測試題的 5／10／15／20 盤各 1/4（v4：聚合溫度改用對數損失挑）
FRESH_OFFSET = 1009   # 「換一組取樣」用的 seed 位移：盤內取哪幾手、題目怎麼組，都和挑 best.pt 時不同
SPLIT_ARGS = ("seed", "val_players_per_rank", "val_games_per_player", "no_group_split", "min_ply")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="用訓練時的驗證玩家評估推論設定（k、TTA）與過擬合程度")
    ap.add_argument("--data", required=True, type=Path, help="packed 訓練資料（和訓練時同一份）")
    ap.add_argument("--ckpt", required=True, type=Path, nargs="+",
                    help="best.pt 或 last.pt；給多個 = ensemble（各模型的 log 機率平均）")
    ap.add_argument("--k", type=int, nargs="+", default=[8, 24], help="每盤取幾手（可以給多個；0 = 每一手都用）")
    ap.add_argument("--tta", nargs="+", choices=list(TTA_CHOICES), default=["none", "d4"])
    ap.add_argument("--train-check", action="store_true",
                    help="另外用訓練過的玩家考一次（k 取最小那個、不轉），看過擬合程度")
    ap.add_argument("--batch-games", type=int, default=96,
                    help="預設和訓練一樣，k=8 不轉時的分數才會和訓練 log 一致")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--handicap", choices=["auto", *HANDICAP_MODES], default="auto",
                    help="表二（換取樣）的讓子棋處理方式；auto = 模型訓練時的設定，舊模型看讓子棋檢查的建議。"
                         "表一一律用訓練時的設定（才能重現訓練 log）")
    ap.add_argument("--out", type=Path, default=None, help="結果 json（預設放在 checkpoint 旁邊）")
    ap.add_argument("--force", action="store_true", help="忽略之前存的結果，全部重算")
    return ap.parse_args(argv)


def train_sample(base: PackedGoGames, val_idx: np.ndarray, players_per_rank: int,
                 games_per_player: int, seed: int) -> np.ndarray:
    """從「訓練玩家」裡用和驗證集一樣的規則抽一組玩家（每級同樣多人、每人最多同樣多盤）。"""
    sid = base.set_id.copy()
    sid[np.isin(sid, np.unique(base.set_id[val_idx]))] = -1   # 驗證玩家排除在外
    _, idx = split_by_player_stratified(sid, base.labels, players_per_rank,
                                        games_per_player, seed=seed + 1)
    return idx


@torch.no_grad()
def infer_val(model, base: PackedGoGames, idx: np.ndarray, k: int, ttas: list[str],
              seed: int, device, batch_games: int, workers: int):
    """同一批盤，一次推論同時算出 TTA none 與 d4（none 就是 d4 的第 0 種對稱）。

    回傳 ({tta: 每盤 log 機率}, 標籤, 盤在 base 裡的索引)。seed 決定每盤取哪幾手。
    """
    ds = base.subset(idx, train=False, seed=seed)
    ds.k = k
    ld = DataLoader(ds, batch_size=batch_games, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda", collate_fn=collate_varlen)
    syms = range(8) if "d4" in ttas else [0]
    acc = {t: [] for t in ttas}
    ys, gs = [], []
    for planes, lengths, y, g in ld:
        per_sym = game_logp_syms(model, planes, lengths, device, syms)
        if "none" in acc:
            acc["none"].append(per_sym[0].numpy())
        if "d4" in acc:
            acc["d4"].append(torch.stack(per_sym).mean(0).numpy())
        ys.append(y.numpy())
        gs.append(g.numpy())
    return {t: np.concatenate(v) for t, v in acc.items()}, np.concatenate(ys), np.concatenate(gs)


def run_set(model, base: PackedGoGames, idx: np.ndarray, k: int, syms_wanted: list[str],
            seed: int, device, batch_games: int, workers: int) -> dict:
    """訓練 eval 同一種算法（重現訓練 log 的分數用）。"""
    lps, y, g = infer_val(model, base, idx, k, syms_wanted, seed, device, batch_games, workers)
    return {t: summarize_logp(v, y, base.set_id[g]) for t, v in lps.items()}


def run_fresh(model, base: PackedGoGames, idx: np.ndarray, k: int, ttas: list[str],
              seed: int, device, batch_games: int, workers: int) -> dict:
    """換一組取樣 + 照測試集盤數分布出題：挑推論設定、挑要交哪個模型都看這組分數。"""
    s2 = seed + FRESH_OFFSET
    lps, y, g = infer_val(model, base, idx, k, ttas, s2, device, batch_games, workers)
    return {t: decision_metrics(v, y, base.set_id[g], seed=s2) for t, v in lps.items()}


def pick_best(rows):
    """rows: [(q_final, 單盤, label, k, tta, tau, beta)]。
    模擬測試題的誤差約 ±0.005：在最高分 0.005 以內的設定視為一樣好，其中取單盤分數最高的。"""
    top = max(r[0] for r in rows)
    return max((r for r in rows if r[0] >= top - 0.005), key=lambda r: r[1])


def k_text(k) -> str:
    return f"k={k_label(k)}"


def predict_args(k, tta, tau, beta) -> str:
    s = f"--k {k} --tta {tta}"
    if (tau, beta) != (1.0, 0.0):
        s += f" --tau {tau:g} --beta {beta:g}"
    return s


def main(argv=None):
    a = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = list(a.ckpt)
    if a.out:
        out_path = a.out
    elif len(ckpts) == 1:
        out_path = ckpts[0].with_name(f"eval_{ckpts[0].stem}.json")
    else:
        out_path = ckpts[0].parent.parent / ("eval_ensemble__" + "+".join(p.parent.name for p in ckpts) + ".json")

    models, cks = load_models(ckpts, device)
    tr = cks[0].get("args", {})
    for p, ck in zip(ckpts[1:], cks[1:]):
        diff = [k for k in SPLIT_ARGS if str(ck.get("args", {}).get(k)) != str(tr.get(k))]
        if diff:
            raise SystemExit(f"{p} 的驗證集切法和 {ckpts[0]} 不同（{diff}），不能放在一起比較或 ensemble")
    if tr.get("no_group_split"):
        raise SystemExit("這個 checkpoint 訓練時沒有按玩家切驗證集，eval_rank 無法重建同一批驗證玩家")
    seed = int(tr.get("seed", 0))
    vppr = int(tr.get("val_players_per_rank", 20))
    vgpp = int(tr.get("val_games_per_player", 30))
    for p, ck in zip(ckpts, cks):
        print(f"載入 {p}（step {ck.get('step')}，訓練時 best {ck.get('best', float('nan')):.4f}）")
    if len(ckpts) > 1:
        print(f"ensemble：{len(ckpts)} 個模型的 log 機率取平均")

    base = PackedGoGames(a.data, k=8, min_ply=int(tr.get("min_ply", 10)),
                         max_ply=tr.get("max_ply"))
    _, val_idx = split_by_player_stratified(base.set_id, base.labels, vppr, vgpp, seed=seed)
    n_vp = len(np.unique(base.set_id[val_idx]))
    print(f"驗證玩家 {n_vp} 位 / {len(val_idx)} 盤（和訓練時同一批）")
    t_mode = model_mode(tr)
    i_mode, why = inference_mode([ck.get("args", {}) for ck in cks], a.data, a.handicap)
    if (t_mode != "off" or i_mode != "off") and not base.has_hd:
        raise SystemExit(f"讓子棋處理 {t_mode}/{i_mode} 需要 {a.data}/hd.npy：請用 v2026-10-23 以後的程式重新打包")
    n_h = int((base.hd[val_idx] >= 2).sum())
    if base.has_hd:
        print(f"讓子棋：驗證玩家 {n_h} 盤 | 表一用訓練時的 {t_mode}、表二用 {i_mode}（{why}）")
    base_train, base_inf = base.with_handicap(t_mode), base.with_handicap(i_mode)

    ck_sig = dict(ckpts=[ckpt_signature(p) for p in ckpts],
                  data=(read_stamp(a.data) or {}).get("fingerprint"), v=EVAL_VERSION,
                  batch=a.batch_games, handicap=[t_mode, i_mode])
    saved = {}
    if out_path.exists() and not a.force:
        try:
            saved = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    results = saved.get("results", {}) if saved.get("ckpt_sig") == ck_sig else {}

    jobs = [("驗證玩家", val_idx, k, list(a.tta)) for k in a.k]
    jobs += [("換取樣", val_idx, k, list(a.tta)) for k in a.k]
    pos_k = [k for k in a.k if k > 0]
    k_check = min(pos_k) if pos_k else a.k[0]      # 過擬合檢查用最小的正 k（不用 k=0，太慢）
    if a.train_check:
        t_idx = train_sample(base, val_idx, vppr, vgpp, seed)
        jobs.append(("訓練玩家", t_idx, k_check, ["none"]))

    t0 = time.time()
    for name, idx, k, ttas in jobs:
        todo = [t for t in ttas if f"{name}|k={k}|{t}" not in results]
        if not todo:
            continue
        fn = run_fresh if name == "換取樣" else run_set
        r = fn(models, base_inf if name == "換取樣" else base_train, idx, k, todo, seed, device,
               a.batch_games, a.workers)
        for t, m in r.items():
            results[f"{name}|k={k}|{t}"] = m
        atomic_write_json(out_path, {"ckpt_sig": ck_sig, "results": results})
        print(f"  {name} {k_text(k)} 完成（{time.time() - t0:.0f}s）")

    # ---- 結果表 ----
    # 數字放前面：中文字在等寬字型裡佔兩格，放後面才不會把欄位擠歪
    print("\n【表一】和訓練 eval 同一組取樣（核對與過擬合用）")
    print("單盤bayes  模擬測試題  設定")
    print("-" * 44)
    for k in a.k:
        for t in a.tta:
            m = results[f"驗證玩家|k={k}|{t}"]
            label = f"驗證玩家 {k_text(k)}" + (" + TTA" if t == "d4" else "")
            note = "（＝訓練時挑 best.pt 用的那組，偏高）" if (k == 8 and t == "none") else ""
            print(f"{m['score_bayes']:>9.4f}  {m['score_question']:>10.4f}  {label}{note}")
    if a.train_check:
        k0 = k_check
        m = results[f"訓練玩家|k={k0}|none"]
        v = results.get(f"驗證玩家|k={k0}|none")
        print(f"{m['score_bayes']:>9.4f}  {m['score_question']:>10.4f}  訓練玩家 {k_text(k0)}（過擬合檢查）")
        if v:
            gap = m["score_bayes"] - v["score_bayes"]
            print(f"\n過擬合程度（訓練玩家 − 驗證玩家，單盤 bayes）：{gap:+.4f}")
            print("  接近 0 = 模型還沒把能力用滿，換大一點的模型或練久一點可能有幫助")
            print("  明顯大於 0（例如 > 0.03）= 還在背訓練資料，優先加強正則化 / 資料擴增")

    print("\n【表二】換一組取樣、題目盤數照公開測試集分布、每位玩家 80 題取平均——挑設定看這張")
    print("單盤bayes  模擬題(均勻)  模擬題(測試分布)  校準後(交叉驗證)  校準的進步±標準誤  τ/β     設定")
    print("-" * 96)
    rows = []
    for k in a.k:
        for t in a.tta:
            m = results[f"換取樣|k={k}|{t}"]
            label = k_text(k) + (" + TTA" if t == "d4" else "")
            tb = f"{m['tau']:g}/{m['beta']:g}" if m["use_cal"] else "不採用"
            print(f"{m['score_bayes']:>9.4f}  {m['q_uniform']:>12.4f}  {m['q_test']:>15.4f}  {m['q_test_cal']:>15.4f}"
                  f"  {m['cal_gain']:>+9.4f}±{m['cal_gain_se']:.4f}  {tb:<7}  {label}")
            rows.append((m["q_final"], m["score_bayes"], label, k, t, m["tau"], m["beta"]))
    best = pick_best(rows)
    print(f"\n建議的推論設定：{best[2]}（測試分布模擬題 {best[0]:.4f}、單盤 {best[1]:.4f}）")
    print(f"  對應 predict_rank 參數：{predict_args(best[3], best[4], best[5], best[6])} --handicap {i_mode}")
    print("  挑法：表二的模擬測試題在最高分 0.005 以內的設定視為一樣好，其中取單盤分數最高的")
    print("  τ、β 是「聚合溫度」（每題 z = τ·盤數^β·平均 log 機率）：用對數損失挑，讓機率校準；")
    print("  交叉驗證（一半玩家挑、另一半計分）的進步 > 0.001 才採用，採用時表二的分數已是挑完之後的誠實估計")
    print(f"結果 -> {out_path}")


if __name__ == "__main__":
    main()
