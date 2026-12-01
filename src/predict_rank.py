"""對測試集推論並產生 submission。

兩層聚合：
  手數 -> 單盤   ：K 個取樣手數的 log-prob 取平均
  單盤 -> 棋譜集 ：同一個 set_id 的所有棋譜 log-prob 再取平均
最後用 metric.bayes_decision 對著評分函數做決策（不是直接 argmax）。

  python -m src.predict_rank --data /content/data/test --ckpt .../best.pt --out sub.csv --k 24

--k 和 --tta 用 eval_rank 在驗證玩家上挑（第 7.5 節），不要憑感覺。
--tau / --beta 是「聚合溫度」（每題 z = τ · 盤數^β · 平均 log 機率），由 choose_submission 在驗證玩家上挑；
預設 τ=1、β=0 就是原本「平均後取機率」的做法。

--opponent-weight a（v2026-11-05c）：每盤 = (1 − a) × 目標玩家的手 + a × 對手的手 的 log 機率
（同一個模型各算一次；a 由 opponent_eval 在驗證玩家上挑）。a = 0 和原本完全一樣。
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.handicap import inference_mode
from src.infer_utils import TTA_CHOICES, ckpt_signature, game_logp_syms, load_models
from src.step_cache import fingerprint
from src.packed_dataset import HANDICAP_MODES, PackedGoGames, collate_varlen, k_label
from src.rank_metric import LEVEL_ORDER, aggregate_prob, bayes_decision


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path, nargs="+",
                    help="一個或多個 checkpoint；多個 = ensemble（各模型的 log 機率平均）")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--k", type=int, default=24, help="每盤取幾手；0 = 這位玩家的每一手都用（choose_submission 挑）")
    ap.add_argument("--tta", choices=list(TTA_CHOICES), default="none",
                    help="d4：8 種盤面對稱各算一次再取平均（推論時間 x8）")
    ap.add_argument("--tau", type=float, default=1.0, help="聚合溫度 τ（choose_submission 挑的值）")
    ap.add_argument("--beta", type=float, default=0.0, help="盤數指數 β（choose_submission 挑的值）")
    ap.add_argument("--handicap", choices=["auto", *HANDICAP_MODES], default="auto",
                    help="讓子棋處理方式（choose_submission 挑的值）；auto = 模型訓練時的設定")
    ap.add_argument("--opponent-weight", type=float, default=0.0,
                    help="對手的手的權重 a：每盤 = (1-a)·目標 + a·對手（opponent_eval 挑的值）；0 = 只看目標玩家")
    ap.add_argument("--batch-games", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--by-set", action="store_true", help="用 set_id 聚合成棋譜集層級的答案")
    ap.add_argument("--save-probs", type=Path, default=None, help="另存每盤機率 .npy，做 ensemble 用")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="推論結果快取目錄（預設是 --out 旁邊的 .predcache）")
    ap.add_argument("--force", action="store_true", help="忽略快取，重新推論")
    a = ap.parse_args(argv)
    if not 0.0 <= a.opponent_weight <= 1.0:
        ap.error(f"--opponent-weight 要在 0～1 之間，收到 {a.opponent_weight}")
    return a


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


@torch.no_grad()
def side_logp(model, ckpt: Path, ds, a, tr, hmode, device, side: str):
    """一個模型、一方（target / opponent）每盤的 log 機率與盤號；有快取就直接讀。

    v2026-11-05d 起每個模型各自快取，ensemble = 各模型的每盤 log 機率取平均
    （和原本「每一手先對模型取平均」在數學上相同：都是線性平均）。好處：換組合時不用重算。
    """
    # ---- 推論快取：同一個 checkpoint + 同一份資料 + 同樣的 k，結果一定一樣 ----
    # 推論本身要幾分鐘，但調聚合方式、比較 argmax/bayes、做 ensemble 時會反覆跑，
    # 每次重算純粹是浪費 A100 額度。取樣的 rng 用固定 seed，所以結果可重現。
    # 目標玩家那一方的快取鍵和 v2026-11-05b 以前一樣（舊快取可以直接用）。
    key = fingerprint(ckpts=[ckpt_signature(ckpt)],
                      data=str(a.data), n=len(ds), k=a.k,
                      min_ply=int(tr.get("min_ply", 10)), seed=1234, tta=a.tta,
                      **({"handicap": hmode} if hmode != "off" else {}),
                      **({"side": side} if side != "target" else {}))
    cache_dir = a.cache_dir or (a.out.parent / ".predcache")
    cache_file = Path(cache_dir) / f"logp_{key}.npz"
    who = ("目標玩家" if side == "target" else "對手") + (f"（{ckpt.parent.name}）" if len(a.ckpt) > 1 else "")
    if cache_file.exists() and not a.force:
        z = np.load(cache_file)
        print(f"{who}：用快取的推論結果 {cache_file.name}（要重算請加 --force）")
        return z["logp"], z["gidx"]
    ld = DataLoader(ds.with_side(side), batch_size=a.batch_games, shuffle=False, num_workers=a.workers,
                    pin_memory=device.type == "cuda", collate_fn=collate_varlen)
    syms = range(8) if a.tta == "d4" else [0]
    logps, gidx = [], []
    for planes, lengths, _, g in ld:
        per_sym = game_logp_syms(model, planes, lengths, device, syms)
        logps.append(torch.stack(per_sym).mean(0).numpy())
        gidx.append(g.numpy())
    logp = np.concatenate(logps)
    gidx = np.concatenate(gidx)
    order = np.argsort(gidx)
    logp, gidx = logp[order], gidx[order]
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    # 注意：np.savez_compressed 收到「不是 .npz 結尾」的路徑會自己補上 .npz，
    # 所以這裡傳檔案物件，才能確保寫到我們指定的暫存檔名。
    tmp = cache_file.with_name(cache_file.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, logp=logp, gidx=gidx)
    os.replace(tmp, cache_file)
    print(f"{who}：推論完成並存入快取 {cache_file.name}")
    return logp, gidx


@torch.no_grad()
def main(argv=None):
    a = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, cks = load_models(a.ckpt, device)
    tr = cks[0].get("args", {})
    for p, ck in zip(a.ckpt, cks):
        print(f"載入 {p}（step {ck.get('step')}, best {ck.get('best')}）")
    print(f"推論設定：{len(a.ckpt)} 個模型 | k={k_label(a.k)} | tta={a.tta} | 聚合 τ={a.tau:g} β={a.beta:g}"
          + (f" | 對手權重 {a.opponent_weight:g}" if a.opponent_weight > 0 else ""))

    ds = PackedGoGames(a.data, k=a.k, min_ply=int(tr.get("min_ply", 10)), train=False, seed=1234)
    hmode, why = inference_mode([ck.get("args", {}) for ck in cks], None, a.handicap)
    if hmode != "off" and not ds.has_hd:
        raise SystemExit(f"讓子棋處理 {hmode} 需要 {a.data}/hd.npy：請用 v2026-10-23 以後的程式重新打包測試題")
    ds = ds.with_handicap(hmode)
    if ds.has_hd:
        print(f"讓子棋：{int((ds.hd >= 2).sum())} 盤（讓先 {int((ds.hd == 1).sum())} 盤），處理方式 {hmode}（{why}）")
        if hmode != "off" and not (ds.hd >= 1).any():
            print("  [注意] 測試題裡完全沒有 HD[1]～HD[9]：如果官方測試檔其實沒有附讓子資訊，讓子棋的還原不會生效"
                  "（模型會把讓子棋當互先看）。請把這段輸出貼給我確認")

    def ensemble(side):
        out, gref = [], None
        for m, p in zip(model, a.ckpt):
            lp, g = side_logp(m, p, ds, a, tr, hmode, device, side)
            if gref is not None and not np.array_equal(g, gref):
                raise SystemExit("各模型的推論結果盤號對不上（快取壞了？加 --force 重算）")
            out.append(lp.astype(np.float64))
            gref = g
        return np.mean(out, axis=0), gref

    logp, gidx = ensemble("target")
    w_o = a.opponent_weight
    if w_o > 0:
        if (ds.tcolor <= 0).any():
            raise SystemExit(f"--opponent-weight 需要知道目標玩家執什麼色：{int((ds.tcolor <= 0).sum())} 盤沒有顏色資訊")
        lo, go = ensemble("opponent")
        if not np.array_equal(go, gidx):
            raise SystemExit("目標玩家與對手的推論結果盤號對不上（快取壞了？加 --force 重算）")
        logp = log_softmax((1.0 - w_o) * logp + w_o * lo)
        print(f"每盤 = {1 - w_o:g} × 目標玩家 + {w_o:g} × 對手（log 機率）")

    if a.save_probs:
        np.save(a.save_probs, np.exp(logp))
        print(f"每盤機率 -> {a.save_probs}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if a.by_set and (ds.set_id >= 0).any():
            acc = defaultdict(list)
            for row, g in zip(logp, gidx):
                acc[int(ds.set_id[g])].append(row)
            # 官方 submission 欄位（競賽二）：question_id, pred_rank
            w.writerow(["question_id", "pred_rank"])
            for sid in sorted(acc):
                rows = np.asarray(acc[sid])
                p = aggregate_prob(rows.mean(axis=0), len(rows), a.tau, a.beta)[0]
                qid = ds.set_keys[sid] if sid < len(ds.set_keys) else str(sid)
                w.writerow([qid, LEVEL_ORDER[int(bayes_decision(p[None])[0])]])
            print(f"{len(acc)} 題 -> {a.out}")
            print("注意：正式上傳必須把 public 與 private 兩份合併成一個檔（共 800 列）")
        else:
            pred = bayes_decision(np.exp(logp))
            w.writerow(["game_id", "pred_rank"])
            for g, pv in zip(gidx, pred):
                w.writerow([ds.game_ids[int(g)], LEVEL_ORDER[int(pv)]])
            print(f"{len(pred)} 盤 -> {a.out}")


if __name__ == "__main__":
    main()
