"""強度分數模型（train_strength）的每一手輸出 → 每盤特徵（v2026-11-11，notebook 第 20 節）。

對指定的盤，**雙方**每一手都算（8 向對稱平均）：
  beta  強度分數
  slp   cls 頭的等級 log 機率
存成每一手的原始檔 smoves_<tag>_<side>__<模型>.npz，再整理成每盤特徵 sfeats_<tag>__<模型>.npz：
  每一方 18 維 = β 的平均、開局／中盤／後半的平均、標準差、第 10／90 百分位、log 手數 + slp 的每盤平均（10 維），
  雙方共 36 維，另加讓先、執黑。
盤的清單和順序與 move_features 完全一樣（同一套函數），所以可以和 r06／r09／r10 的特徵檔逐盤對上。

  python -m src.strength_features --data /content/data/train --ckpt .../s01/last.pt --out .../meta/s01 --split holdout
  python -m src.strength_features --data /content/data/train --ckpt .../s01/last.pt --out .../meta/s01 --split val
  python -m src.strength_features --data /content/data/test_public --ckpt .../s01/last.pt --out .../meta/s01 --split all --tag test_public
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.move_features import PHASES, SIDES

K = 10
PER_SIDE = (["beta", "beta_ph0", "beta_ph1", "beta_ph2", "beta_sd", "beta_q10", "beta_q90", "log_n"]
            + [f"slp_{k}" for k in range(K)])


def feature_names() -> list[str]:
    return [f"{s[0]}_{n}" for s in SIDES for n in PER_SIDE] + ["hd1", "black"]


def side_block(mv: dict) -> np.ndarray:
    """一方的每一手 → 每盤 18 維。mv: beta (總手數,)、slp (總手數, 10)、ply、starts、lengths。"""
    G = len(mv["starts"])
    out = np.zeros((G, len(PER_SIDE)), np.float32)
    for i in range(G):
        a, n = int(mv["starts"][i]), int(mv["lengths"][i])
        if n == 0:
            continue
        b = mv["beta"][a:a + n].astype(np.float32)
        ply = mv["ply"][a:a + n]
        allm = b.mean()
        ph = [b[(ply >= lo) & (ply < hi)].mean() if ((ply >= lo) & (ply < hi)).any() else allm for lo, hi in PHASES]
        out[i] = np.concatenate([[allm, *ph, b.std(), np.percentile(b, 10), np.percentile(b, 90), np.log(n)],
                                 mv["slp"][a:a + n].astype(np.float32).mean(0)])
    return out


def build_features(moves: dict, hd: np.ndarray, tcolor: np.ndarray) -> np.ndarray:
    return np.column_stack([side_block(moves[s]) for s in SIDES]
                           + [(hd == 1).astype(np.float32), (tcolor == 1).astype(np.float32)])


def load_score_model(ckpt_path: Path, device):
    import torch

    from src.strength_model import GoStrengthScoreNet
    from src.train_rank import load_ckpt

    ck = load_ckpt(Path(ckpt_path), device)
    tr = ck.get("args", {})
    if tr.get("model") != "score":
        raise SystemExit(f"{ckpt_path} 不是強度分數模型（train_strength 練出來的），是 {tr.get('model')}")
    model = GoStrengthScoreNet(int(tr.get("in_ch", 18)), int(tr.get("ch", 192)), int(tr.get("blocks", 10)),
                               int(tr.get("num_classes", 10)), dropout=0.0)
    model.load_state_dict(ck["model"])
    model = model.to(device).to(memory_format=torch.channels_last)
    model.eval()
    return model, ck


def run_side(model, ds, games: np.ndarray, device, batch_games: int, workers: int) -> dict:
    """一方：每一手的 β 與 slp（8 向對稱平均）、手數；盤的順序 = games。"""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from src.infer_utils import amp_dtype, sym_torch
    from src.packed_dataset import collate_varlen

    sub = ds.subset(games, train=False, seed=0)
    sub.k = 0
    ld = DataLoader(sub, batch_size=batch_games, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda", collate_fn=collate_varlen)
    betas, slps, plies, lengths, order = [], [], [], [], []
    with torch.no_grad():
        for planes, lens, _, g in ld:
            for gg, ln in zip(g.tolist(), lens.tolist()):
                seq, tc, off = sub.game_input(gg)
                p = sub._pick_plies(seq[off:], tc, None) + off
                if len(p) != ln:
                    raise RuntimeError(f"盤 {gg} 的手數對不上（{len(p)} vs {ln}）")
                plies.append(p.astype(np.int16))
            lengths.append(lens.numpy())
            order.append(g.numpy())
            for a in range(0, planes.shape[0], 4096):
                x = planes[a:a + 4096].to(device, non_blocking=True)
                tb = tl = None
                for s in range(8):
                    xs = sym_torch(x, s).contiguous(memory_format=torch.channels_last)
                    with torch.autocast("cuda", dtype=amp_dtype(device), enabled=device.type == "cuda"):
                        beta, logits = model(xs)
                    lp = F.log_softmax(logits.float(), dim=-1)
                    tb = beta.float() if tb is None else tb + beta.float()
                    tl = lp if tl is None else tl + lp
                betas.append((tb / 8).cpu().numpy())
                slps.append((tl / 8).cpu().numpy())
    out = {"beta": np.concatenate(betas).astype(np.float32), "slp": np.concatenate(slps).astype(np.float32),
           "ply": np.concatenate(plies), "lengths": np.concatenate(lengths).astype(np.int32),
           "games": np.concatenate(order).astype(np.int64)}
    if not np.array_equal(out["games"], games):
        raise RuntimeError("推論結果的盤順序和要求的不一樣")
    out["starts"] = np.concatenate([[0], np.cumsum(out["lengths"])[:-1]]).astype(np.int64)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="強度分數模型的每盤特徵")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", choices=["val", "all", "holdout"], default="val",
                    help="val = 驗證玩家；holdout = 這個模型訓練時保留的玩家；all = 全部的盤（測試題用）。都拿掉讓 2 子以上的棋（all 除外）")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--batch-games", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    tag = a.tag or a.split
    name = a.ckpt.parent.name
    a.out.mkdir(parents=True, exist_ok=True)
    fpath = a.out / f"sfeats_{tag}__{name}.npz"

    labels = np.load(a.data / "labels.npy").astype(np.int64)
    set_id = np.load(a.data / "set_id.npy")
    tcolor = np.load(a.data / "target_color.npy")
    hd = np.load(a.data / "hd.npy") if (a.data / "hd.npy").exists() else np.zeros(len(labels), np.int8)
    if a.split == "val":
        from src.katago_eval import val_order
        games, seed = val_order(a.data, a.ckpt, hd)
    elif a.split == "holdout":
        from src.katago_eval import holdout_order
        games, seed, n_players = holdout_order(a.data, a.ckpt, hd)
        print(f"保留玩家（{name} 訓練時沒看過）：{n_players} 位 / {len(games)} 盤（拿掉讓子棋）")
    else:
        games, seed = np.arange(len(labels)), -1

    moves = {}
    t0 = time.time()
    model = None
    for side in SIDES:
        mp = a.out / f"smoves_{tag}_{side}__{name}.npz"
        if mp.exists():
            z = np.load(mp)
            if np.array_equal(z["games"], games):
                moves[side] = {k: z[k] for k in z.files}
                print(f"{side}：用快取 {mp.name}")
                continue
        import torch

        from src.packed_dataset import PackedGoGames

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model is None:
            model, ck = load_score_model(a.ckpt, device)
        tr = ck.get("args", {})
        base = PackedGoGames(a.data, k=0, min_ply=int(tr.get("min_ply", 10)), train=False).with_side(side)
        mv = run_side(model, base, games, device, a.batch_games, a.workers)
        np.savez_compressed(mp, **{k: (v.astype(np.float16) if k in ("beta", "slp") else v) for k, v in mv.items()})
        moves[side] = mv
        print(f"{side}：{len(games)} 盤 / {len(mv['ply'])} 手，{time.time() - t0:.0f}s -> {mp.name}", flush=True)

    X = build_features(moves, hd[games], tcolor[games])
    names = feature_names()
    assert X.shape[1] == len(names)
    keys = json.loads((a.data / "set_keys.json").read_text(encoding="utf-8")) if (a.data / "set_keys.json").exists() else []
    np.savez_compressed(fpath, X=X.astype(np.float32), names=np.array(names), games=games, y=labels[games], seed=seed,
                        player=set_id[games], set_keys=np.array(keys))
    print(f"每盤特徵 {X.shape[0]} 盤 × {X.shape[1]} 維 -> {fpath}")


if __name__ == "__main__":
    main()
