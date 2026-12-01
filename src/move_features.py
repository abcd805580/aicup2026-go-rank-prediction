"""階段 A（v2026-11-06）：每一手的細節 → 每盤特徵，給分類器用。

依據：Kuboki et al.（AIIDE 2025，東華大學 = 主辦單位的實驗室）把「實際那一手在各棋力 policy 下的機率」整理成特徵，
交給 LightGBM 判斷段位，20 盤 91.7%；我們現在只把每盤每個等級的平均 log 機率直接相加，
沒用到「哪個階段、哪種手」的分布。

GPU：對指定的盤，**雙方**每一手都算（k=全部、8 向對稱平均）：
  lp    每一手的等級 log 機率（現在每盤的分數就是它的平均）
  lik   各等級 policy 對實際那一手的 log 機率
  top1  實際那一手是不是該等級 policy 的第一選擇（8 向平均 = 比例）
  ent   各等級 policy 的熵
存成每一手的原始檔 moves_<tag>__<模型>.npz（之後想加新特徵不用重算 GPU），
再整理成每盤特徵 feats_<tag>__<模型>.npz（每一方 92 維 × 雙方 + 讓先 + 執色）。

  python -m src.move_features --data /content/data/train --ckpt .../r06/last.pt --out .../meta/r06 --split val
  python -m src.move_features --data /content/data/test_public --ckpt .../r06/last.pt --out .../meta/r06 --split all --tag test_public
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

FIELDS = ("lp", "lik", "top1", "ent")
PHASES = ((0, 60), (60, 150), (150, 10 ** 6))      # 依「這盤的第幾手」分開局／中盤／收官
SIDES = ("target", "opponent")
K = 10
SYM_SETS = {1: (0,), 2: (0, 5), 4: (0, 2, 5, 7), 8: tuple(range(8))}     # 對稱平均用哪幾種轉法（少一點比較快）


def sym_set(syms) -> tuple:
    """1/2/4/8 → SYM_SETS 裡那幾種轉法；或直接給編號（list／tuple／"1,3,4,6"），0～7 不重複。"""
    if isinstance(syms, str):
        syms = [int(x) for x in syms.split(",") if x.strip()] if "," in syms else int(syms)
    if isinstance(syms, (int, np.integer)):
        if int(syms) not in SYM_SETS:
            raise ValueError(f"對稱數只能是 {sorted(SYM_SETS)}，收到 {syms}")
        return SYM_SETS[int(syms)]
    out = tuple(int(x) for x in syms)
    if not out or len(set(out)) != len(out) or not all(0 <= x < 8 for x in out):
        raise ValueError(f"轉法編號要是 0～7、不重複：{syms}")
    return tuple(sorted(out))


def stored_syms(mv: dict, default: int) -> tuple:
    """每一手原始檔用了哪幾種轉法：v2026-11-18 起存在 sym_set；更早的檔照當時的 --syms（SYM_SETS）。"""
    return tuple(int(x) for x in mv["sym_set"]) if "sym_set" in mv else SYM_SETS[default]


def merge_moves(parts: list) -> dict:
    """同一批盤、轉法不重疊的幾份每一手原始檔 → 一份（依轉法數加權平均；lp/lik/top1/ent 都是各轉法的平均，所以合併後完全等於一次算全部）。
    parts: [(mv, 轉法 tuple), ...]。"""
    base = parts[0][0]
    for mv, _ in parts[1:]:
        for k in ("games", "lengths", "ply"):
            if not np.array_equal(mv[k], base[k]):
                raise SystemExit(f"要合併的每一手原始檔 {k} 不一樣（不是同一批盤）")
    allsyms = [x for _, ss in parts for x in ss]
    if len(set(allsyms)) != len(allsyms):
        raise SystemExit(f"要合併的轉法有重疊：{[ss for _, ss in parts]}")
    tot = sum(len(ss) for _, ss in parts)
    out = {k: v for k, v in base.items() if k not in FIELDS}
    for k in FIELDS:
        out[k] = sum(mv[k].astype(np.float32) * (len(ss) / tot) for mv, ss in parts)
    out["sym_set"] = np.asarray(sorted(allsyms), np.int8)
    return out


def feature_names() -> list[str]:
    per = ([f"lp_{k}" for k in range(K)] + [f"likc_{k}" for k in range(K)]
           + [f"likc_ph{p}_{k}" for p in range(len(PHASES)) for k in range(K)]
           + [f"likc_std_{k}" for k in range(K)] + [f"best_{k}" for k in range(K)]
           + [f"top1_{k}" for k in range(K)] + [f"ent_{k}" for k in range(K)] + ["lik_all", "log_n"])
    return [f"{s[0]}_{n}" for s in SIDES for n in per] + ["hd1", "black"]


def side_block(mv: dict, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    """一方的每一手 → 每盤 92 維。mv: lp/lik/top1/ent (總手數, 10)、ply (總手數,)。"""
    G = len(start)
    out = np.zeros((G, 92), np.float32)
    for i in range(G):
        a, n = int(start[i]), int(length[i])
        if n == 0:
            continue
        lp = mv["lp"][a:a + n].astype(np.float32)
        lik = mv["lik"][a:a + n].astype(np.float32)
        likc = lik - lik.mean(1, keepdims=True)
        ply = mv["ply"][a:a + n]
        allm = likc.mean(0)
        ph = []
        for lo, hi in PHASES:
            sel = (ply >= lo) & (ply < hi)
            ph.append(likc[sel].mean(0) if sel.any() else allm)
        best = np.bincount(lik.argmax(1), minlength=K) / n
        out[i] = np.concatenate([lp.mean(0), allm, *ph, likc.std(0), best,
                                 mv["top1"][a:a + n].astype(np.float32).mean(0),
                                 mv["ent"][a:a + n].astype(np.float32).mean(0),
                                 [lik.mean(), np.log(n)]])
    return out


def build_features(moves: dict, hd: np.ndarray, tcolor: np.ndarray) -> np.ndarray:
    """moves[side] = 每一手的陣列 + starts/lengths（和盤的順序一樣）。"""
    blocks = [side_block(moves[s], moves[s]["starts"], moves[s]["lengths"]) for s in SIDES]
    return np.column_stack(blocks + [(hd == 1).astype(np.float32), (tcolor == 1).astype(np.float32)])


def train_sample(data: Path, ckpt: Path, labels, set_id, hd, per_rank: int, per_player: int, seed: int):
    """訓練玩家（模型訓練時看過的）裡分層抽樣，用來學「怎麼合併證據」。驗證玩家一律排除。"""
    from src.katago_eval import val_order
    from src.packed_dataset import split_by_player_stratified

    val_games, vseed = val_order(data, ckpt, hd)
    lab = labels.copy()
    lab[np.isin(set_id, np.unique(set_id[val_games]))] = -1       # 驗證玩家不能被抽到
    _, idx = split_by_player_stratified(set_id, lab, per_rank, per_player, seed=seed)
    idx = idx[hd[idx] < 2]
    assert not np.isin(set_id[idx], set_id[val_games]).any()
    return idx, vseed


def load_moves(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def run_side(model, ds, games: np.ndarray, device, batch_games: int, workers: int, syms=8, chunk: int = 4096) -> dict:
    """一方：每一手的 lp/lik/top1/ent（syms 向對稱平均，預設 8）與手數；盤的順序 = games。
    syms 可以是 1/2/4/8（SYM_SETS）或直接給轉法的編號（v2026-11-18，例如 (1, 3, 4, 6) = 4 向的另一半）。"""
    sset = sym_set(syms)
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from src.infer_utils import amp_dtype, sym_torch
    from src.packed_dataset import collate_varlen

    sub = ds.subset(games, train=False, seed=0)
    sub.k = 0
    ld = DataLoader(sub, batch_size=batch_games, shuffle=False, num_workers=workers,
                    pin_memory=device.type == "cuda", collate_fn=collate_varlen)
    acc = {k: [] for k in FIELDS}
    plies, lengths, order = [], [], []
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
            for a in range(0, planes.shape[0], chunk):
                x = planes[a:a + chunk].to(device, non_blocking=True)
                tot = None
                for s in sset:
                    xs = sym_torch(x, s).contiguous(memory_format=torch.channels_last)
                    with torch.autocast("cuda", dtype=amp_dtype(device), enabled=device.type == "cuda"):
                        d = model.details(xs)
                    d = {k: v.float() for k, v in d.items()}
                    d["lp"] = F.log_softmax(d.pop("logits"), dim=-1)
                    tot = d if tot is None else {k: tot[k] + d[k] for k in tot}
                for k in FIELDS:
                    acc[k].append((tot[k] / len(sset)).cpu().numpy())
    out = {k: np.concatenate(v).astype(np.float32) for k, v in acc.items()}
    out["ply"] = np.concatenate(plies)
    out["lengths"] = np.concatenate(lengths).astype(np.int32)
    out["games"] = np.concatenate(order).astype(np.int64)
    if not np.array_equal(out["games"], games):
        raise RuntimeError("推論結果的盤順序和要求的不一樣")
    out["starts"] = np.concatenate([[0], np.cumsum(out["lengths"])[:-1]]).astype(np.int64)
    out["sym_set"] = np.asarray(sset, np.int8)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="每一手的細節 → 每盤特徵（階段 A）")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", choices=["val", "all", "train-sample", "holdout"], default="val",
                    help="val = 驗證玩家（拿掉讓子棋，順序和第 7.6 / 11 節一樣）；all = 全部的盤（測試題用）；"
                         "train-sample = 從訓練玩家（不含驗證玩家）每個等級抽 --players-per-rank 位、每人最多 --games-per-player 盤；"
                         "holdout = 這個模型訓練時保留（完全沒看）的玩家（train_rank --holdout-per-rank，階段 B）")
    ap.add_argument("--players-per-rank", type=int, default=200)
    ap.add_argument("--games-per-player", type=int, default=25)
    ap.add_argument("--sample-seed", type=int, default=1)
    ap.add_argument("--tag", default=None, help="檔名用的標籤（預設 = --split）")
    ap.add_argument("--check-cache", type=Path, default=None,
                    help="opponent_eval 的 lp_target 快取：每盤平均要和它一樣（核對用）")
    ap.add_argument("--batch-games", type=int, default=64)
    ap.add_argument("--syms", type=int, choices=sorted(SYM_SETS), default=8,
                    help="每個局面用幾種旋轉／翻轉的平均（預設 8，和之前一樣）。大模型可以用 2 或 4 省時間；"
                         "同一個模型的各份特徵（保留玩家、驗證、測試題）要用同一個值")
    ap.add_argument("--sym-set", default=None,
                    help="（v2026-11-18）直接指定轉法編號，例如 1,3,4,6 = --syms 4 的另一半；給了就不看 --syms。"
                         "要用不同的 --tag，才不會讀到 4 向的快取")
    ap.add_argument("--merge-tags", nargs="+", default=None,
                    help="（v2026-11-18）不用 GPU：把幾份同一批盤、轉法不重疊的每一手原始檔（moves_<tag>_<side>）合併，"
                         "存成 --tag 的每一手原始檔與每盤特徵。例：--merge-tags val val_c --tag val_s8（4 向 + 另一半 = 8 向）")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    tag = a.tag or a.split
    name = a.ckpt.parent.name
    a.out.mkdir(parents=True, exist_ok=True)
    fpath = a.out / f"feats_{tag}__{name}.npz"

    labels = np.load(a.data / "labels.npy").astype(np.int64)
    set_id = np.load(a.data / "set_id.npy")
    tcolor = np.load(a.data / "target_color.npy")
    hd = np.load(a.data / "hd.npy") if (a.data / "hd.npy").exists() else np.zeros(len(labels), np.int8)
    if a.split == "val":
        from src.katago_eval import val_order
        games, seed = val_order(a.data, a.ckpt, hd)
    elif a.split == "train-sample":
        games, seed = train_sample(a.data, a.ckpt, labels, set_id, hd, a.players_per_rank,
                                   a.games_per_player, a.sample_seed)
        print(f"訓練玩家抽樣：{len(np.unique(set_id[games]))} 位 / {len(games)} 盤（不含驗證玩家、拿掉讓子棋）")
    elif a.split == "holdout":
        from src.katago_eval import holdout_order
        games, seed, n_players = holdout_order(a.data, a.ckpt, hd)
        print(f"保留玩家（{name} 訓練時沒看過）：{n_players} 位 / {len(games)} 盤（拿掉讓子棋）")
    else:
        games, seed = np.arange(len(labels)), -1

    moves = {}
    t0 = time.time()
    if a.merge_tags:
        if a.tag is None or a.tag in a.merge_tags:
            raise SystemExit("--merge-tags 要給一個新的 --tag（合併後的檔名）")
        for side in SIDES:
            parts = []
            for t in a.merge_tags:
                mp = a.out / f"moves_{t}_{side}__{name}.npz"
                if not mp.exists():
                    raise SystemExit(f"找不到 {mp}")
                mv = load_moves(mp)
                if not np.array_equal(mv["games"], games):
                    raise SystemExit(f"{mp.name} 的盤和 --split {a.split} 不一樣")
                parts.append((mv, stored_syms(mv, a.syms)))
            moves[side] = merge_moves(parts)
            np.savez_compressed(a.out / f"moves_{tag}_{side}__{name}.npz",
                                **{k: (v.astype(np.float16) if k in FIELDS else v) for k, v in moves[side].items()})
            print(f"{side}：合併 {' + '.join(f'{t}{list(ss)}' for t, (_, ss) in zip(a.merge_tags, parts))}"
                  f" → {len(moves[side]['sym_set'])} 向")
    for side in SIDES:
        if side in moves:
            continue
        mp = a.out / f"moves_{tag}_{side}__{name}.npz"
        if mp.exists():
            mv = load_moves(mp)
            want = sym_set(a.sym_set if a.sym_set else a.syms)
            if "sym_set" in mv and tuple(int(x) for x in mv["sym_set"]) != want:
                raise SystemExit(f"{mp.name} 是 {list(mv['sym_set'])} 這幾種轉法算的，和這次要的 {list(want)} 不同：換一個 --tag")
            if np.array_equal(mv["games"], games):
                moves[side] = mv
                print(f"{side}：用快取 {mp.name}")
                continue
        import torch

        from src.infer_utils import load_models
        from src.packed_dataset import PackedGoGames

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models, cks = load_models([a.ckpt], device)
        if not hasattr(models[0], "details"):
            raise SystemExit("這個模型不是 policy 模型（沒有每一手的落子機率），不能算細節特徵")
        tr = cks[0].get("args", {})
        kata = tr.get("model") == "kata"
        base = PackedGoGames(a.data, k=0, min_ply=int(tr.get("min_ply", 10)), max_ply=tr.get("max_ply"),
                             train=False).with_side(side).with_inputs(tr.get("model"))
        # kata 的輸入是 59 個平面（原本 18 個）：一次少放幾盤，記憶體才不會爆
        mv = run_side(models[0], base, games, device, min(a.batch_games, 16) if kata else a.batch_games, a.workers,
                      syms=a.sym_set if a.sym_set else a.syms, chunk=1024 if kata else 4096)
        np.savez_compressed(mp, **{k: (v.astype(np.float16) if k in FIELDS else v) for k, v in mv.items()})
        moves[side] = mv
        print(f"{side}：{len(games)} 盤 / {len(mv['ply'])} 手，{time.time() - t0:.0f}s -> {mp.name}")

    lp_mean = np.stack([moves["target"]["lp"][s:s + n].astype(np.float32).mean(0)
                        for s, n in zip(moves["target"]["starts"], moves["target"]["lengths"])])
    if a.check_cache is not None and a.check_cache.exists():
        z = np.load(a.check_cache)
        if np.array_equal(z["games"], games):
            d = float(np.abs(lp_mean - z["logp"]).max())
            print(f"核對：目標玩家每盤平均 log 機率 和 {a.check_cache.name} 最大差 {d:.4f}"
                  + ("（一致）" if d < 0.02 else "（**不一致**，先停下來檢查）"))
    X = build_features(moves, hd[games], tcolor[games])
    names = feature_names()
    assert X.shape[1] == len(names)
    keys = json.loads((a.data / "set_keys.json").read_text(encoding="utf-8")) if (a.data / "set_keys.json").exists() else []
    np.savez_compressed(fpath, X=X.astype(np.float32), names=np.array(names), games=games, y=labels[games], seed=seed,
                        player=set_id[games], set_keys=np.array(keys), lp_target=lp_mean,
                        lp_opponent=np.stack([moves["opponent"]["lp"][s:s + n].astype(np.float32).mean(0)
                                              for s, n in zip(moves["opponent"]["starts"],
                                                              moves["opponent"]["lengths"])]))
    print(f"每盤特徵 {X.shape[0]} 盤 × {X.shape[1]} 維 -> {fpath}")


if __name__ == "__main__":
    main()
