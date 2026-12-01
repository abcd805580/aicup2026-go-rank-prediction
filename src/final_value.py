"""v2026-11-23：每盤最後一個局面的 KataGo 勝率（「這盤誰贏」的估計）。

為什麼（docs/breakthrough/README.md 第 4h 節、cpu16/lab22～23）：官方棋譜只有落子，沒有 RE[]（勝負）、也沒有 pass。
「誰下最後一手」（輸的一方認輸時，最後一手通常是贏的人下的）放進對局配對模型，每盤配對核的中心依勝負挪動
（贏的那盤對手通常比較弱），每一折都學到一致的 δ_win ≈ −0.5，但「最後一手」只是勝負的粗略代理。
這裡改用 KataGo 人類棋風網路的價值頭，直接估計最後局面「輪到下的一方」贏的機率與目數差，給更準的勝負。

每盤：把整盤下完（最後補一手虛擬 pass，取「下完之後、輪到對方下」的局面），用 src.kata_board 算 KataGo 的輸入，
完整的 b18c384nbt-humanv0（含價值頭，對局資訊用中性的「雙方 2 級」）算 value（勝、負、和局）與目數期望。
讓子棋（HD ≥ 2）的黑白標記與實際相反、讓子石沒記錄，輸出 NaN（保留玩家與測試題本來就沒有讓子棋）。

輸出 npz：games（和特徵檔同一組盤號）、stm（輪到誰：1 黑 2 白）、last_color、n_moves、
p_stm（輪到的一方贏的機率）、p_black（黑贏的機率）、score_stm（輪到的一方領先幾目，KataGo 的 scoremean）、target_color（packed 的標記）。

  python -m src.final_value --data /content/data/train --games meta/k02/feats_val__k02.npz --kata-ckpt katago/b18c384nbt-humanv0.ckpt \\
      --out meta/final_value/fv_val.npz
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.go_board import PASS, STRIDE
from src.kata_board import KATA_BIN, KATA_GLOBAL, komi_for, replay_and_sample_kata
from src.kata_model import DEFAULT_META_RANK, build_katago, load_humansl_state, meta_row

SCORE_MULT = 20.0          # KataGo 的 miscvalue[:, 0] 乘 20 = 目數期望（model_pytorch 的 score 尺度）


def final_inputs(moves: np.ndarray, hd: int) -> tuple[np.ndarray | None, int, int]:
    """一盤棋下完之後、輪到對方下的局面的 KataGo 輸入 float32[41, 19, 19]；回傳 (輸入, 輪到誰, 最後一手的顏色)。
    沒有手、或讓子棋 → (None, 0, 0)。"""
    m = np.asarray(moves, dtype=np.int16)
    if len(m) == 0 or int(hd) >= 2:
        return None, 0, 0
    last = int(m[-1]) // STRIDE + 1
    stm = 3 - last
    ext = np.append(m, np.int16(PASS + STRIDE * (stm - 1)))
    x = replay_and_sample_kata(ext, np.array([len(m)], np.int32), komi_for(int(hd)), with_ours=False)[0]
    return x, stm, last


def load_full_katago(ckpt: str | Path, pydir=None):
    """完整的 KataGo 人類棋風網路（含價值頭），eval 模式。"""
    config, sd = load_humansl_state(ckpt)
    net = build_katago(config, pydir)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("intermediate_")]
    if bad or unexpected:
        raise SystemExit(f"KataGo 權重對不上（缺 {bad[:5]}、多 {list(unexpected)[:5]}）")
    return net.eval()


def evaluate(net, X: np.ndarray, device, batch: int = 256, meta_rank: int = DEFAULT_META_RANK) -> tuple[np.ndarray, np.ndarray]:
    """(N, 41, 19, 19) → (輪到的一方贏的機率, 目數期望)。"""
    import torch

    row = torch.from_numpy(meta_row(meta_rank)).float().view(1, -1).to(device)
    pw, sc = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch]).float().to(device)
            out = net(x[:, :KATA_BIN], x[:, KATA_BIN:KATA_BIN + KATA_GLOBAL, 0, 0], input_meta=row.expand(len(x), -1))[0]
            v = torch.softmax(out[1].float(), -1)
            pw.append((v[:, 0] + 0.5 * v[:, 2]).cpu().numpy())
            sc.append((out[2][:, 0].float() * SCORE_MULT).cpu().numpy())
    return np.concatenate(pw) if pw else np.zeros(0), np.concatenate(sc) if sc else np.zeros(0)


def run(data: Path, games: np.ndarray, ckpt, device, batch: int = 256, pydir=None, net=None) -> dict:
    d = Path(data)
    moves = np.load(d / "moves.npy", mmap_mode="r")
    off = np.load(d / "offsets.npy")
    hd = np.load(d / "hd.npy") if (d / "hd.npy").exists() else np.zeros(len(off) - 1, np.int8)
    tc = np.load(d / "target_color.npy") if (d / "target_color.npy").exists() else np.zeros(len(off) - 1, np.int8)
    n = len(games)
    X = np.zeros((n, KATA_BIN + KATA_GLOBAL, 19, 19), np.float32)
    stm = np.zeros(n, np.int8)
    last = np.zeros(n, np.int8)
    nm = np.zeros(n, np.int32)
    ok = np.zeros(n, bool)
    for i, g in enumerate(np.asarray(games, int)):
        m = np.asarray(moves[off[g]:off[g + 1]])
        nm[i] = len(m)
        x, s, lc = final_inputs(m, int(hd[g]))
        if x is not None:
            X[i], stm[i], last[i], ok[i] = x, s, lc, True
    if net is None:
        net = load_full_katago(ckpt, pydir).to(device)
    p = np.full(n, np.nan)
    sc = np.full(n, np.nan)
    idx = np.nonzero(ok)[0]
    if len(idx):
        p[idx], sc[idx] = evaluate(net, X[idx], device, batch)
    p_black = np.where(stm == 1, p, 1.0 - p)
    return dict(games=np.asarray(games, np.int64), stm=stm, last_color=last, n_moves=nm, p_stm=p, p_black=p_black,
                score_stm=sc, target_color=tc[np.asarray(games, int)].astype(np.int8), hd=hd[np.asarray(games, int)].astype(np.int8))


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path, help="packed 資料夾（moves.npy、offsets.npy、hd.npy）")
    ap.add_argument("--games", required=True, type=Path, help="每盤特徵檔（feats_*.npz），用它的 games 盤號")
    ap.add_argument("--kata-ckpt", required=True, type=Path)
    ap.add_argument("--kata-py", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    games = np.load(a.games)["games"]
    t0 = time.time()
    r = run(a.data, games, a.kata_ckpt, dev, a.batch, a.kata_py)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **r, source=str(a.games))
    ok = np.isfinite(r["p_stm"])
    print(f"{a.out.name}：{len(games)} 盤（算了 {ok.sum()} 盤，{time.time() - t0:.0f} 秒）；"
          f"輪到的一方贏的機率平均 {np.nanmean(r['p_stm']):.3f}、|目數| 中位數 {np.nanmedian(np.abs(r['score_stm'])):.1f}；"
          f"最後一手的人贏（p_stm < 0.5）比例 {np.mean(r['p_stm'][ok] < 0.5):.3f}")


if __name__ == "__main__":
    main()
