"""v2026-11-23c：每一手「損失幾目」（KataGo 價值頭；目標玩家與對手各算一組每盤特徵）。

為什麼（docs/breakthrough/README.md 第 4i 節）：L 的每盤證據都是「這一手像不像某個等級的人會下的」（人類棋風網路的 policy 似然），
沒有用到「這一手客觀上好不好」。L 最依賴對手的證據（對手當尺），但對手的 policy 證據是重尾的（約三成的盤幾乎沒資訊）。
每一手的目數損失是另一種、客觀的棋力量測：下之前輪到的一方領先 S_t 目，下完之後換對方下、對方領先 S_{t+1} 目，
這一手的損失 = S_t + S_{t+1}（都是 KataGo 從「輪到的一方」看的目數期望）；勝率損失同理。

每盤：重播每個局面（第 0 手之前 … 最後一手之後；最後補一手虛擬 pass），完整的 b18c384nbt-humanv0（含價值頭，
對局資訊用「雙方 9 段」：讓價值頭的判斷盡量客觀）算每個局面的目數期望與勝率，再算每一手的損失，
最後依「誰下的」（目標玩家／對手）整理成每盤 10 個特徵（FEATURES）。讓子棋（HD ≥ 2）、沒有手的盤輸出 NaN。

輸出 npz：games（和特徵檔同一組盤號）、F（盤, 2 [目標, 對手], 10）、names、target_color、n_moves。

  python -m src.move_value --data /content/data/train --games meta/k02/feats_val__k02.npz --kata-ckpt katago/b18c384nbt-humanv0.ckpt \\
      --out meta/move_value/mv_val.npz
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.final_value import SCORE_MULT, load_full_katago
from src.go_board import PASS, STRIDE
from src.kata_board import KATA_BIN, KATA_GLOBAL, komi_for, replay_and_sample_kata
from src.kata_model import meta_row

META_RANK = 1                  # 1 = 9 段（雙方）
CLIP = 20.0                    # 每一手的目數損失截在 [0, 20]（價值頭在一面倒的局面很吵）
COMPETITIVE = 15.0             # |下之前的領先| ≤ 15 目才算「還在爭」的局面
FEATURES = ("log_n", "loss", "loss_comp", "big_comp", "good_comp", "wp_comp", "open", "mid", "late", "med_comp")


def game_positions(moves: np.ndarray, hd: int) -> np.ndarray | None:
    """(手數 + 1, 41, 19, 19)：第 t 個 = 第 t 手之前的局面（輪到下第 t 手的人）；最後一個 = 下完之後、輪到對方。"""
    m = np.asarray(moves, dtype=np.int16)
    if len(m) == 0 or int(hd) >= 2:
        return None
    stm = 3 - (int(m[-1]) // STRIDE + 1)
    ext = np.append(m, np.int16(PASS + STRIDE * (stm - 1)))
    return replay_and_sample_kata(ext, np.arange(len(m) + 1, dtype=np.int32), komi_for(int(hd)), with_ours=False)


def move_losses(score: np.ndarray, pwin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每個局面（手數 + 1 個，都從輪到的一方看）→ 每一手的目數損失與勝率損失（手數個）。"""
    s = np.asarray(score, np.float64)
    p = np.asarray(pwin, np.float64)
    return s[:-1] + s[1:], p[:-1] - (1.0 - p[1:])


def side_features(loss: np.ndarray, wploss: np.ndarray, before: np.ndarray, ply: np.ndarray) -> np.ndarray:
    """一方的每一手（目數損失、勝率損失、下之前的領先、第幾手）→ FEATURES 那 10 個數。"""
    out = np.full(len(FEATURES), np.nan)
    n = len(loss)
    if n == 0:
        return out
    lc = np.clip(loss, 0.0, CLIP)
    comp = np.abs(before) <= COMPETITIVE

    def mean(a, m):
        return float(a[m].mean()) if m.any() else np.nan

    out[0] = np.log(n)
    out[1] = float(lc.mean())
    out[2] = mean(lc, comp)
    out[3] = mean((loss > 5.0).astype(float), comp)
    out[4] = mean((loss < 0.5).astype(float), comp)
    out[5] = mean(np.clip(wploss, 0.0, 1.0), comp)
    out[6] = mean(lc, ply < 50)
    out[7] = mean(lc, (ply >= 50) & (ply < 150))
    out[8] = mean(lc, ply >= 150)
    out[9] = float(np.median(lc[comp])) if comp.any() else np.nan
    return out


def game_features(moves: np.ndarray, score: np.ndarray, pwin: np.ndarray, target_color: int) -> np.ndarray:
    """(2, 10)：[目標玩家, 對手]。target_color：1 黑、2 白（0 = 不知道 → 全 NaN）。"""
    m = np.asarray(moves)
    loss, wpl = move_losses(score, pwin)
    color = m // STRIDE + 1
    ply = np.arange(len(m))
    out = np.full((2, len(FEATURES)), np.nan)
    if target_color not in (1, 2):
        return out
    for i, c in enumerate((target_color, 3 - target_color)):
        sel = color == c
        out[i] = side_features(loss[sel], wpl[sel], np.asarray(score)[:-1][sel], ply[sel])
    return out


def evaluate(net, X: np.ndarray, device, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """(N, 41, 19, 19) → (輪到的一方的目數期望, 輪到的一方贏的機率)。GPU 上用 bfloat16。"""
    import torch

    row = torch.from_numpy(meta_row(META_RANK)).float().view(1, -1).to(device)
    sc, pw = [], []
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.no_grad(), amp:
        for i in range(0, len(X), batch):
            x = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).float().to(device, non_blocking=True)
            out = net(x[:, :KATA_BIN], x[:, KATA_BIN:KATA_BIN + KATA_GLOBAL, 0, 0], input_meta=row.expand(len(x), -1))[0]
            v = torch.softmax(out[1].float(), -1)
            pw.append((v[:, 0] + 0.5 * v[:, 2]).cpu().numpy())
            sc.append((out[2][:, 0].float() * SCORE_MULT).cpu().numpy())
    return (np.concatenate(sc) if sc else np.zeros(0)), (np.concatenate(pw) if pw else np.zeros(0))


class _Games:
    """DataLoader 用：第 i 盤的所有局面（numba 重播在 worker 裡平行做）。"""

    def __init__(self, data: Path, games: np.ndarray):
        self.data, self.games = Path(data), np.asarray(games, int)
        self.moves = self.off = self.hd = None

    def _open(self):
        if self.moves is None:
            self.moves = np.load(self.data / "moves.npy", mmap_mode="r")
            self.off = np.load(self.data / "offsets.npy")
            p = self.data / "hd.npy"
            self.hd = np.load(p) if p.exists() else np.zeros(len(self.off) - 1, np.int8)

    def __len__(self):
        return len(self.games)

    def __getitem__(self, i):
        self._open()
        g = int(self.games[i])
        m = np.asarray(self.moves[self.off[g]:self.off[g + 1]])
        x = game_positions(m, int(self.hd[g]))
        return i, m, (np.zeros((0, KATA_BIN + KATA_GLOBAL, 19, 19), np.float32) if x is None else x)


def run(data: Path, games: np.ndarray, ckpt, device, batch: int = 1024, workers: int = 0, pydir=None, net=None,
        log_every: int = 2000) -> dict:
    import torch

    d = Path(data)
    tc_all = np.load(d / "target_color.npy") if (d / "target_color.npy").exists() else np.zeros(len(np.load(d / "offsets.npy")) - 1, np.int8)
    games = np.asarray(games, int)
    tc = tc_all[games].astype(int)
    if net is None:
        net = load_full_katago(ckpt, pydir).to(device)
    F = np.full((len(games), 2, len(FEATURES)), np.nan)
    nm = np.zeros(len(games), np.int32)
    ds = _Games(d, games)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers,
                                     collate_fn=lambda x: x, prefetch_factor=4 if workers else None)
    buf_x, buf_meta = [], []
    t0 = time.time()

    def flush():
        if not buf_x:
            return
        X = np.concatenate(buf_x)
        sc, pw = evaluate(net, X, device, batch)
        a = 0
        for i, m, n in buf_meta:
            if n:
                F[i] = game_features(m, sc[a:a + n], pw[a:a + n], tc[i])
            a += n
        buf_x.clear()
        buf_meta.clear()

    pending = 0
    for k, (i, m, x) in enumerate(dl):
        nm[i] = len(m)
        buf_x.append(x)
        buf_meta.append((i, m, len(x)))
        pending += len(x)
        if pending >= 8 * batch:
            flush()
            pending = 0
        if log_every and (k + 1) % log_every == 0:
            print(f"  {k + 1} / {len(games)} 盤（{time.time() - t0:.0f} 秒）", flush=True)
    flush()
    return dict(games=games.astype(np.int64), F=F, names=np.array(FEATURES), target_color=tc.astype(np.int8), n_moves=nm)


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--games", required=True, type=Path, help="每盤特徵檔（feats_*.npz），用它的 games 盤號")
    ap.add_argument("--kata-ckpt", required=True, type=Path)
    ap.add_argument("--kata-py", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    games = np.load(a.games)["games"]
    t0 = time.time()
    r = run(a.data, games, a.kata_ckpt, dev, a.batch, a.workers, a.kata_py)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **r, source=str(a.games))
    ok = np.isfinite(r["F"][:, 0, 1])
    print(f"{a.out.name}：{len(games)} 盤（算了 {ok.sum()} 盤，{(time.time() - t0) / 60:.1f} 分鐘）；"
          f"每手平均損失 目標 {np.nanmean(r['F'][:, 0, 1]):.2f}、對手 {np.nanmean(r['F'][:, 1, 1]):.2f} 目")


if __name__ == "__main__":
    main()
