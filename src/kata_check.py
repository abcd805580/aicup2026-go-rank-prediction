"""--model kata 開練之前的檢查（v2026-11-12）：輸入有沒有對齊、資料端和 GPU 各能跑多快、記憶體夠不夠。

    python -m src.kata_check --data /content/data/train --kata-ckpt <.../b18c384nbt-humanv0.ckpt>

印出：
  1. KataGo 原本的人類落子機率對「實際那一手」：是第一選擇的比例、平均 log 機率。
     輸入對齊的話，命中率大約 50%（本機用官方測試題 96 個局面量到 54%）；對錯了會掉到 10% 以下。
  2. 資料端：每秒能準備幾個局面（--workers 個行程）。
  3. GPU：推論每秒幾個局面；訓練一步（主幹凍結／整個主幹都練）要幾毫秒、最多用多少記憶體。
  4. 照這些數字估：兩個階段的訓練、算每盤特徵各要多久。

只看、不存任何東西。資料用訓練集裡隨機挑的盤（只是量速度和命中率，和驗證集怎麼切無關）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.infer_utils import amp_dtype
from src.kata_board import KATA_PLANES
from src.kata_model import build_kata
from src.packed_dataset import PackedGoGames
from src.rank_model import MOVE_PLANE


def main(argv=None):
    ap = argparse.ArgumentParser(description="KataGo 主幹：開練前的對齊與速度檢查")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--kata-ckpt", required=True, type=Path)
    ap.add_argument("--kata-py", type=Path, default=None)
    ap.add_argument("--games", type=int, default=400, help="量命中率用幾盤（每盤 8 手）")
    ap.add_argument("--batch-games", type=int, nargs="+", default=[64, 96], help="量訓練速度用的每步盤數（x 8 手）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=20.0, help="每一項量幾秒")
    ap.add_argument("--plan-steps", type=int, nargs=2, default=[3000, 60000], help="估時間用：階段一、階段二的步數")
    ap.add_argument("--plan-games", type=int, default=32000, help="估時間用：要算每盤特徵的盤數（保留玩家 + 驗證 + 測試題）")
    a = ap.parse_args(argv)
    if a.kata_py is not None:
        import os
        os.environ["KATAGO_PY"] = str(a.kata_py)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SimpleNamespace(num_classes=10, dropout=0.1, kata_ckpt=str(a.kata_ckpt), kata_unfreeze=0, kata_meta_rank=11, model="kata")
    model = build_kata(cfg).to(device).to(memory_format=torch.channels_last)
    print(f"裝置 {device}" + (f"（{torch.cuda.get_device_name(0)}）" if device.type == "cuda" else "") + f"；輸入 {KATA_PLANES} 個平面")

    base = PackedGoGames(a.data, k=8, train=False, seed=7).with_inputs("kata")
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(base), size=min(a.games, len(base)), replace=False))
    ld = DataLoader(base.subset(pick, train=False, seed=7), batch_size=32, shuffle=False, num_workers=a.workers)
    hit, lps, n = 0.0, 0.0, 0
    model.eval()
    with torch.no_grad():
        for planes, y, g in ld:
            x = planes.flatten(0, 1).to(device).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=amp_dtype(device), enabled=device.type == "cuda"):
                lp = model.base_policy_logp(x)
            idx = x[:, MOVE_PLANE].flatten(1).argmax(1)
            hit += float((lp.argmax(1) == idx).float().sum())
            lps += float(lp.gather(1, idx[:, None]).sum())
            n += len(idx)
    print(f"[1] KataGo 原本的人類落子（段位設定固定 2 級）對實際那一手：{n} 個局面，是第一選擇 {hit / n:.1%}、"
          f"平均 log 機率 {lps / n:.3f}（幾何平均機率 {np.exp(lps / n):.3f}）")
    print("    " + ("對齊正常。" if hit / n > 0.35 else "**命中率太低，輸入可能沒對齊：先停下來，不要開始訓練。**"))

    # 資料端
    tds = base.subset(np.arange(len(base)), train=True, augment="d4")
    tl = DataLoader(tds, batch_size=min(64, len(tds)), shuffle=True, num_workers=a.workers, drop_last=True,
                    persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None)

    def forever():
        while True:
            yield from tl

    it = forever()
    next(it)
    t0, npos = time.time(), 0
    while time.time() - t0 < a.seconds:
        planes, y, g = next(it)
        npos += planes.shape[0] * planes.shape[1]
    data_rate = npos / (time.time() - t0)
    print(f"[2] 資料端（{a.workers} 個行程、每盤 8 手、隨機旋轉翻轉）：每秒 {data_rate:,.0f} 個局面")
    del it, tl

    if device.type != "cuda":
        print("沒有 GPU：速度的部分略過（請在 A100 的執行階段跑）")
        return
    x = planes.flatten(0, 1)

    def sync():
        torch.cuda.synchronize()

    # 推論
    xi = torch.cat([x] * (1024 // len(x) + 1))[:1024].to(device).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        for _ in range(2):
            with torch.autocast("cuda", dtype=amp_dtype(device)):
                model.details(xi)
        sync()
        t0, k = time.time(), 0
        while time.time() - t0 < a.seconds / 2:
            with torch.autocast("cuda", dtype=amp_dtype(device)):
                model.details(xi)
            k += 1
        sync()
        infer_rate = k * len(xi) / (time.time() - t0)
    print(f"[3] 推論（每批 1024 個局面）：每秒 {infer_rate:,.0f} 個局面")

    step_ms = {}
    for unfreeze, name in ((0, "主幹凍結"), (-1, "整個主幹都練")):
        for bg in a.batch_games:
            model.set_unfreeze(unfreeze)
            model.train()
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-5)
            nb = bg * 8
            xb = torch.cat([x] * (nb // len(x) + 1))[:nb].to(device).contiguous(memory_format=torch.channels_last)
            yb = torch.randint(0, 10, (bg,), device=device)
            torch.cuda.reset_peak_memory_stats()
            try:
                k, t0 = 0, None
                while True:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, lik = model(xb, return_lik=True)
                    loss = F.cross_entropy(F.log_softmax(logits.float(), -1).view(bg, 8, -1).mean(1), yb) \
                        - lik.float().gather(1, yb.repeat_interleave(8)[:, None]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    k += 1
                    if k == 3:
                        sync()
                        t0 = time.time()
                    if t0 is not None and time.time() - t0 > a.seconds / 2:
                        break
                sync()
                ms = 1000 * (time.time() - t0) / (k - 3)
                mem = torch.cuda.max_memory_allocated() / 2 ** 30
                step_ms[(unfreeze, bg)] = ms
                print(f"    訓練一步（{name}，{bg} 盤 x 8 手 = {nb} 個局面）：{ms:.0f} 毫秒、最多用 {mem:.1f} GB"
                      f"；資料端要每秒 {nb / (ms / 1000):,.0f} 個局面" + ("（**資料端跟不上**）" if nb / (ms / 1000) > data_rate else ""))
            except torch.cuda.OutOfMemoryError:
                print(f"    訓練一步（{name}，{bg} 盤 x 8 手）：記憶體不夠")
            del opt
            torch.cuda.empty_cache()
    model.set_unfreeze(0)

    def hours(unfreeze, steps):
        opts = [(bg, ms) for (u, bg), ms in step_ms.items() if u == unfreeze]
        if not opts:
            return None
        bg, ms = max(opts)                                  # 放得下的最大那一種
        nb = bg * 8
        per = max(ms / 1000, nb / data_rate)
        return bg, steps * per / 3600

    print("[4] 估計時間（不含每 2000 步的驗證）")
    for (u, steps), name in zip(((0, a.plan_steps[0]), (-1, a.plan_steps[1])), ("階段一（主幹凍結）", "階段二（整個主幹都練）")):
        h = hours(u, steps)
        if h:
            print(f"    {name} {steps:,} 步、每步 {h[0]} 盤：約 {h[1]:.1f} 小時")
    pos = a.plan_games * 220
    for syms in (2, 4, 8):
        print(f"    算每盤特徵（{a.plan_games:,} 盤、雙方每一手、{syms} 向對稱平均）：約 {pos * syms / infer_rate / 3600:.1f} 小時")


if __name__ == "__main__":
    main()
