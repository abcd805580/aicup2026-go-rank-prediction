"""報告圖 1：系統流程（matplotlib 畫，放進報告寬 14.5 cm 時字約 9～11 pt）。
  python3 docs/report/make_fig1.py OUT_DIR"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans CJK TC"})

W, H = 6.0, 4.78                     # 英吋；座標 = 英吋
fig = plt.figure(figsize=(W, H))
fig.subplots_adjust(0, 0, 1, 1)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

NEUTRAL = ("#8c8c8c", "#f5f5f5")
TARGET = ("#5c9b6b", "#e9f4ec")      # 目標玩家（綠）
OPP = ("#4a7ea8", "#edf4fa")         # 對手（藍）
FINAL = ("#1f4e79", "#dbe8f5")
BH = 0.62                             # 框高


def box(x, y, w, title, sub, col):
    ec, fc = col
    ax.add_patch(FancyBboxPatch((x, y), w, BH, boxstyle="round,pad=0,rounding_size=0.08", ec=ec, fc=fc, lw=1.3))
    if sub:
        ax.text(x + w / 2, y + BH * 0.66, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1a1a1a")
        ax.text(x + w / 2, y + BH * 0.28, sub, ha="center", va="center", fontsize=9, color="#333333")
    else:
        ax.text(x + w / 2, y + BH / 2, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1a1a1a")


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color="#7a7a7a", lw=1.2))


L, R_, FW = 0.08, 3.08, 5.84         # 左欄 x、右欄 x、全寬
HW = 2.84                             # 半寬
GAP = 0.18
ys = [H - 0.08 - BH - k * (BH + GAP) for k in range(6)]

box(L, ys[0], FW, "一題：同一位玩家的 5～20 盤棋譜", "", NEUTRAL)
box(L, ys[1], FW, "每一手：四個微調的 KataGo 主幹（k02、k03、k04、k06）", "目標玩家與對手的每一手，都算 10 個等級的 lp、likc、top1、ent", NEUTRAL)
box(L, ys[2], HW, "目標玩家的手 → 每盤證據 T(r)", "學的每一手權重 × 通道權重，四主幹平均", TARGET)
box(R_, ys[2], HW, "對手的手 → 每盤證據 O(r)", "同一套做法；對手的難手權重較大", OPP)
box(L, ys[3], HW, "整個人共用的偏移 b", "自己的棋風偏差，先驗寬 σ_b = 1.27 級", TARGET)
box(R_, ys[3], HW, "對手等級是隱變數（對手是尺）", "配對核寬 σ_m = 0.55 級，重尾 ε = 0.30", OPP)
box(L, ys[4], FW, "兩邊相加得 log P(r)，再加等級平移 (F·θ)(r − 4.5)", "", NEUTRAL)
box(L, ys[5], FW, "取期望得分最高的等級（猜中 1 分、差一級 1/e 分）", "", FINAL)

cx, lx, rx = L + FW / 2, L + HW / 2, R_ + HW / 2
arrow(cx, ys[0], cx, ys[1] + BH)
arrow(lx, ys[1], lx, ys[2] + BH)
arrow(rx, ys[1], rx, ys[2] + BH)
arrow(lx, ys[2], lx, ys[3] + BH)
arrow(rx, ys[2], rx, ys[3] + BH)
arrow(lx, ys[3], lx, ys[4] + BH)
arrow(rx, ys[3], rx, ys[4] + BH)
arrow(cx, ys[4], cx, ys[5] + BH)

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig1_pipeline.png", dpi=250, facecolor="white")
print("寫入", out / "fig1_pipeline.png")
