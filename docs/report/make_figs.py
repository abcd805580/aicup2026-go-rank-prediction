"""報告「陸、分析與結論」的圖（讀 report_numbers.py 的輸出）。
  python3 docs/report/make_figs.py NUMBERS.npz OUT_DIR"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, ".")  # 在 repo 根目錄執行
from src.meta_matchmaking import decide  # noqa: E402
from src.meta_tied import score  # noqa: E402

for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
GREY, BLUE, LIGHT = "#9a9a9a", "#1f5fa8", "#c9c9c9"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
z = np.load(sys.argv[1], allow_pickle=True)
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
P, OWN, OPP, lab, n, pl = z["P"], z["OWN"], z["OPP"], z["lab"], z["n"], z["players"]
s, so, sp = score(P, lab), score(OWN, lab), score(OPP, lab)

# 圖 2：每題盤數 × 三種證據
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ns = [5, 10, 15, 20]
for arr, name, c, lw in ((so, "只看目標玩家自己的落子", LIGHT, 2), (sp, "只看對手的落子", GREY, 2), (s, "完整方法 L", BLUE, 2.6)):
    ys = [arr[n == k].mean() for k in ns]
    ax.plot(ns, ys, "o-", color=c, lw=lw, label=name)
    for k, y in zip(ns, ys):
        ax.annotate(f"{y:.3f}", (k, y), textcoords="offset points", xytext=(0, 8 if c == BLUE else -16), ha="center", fontsize=10, color=c if c != LIGHT else GREY)
ax.set_xticks(ns)
ax.set_xlabel("每題的盤數")
ax.set_ylabel("平均得分")
ax.set_ylim(0.5, 0.82)
ax.set_title("對手的落子比自己的落子更能判斷等級，而且盤數越多越準", fontsize=12, loc="left")
ax.legend(frameon=False, fontsize=10.5, loc="center right", bbox_to_anchor=(1.0, 0.45))
fig.tight_layout()
fig.savefig(out / "fig2_by_n.png", dpi=220)

# 圖 3：混淆矩陣（列 = 真實等級，依列標準化）＋各等級得分
d = decide(P)
C = np.zeros((10, 10))
for a, b in zip(lab, d):
    C[a, b] += 1
Cn = C / C.sum(1, keepdims=True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1.15, 1]})
im = a1.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
for i in range(10):
    for j in range(10):
        if Cn[i, j] >= 0.05:
            a1.text(j, i, f"{Cn[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=8.5, color="white" if Cn[i, j] > 0.5 else "#333333")
a1.set_xticks(range(10), LV, fontsize=10)
a1.set_yticks(range(10), LV, fontsize=10)
a1.set_xlabel("預測等級")
a1.set_ylabel("真實等級")
a1.set_title("(a) 混淆矩陣（每列加總為 1）", fontsize=11.5, loc="left")
a1.spines[:].set_visible(True)
per = [s[lab == k].mean() for k in range(10)]
a2.bar(range(10), per, color=[BLUE if k in (0, 9) else GREY for k in range(10)])
for k, v in enumerate(per):
    a2.text(k, v + 0.01, f"{v:.2f}".lstrip("0"), ha="center", fontsize=9.5)
a2.set_xticks(range(10), LV, fontsize=10)
a2.set_ylim(0, 1)
a2.set_ylabel("平均得分")
a2.set_title("(b) 各等級的得分：兩端最好、中段最難", fontsize=11.5, loc="left")
fig.tight_layout()
fig.savefig(out / "fig3_levels.png", dpi=220)

# 圖 4：成功與失敗的例子（每題 10 個等級的機率）
def prob(L):
    e = np.exp(L - L.max())
    return e / e.sum()


def pick_success():
    ok = (decide(P) == lab) & (decide(OPP) == lab) & (np.abs(decide(OWN) - lab) >= 2) & (pl == 7420) & (n == 5)
    return int(np.nonzero(ok)[0][0])


def pick_failure():
    m = np.nonzero((pl == 862) & (n == 10))[0]
    return int(m[0])


fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True)
for ax, (i, ttl) in zip(axes, ((pick_success(), "(a) 成功：目標玩家 D 級、5 盤"), (pick_failure(), "(b) 失敗：目標玩家 2D 級、10 盤"))):
    w = 0.27
    x = np.arange(10)
    for off, L, name, c in ((-w, OWN[i], "只看自己的落子", LIGHT), (0, OPP[i], "只看對手的落子", GREY), (w, P[i], "完整方法 L", BLUE)):
        ax.bar(x + off, prob(L), width=w, color=c, label=name)
    ax.axvline(lab[i], color="#c0392b", ls="--", lw=1.2)
    ax.text(lab[i] + 0.15, 0.93, "真實等級", color="#c0392b", fontsize=10.5)
    ax.set_xticks(x, LV, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title(ttl, fontsize=11.5, loc="left")
axes[0].set_ylabel("機率")
axes[0].legend(frameon=False, fontsize=10, loc="upper right")
fig.tight_layout()
fig.savefig(out / "fig4_examples.png", dpi=220)
i_s, i_f = pick_success(), pick_failure()
for nm, i in (("成功", i_s), ("失敗", i_f)):
    print(nm, "題", i, "真實", LV[lab[i]], "盤數", n[i], "自己→", LV[decide(OWN[i:i + 1])[0]], "對手→", LV[decide(OPP[i:i + 1])[0]], "L→", LV[decide(P[i:i + 1])[0]],
          "L 機率最高", round(float(prob(P[i]).max()), 2))
