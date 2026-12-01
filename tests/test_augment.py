"""r02 新功能的測試：棋盤對稱擴增、驗證集切法的續訓防呆、登記簿的 recent5。

    python -m tests.test_augment
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.go_board import NEIGH, NN, STRIDE, encode, replay_and_sample  # noqa: E402
from src.packed_dataset import PackedGoGames, apply_symmetry  # noqa: E402
from src import run_registry  # noqa: E402

ok = 0
fail = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def run(args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)


# ---------------------------------------------------------------- 對稱本身
print("== 8 種對稱 ==")
grid = np.arange(NN).reshape(19, 19)
outs = [apply_symmetry(grid, s) for s in range(8)]
check("8 種結果兩兩不同", len({o.tobytes() for o in outs}) == 8)
check("sym 0 是恆等", np.array_equal(outs[0], grid))
check("每一種都只是重新排列格點", all(sorted(o.ravel().tolist()) == list(range(NN)) for o in outs))
# 群的封閉性：任兩種接連做，結果仍然是 8 種之一
closed = all(any(np.array_equal(apply_symmetry(apply_symmetry(grid, a), b), o) for o in outs)
             for a in range(8) for b in range(8))
check("接連做兩次仍是 8 種之一（是一個群）", closed)


def coord_map(sym):
    """原本第 i 個點，轉完之後跑到哪裡。"""
    t = apply_symmetry(grid, sym).ravel()
    m = np.empty(NN, np.int64)
    m[t] = np.arange(NN)
    return m


# ---------------------------------------------------------------- 和「轉過的棋譜重播」完全一致
print("\n== 轉特徵平面 = 先轉棋譜再重播 ==")
rng = np.random.default_rng(0)
board_pts = rng.permutation(NN)[:150]       # 150 手隨機但合法的落點（不重複，不會打劫）
moves = np.array([encode(int(p), 1 + (t % 2)) for t, p in enumerate(board_pts)], np.int16)
plies = np.array([10, 37, 80, 120, 149], np.int32)
base = replay_and_sample(moves, NEIGH, plies)
all_same = True
for s in range(8):
    m = coord_map(s)
    mv_s = np.array([encode(int(m[v % STRIDE]), v // STRIDE + 1) for v in moves], np.int16)
    want = replay_and_sample(mv_s, NEIGH, plies)
    got = np.stack([apply_symmetry(p, s) for p in base])
    if not np.array_equal(want, got):
        all_same = False
        print("    不一致的 sym:", s)
check("8 種對稱下所有 18 層平面都完全一致（含提子、氣數、這一手、前 4 手）", all_same)

# ---------------------------------------------------------------- Dataset 行為
print("\n== Dataset ==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_aug_"))
dummy = tmp / "dummy"
r = run(["src.make_fake_games", "--out", str(dummy), "--games", "400", "--players", "40", "--moves", "40"])
check("產生假資料", r.returncode == 0, r.stderr[-300:])

ds = PackedGoGames(dummy, k=4)
idx = np.arange(len(ds.labels))
val = ds.subset(idx, train=False, seed=0, augment="d4")
a1, _, _ = val[3]
a2, _, _ = val[3]
check("驗證集即使設了 d4 也不轉（結果固定）", np.array_equal(a1.numpy(), a2.numpy()))

tr_plain = ds.subset(idx, train=True, augment="none")
tr_aug = ds.subset(idx, train=True, augment="d4")
x, y, g = tr_aug[5]
check("擴增後形狀不變", tuple(x.shape) == (4, 18, 19, 19), str(tuple(x.shape)))
check("擴增後是連續記憶體", x.is_contiguous())
# 擴增只改方向：每個局面的子數、空點數、這一手的個數都不變
stones_ok = all(float(x[i, 0].sum() + x[i, 1].sum() + x[i, 2].sum()) == NN for i in range(4))
check("擴增後每個局面的黑白空加起來仍是 361", stones_ok)
seen = set()
for _ in range(40):
    xx, _, _ = tr_aug[5]
    seen.add(xx.numpy().tobytes())
check("同一盤棋多次取樣會出現不同方向", len(seen) > 5, str(len(seen)))
check("原本的 dataset 沒被 subset 改到", ds.augment == "none" and tr_plain.augment == "none")
try:
    ds.subset(idx, augment="d8")
    check("不合法的 augment 會報錯", False)
except ValueError:
    check("不合法的 augment 會報錯", True)

# ---------------------------------------------------------------- 訓練 + 續訓防呆
print("\n== 訓練與續訓防呆 ==")
ck = tmp / "ckpt" / "r02_test_sym8"
base_args = ["src.train_rank", "--data", str(dummy), "--ckpt", str(ck),
             "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
             "--eval-every", "40", "--save-every", "40", "--log-every", "40",
             "--workers", "0", "--warmup", "10", "--val-players-per-rank", "2"]
t1 = run(base_args + ["--steps", "40", "--augment", "d4"])
check("用 --augment d4 訓練成功", t1.returncode == 0, (t1.stdout + t1.stderr)[-400:])
check("開頭印出擴增設定", "擴增 d4" in t1.stdout, t1.stdout[:400])
cfg = json.loads((ck / "config.json").read_text(encoding="utf-8"))
check("config.json 記了 augment", cfg.get("augment") == "d4", str(cfg.get("augment")))
tab_d4 = run_registry.table(run_registry.load(ck))   # 登記簿反映「目前」設定，所以在改回 none 之前先存

i = base_args.index("--val-players-per-rank")
changed = base_args[:i + 1] + ["3"] + base_args[i + 2:]
t2 = run(changed + ["--steps", "80", "--augment", "d4"])
check("續訓時改驗證集切法會擋下來",
      t2.returncode != 0 and "不能改驗證集的切法" in (t2.stdout + t2.stderr),
      (t2.stdout + t2.stderr)[-300:])
t3 = run(base_args + ["--steps", "80", "--augment", "d4", "--seed", "1"])
check("續訓時改 seed 也會擋下來（seed 決定驗證集）",
      t3.returncode != 0 and "seed" in (t3.stdout + t3.stderr))
t4 = run(base_args + ["--steps", "80", "--augment", "none"])
check("續訓時改 augment 只提醒、照常續訓",
      t4.returncode == 0 and "[注意] augment" in t4.stdout and "[resume]" in t4.stdout,
      (t4.stdout + t4.stderr)[-400:])

# 舊 checkpoint（r01）沒有 augment 這個鍵：用預設值續訓不應該跳出提醒
from src.train_rank import check_resume_compat, parse_args  # noqa: E402
import io  # noqa: E402
import contextlib  # noqa: E402
a_now = parse_args(["--data", "x", "--ckpt", "y"])
legacy = {k: v for k, v in vars(a_now).items() if k != "augment"}
legacy = {k: (str(v) if isinstance(v, Path) else v) for k, v in legacy.items()}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    check_resume_compat(legacy, a_now)
check("舊 checkpoint 沒有 augment 鍵、用預設值續訓不會誤報", "augment" not in buf.getvalue(),
      buf.getvalue())

# ---------------------------------------------------------------- 登記簿
print("\n== 登記簿 ==")
cfg_old = {k: legacy.get(k) for k in run_registry.CONFIG_KEYS}
cfg_none = dict(cfg_old, augment="none")
cfg_d4 = dict(cfg_old, augment="d4")
check("augment=none 的雜湊和舊版（沒有這個鍵）相同",
      run_registry.config_hash(cfg_old) == run_registry.config_hash(cfg_none))
check("augment=d4 的雜湊不同", run_registry.config_hash(cfg_old) != run_registry.config_hash(cfg_d4))

tab = run_registry.table(run_registry.load(ck))
check("表格顯示 aug=d4", "aug=d4" in tab_d4, tab_d4)
check("改回 none 續訓後，表格跟著反映目前設定", "aug=" not in tab, tab)
check("表格有 recent5 欄", "recent5" in tab)
check("長名字不會擠壞欄位", "r02_test_sym8  " in tab, tab)

logp = tmp / "fake_log"
logp.mkdir()
with (logp / "log.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["step", "loss", "lr", "sec_per_step", "acc", "score_argmax", "score_bayes", "mae",
                "score_question"])
    for s, q in [(100, ""), (200, "0.1"), (300, "0.2"), (400, "0.3"), (500, "0.4"), (600, "0.5"),
                 (700, "0.6"), (800, "nan")]:
        w.writerow([s, 1.0, 1e-3, 0.04, "", "", "", "", q])
r5 = run_registry.recent_score(logp)
check("recent5 = 最後 5 次有效 eval 的平均", r5 is not None and abs(r5 - 0.4) < 1e-9, str(r5))
check("沒有 log.csv 時 recent5 是 None", run_registry.recent_score(tmp / "nope") is None)

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)
